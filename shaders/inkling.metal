// =============================================================================
// inkling.metal — High-Speed Native Apple Silicon Metal 3.1 / 4.0 Compute Suite
// for Inkling-2-Mini (`general.architecture == "inkling2_loop"`).
//
// Paired with `q4k_gemv.metal`, `iq_gemv.metal`, and `ane_bridge.metal` in the
// same Metal library (all symbols prefixed `ink_` for zero collisions).
//
// Performance architecture:
//   - Apple7+ hardware `simdgroup_float8x8` MMA (`BM=64, BN=32` when M >= 48, `32x32` fallback,
//     aliased `sOut` in `< 7 KB` TG SRAM, `[[max_total_threads_per_threadgroup(128)]]`)
//     for ALL F32, BF16, Q8_0 dense projections AND grouped MoE (`gate_up`+SiTU & `down`)!
//   - Single-pass register-resident RMSNorm (`float v[9]`) specialized for `H == 2304` (0-ULP).
//   - BF16 prefill activation stream (`cur`, `norm_blocks`, loop-ctrl, MoE SiTU) with FP32 compute.
//   - GQA + multi-query shared-KV Split-K attention (`16`-token FP16 K/V tile in `8 KB` TG SRAM).
//   - Hardware `constant InkIqTables*` broadcast cache for all IQ1/IQ2 MoE kernels.
//   - 8-lane sub-warp wide-load Q2_0 & IQ4_NL MoE decode + full-SG `ctrl_down` GEMV.
//
// Compiles with 0 warnings under both `-std=metal3.1 -ffast-math -Wall -Werror`
// and `-std=metal4.0 -ffast-math -Wall -Werror`.
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Parameter Structs (16-byte aligned)
// =============================================================================

struct InkNormParams {
    uint  T;
    uint  H;
    float eps;
    uint  pad0;
};

struct InkMixParams {
    uint  T;
    uint  H;
    uint  n_blocks;   // number of completed blocks in `norm_blocks` (0..4)
    uint  n_queries;  // 1 (SWA / FFN / output), 3 (full-attn), 4 (loop msg)
    float inv_sqrt_h; // 1.0f / sqrt(float(H))
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

struct InkLoopCtrlParams {
    uint T;
    uint H;
    uint pad0;
    uint pad1;
};

struct InkShortConvParams {
    uint  T;
    uint  C;           // channels (1024 for K/V, 2304 for attn_post/ffn_post)
    uint  head_dim;    // 128 when has_dynamic != 0
    uint  has_dynamic; // 0 = static only, 1 = static + dynamic per-head taps
    float inv_sqrt_n;  // 1/sqrt(5) for static, 1/3 for static+dynamic
    uint  add_res;     // 0 = no residual add, 1 = add `res_in` after scale
    uint  pad0;
    uint  pad1;
};

struct InkQkClipParams {
    uint  T;
    uint  n_heads;
    uint  head_dim;
    uint  has_scale;     // 1 = multiply by per-channel clip_scale, 0 = none
    float threshold;     // qk_clip or relative_clip
    uint  apply_tau;     // 1 = multiply by tau[t], 0 = no tau
    uint  pos_start;     // starting sequence position
    uint  k_cap;         // KV cache ring capacity (for K write)
    uint  is_swa;        // 1 = circular pos % k_cap, 0 = linear pos
    uint  write_kv;      // 1 = write FP16 K into k_cache, 0 = write F32 out
    float log_floor_inv; // 1.0f / float(log_scale_floor)
    float log_alpha;     // log_scale_alpha
};

struct InkVNormParams {
    uint  T;
    uint  n_head_kv;
    uint  head_dim;
    float eps;
    uint  pos_start;
    uint  k_cap;
    uint  is_swa;
    uint  pad0;
};

struct InkAttnParams {
    uint  T;
    uint  n_head;       // 24
    uint  n_head_kv;    // 8
    uint  head_dim;     // 128
    uint  pos_start;    // starting position of chunk
    uint  k_cap;        // KV cache ring capacity
    uint  is_swa;       // 1 = SWA, 0 = global
    uint  swa_window;   // 1024
    uint  rel_len;      // 16
    uint  rel_extent;   // 1024
    uint  n_splits;     // Split-K partitions (1..16)
    float scale;        // 1.0f / sqrt(128.0f)
    uint  gate_is_fp16; // 0 = BF16 GPU gate, 1 = FP16 ANE gate
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

struct InkMatParams {
    uint M; // output rows
    uint K; // input cols
    uint T; // tokens
    uint pad0;
};

struct InkRouterParams {
    uint  T;
    uint  n_expert;     // 128
    uint  k_used;       // 8
    float weight_scale; // 8.0f
    float norm_eps;     // 1e-20f
    uint  has_bias;     // 1
    uint  pad0;
    uint  pad1;
};

struct InkMoeParams {
    uint  T;
    uint  K;            // input dim (2304 for gate_up, 1152 for down)
    uint  N_out;        // output dim (1152 for gate_up->SiTU, 2304 for down)
    uint  k_used;       // 8
    uint  n_expert;     // 128
    float situ_beta;    // 4.0f
    float situ_lb;      // 25.0f
    uint  act_bf16;     // 0 = FP32 MoE intermediates, 1 = BF16 MoE intermediates
};

struct InkGroupBuildParams {
    uint total_slots; // T * k_used
    uint n_expert;    // 128
    uint tile_bt;     // 32
    uint k_used;      // 8
};

struct InkArgmaxParams {
    uint vocab_unpadded;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct InkShortlistLmParams {
    uint  K_short;
    uint  H;
    float softcap;
    uint  pad0;
};

struct InkLmBatchParams {
    uint  M;
    uint  K;
    uint  B;
    float softcap;
};

struct InkArgmaxBatchParams {
    uint vocab_unpadded;
    uint n_rows;
    uint row_stride;
    uint pad0;
};

struct InkLoopCtrlStackParams {
    uint T;
    uint H;
    uint gate_rank;
    uint ctrl_base;
    uint n_ctrl;
    uint shared_cur;
    uint pad0;
    uint pad1;
};

struct InkMoeFusedPostParams {
    uint  T;
    uint  K;
    uint  N_out;
    uint  k_used;
    uint  n_expert;
    float inv_sqrt_n;
    uint  add_res;
    uint  pad0;
};

struct InkDsTapParams {
    uint T;
    uint H;
    uint tap_idx;
    uint num_taps;
    uint src_bf16;
    uint row_idx;
    uint pad0;
    uint pad1;
};

struct InkDsMixParams {
    uint  rows;
    uint  H;
    uint  row_off;
    float eps;
    float a0;
    float a1;
    float a2;
    float a3;
};

struct InkDsBlockParams {
    uint  H;
    uint  B;
    float eps;
    uint  has_res;
};

struct InkDsRopeParams {
    uint  rows;
    uint  start_pos;
    uint  cap;
    uint  n_heads;
    uint  n_kv;
    uint  is_ring;
    float eps;
    float theta;
};

struct InkDsAttnParams {
    uint  B;
    uint  n_head;
    uint  n_head_kv;
    uint  head_dim;
    uint  prefix_len;
    uint  cap;
    uint  is_ring;
    uint  window;
    uint  n_splits;
    float scale;
    uint  pad0;
    uint  pad1;
};

struct InkDsMarkovCtxParams {
    uint H;
    uint rank;
    uint count;
    uint pad0;
};

struct InkDsMarkovStepParams {
    uint step;
    uint rank;
    uint n_blks_row;
    uint pad0;
};

struct InkDsMarkovVocabParams {
    uint  V;
    uint  step;
    float softcap;
    uint  pad0;
};

struct InkD2ConvParams {
    uint B;          // block rows (e.g. 8)
    uint H;          // hidden (2304)
    uint side;       // 0 = prepare, 1 = finish
    uint add_to_out; // 0 = overwrite out, 1 = out += v
};

struct InkD2TopkParams {
    uint K;          // draft slots (1..15)
    uint n_vocab;    // vocab_unpadded (200058)
    uint row_stride; // logits row stride
    uint pad0;
};

struct InkD2SelectorParams {
    uint  K;             // draft slots (1..15)
    uint  rank;          // 256
    uint  anchor_tok;    // anchor token ID
    uint  use_sampling;  // 0 = greedy, 1 = stochastic
    float temperature;
    float min_p;
    float unary_softcap;
    uint  pad0;
    ulong seed;
    ulong pad1;
};

// Packed 21,504-byte IQ codebook table matching `gguf::build_iq_tables_gpu_bytes()`.
struct InkIqTables {
    uint2  iq2xxs_grid[256];
    uint2  iq2xs_grid[512];
    uint2  iq2s_grid[1024];
    uint   iq3xxs_grid[256];
    uint   iq3s_grid[512];
    ushort iq1s_grid[2048];
};

constant float ink_kvalues_iq4nl_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

constant uint INK_MOE_FMT_IQ2XXS = 0u;
constant uint INK_MOE_FMT_IQ2XS  = 1u;
constant uint INK_MOE_FMT_IQ2S   = 2u;
constant uint INK_MOE_FMT_IQ1S   = 3u;
constant uint INK_MOE_FMT_IQ1M   = 4u;
constant uint INK_MOE_FMT_Q4K    = 5u;
constant uint INK_MOE_FMT_Q5K    = 6u;
constant uint INK_MOE_FMT_IQ4XS  = 7u;
constant uint INK_MOE_FMT_Q6K    = 8u;

static inline uint ink_moe_block_bytes(uint fmt) {
    if (fmt == INK_MOE_FMT_IQ2XXS) return  66u;
    if (fmt == INK_MOE_FMT_IQ2XS)  return  74u;
    if (fmt == INK_MOE_FMT_IQ2S)   return  82u;
    if (fmt == INK_MOE_FMT_IQ1S)   return  50u;
    if (fmt == INK_MOE_FMT_IQ1M)   return  56u;
    if (fmt == INK_MOE_FMT_Q4K)    return 144u;
    if (fmt == INK_MOE_FMT_Q5K)    return 176u;
    if (fmt == INK_MOE_FMT_IQ4XS)  return 136u;
    return 210u; // Q6K
}

// =============================================================================
// Low-Level Helpers
// =============================================================================

static inline float4 ink_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16u),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16u),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

static inline float4 ink_ld_bf4(const device bfloat* p) {
    return ink_bf4_to_f4(*(reinterpret_cast<const device uint2*>(p)));
}

static inline ushort ink_ld_u16(const device uchar* p) {
    return *(reinterpret_cast<const device ushort*>(p));
}

static inline half ink_ld_half(const device uchar* p) {
    return as_type<half>(ink_ld_u16(p));
}

static inline ushort2 ink_ld_u16x2(const device uchar* p) {
    return ushort2(*(reinterpret_cast<const device packed_ushort2*>(p)));
}

static inline uint ink_ld_u32_unaligned(const device uchar* p) {
    const ushort2 v = ink_ld_u16x2(p);
    return uint(v.x) | (uint(v.y) << 16u);
}

static inline uint ink_parity_signs(uint s7) {
    return s7 | ((metal::popcount(s7) & 1u) << 7u);
}

static inline float ink_hw_sum(float v) {
    v += metal::simd_shuffle_xor(v, ushort(1));
    v += metal::simd_shuffle_xor(v, ushort(2));
    v += metal::simd_shuffle_xor(v, ushort(4));
    v += metal::simd_shuffle_xor(v, ushort(8));
    return v;
}

static inline float ink_sw8_sum(float v) {
    v += metal::simd_shuffle_xor(v, ushort(1));
    v += metal::simd_shuffle_xor(v, ushort(2));
    v += metal::simd_shuffle_xor(v, ushort(4));
    return v;
}

static inline float ink_sigmoid_f32(float x) {
    return 1.0f / (1.0f + metal::precise::exp(-metal::clamp(x, -40.0f, 40.0f)));
}

static inline float ink_tanh_f32(float x) {
    return metal::precise::tanh(metal::clamp(x, -20.0f, 20.0f));
}

static inline float ink_apply_softcap(float v, float softcap) {
    return (softcap > 0.0f) ? (softcap * ink_tanh_f32(v / softcap)) : v;
}

static inline float ink_situ_f32(float g, float u, float beta, float lb) {
    const float act = beta * ink_tanh_f32(g / beta) * ink_sigmoid_f32(g);
    const float up  = (lb > 0.0f) ? (lb * ink_tanh_f32(u / lb)) : u;
    return act * up;
}

static inline float ink_compute_tau(uint pos, float log_floor_inv, float log_alpha) {
    const float ratio = metal::max(1.0f, float(pos + 1u) * log_floor_inv);
    return 1.0f + log_alpha * metal::precise::log(ratio);
}

static inline float4 ink_iq_dequant4_signed_f4(uint g, uint s4, float scale) {
    const float4 v = float4(as_type<uchar4>(g)) * scale;
    const uint4 sm = (uint4(s4) << uint4(31u, 30u, 29u, 28u)) & uint4(0x80000000u);
    return as_type<float4>(as_type<uint4>(v) ^ sm);
}

// `OraLLMCompress/ora-vllm` 0x6400 FP16-magic unpack for 4 u8 lattice magnitudes + 2-op sign mask.
// Exact for all u8 values in [0..255] -> 0-ULP bit-exact with `ink_iq_dequant4_signed_f4`!
static inline float4 ink_iq_dequant4_signed_ora_f4(uint g, uint s4, float scale) {
    const uint p0 = (g & 0x000000FFu) | ((g & 0x0000FF00u) << 8u) | 0x64006400u;
    const uint p1 = ((g >> 16u) & 0x000000FFu) | ((g >> 8u) & 0x00FF0000u) | 0x64006400u;
    const half2 h0 = as_type<half2>(p0) - half2(1024.0h);
    const half2 h1 = as_type<half2>(p1) - half2(1024.0h);
    const uint sm0 = ((s4 & 3u) * 0x40008000u) & 0x80008000u;
    const uint sm1 = (((s4 >> 2u) & 3u) * 0x40008000u) & 0x80008000u;
    const half2 sh0 = as_type<half2>(as_type<uint>(h0) ^ sm0);
    const half2 sh1 = as_type<half2>(as_type<uint>(h1) ^ sm1);
    return float4(float(sh0.x), float(sh0.y), float(sh1.x), float(sh1.y)) * scale;
}

// Register-only IQ4_NL / IQ4_XS codebook decode (`OraLLMCompress/ora-vllm` + `0x6400` FP16 magic):
// Packs all 16 biased values (kvalues_iq4nl[i] + 128) into two 64-bit integer registers ->
// zero constant-memory LUT gathers, 0-ULP bit-exact with `ink_kvalues_iq4nl_f[16]`!
static inline uchar ink_iq4nl_reg_u8(uint n) {
    const ulong w = ((n & 8u) != 0u) ? 0xF1D9C5B5A6998D81ul : 0x766A5D4F3F2D1801ul;
    return uchar((w >> ((n & 7u) << 3u)) & 0xFFul);
}

static inline half4 ink_iq4nl_reg_h4(uint n4) {
    const uint b0 = uint(ink_iq4nl_reg_u8( n4         & 0x0Fu));
    const uint b1 = uint(ink_iq4nl_reg_u8((n4 >>  8u) & 0x0Fu));
    const uint b2 = uint(ink_iq4nl_reg_u8((n4 >> 16u) & 0x0Fu));
    const uint b3 = uint(ink_iq4nl_reg_u8((n4 >> 24u) & 0x0Fu));
    const half2 h01 = as_type<half2>(0x64006400u | b0 | (b1 << 16u)) - half2(1152.0h);
    const half2 h23 = as_type<half2>(0x64006400u | b2 | (b3 << 16u)) - half2(1152.0h);
    return half4(h01, h23);
}

static inline float4 ink_iq4nl_reg_f4(uint n4) {
    return float4(ink_iq4nl_reg_h4(n4));
}

// `trymirai/uzu` branchless 4-nibble unpack from 32-bit `q`:
//   - low nibbles (`is_hi == 0`): `(p & 0x000F000Fu) | 0x64006400u` - `1024.0h`
//   - high nibbles (`is_hi != 0`): `(p & 0x00F000F0u) | 0x54005400u` - `64.0h` (ZERO right-shift!)
// Exact for all nibbles [0..15] -> 0-ULP bit-exact with shift+mask!
static inline float4 ink_uzu_unpack4_nibbles_f4(uint q, uint is_hi) {
    const uint p0 = (q & 0x000000FFu) | ((q & 0x0000FF00u) << 8u);
    const uint p1 = ((q >> 16u) & 0x000000FFu) | ((q >> 8u) & 0x00FF0000u);
    half2 h0, h1;
    if (is_hi != 0u) {
        h0 = as_type<half2>((p0 & 0x00F000F0u) | 0x54005400u) - half2(64.0h);
        h1 = as_type<half2>((p1 & 0x00F000F0u) | 0x54005400u) - half2(64.0h);
    } else {
        h0 = as_type<half2>((p0 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
        h1 = as_type<half2>((p1 & 0x000F000Fu) | 0x64006400u) - half2(1024.0h);
    }
    return float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y));
}

// `trymirai/uzu` branchless Q4_0 signed 4-nibble unpack (`(nibble - 8) * d`):
//   - low nibbles: `(p & 0x000F000Fu) | 0x64006400u` - `1032.0h` (`1024 + 8`)
//   - high nibbles: `(p & 0x00F000F0u) | 0x54005400u` - `72.0h` (`64 + 8`, ZERO right-shift!)
static inline float4 ink_q4_0_unpack4_f4(uint q, uint is_hi, float d) {
    const uint p0 = (q & 0x000000FFu) | ((q & 0x0000FF00u) << 8u);
    const uint p1 = ((q >> 16u) & 0x000000FFu) | ((q >> 8u) & 0x00FF0000u);
    half2 h0, h1;
    if (is_hi != 0u) {
        h0 = as_type<half2>((p0 & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
        h1 = as_type<half2>((p1 & 0x00F000F0u) | 0x54005400u) - half2(72.0h);
    } else {
        h0 = as_type<half2>((p0 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
        h1 = as_type<half2>((p1 & 0x000F000Fu) | 0x64006400u) - half2(1032.0h);
    }
    return float4(float(h0.x), float(h0.y), float(h1.x), float(h1.y)) * d;
}

static inline void ink_iq1_dequant8_f4x2(ushort g16, float dl, float dm, thread float4& out0, thread float4& out1) {
    const uint g = uint(g16);
    const float4 c0 = float4(
        float( g        & 3u),
        float((g >> 2u) & 3u),
        float((g >> 4u) & 3u),
        float((g >> 6u) & 3u)
    );
    const float4 c1 = float4(
        float((g >>  8u) & 3u),
        float((g >> 10u) & 3u),
        float((g >> 12u) & 3u),
        float((g >> 14u) & 3u)
    );
    out0 = (c0 + dm) * dl;
    out1 = (c1 + dm) * dl;
}

// Aliased threadgroup SRAM unions: `sOut[32][36]` (4,608 B) reuses dead `sX + sW` after K-loop!
struct InkMma32x32AB {
    half sX[32][36];
    half sW[32][36];
};

union InkMma32x32Shared {
    InkMma32x32AB ab;
    float sOut[32][36];
};

struct InkMma64x32AB {
    half sX[64][36];
    half sW[32][36];
};

union InkMma64x32Shared {
    InkMma64x32AB ab;
    float sOut[32][36];
};

// Shared helper: run 4x4=16 hardware Apple7 FP16xFP16->FP32 MMA steps on
// `half sX[32][36]` and `half sW[32][36]` (2x MMA throughput + 2x occupancy vs FP32!).
static inline void ink_mma_32x32_k32_h(
    const threadgroup half (*sX)[36],
    const threadgroup half (*sW)[36],
    uint sg_t,
    uint sg_m,
    thread simdgroup_float8x8 acc[2][2])
{
    #pragma unroll
    for (uint ks = 0u; ks < 32u; ks += 8u) {
        simdgroup_half8x8 a0, a1, b0, b1;
        simdgroup_load(a0, &sX[0][0], 36ul, ulong2(ks, sg_t + 0u), false);
        simdgroup_load(a1, &sX[0][0], 36ul, ulong2(ks, sg_t + 8u), false);
        simdgroup_load(b0, &sW[0][0], 36ul, ulong2(ks, sg_m + 0u), true);
        simdgroup_load(b1, &sW[0][0], 36ul, ulong2(ks, sg_m + 8u), true);
        simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
    }
}

// BM=64, BN=32, BK=32 hardware Apple7 FP16xFP16->FP32 MMA (`ml-explore/mlx` PR #5249):
// Each dequantized `32x32` weight tile serves 64 token rows (2x weight reuse, 0 extra RAM!).
static inline void ink_mma_64x32_k32_h(
    const threadgroup half (*sX)[36],
    const threadgroup half (*sW)[36],
    uint sg_t,
    uint sg_m,
    thread simdgroup_float8x8 acc[4][2])
{
    #pragma unroll
    for (uint ks = 0u; ks < 32u; ks += 8u) {
        simdgroup_half8x8 a0, a1, a2, a3, b0, b1;
        simdgroup_load(a0, &sX[0][0], 36ul, ulong2(ks, sg_t +  0u), false);
        simdgroup_load(a1, &sX[0][0], 36ul, ulong2(ks, sg_t +  8u), false);
        simdgroup_load(a2, &sX[0][0], 36ul, ulong2(ks, sg_t + 16u), false);
        simdgroup_load(a3, &sX[0][0], 36ul, ulong2(ks, sg_t + 24u), false);
        simdgroup_load(b0, &sW[0][0], 36ul, ulong2(ks, sg_m +  0u), true);
        simdgroup_load(b1, &sW[0][0], 36ul, ulong2(ks, sg_m +  8u), true);
        simdgroup_multiply_accumulate(acc[0][0], a0, b0, acc[0][0]);
        simdgroup_multiply_accumulate(acc[0][1], a0, b1, acc[0][1]);
        simdgroup_multiply_accumulate(acc[1][0], a1, b0, acc[1][0]);
        simdgroup_multiply_accumulate(acc[1][1], a1, b1, acc[1][1]);
        simdgroup_multiply_accumulate(acc[2][0], a2, b0, acc[2][0]);
        simdgroup_multiply_accumulate(acc[2][1], a2, b1, acc[2][1]);
        simdgroup_multiply_accumulate(acc[3][0], a3, b0, acc[3][0]);
        simdgroup_multiply_accumulate(acc[3][1], a3, b1, acc[3][1]);
    }
}

// =============================================================================
// 1. Cast & Single-Pass Register-Resident RMSNorm Kernels (`H == 2304` -> `v[9]`)
// =============================================================================

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_rms_norm_bf16_to_f32(
    const device bfloat*    x [[buffer(0)]],
    const device float*     w [[buffer(1)]],
    device float*           y [[buffer(2)]],
    constant InkNormParams& p [[buffer(3)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const device bfloat* xr = x + ulong(t) * ulong(p.H);
    device float*        yr = y + ulong(t) * ulong(p.H);

    threadgroup float sg_sum[8];
    if (p.H == 2304u) {
        float v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const float val = float(xr[tid + i * 256u]);
            v[i] = val;
            ss = metal::fma(val, val, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_sum[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float total = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
            if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(total / 2304.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sum[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            yr[d] = v[i] * inv * w[d];
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        const float v = float(xr[d]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float total = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
        if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    for (uint d = tid; d < p.H; d += 256u) {
        yr[d] = float(xr[d]) * inv * w[d];
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_rms_norm_bf16_to_bf16(
    const device bfloat*    x [[buffer(0)]],
    const device float*     w [[buffer(1)]],
    device bfloat*          y [[buffer(2)]],
    constant InkNormParams& p [[buffer(3)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const device bfloat* xr = x + ulong(t) * ulong(p.H);
    device bfloat*       yr = y + ulong(t) * ulong(p.H);

    threadgroup float sg_sum[8];
    if (p.H == 2304u) {
        float v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const float val = float(xr[tid + i * 256u]);
            v[i] = val;
            ss = metal::fma(val, val, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_sum[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float total = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
            if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(total / 2304.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sum[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            yr[d] = bfloat(v[i] * inv * w[d]);
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        const float v = float(xr[d]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float total = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
        if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    for (uint d = tid; d < p.H; d += 256u) {
        yr[d] = bfloat(float(xr[d]) * inv * w[d]);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_rms_norm_f32_to_bf16(
    const device float*     x [[buffer(0)]],
    const device float*     w [[buffer(1)]],
    device bfloat*          y [[buffer(2)]],
    constant InkNormParams& p [[buffer(3)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const device float* xr = x + ulong(t) * ulong(p.H);
    device bfloat*      yr = y + ulong(t) * ulong(p.H);

    threadgroup float sg_sum[8];
    if (p.H == 2304u) {
        float v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const float val = xr[tid + i * 256u];
            v[i] = val;
            ss = metal::fma(val, val, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_sum[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float total = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
            if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(total / 2304.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sum[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            yr[d] = bfloat(v[i] * inv * w[d]);
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        const float v = xr[d];
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float total = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
        if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    for (uint d = tid; d < p.H; d += 256u) {
        yr[d] = bfloat(xr[d] * inv * w[d]);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_rms_norm_unit_f32(
    const device float*     x [[buffer(0)]],
    device float*           y [[buffer(1)]],
    constant InkNormParams& p [[buffer(2)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const device float* xr = x + ulong(t) * ulong(p.H);
    device float*       yr = y + ulong(t) * ulong(p.H);

    threadgroup float sg_sum[8];
    if (p.H == 2304u) {
        float v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const float val = xr[tid + i * 256u];
            v[i] = val;
            ss = metal::fma(val, val, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_sum[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float total = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
            if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(total / 2304.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sum[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            yr[d] = v[i] * inv;
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        const float v = xr[d];
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float total = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
        if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    for (uint d = tid; d < p.H; d += 256u) {
        yr[d] = xr[d] * inv;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_rms_norm_unit_bf16(
    const device bfloat*    x [[buffer(0)]],
    device bfloat*          y [[buffer(1)]],
    constant InkNormParams& p [[buffer(2)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const device bfloat* xr = x + ulong(t) * ulong(p.H);
    device bfloat*       yr = y + ulong(t) * ulong(p.H);

    threadgroup float sg_sum[8];
    if (p.H == 2304u) {
        float v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const float val = float(xr[tid + i * 256u]);
            v[i] = val;
            ss = metal::fma(val, val, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_sum[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float total = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
            if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(total / 2304.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sum[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            yr[d] = bfloat(v[i] * inv);
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < p.H; d += 256u) {
        const float v = float(xr[d]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float total = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
        if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(total / float(p.H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    for (uint d = tid; d < p.H; d += 256u) {
        yr[d] = bfloat(float(xr[d]) * inv);
    }
}

kernel void ink_f32_to_bf16(
    const device float* x [[buffer(0)]],
    device bfloat*      y [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        y[gid] = bfloat(x[gid]);
    }
}

kernel void ink_bf16_to_f32_vec(
    const device bfloat* x [[buffer(0)]],
    device float*        y [[buffer(1)]],
    constant uint&       n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        y[gid] = float(x[gid]);
    }
}

kernel void ink_copy_f32_vec(
    const device float* x [[buffer(0)]],
    device float*       y [[buffer(1)]],
    constant uint&      n [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < n) {
        y[gid] = x[gid];
    }
}

// =============================================================================
// 2. Attention Residuals Depth-Mix (`ink_attn_res_mix`)
// =============================================================================

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_attn_res_mix(
    const device float*    norm_blocks [[buffer(0)]],
    const device float*    cur         [[buffer(1)]],
    const device float*    query       [[buffer(2)]],
    device float*          out         [[buffer(3)]],
    constant InkMixParams& p           [[buffer(4)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const uint H        = p.H;
    const uint n_blocks = p.n_blocks;
    const uint n_states = n_blocks + 1u;
    const ulong block_stride = ulong(p.T) * ulong(H);
    const ulong tok_off      = ulong(t) * ulong(H);

    const device float* cur_r = cur + tok_off;
    threadgroup float sg_tmp[8];
    threadgroup float probs[8];

    if (H == 2304u) {
        float cur_v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const float v = cur_r[tid + i * 256u];
            cur_v[i] = v;
            ss = metal::fma(v, v, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_tmp[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
            if (ln == 0u) sg_tmp[0] = metal::precise::rsqrt(tot / 2304.0f + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float cur_inv = sg_tmp[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            cur_v[i] *= cur_inv;
        }

        for (uint q = 0u; q < p.n_queries; ++q) {
            const device float* qr = query + ulong(q) * 2304ul;

            for (uint k = 0u; k < n_states; ++k) {
                float dot = 0.0f;
                if (k < n_blocks) {
                    const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                    #pragma unroll
                    for (uint i = 0u; i < 9u; ++i) {
                        const uint d = tid + i * 256u;
                        dot = metal::fma(bk[d], qr[d], dot);
                    }
                } else {
                    #pragma unroll
                    for (uint i = 0u; i < 9u; ++i) {
                        const uint d = tid + i * 256u;
                        dot = metal::fma(cur_v[i], qr[d], dot);
                    }
                }
                dot = metal::simd_sum(dot);
                if (ln == 0u) sg_tmp[sg] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
                    if (ln == 0u) probs[k] = tot * p.inv_sqrt_h;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tid == 0u) {
                float m = probs[0];
                for (uint k = 1u; k < n_states; ++k) {
                    m = metal::max(m, probs[k]);
                }
                float sum_e = 0.0f;
                for (uint k = 0u; k < n_states; ++k) {
                    const float e = metal::precise::exp(probs[k] - m);
                    probs[k] = e;
                    sum_e += e;
                }
                const float inv_s = 1.0f / sum_e;
                for (uint k = 0u; k < n_states; ++k) {
                    probs[k] *= inv_s;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device float* out_r = out + ulong(q) * block_stride + tok_off;
            const float p_cur = probs[n_blocks];
            #pragma unroll
            for (uint i = 0u; i < 9u; ++i) {
                const uint d = tid + i * 256u;
                float acc = cur_v[i] * p_cur;
                for (uint k = 0u; k < n_blocks; ++k) {
                    const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                    acc = metal::fma(bk[d], probs[k], acc);
                }
                out_r[d] = acc;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float v = cur_r[d];
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_tmp[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
        if (ln == 0u) sg_tmp[0] = metal::precise::rsqrt(tot / float(H) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float cur_inv = sg_tmp[0];

    for (uint q = 0u; q < p.n_queries; ++q) {
        const device float* qr = query + ulong(q) * ulong(H);

        for (uint k = 0u; k < n_states; ++k) {
            float dot = 0.0f;
            if (k < n_blocks) {
                const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                for (uint d = tid; d < H; d += 256u) {
                    dot = metal::fma(bk[d], qr[d], dot);
                }
            } else {
                for (uint d = tid; d < H; d += 256u) {
                    dot = metal::fma(cur_r[d] * cur_inv, qr[d], dot);
                }
            }
            dot = metal::simd_sum(dot);
            if (ln == 0u) sg_tmp[sg] = dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
                if (ln == 0u) probs[k] = tot * p.inv_sqrt_h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            float m = probs[0];
            for (uint k = 1u; k < n_states; ++k) {
                m = metal::max(m, probs[k]);
            }
            float sum_e = 0.0f;
            for (uint k = 0u; k < n_states; ++k) {
                const float e = metal::precise::exp(probs[k] - m);
                probs[k] = e;
                sum_e += e;
            }
            const float inv_s = 1.0f / sum_e;
            for (uint k = 0u; k < n_states; ++k) {
                probs[k] *= inv_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* out_r = out + ulong(q) * block_stride + tok_off;
        for (uint d = tid; d < H; d += 256u) {
            float acc = (cur_r[d] * cur_inv) * probs[n_blocks];
            for (uint k = 0u; k < n_blocks; ++k) {
                const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                acc = metal::fma(bk[d], probs[k], acc);
            }
            out_r[d] = acc;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// BF16 Prefill Activations (`ggml-org/llama.cpp` PR #35361):
// Reads BF16 `norm_blocks` and `cur`, computes RMS/dots/softmax/mix in FP32, rounds once to BF16!
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_attn_res_mix_bf16(
    const device bfloat*   norm_blocks [[buffer(0)]],
    const device bfloat*   cur         [[buffer(1)]],
    const device float*    query       [[buffer(2)]],
    device bfloat*         out         [[buffer(3)]],
    constant InkMixParams& p           [[buffer(4)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const uint H        = p.H;
    const uint n_blocks = p.n_blocks;
    const uint n_states = n_blocks + 1u;
    const ulong block_stride = ulong(p.T) * ulong(H);
    const ulong tok_off      = ulong(t) * ulong(H);

    const device bfloat* cur_r = cur + tok_off;
    threadgroup float sg_tmp[8];
    threadgroup float probs[8];

    if (H == 2304u) {
        float cur_v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const float v = float(cur_r[tid + i * 256u]);
            cur_v[i] = v;
            ss = metal::fma(v, v, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_tmp[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
            if (ln == 0u) sg_tmp[0] = metal::precise::rsqrt(tot / 2304.0f + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float cur_inv = sg_tmp[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            cur_v[i] *= cur_inv;
        }

        for (uint q = 0u; q < p.n_queries; ++q) {
            const device float* qr = query + ulong(q) * 2304ul;

            for (uint k = 0u; k < n_states; ++k) {
                float dot = 0.0f;
                if (k < n_blocks) {
                    const device bfloat* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                    #pragma unroll
                    for (uint i = 0u; i < 9u; ++i) {
                        const uint d = tid + i * 256u;
                        dot = metal::fma(float(bk[d]), qr[d], dot);
                    }
                } else {
                    #pragma unroll
                    for (uint i = 0u; i < 9u; ++i) {
                        const uint d = tid + i * 256u;
                        dot = metal::fma(cur_v[i], qr[d], dot);
                    }
                }
                dot = metal::simd_sum(dot);
                if (ln == 0u) sg_tmp[sg] = dot;
                threadgroup_barrier(mem_flags::mem_threadgroup);
                if (sg == 0u) {
                    const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
                    if (ln == 0u) probs[k] = tot * p.inv_sqrt_h;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            if (tid == 0u) {
                float m = probs[0];
                for (uint k = 1u; k < n_states; ++k) {
                    m = metal::max(m, probs[k]);
                }
                float sum_e = 0.0f;
                for (uint k = 0u; k < n_states; ++k) {
                    const float e = metal::precise::exp(probs[k] - m);
                    probs[k] = e;
                    sum_e += e;
                }
                const float inv_s = 1.0f / sum_e;
                for (uint k = 0u; k < n_states; ++k) {
                    probs[k] *= inv_s;
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            device bfloat* out_r = out + ulong(q) * block_stride + tok_off;
            const float p_cur = probs[n_blocks];
            #pragma unroll
            for (uint i = 0u; i < 9u; ++i) {
                const uint d = tid + i * 256u;
                float acc = cur_v[i] * p_cur;
                for (uint k = 0u; k < n_blocks; ++k) {
                    const device bfloat* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                    acc = metal::fma(float(bk[d]), probs[k], acc);
                }
                out_r[d] = bfloat(acc);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float v = float(cur_r[d]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_tmp[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
        if (ln == 0u) sg_tmp[0] = metal::precise::rsqrt(tot / float(H) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float cur_inv = sg_tmp[0];

    for (uint q = 0u; q < p.n_queries; ++q) {
        const device float* qr = query + ulong(q) * ulong(H);

        for (uint k = 0u; k < n_states; ++k) {
            float dot = 0.0f;
            if (k < n_blocks) {
                const device bfloat* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                for (uint d = tid; d < H; d += 256u) {
                    dot = metal::fma(float(bk[d]), qr[d], dot);
                }
            } else {
                for (uint d = tid; d < H; d += 256u) {
                    dot = metal::fma(float(cur_r[d]) * cur_inv, qr[d], dot);
                }
            }
            dot = metal::simd_sum(dot);
            if (ln == 0u) sg_tmp[sg] = dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
                if (ln == 0u) probs[k] = tot * p.inv_sqrt_h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            float m = probs[0];
            for (uint k = 1u; k < n_states; ++k) {
                m = metal::max(m, probs[k]);
            }
            float sum_e = 0.0f;
            for (uint k = 0u; k < n_states; ++k) {
                const float e = metal::precise::exp(probs[k] - m);
                probs[k] = e;
                sum_e += e;
            }
            const float inv_s = 1.0f / sum_e;
            for (uint k = 0u; k < n_states; ++k) {
                probs[k] *= inv_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* out_r = out + ulong(q) * block_stride + tok_off;
        for (uint d = tid; d < H; d += 256u) {
            float acc = (float(cur_r[d]) * cur_inv) * probs[n_blocks];
            for (uint k = 0u; k < n_blocks; ++k) {
                const device bfloat* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                acc = metal::fma(float(bk[d]), probs[k], acc);
            }
            out_r[d] = bfloat(acc);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Inverted Single-Pass Multi-Query Attention Residuals Depth-Mix (`Niko1221/Strata` `090b3ba`):
// Supports `n_queries <= 4` (`1`, `3`, `4`) with 1 single read pass over `norm_blocks` for dots
// (1 barrier per block via double-buffered `sg_tmp[2][4][8]`), parallel per-SG softmax under 1
// barrier, and 1 single read pass over `norm_blocks` for all `n_queries` output rows (0-ULP exact!).
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_attn_res_mix_sp(
    const device float*    norm_blocks [[buffer(0)]],
    const device float*    cur         [[buffer(1)]],
    const device float*    query       [[buffer(2)]],
    device float*          out         [[buffer(3)]],
    constant InkMixParams& p           [[buffer(4)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T || p.n_queries == 0u || p.n_queries > 4u) return;
    const uint H        = p.H;
    const uint n_blocks = p.n_blocks;
    const uint n_states = n_blocks + 1u;
    const uint n_q      = p.n_queries;
    const ulong block_stride = ulong(p.T) * ulong(H);
    const ulong tok_off      = ulong(t) * ulong(H);

    const device float* cur_r = cur + tok_off;
    const device float* q0 = query;
    const device float* q1 = (n_q > 1u) ? (query + 1ul * ulong(H)) : query;
    const device float* q2 = (n_q > 2u) ? (query + 2ul * ulong(H)) : query;
    const device float* q3 = (n_q > 3u) ? (query + 3ul * ulong(H)) : query;

    threadgroup float cur_inv_tg;
    threadgroup float sg_tmp[2][4][8];
    threadgroup float probs[4][8];

    if (H == 2304u) {
        float cur_v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const float v = cur_r[tid + i * 256u];
            cur_v[i] = v;
            ss = metal::fma(v, v, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_tmp[0][0][sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[0][0][ln] : 0.0f);
            if (ln == 0u) cur_inv_tg = metal::precise::rsqrt(tot / 2304.0f + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float cur_inv = cur_inv_tg;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            cur_v[i] *= cur_inv;
        }

        for (uint k = 0u; k < n_states; ++k) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (k < n_blocks) {
                const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                #pragma unroll
                for (uint i = 0u; i < 9u; ++i) {
                    const uint d = tid + i * 256u;
                    const float bv = bk[d];
                    d0 = metal::fma(bv, q0[d], d0);
                    if (n_q > 1u) d1 = metal::fma(bv, q1[d], d1);
                    if (n_q > 2u) d2 = metal::fma(bv, q2[d], d2);
                    if (n_q > 3u) d3 = metal::fma(bv, q3[d], d3);
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 9u; ++i) {
                    const uint d = tid + i * 256u;
                    const float bv = cur_v[i];
                    d0 = metal::fma(bv, q0[d], d0);
                    if (n_q > 1u) d1 = metal::fma(bv, q1[d], d1);
                    if (n_q > 2u) d2 = metal::fma(bv, q2[d], d2);
                    if (n_q > 3u) d3 = metal::fma(bv, q3[d], d3);
                }
            }
            d0 = metal::simd_sum(d0);
            if (n_q > 1u) d1 = metal::simd_sum(d1);
            if (n_q > 2u) d2 = metal::simd_sum(d2);
            if (n_q > 3u) d3 = metal::simd_sum(d3);

            const uint slot = k & 1u;
            if (ln == 0u) {
                sg_tmp[slot][0][sg] = d0;
                if (n_q > 1u) sg_tmp[slot][1][sg] = d1;
                if (n_q > 2u) sg_tmp[slot][2][sg] = d2;
                if (n_q > 3u) sg_tmp[slot][3][sg] = d3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg < n_q) {
                const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[slot][sg][ln] : 0.0f);
                if (ln == 0u) probs[sg][k] = tot * p.inv_sqrt_h;
            }
        }

        if (sg < n_q && ln == 0u) {
            float m = probs[sg][0];
            for (uint k = 1u; k < n_states; ++k) {
                m = metal::max(m, probs[sg][k]);
            }
            float sum_e = 0.0f;
            for (uint k = 0u; k < n_states; ++k) {
                const float e = metal::precise::exp(probs[sg][k] - m);
                probs[sg][k] = e;
                sum_e += e;
            }
            const float inv_s = 1.0f / sum_e;
            for (uint k = 0u; k < n_states; ++k) {
                probs[sg][k] *= inv_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device float* out0 = out + tok_off;
        device float* out1 = (n_q > 1u) ? (out + 1ul * block_stride + tok_off) : out0;
        device float* out2 = (n_q > 2u) ? (out + 2ul * block_stride + tok_off) : out0;
        device float* out3 = (n_q > 3u) ? (out + 3ul * block_stride + tok_off) : out0;

        const float p0_cur = probs[0][n_blocks];
        const float p1_cur = (n_q > 1u) ? probs[1][n_blocks] : 0.0f;
        const float p2_cur = (n_q > 2u) ? probs[2][n_blocks] : 0.0f;
        const float p3_cur = (n_q > 3u) ? probs[3][n_blocks] : 0.0f;

        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            float a0 = cur_v[i] * p0_cur;
            float a1 = (n_q > 1u) ? (cur_v[i] * p1_cur) : 0.0f;
            float a2 = (n_q > 2u) ? (cur_v[i] * p2_cur) : 0.0f;
            float a3 = (n_q > 3u) ? (cur_v[i] * p3_cur) : 0.0f;
            for (uint k = 0u; k < n_blocks; ++k) {
                const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                const float bv = bk[d];
                a0 = metal::fma(bv, probs[0][k], a0);
                if (n_q > 1u) a1 = metal::fma(bv, probs[1][k], a1);
                if (n_q > 2u) a2 = metal::fma(bv, probs[2][k], a2);
                if (n_q > 3u) a3 = metal::fma(bv, probs[3][k], a3);
            }
            out0[d] = a0;
            if (n_q > 1u) out1[d] = a1;
            if (n_q > 2u) out2[d] = a2;
            if (n_q > 3u) out3[d] = a3;
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float v = cur_r[d];
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_tmp[0][0][sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[0][0][ln] : 0.0f);
        if (ln == 0u) cur_inv_tg = metal::precise::rsqrt(tot / float(H) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float cur_inv = cur_inv_tg;

    for (uint k = 0u; k < n_states; ++k) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (k < n_blocks) {
            const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
            for (uint d = tid; d < H; d += 256u) {
                const float bv = bk[d];
                d0 = metal::fma(bv, q0[d], d0);
                if (n_q > 1u) d1 = metal::fma(bv, q1[d], d1);
                if (n_q > 2u) d2 = metal::fma(bv, q2[d], d2);
                if (n_q > 3u) d3 = metal::fma(bv, q3[d], d3);
            }
        } else {
            for (uint d = tid; d < H; d += 256u) {
                const float bv = cur_r[d] * cur_inv;
                d0 = metal::fma(bv, q0[d], d0);
                if (n_q > 1u) d1 = metal::fma(bv, q1[d], d1);
                if (n_q > 2u) d2 = metal::fma(bv, q2[d], d2);
                if (n_q > 3u) d3 = metal::fma(bv, q3[d], d3);
            }
        }
        d0 = metal::simd_sum(d0);
        if (n_q > 1u) d1 = metal::simd_sum(d1);
        if (n_q > 2u) d2 = metal::simd_sum(d2);
        if (n_q > 3u) d3 = metal::simd_sum(d3);

        const uint slot = k & 1u;
        if (ln == 0u) {
            sg_tmp[slot][0][sg] = d0;
            if (n_q > 1u) sg_tmp[slot][1][sg] = d1;
            if (n_q > 2u) sg_tmp[slot][2][sg] = d2;
            if (n_q > 3u) sg_tmp[slot][3][sg] = d3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < n_q) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[slot][sg][ln] : 0.0f);
            if (ln == 0u) probs[sg][k] = tot * p.inv_sqrt_h;
        }
    }

    if (sg < n_q && ln == 0u) {
        float m = probs[sg][0];
        for (uint k = 1u; k < n_states; ++k) {
            m = metal::max(m, probs[sg][k]);
        }
        float sum_e = 0.0f;
        for (uint k = 0u; k < n_states; ++k) {
            const float e = metal::precise::exp(probs[sg][k] - m);
            probs[sg][k] = e;
            sum_e += e;
        }
        const float inv_s = 1.0f / sum_e;
        for (uint k = 0u; k < n_states; ++k) {
            probs[sg][k] *= inv_s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device float* out0 = out + tok_off;
    device float* out1 = (n_q > 1u) ? (out + 1ul * block_stride + tok_off) : out0;
    device float* out2 = (n_q > 2u) ? (out + 2ul * block_stride + tok_off) : out0;
    device float* out3 = (n_q > 3u) ? (out + 3ul * block_stride + tok_off) : out0;

    const float p0_cur = probs[0][n_blocks];
    const float p1_cur = (n_q > 1u) ? probs[1][n_blocks] : 0.0f;
    const float p2_cur = (n_q > 2u) ? probs[2][n_blocks] : 0.0f;
    const float p3_cur = (n_q > 3u) ? probs[3][n_blocks] : 0.0f;

    for (uint d = tid; d < H; d += 256u) {
        const float cv = cur_r[d] * cur_inv;
        float a0 = cv * p0_cur;
        float a1 = (n_q > 1u) ? (cv * p1_cur) : 0.0f;
        float a2 = (n_q > 2u) ? (cv * p2_cur) : 0.0f;
        float a3 = (n_q > 3u) ? (cv * p3_cur) : 0.0f;
        for (uint k = 0u; k < n_blocks; ++k) {
            const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
            const float bv = bk[d];
            a0 = metal::fma(bv, probs[0][k], a0);
            if (n_q > 1u) a1 = metal::fma(bv, probs[1][k], a1);
            if (n_q > 2u) a2 = metal::fma(bv, probs[2][k], a2);
            if (n_q > 3u) a3 = metal::fma(bv, probs[3][k], a3);
        }
        out0[d] = a0;
        if (n_q > 1u) out1[d] = a1;
        if (n_q > 2u) out2[d] = a2;
        if (n_q > 3u) out3[d] = a3;
    }
}

// BF16 Inverted Single-Pass Multi-Query Attention Residuals Depth-Mix (`Niko1221/Strata` `090b3ba`).
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_attn_res_mix_bf16_sp(
    const device bfloat*   norm_blocks [[buffer(0)]],
    const device bfloat*   cur         [[buffer(1)]],
    const device float*    query       [[buffer(2)]],
    device bfloat*         out         [[buffer(3)]],
    constant InkMixParams& p           [[buffer(4)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T || p.n_queries == 0u || p.n_queries > 4u) return;
    const uint H        = p.H;
    const uint n_blocks = p.n_blocks;
    const uint n_states = n_blocks + 1u;
    const uint n_q      = p.n_queries;
    const ulong block_stride = ulong(p.T) * ulong(H);
    const ulong tok_off      = ulong(t) * ulong(H);

    const device bfloat* cur_r = cur + tok_off;
    const device float* q0 = query;
    const device float* q1 = (n_q > 1u) ? (query + 1ul * ulong(H)) : query;
    const device float* q2 = (n_q > 2u) ? (query + 2ul * ulong(H)) : query;
    const device float* q3 = (n_q > 3u) ? (query + 3ul * ulong(H)) : query;

    threadgroup float cur_inv_tg;
    threadgroup float sg_tmp[2][4][8];
    threadgroup float probs[4][8];

    if (H == 2304u) {
        float cur_v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const float v = float(cur_r[tid + i * 256u]);
            cur_v[i] = v;
            ss = metal::fma(v, v, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_tmp[0][0][sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[0][0][ln] : 0.0f);
            if (ln == 0u) cur_inv_tg = metal::precise::rsqrt(tot / 2304.0f + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float cur_inv = cur_inv_tg;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            cur_v[i] *= cur_inv;
        }

        for (uint k = 0u; k < n_states; ++k) {
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            if (k < n_blocks) {
                const device bfloat* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                #pragma unroll
                for (uint i = 0u; i < 9u; ++i) {
                    const uint d = tid + i * 256u;
                    const float bv = float(bk[d]);
                    d0 = metal::fma(bv, q0[d], d0);
                    if (n_q > 1u) d1 = metal::fma(bv, q1[d], d1);
                    if (n_q > 2u) d2 = metal::fma(bv, q2[d], d2);
                    if (n_q > 3u) d3 = metal::fma(bv, q3[d], d3);
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 9u; ++i) {
                    const uint d = tid + i * 256u;
                    const float bv = cur_v[i];
                    d0 = metal::fma(bv, q0[d], d0);
                    if (n_q > 1u) d1 = metal::fma(bv, q1[d], d1);
                    if (n_q > 2u) d2 = metal::fma(bv, q2[d], d2);
                    if (n_q > 3u) d3 = metal::fma(bv, q3[d], d3);
                }
            }
            d0 = metal::simd_sum(d0);
            if (n_q > 1u) d1 = metal::simd_sum(d1);
            if (n_q > 2u) d2 = metal::simd_sum(d2);
            if (n_q > 3u) d3 = metal::simd_sum(d3);

            const uint slot = k & 1u;
            if (ln == 0u) {
                sg_tmp[slot][0][sg] = d0;
                if (n_q > 1u) sg_tmp[slot][1][sg] = d1;
                if (n_q > 2u) sg_tmp[slot][2][sg] = d2;
                if (n_q > 3u) sg_tmp[slot][3][sg] = d3;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg < n_q) {
                const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[slot][sg][ln] : 0.0f);
                if (ln == 0u) probs[sg][k] = tot * p.inv_sqrt_h;
            }
        }

        if (sg < n_q && ln == 0u) {
            float m = probs[sg][0];
            for (uint k = 1u; k < n_states; ++k) {
                m = metal::max(m, probs[sg][k]);
            }
            float sum_e = 0.0f;
            for (uint k = 0u; k < n_states; ++k) {
                const float e = metal::precise::exp(probs[sg][k] - m);
                probs[sg][k] = e;
                sum_e += e;
            }
            const float inv_s = 1.0f / sum_e;
            for (uint k = 0u; k < n_states; ++k) {
                probs[sg][k] *= inv_s;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        device bfloat* out0 = out + tok_off;
        device bfloat* out1 = (n_q > 1u) ? (out + 1ul * block_stride + tok_off) : out0;
        device bfloat* out2 = (n_q > 2u) ? (out + 2ul * block_stride + tok_off) : out0;
        device bfloat* out3 = (n_q > 3u) ? (out + 3ul * block_stride + tok_off) : out0;

        const float p0_cur = probs[0][n_blocks];
        const float p1_cur = (n_q > 1u) ? probs[1][n_blocks] : 0.0f;
        const float p2_cur = (n_q > 2u) ? probs[2][n_blocks] : 0.0f;
        const float p3_cur = (n_q > 3u) ? probs[3][n_blocks] : 0.0f;

        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            float a0 = cur_v[i] * p0_cur;
            float a1 = (n_q > 1u) ? (cur_v[i] * p1_cur) : 0.0f;
            float a2 = (n_q > 2u) ? (cur_v[i] * p2_cur) : 0.0f;
            float a3 = (n_q > 3u) ? (cur_v[i] * p3_cur) : 0.0f;
            for (uint k = 0u; k < n_blocks; ++k) {
                const device bfloat* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                const float bv = float(bk[d]);
                a0 = metal::fma(bv, probs[0][k], a0);
                if (n_q > 1u) a1 = metal::fma(bv, probs[1][k], a1);
                if (n_q > 2u) a2 = metal::fma(bv, probs[2][k], a2);
                if (n_q > 3u) a3 = metal::fma(bv, probs[3][k], a3);
            }
            out0[d] = bfloat(a0);
            if (n_q > 1u) out1[d] = bfloat(a1);
            if (n_q > 2u) out2[d] = bfloat(a2);
            if (n_q > 3u) out3[d] = bfloat(a3);
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float v = float(cur_r[d]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_tmp[0][0][sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[0][0][ln] : 0.0f);
        if (ln == 0u) cur_inv_tg = metal::precise::rsqrt(tot / float(H) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float cur_inv = cur_inv_tg;

    for (uint k = 0u; k < n_states; ++k) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        if (k < n_blocks) {
            const device bfloat* bk = norm_blocks + ulong(k) * block_stride + tok_off;
            for (uint d = tid; d < H; d += 256u) {
                const float bv = float(bk[d]);
                d0 = metal::fma(bv, q0[d], d0);
                if (n_q > 1u) d1 = metal::fma(bv, q1[d], d1);
                if (n_q > 2u) d2 = metal::fma(bv, q2[d], d2);
                if (n_q > 3u) d3 = metal::fma(bv, q3[d], d3);
            }
        } else {
            for (uint d = tid; d < H; d += 256u) {
                const float bv = float(cur_r[d]) * cur_inv;
                d0 = metal::fma(bv, q0[d], d0);
                if (n_q > 1u) d1 = metal::fma(bv, q1[d], d1);
                if (n_q > 2u) d2 = metal::fma(bv, q2[d], d2);
                if (n_q > 3u) d3 = metal::fma(bv, q3[d], d3);
            }
        }
        d0 = metal::simd_sum(d0);
        if (n_q > 1u) d1 = metal::simd_sum(d1);
        if (n_q > 2u) d2 = metal::simd_sum(d2);
        if (n_q > 3u) d3 = metal::simd_sum(d3);

        const uint slot = k & 1u;
        if (ln == 0u) {
            sg_tmp[slot][0][sg] = d0;
            if (n_q > 1u) sg_tmp[slot][1][sg] = d1;
            if (n_q > 2u) sg_tmp[slot][2][sg] = d2;
            if (n_q > 3u) sg_tmp[slot][3][sg] = d3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg < n_q) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[slot][sg][ln] : 0.0f);
            if (ln == 0u) probs[sg][k] = tot * p.inv_sqrt_h;
        }
    }

    if (sg < n_q && ln == 0u) {
        float m = probs[sg][0];
        for (uint k = 1u; k < n_states; ++k) {
            m = metal::max(m, probs[sg][k]);
        }
        float sum_e = 0.0f;
        for (uint k = 0u; k < n_states; ++k) {
            const float e = metal::precise::exp(probs[sg][k] - m);
            probs[sg][k] = e;
            sum_e += e;
        }
        const float inv_s = 1.0f / sum_e;
        for (uint k = 0u; k < n_states; ++k) {
            probs[sg][k] *= inv_s;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device bfloat* out0 = out + tok_off;
    device bfloat* out1 = (n_q > 1u) ? (out + 1ul * block_stride + tok_off) : out0;
    device bfloat* out2 = (n_q > 2u) ? (out + 2ul * block_stride + tok_off) : out0;
    device bfloat* out3 = (n_q > 3u) ? (out + 3ul * block_stride + tok_off) : out0;

    const float p0_cur = probs[0][n_blocks];
    const float p1_cur = (n_q > 1u) ? probs[1][n_blocks] : 0.0f;
    const float p2_cur = (n_q > 2u) ? probs[2][n_blocks] : 0.0f;
    const float p3_cur = (n_q > 3u) ? probs[3][n_blocks] : 0.0f;

    for (uint d = tid; d < H; d += 256u) {
        const float cv = float(cur_r[d]) * cur_inv;
        float a0 = cv * p0_cur;
        float a1 = (n_q > 1u) ? (cv * p1_cur) : 0.0f;
        float a2 = (n_q > 2u) ? (cv * p2_cur) : 0.0f;
        float a3 = (n_q > 3u) ? (cv * p3_cur) : 0.0f;
        for (uint k = 0u; k < n_blocks; ++k) {
            const device bfloat* bk = norm_blocks + ulong(k) * block_stride + tok_off;
            const float bv = float(bk[d]);
            a0 = metal::fma(bv, probs[0][k], a0);
            if (n_q > 1u) a1 = metal::fma(bv, probs[1][k], a1);
            if (n_q > 2u) a2 = metal::fma(bv, probs[2][k], a2);
            if (n_q > 3u) a3 = metal::fma(bv, probs[3][k], a3);
        }
        out0[d] = bfloat(a0);
        if (n_q > 1u) out1[d] = bfloat(a1);
        if (n_q > 2u) out2[d] = bfloat(a2);
        if (n_q > 3u) out3[d] = bfloat(a3);
    }
}

// =============================================================================
// 3. Cross-Pass Loop Controller
// =============================================================================

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_loop_ctrl_concat_norm(
    const device float*         cur [[buffer(0)]],
    const device float*         msg [[buffer(1)]],
    device float*               dst [[buffer(2)]],
    constant InkLoopCtrlParams& p   [[buffer(3)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const uint H = p.H;
    const device float* cr = cur + ulong(t) * ulong(H);
    const device float* mr = msg + ulong(t) * ulong(H);
    device float*       dr = dst + ulong(t) * ulong(2u * H);

    threadgroup float sg_c[8];
    threadgroup float sg_m[8];

    if (H == 2304u) {
        float vc[9];
        float vm[9];
        float ss_c = 0.0f;
        float ss_m = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            const float c = cr[d];
            const float m = mr[d];
            vc[i] = c;
            vm[i] = m;
            ss_c = metal::fma(c, c, ss_c);
            ss_m = metal::fma(m, m, ss_m);
        }
        ss_c = metal::simd_sum(ss_c);
        ss_m = metal::simd_sum(ss_m);
        if (ln == 0u) {
            sg_c[sg] = ss_c;
            sg_m[sg] = ss_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tc = metal::simd_sum((ln < 8u) ? sg_c[ln] : 0.0f);
            const float tm = metal::simd_sum((ln < 8u) ? sg_m[ln] : 0.0f);
            if (ln == 0u) {
                sg_c[0] = metal::precise::rsqrt(tc / 2304.0f + 1e-6f);
                sg_m[0] = metal::precise::rsqrt(tm / 2304.0f + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_c = sg_c[0];
        const float inv_m = sg_m[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            dr[d]         = vc[i] * inv_c;
            dr[2304u + d] = vm[i] * inv_m;
        }
        return;
    }

    float ss_c = 0.0f;
    float ss_m = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float vc = cr[d];
        const float vm = mr[d];
        ss_c = metal::fma(vc, vc, ss_c);
        ss_m = metal::fma(vm, vm, ss_m);
    }
    ss_c = metal::simd_sum(ss_c);
    ss_m = metal::simd_sum(ss_m);
    if (ln == 0u) {
        sg_c[sg] = ss_c;
        sg_m[sg] = ss_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tc = metal::simd_sum((ln < 8u) ? sg_c[ln] : 0.0f);
        const float tm = metal::simd_sum((ln < 8u) ? sg_m[ln] : 0.0f);
        if (ln == 0u) {
            sg_c[0] = metal::precise::rsqrt(tc / float(H) + 1e-6f);
            sg_m[0] = metal::precise::rsqrt(tm / float(H) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_c = sg_c[0];
    const float inv_m = sg_m[0];
    for (uint d = tid; d < H; d += 256u) {
        dr[d]     = cr[d] * inv_c;
        dr[H + d] = mr[d] * inv_m;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_loop_ctrl_concat_norm_bf16(
    const device bfloat*        cur [[buffer(0)]],
    const device bfloat*        msg [[buffer(1)]],
    device bfloat*              dst [[buffer(2)]],
    constant InkLoopCtrlParams& p   [[buffer(3)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const uint H = p.H;
    const device bfloat* cr = cur + ulong(t) * ulong(H);
    const device bfloat* mr = msg + ulong(t) * ulong(H);
    device bfloat*       dr = dst + ulong(t) * ulong(2u * H);

    threadgroup float sg_c[8];
    threadgroup float sg_m[8];

    if (H == 2304u) {
        float vc[9];
        float vm[9];
        float ss_c = 0.0f;
        float ss_m = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            const float c = float(cr[d]);
            const float m = float(mr[d]);
            vc[i] = c;
            vm[i] = m;
            ss_c = metal::fma(c, c, ss_c);
            ss_m = metal::fma(m, m, ss_m);
        }
        ss_c = metal::simd_sum(ss_c);
        ss_m = metal::simd_sum(ss_m);
        if (ln == 0u) {
            sg_c[sg] = ss_c;
            sg_m[sg] = ss_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tc = metal::simd_sum((ln < 8u) ? sg_c[ln] : 0.0f);
            const float tm = metal::simd_sum((ln < 8u) ? sg_m[ln] : 0.0f);
            if (ln == 0u) {
                sg_c[0] = metal::precise::rsqrt(tc / 2304.0f + 1e-6f);
                sg_m[0] = metal::precise::rsqrt(tm / 2304.0f + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_c = sg_c[0];
        const float inv_m = sg_m[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            dr[d]         = bfloat(vc[i] * inv_c);
            dr[2304u + d] = bfloat(vm[i] * inv_m);
        }
        return;
    }

    float ss_c = 0.0f;
    float ss_m = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float vc = float(cr[d]);
        const float vm = float(mr[d]);
        ss_c = metal::fma(vc, vc, ss_c);
        ss_m = metal::fma(vm, vm, ss_m);
    }
    ss_c = metal::simd_sum(ss_c);
    ss_m = metal::simd_sum(ss_m);
    if (ln == 0u) {
        sg_c[sg] = ss_c;
        sg_m[sg] = ss_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tc = metal::simd_sum((ln < 8u) ? sg_c[ln] : 0.0f);
        const float tm = metal::simd_sum((ln < 8u) ? sg_m[ln] : 0.0f);
        if (ln == 0u) {
            sg_c[0] = metal::precise::rsqrt(tc / float(H) + 1e-6f);
            sg_m[0] = metal::precise::rsqrt(tm / float(H) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_c = sg_c[0];
    const float inv_m = sg_m[0];
    for (uint d = tid; d < H; d += 256u) {
        dr[d]     = bfloat(float(cr[d]) * inv_c);
        dr[H + d] = bfloat(float(mr[d]) * inv_m);
    }
}

kernel void ink_loop_ctrl_apply(
    const device float*         cur    [[buffer(0)]],
    const device float*         msg    [[buffer(1)]],
    const device float*         gain   [[buffer(2)]],
    const device float*         forget [[buffer(3)]],
    device float*               out    [[buffer(4)]],
    constant InkLoopCtrlParams& p      [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.T * p.H;
    if (gid >= total) return;
    const float c = cur[gid];
    const float m = msg[gid];
    const float g = ink_tanh_f32(gain[gid]);
    const float f = ink_tanh_f32(forget[gid]);
    out[gid] = (c - f * c) + g * m;
}

kernel void ink_loop_ctrl_apply_bf16(
    const device bfloat*        cur    [[buffer(0)]],
    const device bfloat*        msg    [[buffer(1)]],
    const device bfloat*        gain   [[buffer(2)]],
    const device bfloat*        forget [[buffer(3)]],
    device bfloat*              out    [[buffer(4)]],
    constant InkLoopCtrlParams& p      [[buffer(5)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.T * p.H;
    if (gid >= total) return;
    const float c = float(cur[gid]);
    const float m = float(msg[gid]);
    const float g = ink_tanh_f32(float(gain[gid]));
    const float f = ink_tanh_f32(float(forget[gid]));
    out[gid] = bfloat((c - f * c) + g * m);
}

// =============================================================================
// 4. Causal Short Convolution (`l_cache = 4`)
// =============================================================================

kernel void ink_short_conv_bf16(
    const device bfloat*         cur     [[buffer(0)]],
    const device float*          weight  [[buffer(1)]],
    const device float*          dynamic [[buffer(2)]],
    const device float*          history [[buffer(3)]],
    const device float*          res_in  [[buffer(4)]],
    device float*                out     [[buffer(5)]],
    constant InkShortConvParams& p       [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.C || t >= p.T) return;

    const ulong C = ulong(p.C);
    const float x0 = float(cur[ulong(t) * C + ulong(c)]);
    const float x1 = (t >= 1u) ? float(cur[ulong(t - 1u) * C + ulong(c)]) : history[2ul * C + ulong(c)];
    const float x2 = (t >= 2u) ? float(cur[ulong(t - 2u) * C + ulong(c)]) : ((t == 1u) ? history[2ul * C + ulong(c)] : history[1ul * C + ulong(c)]);
    const float x3 = (t >= 3u) ? float(cur[ulong(t - 3u) * C + ulong(c)]) : ((t == 2u) ? history[2ul * C + ulong(c)] : ((t == 1u) ? history[1ul * C + ulong(c)] : history[0ul * C + ulong(c)]));

    const device float* w = weight + ulong(c) * 4ul;
    float acc = x3 * w[0] + x2 * w[1] + x1 * w[2] + x0 * w[3];

    if (p.has_dynamic != 0u) {
        const uint n_heads = p.C / p.head_dim;
        const uint h       = c / p.head_dim;
        const device float* d = dynamic + (ulong(t) * ulong(n_heads) + ulong(h)) * 4ul;
        acc = metal::fma(x0, d[0], acc);
        acc = metal::fma(x1, d[1], acc);
        acc = metal::fma(x2, d[2], acc);
        acc = metal::fma(x3, d[3], acc);
    }

    float val = (x0 + acc) * p.inv_sqrt_n;
    if (p.add_res != 0u) {
        val += res_in[ulong(t) * C + ulong(c)];
    }
    out[ulong(t) * C + ulong(c)] = val;
}

kernel void ink_short_conv_f32(
    const device float*          cur     [[buffer(0)]],
    const device float*          weight  [[buffer(1)]],
    const device float*          history [[buffer(2)]],
    const device float*          res_in  [[buffer(3)]],
    device float*                out     [[buffer(4)]],
    constant InkShortConvParams& p       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.C || t >= p.T) return;

    const ulong C = ulong(p.C);
    const float x0 = cur[ulong(t) * C + ulong(c)];
    const float x1 = (t >= 1u) ? cur[ulong(t - 1u) * C + ulong(c)] : history[2ul * C + ulong(c)];
    const float x2 = (t >= 2u) ? cur[ulong(t - 2u) * C + ulong(c)] : ((t == 1u) ? history[2ul * C + ulong(c)] : history[1ul * C + ulong(c)]);
    const float x3 = (t >= 3u) ? cur[ulong(t - 3u) * C + ulong(c)] : ((t == 2u) ? history[2ul * C + ulong(c)] : ((t == 1u) ? history[1ul * C + ulong(c)] : history[0ul * C + ulong(c)]));

    const device float* w = weight + ulong(c) * 4ul;
    const float acc = x3 * w[0] + x2 * w[1] + x1 * w[2] + x0 * w[3];
    float val = (x0 + acc) * p.inv_sqrt_n;
    if (p.add_res != 0u) {
        val += res_in[ulong(t) * C + ulong(c)];
    }
    out[ulong(t) * C + ulong(c)] = val;
}

// Static short-conv reading BF16 input + optional BF16 residual, computing in FP32, storing BF16.
// Used for `attn_post_conv` and `ffn_post_conv` in BF16 prefill activation mode (`t_len > 8`).
kernel void ink_short_conv_bf16_to_bf16(
    const device bfloat*         cur     [[buffer(0)]],
    const device float*          weight  [[buffer(1)]],
    const device float*          history [[buffer(2)]],
    const device bfloat*         res_in  [[buffer(3)]],
    device bfloat*               out     [[buffer(4)]],
    constant InkShortConvParams& p       [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.C || t >= p.T) return;

    const ulong C = ulong(p.C);
    const float x0 = float(cur[ulong(t) * C + ulong(c)]);
    const float x1 = (t >= 1u) ? float(cur[ulong(t - 1u) * C + ulong(c)]) : history[2ul * C + ulong(c)];
    const float x2 = (t >= 2u) ? float(cur[ulong(t - 2u) * C + ulong(c)]) : ((t == 1u) ? history[2ul * C + ulong(c)] : history[1ul * C + ulong(c)]);
    const float x3 = (t >= 3u) ? float(cur[ulong(t - 3u) * C + ulong(c)]) : ((t == 2u) ? history[2ul * C + ulong(c)] : ((t == 1u) ? history[1ul * C + ulong(c)] : history[0ul * C + ulong(c)]));

    const device float* w = weight + ulong(c) * 4ul;
    const float acc = x3 * w[0] + x2 * w[1] + x1 * w[2] + x0 * w[3];
    float val = (x0 + acc) * p.inv_sqrt_n;
    if (p.add_res != 0u) {
        val += float(res_in[ulong(t) * C + ulong(c)]);
    }
    out[ulong(t) * C + ulong(c)] = bfloat(val);
}

kernel void ink_short_conv_update_hist_bf16(
    const device bfloat*         cur     [[buffer(0)]],
    device float*                history [[buffer(1)]],
    constant InkShortConvParams& p       [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    const ulong C = ulong(p.C);
    const uint  T = p.T;
    const float old1 = history[1ul * C + ulong(c)];
    const float old2 = history[2ul * C + ulong(c)];

    float new0, new1, new2;
    if (T >= 3u) {
        new0 = float(cur[ulong(T - 3u) * C + ulong(c)]);
        new1 = float(cur[ulong(T - 2u) * C + ulong(c)]);
        new2 = float(cur[ulong(T - 1u) * C + ulong(c)]);
    } else if (T == 2u) {
        new0 = old2;
        new1 = float(cur[0ul * C + ulong(c)]);
        new2 = float(cur[1ul * C + ulong(c)]);
    } else {
        new0 = old1;
        new1 = old2;
        new2 = float(cur[0ul * C + ulong(c)]);
    }
    history[0ul * C + ulong(c)] = new0;
    history[1ul * C + ulong(c)] = new1;
    history[2ul * C + ulong(c)] = new2;
}

kernel void ink_short_conv_update_hist_f32(
    const device float*          cur     [[buffer(0)]],
    device float*                history [[buffer(1)]],
    constant InkShortConvParams& p       [[buffer(2)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    const ulong C = ulong(p.C);
    const uint  T = p.T;
    const float old1 = history[1ul * C + ulong(c)];
    const float old2 = history[2ul * C + ulong(c)];

    float new0, new1, new2;
    if (T >= 3u) {
        new0 = cur[ulong(T - 3u) * C + ulong(c)];
        new1 = cur[ulong(T - 2u) * C + ulong(c)];
        new2 = cur[ulong(T - 1u) * C + ulong(c)];
    } else if (T == 2u) {
        new0 = old2;
        new1 = cur[0ul * C + ulong(c)];
        new2 = cur[1ul * C + ulong(c)];
    } else {
        new0 = old1;
        new1 = old2;
        new2 = cur[0ul * C + ulong(c)];
    }
    history[0ul * C + ulong(c)] = new0;
    history[1ul * C + ulong(c)] = new1;
    history[2ul * C + ulong(c)] = new2;
}

// =============================================================================
// 5. Q/K/R Clip + Log-Scale Tau + V RMSNorm + FP16 KV Cache Append
// =============================================================================

kernel void ink_q_clip_bf16_to_f32(
    const device bfloat*      q_in       [[buffer(0)]],
    const device float*       clip_scale [[buffer(1)]],
    device float*             q_out      [[buffer(2)]],
    constant InkQkClipParams& p          [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    const ulong base  = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    const ulong sbase = ulong(h) * ulong(p.head_dim) + ulong(lane) * 4ul;
    float4 v = ink_ld_bf4(q_in + base);
    if (p.has_scale != 0u) {
        v *= *(reinterpret_cast<const device float4*>(clip_scale + sbase));
    }
    const float norm = metal::precise::sqrt(metal::simd_sum(metal::dot(v, v)));
    float mul = (norm > p.threshold) ? (p.threshold / norm) : 1.0f;
    if (p.apply_tau != 0u) {
        mul *= ink_compute_tau(p.pos_start + t, p.log_floor_inv, p.log_alpha);
    }
    *(reinterpret_cast<device float4*>(q_out + base)) = v * mul;
}

kernel void ink_k_clip_and_cache(
    const device float*       k_in    [[buffer(0)]],
    device half*              k_cache [[buffer(1)]],
    constant InkQkClipParams& p       [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    const ulong src_off = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    const float4 v = *(reinterpret_cast<const device float4*>(k_in + src_off));
    const float norm = metal::precise::sqrt(metal::simd_sum(metal::dot(v, v)));
    const float mul = (norm > p.threshold) ? (p.threshold / norm) : 1.0f;

    const uint pos = p.pos_start + t;
    const uint slot = (p.is_swa != 0u) ? (pos % p.k_cap) : pos;
    const ulong dst_off = (ulong(slot) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    *(reinterpret_cast<device half4*>(k_cache + dst_off)) = half4(v * mul);
}

kernel void ink_v_norm_and_cache(
    const device float*      v_in    [[buffer(0)]],
    device half*             v_cache [[buffer(1)]],
    constant InkVNormParams& p       [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_head_kv || t >= p.T) return;

    const ulong src_off = (ulong(t) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    const float4 v = *(reinterpret_cast<const device float4*>(v_in + src_off));
    const float inv = metal::precise::rsqrt(metal::simd_sum(metal::dot(v, v)) / float(p.head_dim) + p.eps);

    const uint pos = p.pos_start + t;
    const uint slot = (p.is_swa != 0u) ? (pos % p.k_cap) : pos;
    const ulong dst_off = (ulong(slot) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    *(reinterpret_cast<device half4*>(v_cache + dst_off)) = half4(v * inv);
}

kernel void ink_rel_clip_f32(
    device float*             r_buf      [[buffer(0)]],
    const device float*       clip_scale [[buffer(1)]],
    constant InkQkClipParams& p          [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint d   = lane & 15u;
    const uint h   = tgid.x * 2u + sub;
    const uint t   = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    const ulong off = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim) + ulong(d);
    float v = r_buf[off];
    if (p.has_scale != 0u) {
        v *= clip_scale[ulong(h) * ulong(p.head_dim) + ulong(d)];
    }
    const float norm = metal::precise::sqrt(ink_hw_sum(v * v));
    float mul = (norm > p.threshold) ? (p.threshold / norm) : 1.0f;
    if (p.apply_tau != 0u) {
        mul *= ink_compute_tau(p.pos_start + t, p.log_floor_inv, p.log_alpha);
    }
    r_buf[off] = v * mul;
}

// =============================================================================
// 6. NoPE GQA Relative-Position Bias + Sink Attention + Fused Sigmoid Gate
// =============================================================================

// GQA-coherent single-pass attention: TG = (32, gqa_ratio, 1) -> all Q heads sharing
// `kv_h = tgid.x` step in lockstep over `pos_k`, hitting the same L1 cache line for K, V, rel_bias!
// Grid: (n_head_kv, T, 1), TG: (32, n_head / n_head_kv, 1)
kernel void ink_attn_single_pass(
    const device float*     q_f32    [[buffer(0)]],
    const device half*      k_cache  [[buffer(1)]],
    const device half*      v_cache  [[buffer(2)]],
    const device float*     r_f32    [[buffer(3)]],
    const device float*     rel_bias [[buffer(4)]],
    const device float*     sinks    [[buffer(5)]],
    const device uchar*     gate_raw [[buffer(6)]],
    device bfloat*          out_bf16 [[buffer(7)]],
    constant InkAttnParams& p        [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    const uint gqa_ratio = p.n_head / p.n_head_kv;
    const uint kv_h      = tgid.x;
    const uint h         = kv_h * gqa_ratio + ltid.y;
    const uint lane      = ltid.x;
    const uint t         = tgid.y;
    if (h >= p.n_head || t >= p.T) return;
    const uint pos_q     = p.pos_start + t;
    const uint k_start   = (p.is_swa != 0u && (pos_q + 1u) > p.swa_window) ? (pos_q + 1u - p.swa_window) : 0u;
    const uint k_end     = pos_q + 1u;

    const ulong q_off = (ulong(t) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(lane) * 4ul;
    const float4 q4 = *(reinterpret_cast<const device float4*>(q_f32 + q_off));

    const ulong r_base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.rel_len);
    const float r_val  = (lane < p.rel_len) ? r_f32[r_base + ulong(lane)] : 0.0f;

    float m = sinks[ulong(t) * ulong(p.n_head) + ulong(h)];
    float l = 1.0f;
    float4 acc = float4(0.0f);

    const uint kv_stride = p.n_head_kv * 128u;
    const ulong kv_h_off = ulong(kv_h) * 128ul + ulong(lane) * 4ul;
    const device half* k_head = k_cache + kv_h_off;
    const device half* v_head = v_cache + kv_h_off;

    for (uint pos_k = k_start; pos_k < k_end; ++pos_k) {
        const uint c_slot = (p.is_swa != 0u) ? (pos_k % p.k_cap) : pos_k;
        const uint kv_off = c_slot * kv_stride;
        const float4 k4 = float4(*(reinterpret_cast<const device half4*>(k_head + kv_off)));
        const float4 v4 = float4(*(reinterpret_cast<const device half4*>(v_head + kv_off)));

        float score = metal::simd_sum(metal::dot(q4, k4)) * p.scale;
        const uint dist = pos_q - pos_k;
        if (dist < p.rel_extent) {
            const float rb = (lane < p.rel_len) ? rel_bias[dist * p.rel_len + lane] : 0.0f;
            score += metal::simd_sum(r_val * rb);
        }

        if (score > m) {
            const float alpha = metal::precise::exp(m - score);
            acc = acc * alpha + v4;
            l   = l * alpha + 1.0f;
            m   = score;
        } else {
            const float beta = metal::precise::exp(score - m);
            acc = metal::fma(v4, beta, acc);
            l  += beta;
        }
    }

    const float4 attn_o = acc / l;
    float4 g4;
    if (p.gate_is_fp16 != 0u) {
        const device half* gh = reinterpret_cast<const device half*>(gate_raw) + q_off;
        g4 = float4(*(reinterpret_cast<const device half4*>(gh)));
    } else {
        const device bfloat* gb = reinterpret_cast<const device bfloat*>(gate_raw) + q_off;
        g4 = ink_ld_bf4(gb);
    }
    const float4 sig = float4(
        ink_sigmoid_f32(g4.x),
        ink_sigmoid_f32(g4.y),
        ink_sigmoid_f32(g4.z),
        ink_sigmoid_f32(g4.w)
    );
    const float4 res = attn_o * sig;
    device bfloat* dst = out_bf16 + q_off;
    dst[0] = bfloat(res.x);
    dst[1] = bfloat(res.y);
    dst[2] = bfloat(res.z);
    dst[3] = bfloat(res.w);
}

// GQA + Multi-Query Shared-KV Split-K Attention (`cglab-public/warpgrid` PR #428):
// Stages a 16-token FP16 K/V tile once in 8 KB TG SRAM (`sK[16][128]` + `sV[16][128]`,
// preserving >= 3 TGs/core on Apple7 32 KB SRAM) per `(kv_h, split, t_tile)` and lets
// `gqa_ratio * t_tile` warps consume it in lockstep with exact causal + SWA masking,
// relative-position bias, and sink init!
// Grid: (n_head_kv, n_splits, (T + t_tile - 1) / t_tile), TG: (32, gqa_ratio, t_tile)
[[max_total_threads_per_threadgroup(384)]]
kernel void ink_attn_splitk_part(
    const device float*     q_f32    [[buffer(0)]],
    const device half*      k_cache  [[buffer(1)]],
    const device half*      v_cache  [[buffer(2)]],
    const device float*     r_f32    [[buffer(3)]],
    const device float*     rel_bias [[buffer(4)]],
    const device float*     sinks    [[buffer(5)]],
    device float*           part_o   [[buffer(6)]],
    device float2*          part_ml  [[buffer(7)]],
    constant InkAttnParams& p        [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ltid [[thread_position_in_threadgroup]],
    uint3 tgs  [[threads_per_threadgroup]])
{
    const uint kv_h   = tgid.x;
    const uint sp     = tgid.y;
    const uint t_tile = tgs.z;
    const uint t_base = tgid.z * t_tile;
    if (kv_h >= p.n_head_kv || sp >= p.n_splits || t_base >= p.T) return;

    const uint gqa_ratio  = p.n_head / p.n_head_kv;
    const uint lane       = ltid.x;
    const uint q_local    = ltid.y;
    const uint t_local    = ltid.z;
    const uint h          = kv_h * gqa_ratio + q_local;
    const uint t          = t_base + t_local;
    const bool active     = (q_local < gqa_ratio && h < p.n_head && t < p.T);
    const uint tg_threads = tgs.x * tgs.y * tgs.z;
    const uint tid        = (t_local * tgs.y + q_local) * tgs.x + lane;

    // Union KV key range across all tokens `t_base .. t_last` in this threadgroup,
    // partitioned disjointly across `sp = 0 .. p.n_splits - 1`.
    const uint t_last      = metal::min(p.T, t_base + t_tile) - 1u;
    const uint pos_q_first = p.pos_start + t_base;
    const uint pos_q_last  = p.pos_start + t_last;
    const uint tg_k_start  = (p.is_swa != 0u && (pos_q_first + 1u) > p.swa_window)
                                 ? (pos_q_first + 1u - p.swa_window) : 0u;
    const uint tg_k_end    = pos_q_last + 1u;
    const uint tg_total_k  = tg_k_end - tg_k_start;
    const uint chunk       = (tg_total_k + p.n_splits - 1u) / p.n_splits;
    const uint s_begin     = tg_k_start + sp * chunk;
    const uint s_end       = metal::min(tg_k_end, s_begin + chunk);

    // Per-warp query state (exact causal + SWA bounds and sink init for this `(h, t)`)
    const uint pos_q      = p.pos_start + t;
    const uint my_k_start = (p.is_swa != 0u && (pos_q + 1u) > p.swa_window)
                                ? (pos_q + 1u - p.swa_window) : 0u;
    const uint my_k_end   = pos_q + 1u;

    float4 q4 = float4(0.0f);
    float r_val = 0.0f;
    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    if (active) {
        const ulong q_off = (ulong(t) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(lane) * 4ul;
        q4 = *(reinterpret_cast<const device float4*>(q_f32 + q_off));
        const ulong r_base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.rel_len);
        r_val = (lane < p.rel_len) ? r_f32[r_base + ulong(lane)] : 0.0f;
        if (sp == 0u) {
            m = sinks[ulong(t) * ulong(p.n_head) + ulong(h)];
            l = 1.0f;
        }
    }

    // 16-token FP16 K/V shared tile: 16 * 128 * 2 * 2 = 8,192 B (8 KB <= 8 KB SRAM budget!)
    threadgroup half sK[16][128];
    threadgroup half sV[16][128];

    const uint kv_stride   = p.n_head_kv * 128u;
    const ulong kv_head_off = ulong(kv_h) * 128ul;
    const device half* k_head = k_cache + kv_head_off;
    const device half* v_head = v_cache + kv_head_off;

    for (uint tile_k = s_begin; tile_k < s_end; tile_k += 16u) {
        const uint tile_len   = metal::min(16u, s_end - tile_k);
        const uint total_vecs = tile_len * 32u;

        // Cooperative coalesced load of 16-token K/V tile into TG SRAM (once for all warps!)
        for (uint idx = tid; idx < total_vecs; idx += tg_threads) {
            const uint j      = idx >> 5u;
            const uint l4     = idx & 31u;
            const uint pos_k  = tile_k + j;
            const uint c_slot = (p.is_swa != 0u) ? (pos_k % p.k_cap) : pos_k;
            const uint kv_off = c_slot * kv_stride + l4 * 4u;
            *(reinterpret_cast<threadgroup half4*>(&sK[j][l4 * 4u])) =
                *(reinterpret_cast<const device half4*>(k_head + kv_off));
            *(reinterpret_cast<threadgroup half4*>(&sV[j][l4 * 4u])) =
                *(reinterpret_cast<const device half4*>(v_head + kv_off));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint j = 0u; j < tile_len; ++j) {
                const uint pos_k = tile_k + j;
                if (pos_k < my_k_start || pos_k >= my_k_end) continue;

                const float4 k4 = float4(*(reinterpret_cast<const threadgroup half4*>(&sK[j][lane * 4u])));
                const float4 v4 = float4(*(reinterpret_cast<const threadgroup half4*>(&sV[j][lane * 4u])));

                float score = metal::simd_sum(metal::dot(q4, k4)) * p.scale;
                const uint dist = pos_q - pos_k;
                if (dist < p.rel_extent) {
                    const float rb = (lane < p.rel_len) ? rel_bias[dist * p.rel_len + lane] : 0.0f;
                    score += metal::simd_sum(r_val * rb);
                }

                if (l == 0.0f) {
                    m   = score;
                    acc = v4;
                    l   = 1.0f;
                } else if (score > m) {
                    const float alpha = metal::precise::exp(m - score);
                    acc = acc * alpha + v4;
                    l   = l * alpha + 1.0f;
                    m   = score;
                } else {
                    const float beta = metal::precise::exp(score - m);
                    acc = metal::fma(v4, beta, acc);
                    l  += beta;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        const ulong ml_idx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        *(reinterpret_cast<device float4*>(part_o + ml_idx * 128ul + ulong(lane) * 4ul)) = acc;
        if (lane == 0u) {
            part_ml[ml_idx] = float2(m, l);
        }
    }
}

kernel void ink_attn_splitk_reduce(
    const device float*     part_o   [[buffer(0)]],
    const device float2*    part_ml  [[buffer(1)]],
    const device uchar*     gate_raw [[buffer(2)]],
    device bfloat*          out_bf16 [[buffer(3)]],
    constant InkAttnParams& p        [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_head || t >= p.T) return;

    const ulong base_ml = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits);
    float m_max = -1e30f;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const float2 ml = part_ml[base_ml + ulong(sp)];
        if (ml.y > 0.0f) {
            m_max = metal::max(m_max, ml.x);
        }
    }

    float  l_tot = 0.0f;
    float4 o_tot = float4(0.0f);
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const float2 ml = part_ml[base_ml + ulong(sp)];
        if (ml.y > 0.0f) {
            const float w = metal::precise::exp(ml.x - m_max);
            const float4 po = *(reinterpret_cast<const device float4*>(
                part_o + (base_ml + ulong(sp)) * 128ul + ulong(lane) * 4ul));
            o_tot += po * w;
            l_tot += ml.y * w;
        }
    }

    const float4 attn_o = o_tot / l_tot;
    const ulong q_off = (ulong(t) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(lane) * 4ul;
    float4 g4;
    if (p.gate_is_fp16 != 0u) {
        const device half* gh = reinterpret_cast<const device half*>(gate_raw) + q_off;
        g4 = float4(*(reinterpret_cast<const device half4*>(gh)));
    } else {
        const device bfloat* gb = reinterpret_cast<const device bfloat*>(gate_raw) + q_off;
        g4 = ink_ld_bf4(gb);
    }
    const float4 sig = float4(
        ink_sigmoid_f32(g4.x),
        ink_sigmoid_f32(g4.y),
        ink_sigmoid_f32(g4.z),
        ink_sigmoid_f32(g4.w)
    );
    const float4 res = attn_o * sig;
    device bfloat* dst = out_bf16 + q_off;
    dst[0] = bfloat(res.x);
    dst[1] = bfloat(res.y);
    dst[2] = bfloat(res.z);
    dst[3] = bfloat(res.w);
}

// =============================================================================
// 7. Dense Q8_0, BF16, and F32 GEMV (T < 8) + Apple7 32x32 MMA GEMM (T >= 8)
// =============================================================================

// Q8_0 decode GEMV (`T < 8`): Grid ((M+7)/8, T, 1), TG (128, 1, 1)
kernel void ink_q8_0_gemv_bf16(
    const device bfloat*   x [[buffer(0)]],
    const device uchar*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid.x * 8u + sg * 2u + sub;
    const uint t   = tgid.y;
    if (row >= p.M || t >= p.T) return;

    const uint  n_blk = p.K >> 5u;
    const device uchar*  wr = w + ulong(row) * ulong(n_blk) * 34ul;
    const device bfloat* xr = x + ulong(t) * ulong(p.K);

    float acc = 0.0f;
    for (uint b = l16; b < n_blk; b += 16u) {
        const device uchar* blk = wr + b * 34u;
        const float d = float(ink_ld_half(blk));
        const device char* qs = reinterpret_cast<const device char*>(blk + 2u);
        const device bfloat* xb = xr + b * 32u;

        float bsum = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const float4 xv = ink_ld_bf4(xb + g * 4u);
            const uint o = g * 4u;
            const float4 qv = float4(float(qs[o]), float(qs[o + 1u]), float(qs[o + 2u]), float(qs[o + 3u]));
            bsum += metal::dot(qv, xv);
        }
        acc = metal::fma(d, bsum, acc);
    }
    acc = ink_hw_sum(acc);
    if (l16 == 0u) {
        y[ulong(t) * ulong(p.M) + ulong(row)] = bfloat(acc);
    }
}

// M-invariant Q8_0 verify-window GEMV (`T = 1..8`, `Niko1221/Strata` `3d6b9c7`):
// Shares each Q8_0 weight row load across `T` tokens while keeping exact `M = 1`
// `l16` + `ink_hw_sum` lane-reduction order (strictly 0-ULP bit-exact vs `T = 1`!).
// Grid: ((M + 7) / 8, 1, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_q8_0_gemv_bf16_m1order(
    const device bfloat*   x [[buffer(0)]],
    const device uchar*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint  tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid * 8u + sg * 2u + sub;
    if (row >= p.M || p.T == 0u) return;

    const uint  T     = metal::min(p.T, 8u);
    const uint  n_blk = p.K >> 5u;
    const ulong ks    = ulong(p.K);
    const device uchar* wr = w + ulong(row) * ulong(n_blk) * 34ul;

    float acc[8];
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
    }

    for (uint b = l16; b < n_blk; b += 16u) {
        const device uchar* blk = wr + b * 34u;
        const float d = float(ink_ld_half(blk));
        const device char* qs = reinterpret_cast<const device char*>(blk + 2u);

        float4 qv[8];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const uint o = g * 4u;
            qv[g] = float4(float(qs[o]), float(qs[o + 1u]), float(qs[o + 2u]), float(qs[o + 3u]));
        }

        const uint b_off = b * 32u;
        for (uint ti = 0u; ti < T; ++ti) {
            const device bfloat* xb = x + ulong(ti) * ks + b_off;
            float bsum = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                const float4 xv = ink_ld_bf4(xb + g * 4u);
                bsum += metal::dot(qv[g], xv);
            }
            acc[ti] = metal::fma(d, bsum, acc[ti]);
        }
    }

    for (uint ti = 0u; ti < T; ++ti) {
        const float s = ink_hw_sum(acc[ti]);
        if (l16 == 0u) {
            y[ulong(ti) * ulong(p.M) + ulong(row)] = bfloat(s);
        }
    }
}

// Q8_0 32x32 MMA GEMM (`8 <= T < 48`): BK = 32 == QK8_0!
// Grid: ((M + 31) / 32, (T + 31) / 32, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_q8_0_gemm_bf16(
    const device bfloat*   x [[buffer(0)]],
    const device uchar*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;
    const uint n_blk = p.K >> 5u;

    threadgroup InkMma32x32Shared sh;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;       // 0..31
    const uint ld_c = (tid & 3u) * 8u; // 0, 8, 16, 24
    const bool x_in = (t0 + ld_r < p.T);
    const bool w_in = (m0 + ld_r < p.M);
    const device bfloat* x_base = x_in ? (x + ulong(t0 + ld_r) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device uchar*  w_base = w_in ? (w + ulong(m0 + ld_r) * ulong(n_blk) * 34ul) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const uint k0 = b * 32u;
        if (x_in) {
            const device bfloat* xp = x_base + k0;
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (w_in) {
            const device uchar* blk = w_base + b * 34u;
            const float d = float(ink_ld_half(blk));
            const device char* qs = reinterpret_cast<const device char*>(blk + 2u + ld_c);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                sh.ab.sW[ld_r][ld_c + j] = half(float(qs[j]) * d);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device bfloat* yp = y + ulong(t0 + ld_r) * ulong(p.M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (m0 + ld_c + j < p.M) {
                yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
            }
        }
    }
}

// Q8_0 BM=64, BN=32 MMA GEMM (`T >= 48`): halves dequant ALU at 0 extra RAM!
// Grid: ((M + 31) / 32, (T + 63) / 64, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_q8_0_gemm_bf16_64x32(
    const device bfloat*   x [[buffer(0)]],
    const device uchar*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0   = tgid.x * 32u;
    const uint t0   = tgid.y * 64u;
    const uint sg_t = (sg >> 1u) * 32u;
    const uint sg_m = (sg & 1u) * 16u;
    const uint n_blk = p.K >> 5u;

    threadgroup InkMma64x32Shared sh;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ld_r = tid >> 2u;       // 0..31
    const uint ld_c = (tid & 3u) * 8u; // 0, 8, 16, 24
    const bool x0_in = (t0 + ld_r < p.T);
    const bool x1_in = (t0 + ld_r + 32u < p.T);
    const bool w_in  = (m0 + ld_r < p.M);
    const device bfloat* x_base0 = x0_in ? (x + ulong(t0 + ld_r) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device bfloat* x_base1 = x1_in ? (x + ulong(t0 + ld_r + 32u) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device uchar*  w_base  = w_in  ? (w + ulong(m0 + ld_r) * ulong(n_blk) * 34ul) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const uint k0 = b * 32u;
        if (x0_in) {
            const device bfloat* xp = x_base0 + k0;
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (x1_in) {
            const device bfloat* xp = x_base1 + k0;
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r + 32u][ld_c + 0u] = v0.x; sh.ab.sX[ld_r + 32u][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r + 32u][ld_c + 2u] = v0.z; sh.ab.sX[ld_r + 32u][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r + 32u][ld_c + 4u] = v1.x; sh.ab.sX[ld_r + 32u][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r + 32u][ld_c + 6u] = v1.z; sh.ab.sX[ld_r + 32u][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r + 32u][ld_c + j] = half(0.0h);
        }
        if (w_in) {
            const device uchar* blk = w_base + b * 34u;
            const float d = float(ink_ld_half(blk));
            const device char* qs = reinterpret_cast<const device char*>(blk + 2u + ld_c);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                sh.ab.sW[ld_r][ld_c + j] = half(float(qs[j]) * d);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_64x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_sg_t = (sg >> 1u) * 16u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ai = pass * 2u;
        simdgroup_store(acc[ai + 0u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 0u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 1u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 8u), false);
        simdgroup_store(acc[ai + 1u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 8u), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint loc_t = ((ld_r & 16u) << 1u) + pass * 16u + (ld_r & 15u);
        if (t0 + loc_t < p.T) {
            device bfloat* yp = y + ulong(t0 + loc_t) * ulong(p.M) + ulong(m0 + ld_c);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.M) {
                    yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
                }
            }
        }
        if (pass == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// BF16 weights x BF16 X -> F32 Y: decode GEMV (`T < 8`)
kernel void ink_bf16_gemv_f32(
    const device bfloat*   x [[buffer(0)]],
    const device bfloat*   w [[buffer(1)]],
    device float*          y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid.x * 4u + sg * 2u + sub;
    const uint t   = tgid.y;
    if (row >= p.M || t >= p.T) return;

    const device bfloat* wr = w + ulong(row) * ulong(p.K);
    const device bfloat* xr = x + ulong(t) * ulong(p.K);

    float acc = 0.0f;
    for (uint k = l16 * 4u; k < p.K; k += 64u) {
        acc += metal::dot(ink_ld_bf4(wr + k), ink_ld_bf4(xr + k));
    }
    acc = ink_hw_sum(acc);
    if (l16 == 0u) {
        y[ulong(t) * ulong(p.M) + ulong(row)] = acc;
    }
}

// M-invariant BF16 weights x BF16 X -> F32 Y verify-window GEMV (`T = 1..8`, `Niko1221/Strata` `3d6b9c7`):
// Shares each BF16 weight load across `T` tokens while keeping exact `M = 1` `l16` + `ink_hw_sum` order.
// Grid: ((M + 3) / 4, 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_bf16_gemv_f32_m1order(
    const device bfloat*   x [[buffer(0)]],
    const device bfloat*   w [[buffer(1)]],
    device float*          y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint  tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid * 4u + sg * 2u + sub;
    if (row >= p.M || p.T == 0u) return;

    const uint  T  = metal::min(p.T, 8u);
    const ulong ks = ulong(p.K);
    const device bfloat* wr = w + ulong(row) * ks;

    float acc[8];
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
    }

    for (uint k = l16 * 4u; k < p.K; k += 64u) {
        const float4 wv = ink_ld_bf4(wr + k);
        for (uint ti = 0u; ti < T; ++ti) {
            const device bfloat* xr = x + ulong(ti) * ks;
            acc[ti] += metal::dot(wv, ink_ld_bf4(xr + k));
        }
    }

    for (uint ti = 0u; ti < T; ++ti) {
        const float s = ink_hw_sum(acc[ti]);
        if (l16 == 0u) {
            y[ulong(ti) * ulong(p.M) + ulong(row)] = s;
        }
    }
}

// M-invariant BF16 weights x BF16 X -> BF16 Y verify-window GEMV (`T = 1..8`, `Niko1221/Strata` `3d6b9c7`):
// Shares each BF16 weight load across `T` tokens while keeping exact `M = 1` `l16` + `ink_hw_sum` order.
// Grid: ((M + 3) / 4, 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void ink_bf16_gemv_bf16_m1order(
    const device bfloat*   x [[buffer(0)]],
    const device bfloat*   w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint  tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid * 4u + sg * 2u + sub;
    if (row >= p.M || p.T == 0u) return;

    const uint  T  = metal::min(p.T, 8u);
    const ulong ks = ulong(p.K);
    const device bfloat* wr = w + ulong(row) * ks;

    float acc[8];
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
    }

    for (uint k = l16 * 4u; k < p.K; k += 64u) {
        const float4 wv = ink_ld_bf4(wr + k);
        for (uint ti = 0u; ti < T; ++ti) {
            const device bfloat* xr = x + ulong(ti) * ks;
            acc[ti] += metal::dot(wv, ink_ld_bf4(xr + k));
        }
    }

    for (uint ti = 0u; ti < T; ++ti) {
        const float s = ink_hw_sum(acc[ti]);
        if (l16 == 0u) {
            y[ulong(ti) * ulong(p.M) + ulong(row)] = bfloat(s);
        }
    }
}

// BF16 weights x BF16 X -> F32 Y: 32x32 Apple7 MMA GEMM (`8 <= T < 48`)
// Grid: ((M + 31) / 32, (T + 31) / 32, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_bf16_gemm_f32(
    const device bfloat*   x [[buffer(0)]],
    const device bfloat*   w [[buffer(1)]],
    device float*          y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma32x32Shared sh;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;
    const bool x_in = (t0 + ld_r < p.T);
    const bool w_in = (m0 + ld_r < p.M);
    const device bfloat* x_base = x_in ? (x + ulong(t0 + ld_r) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device bfloat* w_base = w_in ? (w + ulong(m0 + ld_r) * ulong(p.K) + ulong(ld_c)) : nullptr;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (x_in) {
            const device bfloat* xp = x_base + k0;
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (w_in) {
            const device bfloat* wp = w_base + k0;
            const half4 v0 = half4(ink_ld_bf4(wp + 0u));
            const half4 v1 = half4(ink_ld_bf4(wp + 4u));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device float* yp = y + ulong(t0 + ld_r) * ulong(p.M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (m0 + ld_c + j < p.M) {
                yp[j] = sh.sOut[ld_r][ld_c + j];
            }
        }
    }
}

// BF16 weights x BF16 X -> F32 Y: BM=64, BN=32 Apple7 MMA GEMM (`T >= 48`)
// Grid: ((M + 31) / 32, (T + 63) / 64, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_bf16_gemm_f32_64x32(
    const device bfloat*   x [[buffer(0)]],
    const device bfloat*   w [[buffer(1)]],
    device float*          y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0   = tgid.x * 32u;
    const uint t0   = tgid.y * 64u;
    const uint sg_t = (sg >> 1u) * 32u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma64x32Shared sh;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;
    const bool x0_in = (t0 + ld_r < p.T);
    const bool x1_in = (t0 + ld_r + 32u < p.T);
    const bool w_in  = (m0 + ld_r < p.M);
    const device bfloat* x_base0 = x0_in ? (x + ulong(t0 + ld_r) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device bfloat* x_base1 = x1_in ? (x + ulong(t0 + ld_r + 32u) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device bfloat* w_base  = w_in  ? (w + ulong(m0 + ld_r) * ulong(p.K) + ulong(ld_c)) : nullptr;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (x0_in) {
            const device bfloat* xp = x_base0 + k0;
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (x1_in) {
            const device bfloat* xp = x_base1 + k0;
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r + 32u][ld_c + 0u] = v0.x; sh.ab.sX[ld_r + 32u][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r + 32u][ld_c + 2u] = v0.z; sh.ab.sX[ld_r + 32u][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r + 32u][ld_c + 4u] = v1.x; sh.ab.sX[ld_r + 32u][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r + 32u][ld_c + 6u] = v1.z; sh.ab.sX[ld_r + 32u][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r + 32u][ld_c + j] = half(0.0h);
        }
        if (w_in) {
            const device bfloat* wp = w_base + k0;
            const half4 v0 = half4(ink_ld_bf4(wp + 0u));
            const half4 v1 = half4(ink_ld_bf4(wp + 4u));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_64x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_sg_t = (sg >> 1u) * 16u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ai = pass * 2u;
        simdgroup_store(acc[ai + 0u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 0u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 1u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 8u), false);
        simdgroup_store(acc[ai + 1u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 8u), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint loc_t = ((ld_r & 16u) << 1u) + pass * 16u + (ld_r & 15u);
        if (t0 + loc_t < p.T) {
            device float* yp = y + ulong(t0 + loc_t) * ulong(p.M) + ulong(m0 + ld_c);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.M) {
                    yp[j] = sh.sOut[ld_r][ld_c + j];
                }
            }
        }
        if (pass == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// F32 weights x BF16 X -> F32 Y: decode GEMV (`T < 8`, MoE router)
kernel void ink_f32_gemv_bf16_in(
    const device bfloat*   x [[buffer(0)]],
    const device float*    w [[buffer(1)]],
    device float*          y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid.x * 4u + sg * 2u + sub;
    const uint t   = tgid.y;
    if (row >= p.M || t >= p.T) return;

    const device float*  wr = w + ulong(row) * ulong(p.K);
    const device bfloat* xr = x + ulong(t) * ulong(p.K);

    float acc = 0.0f;
    for (uint k = l16 * 4u; k < p.K; k += 64u) {
        acc += metal::dot(*(reinterpret_cast<const device float4*>(wr + k)), ink_ld_bf4(xr + k));
    }
    acc = ink_hw_sum(acc);
    if (l16 == 0u) {
        y[ulong(t) * ulong(p.M) + ulong(row)] = acc;
    }
}

// F32 weights x BF16 X -> F32 Y: 32x32 Apple7 MMA GEMM (`8 <= T < 48`, MoE router)
// Grid: ((M + 31) / 32, (T + 31) / 32, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_f32_gemm_bf16_in(
    const device bfloat*   x [[buffer(0)]],
    const device float*    w [[buffer(1)]],
    device float*          y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma32x32Shared sh;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (t0 + ld_r < p.T) {
            const device bfloat* xp = x + ulong(t0 + ld_r) * ulong(p.K) + ulong(k0 + ld_c);
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (m0 + ld_r < p.M) {
            const device float* wp = w + ulong(m0 + ld_r) * ulong(p.K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(wp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(wp + 4u)));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device float* yp = y + ulong(t0 + ld_r) * ulong(p.M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (m0 + ld_c + j < p.M) {
                yp[j] = sh.sOut[ld_r][ld_c + j];
            }
        }
    }
}

// F32 weights x BF16 X -> F32 Y: BM=64, BN=32 Apple7 MMA GEMM (`T >= 48`, MoE router)
// Grid: ((M + 31) / 32, (T + 63) / 64, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_f32_gemm_bf16_in_64x32(
    const device bfloat*   x [[buffer(0)]],
    const device float*    w [[buffer(1)]],
    device float*          y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0   = tgid.x * 32u;
    const uint t0   = tgid.y * 64u;
    const uint sg_t = (sg >> 1u) * 32u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma64x32Shared sh;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        #pragma unroll
        for (uint half_t = 0u; half_t < 2u; ++half_t) {
            const uint rx = ld_r + half_t * 32u;
            if (t0 + rx < p.T) {
                const device bfloat* xp = x + ulong(t0 + rx) * ulong(p.K) + ulong(k0 + ld_c);
                const half4 v0 = half4(ink_ld_bf4(xp + 0u));
                const half4 v1 = half4(ink_ld_bf4(xp + 4u));
                sh.ab.sX[rx][ld_c + 0u] = v0.x; sh.ab.sX[rx][ld_c + 1u] = v0.y;
                sh.ab.sX[rx][ld_c + 2u] = v0.z; sh.ab.sX[rx][ld_c + 3u] = v0.w;
                sh.ab.sX[rx][ld_c + 4u] = v1.x; sh.ab.sX[rx][ld_c + 5u] = v1.y;
                sh.ab.sX[rx][ld_c + 6u] = v1.z; sh.ab.sX[rx][ld_c + 7u] = v1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sX[rx][ld_c + j] = half(0.0h);
            }
        }
        if (m0 + ld_r < p.M) {
            const device float* wp = w + ulong(m0 + ld_r) * ulong(p.K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(wp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(wp + 4u)));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_64x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_sg_t = (sg >> 1u) * 16u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ai = pass * 2u;
        simdgroup_store(acc[ai + 0u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 0u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 1u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 8u), false);
        simdgroup_store(acc[ai + 1u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 8u), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint loc_t = ((ld_r & 16u) << 1u) + pass * 16u + (ld_r & 15u);
        if (t0 + loc_t < p.T) {
            device float* yp = y + ulong(t0 + loc_t) * ulong(p.M) + ulong(m0 + ld_c);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.M) {
                    yp[j] = sh.sOut[ld_r][ld_c + j];
                }
            }
        }
        if (pass == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// F32 weights x BF16 X -> BF16 Y: 32x32 MMA GEMM (`9 <= T < 48`, BF16 loop controllers!)
// Grid: ((M + 31) / 32, (T + 31) / 32, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_f32_gemm_bf16_to_bf16(
    const device bfloat*   x [[buffer(0)]],
    const device float*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma32x32Shared sh;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (t0 + ld_r < p.T) {
            const device bfloat* xp = x + ulong(t0 + ld_r) * ulong(p.K) + ulong(k0 + ld_c);
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (m0 + ld_r < p.M) {
            const device float* wp = w + ulong(m0 + ld_r) * ulong(p.K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(wp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(wp + 4u)));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device bfloat* yp = y + ulong(t0 + ld_r) * ulong(p.M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (m0 + ld_c + j < p.M) {
                yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
            }
        }
    }
}

// F32 weights x BF16 X -> BF16 Y: BM=64, BN=32 MMA GEMM (`T >= 48`, BF16 loop controllers!)
// Grid: ((M + 31) / 32, (T + 63) / 64, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_f32_gemm_bf16_to_bf16_64x32(
    const device bfloat*   x [[buffer(0)]],
    const device float*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0   = tgid.x * 32u;
    const uint t0   = tgid.y * 64u;
    const uint sg_t = (sg >> 1u) * 32u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma64x32Shared sh;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        #pragma unroll
        for (uint half_t = 0u; half_t < 2u; ++half_t) {
            const uint rx = ld_r + half_t * 32u;
            if (t0 + rx < p.T) {
                const device bfloat* xp = x + ulong(t0 + rx) * ulong(p.K) + ulong(k0 + ld_c);
                const half4 v0 = half4(ink_ld_bf4(xp + 0u));
                const half4 v1 = half4(ink_ld_bf4(xp + 4u));
                sh.ab.sX[rx][ld_c + 0u] = v0.x; sh.ab.sX[rx][ld_c + 1u] = v0.y;
                sh.ab.sX[rx][ld_c + 2u] = v0.z; sh.ab.sX[rx][ld_c + 3u] = v0.w;
                sh.ab.sX[rx][ld_c + 4u] = v1.x; sh.ab.sX[rx][ld_c + 5u] = v1.y;
                sh.ab.sX[rx][ld_c + 6u] = v1.z; sh.ab.sX[rx][ld_c + 7u] = v1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sX[rx][ld_c + j] = half(0.0h);
            }
        }
        if (m0 + ld_r < p.M) {
            const device float* wp = w + ulong(m0 + ld_r) * ulong(p.K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(wp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(wp + 4u)));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_64x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_sg_t = (sg >> 1u) * 16u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ai = pass * 2u;
        simdgroup_store(acc[ai + 0u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 0u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 1u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 8u), false);
        simdgroup_store(acc[ai + 1u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 8u), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint loc_t = ((ld_r & 16u) << 1u) + pass * 16u + (ld_r & 15u);
        if (t0 + loc_t < p.T) {
            device bfloat* yp = y + ulong(t0 + loc_t) * ulong(p.M) + ulong(m0 + ld_c);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.M) {
                    yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
                }
            }
        }
        if (pass == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// F32 weights x F32 X -> F32 Y: decode GEMV (`T < 8`, full 32-lane SG per row for high occupancy on M=64!)
// Grid: (M, T, 1), TG: (32, 1, 1)
kernel void ink_f32_gemv_f32_in(
    const device float*    x [[buffer(0)]],
    const device float*    w [[buffer(1)]],
    device float*          y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x;
    const uint t   = tgid.y;
    if (row >= p.M || t >= p.T) return;

    const device float* wr = w + ulong(row) * ulong(p.K);
    const device float* xr = x + ulong(t) * ulong(p.K);

    float acc = 0.0f;
    for (uint k = lane * 4u; k < p.K; k += 128u) {
        acc += metal::dot(
            *(reinterpret_cast<const device float4*>(wr + k)),
            *(reinterpret_cast<const device float4*>(xr + k))
        );
    }
    acc = metal::simd_sum(acc);
    if (lane == 0u) {
        y[ulong(t) * ulong(p.M) + ulong(row)] = acc;
    }
}

// F32 weights x F32 X -> F32 Y: 32x32 Apple7 MMA GEMM (`8 <= T < 48`, FP32 loop controllers)
// Grid: ((M + 31) / 32, (T + 31) / 32, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_f32_gemm_f32_in(
    const device float*    x [[buffer(0)]],
    const device float*    w [[buffer(1)]],
    device float*          y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma32x32Shared sh;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        if (t0 + ld_r < p.T) {
            const device float* xp = x + ulong(t0 + ld_r) * ulong(p.K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(xp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(xp + 4u)));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (m0 + ld_r < p.M) {
            const device float* wp = w + ulong(m0 + ld_r) * ulong(p.K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(wp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(wp + 4u)));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device float* yp = y + ulong(t0 + ld_r) * ulong(p.M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (m0 + ld_c + j < p.M) {
                yp[j] = sh.sOut[ld_r][ld_c + j];
            }
        }
    }
}

// F32 weights x F32 X -> F32 Y: BM=64, BN=32 Apple7 MMA GEMM (`T >= 48`, FP32 loop controllers)
// Grid: ((M + 31) / 32, (T + 63) / 64, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_f32_gemm_f32_in_64x32(
    const device float*    x [[buffer(0)]],
    const device float*    w [[buffer(1)]],
    device float*          y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0   = tgid.x * 32u;
    const uint t0   = tgid.y * 64u;
    const uint sg_t = (sg >> 1u) * 32u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma64x32Shared sh;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < p.K; k0 += 32u) {
        #pragma unroll
        for (uint half_t = 0u; half_t < 2u; ++half_t) {
            const uint rx = ld_r + half_t * 32u;
            if (t0 + rx < p.T) {
                const device float* xp = x + ulong(t0 + rx) * ulong(p.K) + ulong(k0 + ld_c);
                const half4 v0 = half4(*(reinterpret_cast<const device float4*>(xp + 0u)));
                const half4 v1 = half4(*(reinterpret_cast<const device float4*>(xp + 4u)));
                sh.ab.sX[rx][ld_c + 0u] = v0.x; sh.ab.sX[rx][ld_c + 1u] = v0.y;
                sh.ab.sX[rx][ld_c + 2u] = v0.z; sh.ab.sX[rx][ld_c + 3u] = v0.w;
                sh.ab.sX[rx][ld_c + 4u] = v1.x; sh.ab.sX[rx][ld_c + 5u] = v1.y;
                sh.ab.sX[rx][ld_c + 6u] = v1.z; sh.ab.sX[rx][ld_c + 7u] = v1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sX[rx][ld_c + j] = half(0.0h);
            }
        }
        if (m0 + ld_r < p.M) {
            const device float* wp = w + ulong(m0 + ld_r) * ulong(p.K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(wp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(wp + 4u)));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_64x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_sg_t = (sg >> 1u) * 16u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ai = pass * 2u;
        simdgroup_store(acc[ai + 0u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 0u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 1u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 8u), false);
        simdgroup_store(acc[ai + 1u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 8u), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint loc_t = ((ld_r & 16u) << 1u) + pass * 16u + (ld_r & 15u);
        if (t0 + loc_t < p.T) {
            device float* yp = y + ulong(t0 + loc_t) * ulong(p.M) + ulong(m0 + ld_c);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.M) {
                    yp[j] = sh.sOut[ld_r][ld_c + j];
                }
            }
        }
        if (pass == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 8. MoE Router Top-8 Selection (`sigmoid` + `exp_probs_b` + norm + scale=8.0)
// =============================================================================

kernel void ink_moe_router_topk8(
    const device float*       logits  [[buffer(0)]],
    const device float*       bias    [[buffer(1)]],
    device uint*              out_ids [[buffer(2)]],
    device float*             out_w   [[buffer(3)]],
    constant InkRouterParams& p       [[buffer(4)]],
    uint t    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const device float* lr = logits + ulong(t) * ulong(p.n_expert);

    float prob[4];
    float sel[4];
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint e = lane * 4u + j;
        if (e < p.n_expert) {
            const float pr = ink_sigmoid_f32(lr[e]);
            prob[j] = pr;
            sel[j]  = (p.has_bias != 0u) ? (pr + bias[e]) : pr;
        } else {
            prob[j] = 0.0f;
            sel[j]  = -1e30f;
        }
    }

    uint  top_id[8];
    float top_p[8];
    float sum_p = 0.0f;

    for (uint k = 0u; k < p.k_used; ++k) {
        float best_v = -1e30f;
        uint  best_j = 0u;
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (sel[j] > best_v) {
                best_v = sel[j];
                best_j = j;
            }
        }
        const float global_max = metal::simd_max(best_v);
        const uint  cand_e = (best_v == global_max) ? (lane * 4u + best_j) : 0xFFFFFFFFu;
        const uint  win_e  = metal::simd_min(cand_e);
        const uint  win_lane = win_e >> 2u;
        const uint  win_j    = win_e & 3u;

        float win_prob = 0.0f;
        if (lane == win_lane) {
            win_prob = prob[win_j];
            sel[win_j] = -1e30f;
        }
        win_prob = metal::simd_broadcast(win_prob, ushort(win_lane));
        top_id[k] = win_e;
        top_p[k]  = win_prob;
        sum_p    += win_prob;
    }

    if (lane == 0u) {
        const float inv = p.weight_scale / (sum_p + p.norm_eps);
        device uint*  id_dst = out_ids + ulong(t) * ulong(p.k_used);
        device float* w_dst  = out_w   + ulong(t) * ulong(p.k_used);
        for (uint k = 0u; k < p.k_used; ++k) {
            id_dst[k] = top_id[k];
            w_dst[k]  = top_p[k] * inv;
        }
    }
}

// =============================================================================
// 9. GPU Expert Grouping for Prefill Batched MoE MMA GEMM
//    - `tile_bt == 32`: 32-token tiles at `[0 .. meta_out[0])`, `meta_out[1] = 0`
//    - `tile_bt >= 64`: dual tiles at 0 extra RAM:
//        * 32-token tiles (`rem < 48`) at `[0 .. n32)`, `meta_out[0] = n32`
//        * 64-token tiles (`cnt >= 48`) at `[n32 .. n32 + n64)`, `meta_out[1] = n64`
// =============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_build_groups(
    const device uint*            topk_ids     [[buffer(0)]],
    device uint*                  sorted_slots [[buffer(1)]],
    device uint*                  sorted_toks  [[buffer(2)]],
    device uint*                  tile_expert  [[buffer(3)]],
    device uint*                  tile_start   [[buffer(4)]],
    device uint*                  tile_count   [[buffer(5)]],
    device uint*                  meta_out     [[buffer(6)]],
    constant InkGroupBuildParams& p            [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup uint counts[128];
    threadgroup uint offsets[128];
    threadgroup uint tile32_off[128];
    threadgroup uint tile64_off[128];
    threadgroup uint total_t32_tg;

    const uint e = tid;
    uint cnt = 0u;
    if (e < p.n_expert) {
        for (uint s = 0u; s < p.total_slots; ++s) {
            if (topk_ids[s] == e) {
                cnt += 1u;
            }
        }
    }
    counts[e] = cnt;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint run_s   = 0u;
        uint run_t32 = 0u;
        uint run_t64 = 0u;
        const bool dual_64 = (p.tile_bt >= 64u);
        for (uint i = 0u; i < p.n_expert; ++i) {
            offsets[i]    = run_s;
            tile32_off[i] = run_t32;
            tile64_off[i] = run_t64;
            const uint c = counts[i];
            run_s += c;
            if (dual_64) {
                const uint q = c >> 6u;
                const uint r = c & 63u;
                if (r >= 48u) {
                    run_t64 += q + 1u;
                } else {
                    run_t64 += q;
                    run_t32 += (r + 31u) >> 5u;
                }
            } else {
                run_t32 += (c + p.tile_bt - 1u) / p.tile_bt;
            }
        }
        total_t32_tg = run_t32;
        meta_out[0]  = run_t32;
        meta_out[1]  = run_t64;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (e >= p.n_expert) return;

    uint dst = offsets[e];
    for (uint s = 0u; s < p.total_slots; ++s) {
        if (topk_ids[s] == e) {
            sorted_slots[dst] = s;
            sorted_toks[dst]  = s / p.k_used;
            dst += 1u;
        }
    }

    const uint base_s = offsets[e];
    if (p.tile_bt >= 64u) {
        const uint q     = cnt >> 6u;
        const uint r     = cnt & 63u;
        const uint n64   = (r >= 48u) ? (q + 1u) : q;
        const uint rem32 = (r >= 48u) ? 0u : r;
        const uint n32   = (rem32 + 31u) >> 5u;

        const uint base_t64 = total_t32_tg + tile64_off[e];
        for (uint ti = 0u; ti < n64; ++ti) {
            const uint st = base_s + ti * 64u;
            const uint tc = metal::min(64u, cnt - ti * 64u);
            tile_expert[base_t64 + ti] = e;
            tile_start[base_t64 + ti]  = st;
            tile_count[base_t64 + ti]  = tc;
        }
        const uint base_s32 = base_s + n64 * 64u;
        const uint base_t32 = tile32_off[e];
        for (uint ti = 0u; ti < n32; ++ti) {
            const uint st = base_s32 + ti * 32u;
            const uint tc = metal::min(32u, rem32 - ti * 32u);
            tile_expert[base_t32 + ti] = e;
            tile_start[base_t32 + ti]  = st;
            tile_count[base_t32 + ti]  = tc;
        }
    } else {
        const uint n_tiles = (cnt + p.tile_bt - 1u) / p.tile_bt;
        const uint base_t  = tile32_off[e];
        for (uint ti = 0u; ti < n_tiles; ++ti) {
            const uint st = base_s + ti * p.tile_bt;
            const uint tc = metal::min(p.tile_bt, cnt - ti * p.tile_bt);
            tile_expert[base_t + ti] = e;
            tile_start[base_t + ti]  = st;
            tile_count[base_t + ti]  = tc;
        }
    }
}

// Cooperative 128-Thread Atomic Histogram MoE Group Builder (`Niko1221/Strata` `090b3ba`):
// Replaces 128x redundant linear scans of `topk_ids` with 2 cooperative 128-thread strided passes
// (histogram + atomic scatter) and a 4-simdgroup parallel prefix sum across all 128 experts.
// Produces identical `tile_expert`/`tile_start`/`tile_count`/`meta_out` and permutation-invariant
// per-expert slot buckets for both 32-row and dual 32/64-row grouped MoE MMA kernels!
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_build_groups_atomic(
    const device uint*            topk_ids     [[buffer(0)]],
    device uint*                  sorted_slots [[buffer(1)]],
    device uint*                  sorted_toks  [[buffer(2)]],
    device uint*                  tile_expert  [[buffer(3)]],
    device uint*                  tile_start   [[buffer(4)]],
    device uint*                  tile_count   [[buffer(5)]],
    device uint*                  meta_out     [[buffer(6)]],
    constant InkGroupBuildParams& p            [[buffer(7)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup atomic_uint tg_cnt[128];
    threadgroup atomic_uint tg_cur[128];
    threadgroup uint sg_tot_s[4];
    threadgroup uint sg_tot_t32[4];
    threadgroup uint sg_tot_t64[4];

    atomic_store_explicit(&tg_cnt[tid], 0u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_slots; i += 128u) {
        const uint ex = topk_ids[i];
        if (ex < p.n_expert) {
            atomic_fetch_add_explicit(&tg_cnt[ex], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cnt = (tid < p.n_expert) ? atomic_load_explicit(&tg_cnt[tid], memory_order_relaxed) : 0u;
    const bool dual_64 = (p.tile_bt >= 64u);
    uint n32_e = 0u;
    uint n64_e = 0u;
    if (tid < p.n_expert) {
        if (dual_64) {
            const uint q = cnt >> 6u;
            const uint r = cnt & 63u;
            if (r >= 48u) {
                n64_e = q + 1u;
            } else {
                n64_e = q;
                n32_e = (r + 31u) >> 5u;
            }
        } else {
            n32_e = (cnt + p.tile_bt - 1u) / p.tile_bt;
        }
    }

    const uint pfx_s   = metal::simd_prefix_exclusive_sum(cnt);
    const uint pfx_t32 = metal::simd_prefix_exclusive_sum(n32_e);
    const uint pfx_t64 = metal::simd_prefix_exclusive_sum(n64_e);

    if (lane == 31u) {
        sg_tot_s[sg]   = pfx_s + cnt;
        sg_tot_t32[sg] = pfx_t32 + n32_e;
        sg_tot_t64[sg] = pfx_t64 + n64_e;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint sg_base_s = 0u;
    uint sg_base_t32 = 0u;
    uint sg_base_t64 = 0u;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        if (s < sg) {
            sg_base_s   += sg_tot_s[s];
            sg_base_t32 += sg_tot_t32[s];
            sg_base_t64 += sg_tot_t64[s];
        }
    }

    const uint base_s       = sg_base_s + pfx_s;
    const uint base_t32     = sg_base_t32 + pfx_t32;
    const uint base_t64_rel = sg_base_t64 + pfx_t64;
    const uint total_t32    = sg_tot_t32[0] + sg_tot_t32[1] + sg_tot_t32[2] + sg_tot_t32[3];
    const uint total_t64    = sg_tot_t64[0] + sg_tot_t64[1] + sg_tot_t64[2] + sg_tot_t64[3];

    if (tid == 0u) {
        meta_out[0] = total_t32;
        meta_out[1] = total_t64;
    }

    atomic_store_explicit(&tg_cur[tid], base_s, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint i = tid; i < p.total_slots; i += 128u) {
        const uint ex = topk_ids[i];
        if (ex < p.n_expert) {
            const uint dst = atomic_fetch_add_explicit(&tg_cur[ex], 1u, memory_order_relaxed);
            sorted_slots[dst] = i;
            sorted_toks[dst]  = i / p.k_used;
        }
    }

    if (tid < p.n_expert) {
        const uint e = tid;
        if (dual_64) {
            const uint r        = cnt & 63u;
            const uint rem32    = (r >= 48u) ? 0u : r;
            const uint base_t64 = total_t32 + base_t64_rel;
            for (uint ti = 0u; ti < n64_e; ++ti) {
                const uint st = base_s + ti * 64u;
                const uint tc = metal::min(64u, cnt - ti * 64u);
                tile_expert[base_t64 + ti] = e;
                tile_start[base_t64 + ti]  = st;
                tile_count[base_t64 + ti]  = tc;
            }
            const uint base_s32 = base_s + n64_e * 64u;
            for (uint ti = 0u; ti < n32_e; ++ti) {
                const uint st = base_s32 + ti * 32u;
                const uint tc = metal::min(32u, rem32 - ti * 32u);
                tile_expert[base_t32 + ti] = e;
                tile_start[base_t32 + ti]  = st;
                tile_count[base_t32 + ti]  = tc;
            }
        } else {
            for (uint ti = 0u; ti < n32_e; ++ti) {
                const uint st = base_s + ti * p.tile_bt;
                const uint tc = metal::min(p.tile_bt, cnt - ti * p.tile_bt);
                tile_expert[base_t32 + ti] = e;
                tile_start[base_t32 + ti]  = st;
                tile_count[base_t32 + ti]  = tc;
            }
        }
    }
}

// =============================================================================
// 10. MoE `ffn_gate_up_exps` + Fused SiTU (Hardware `constant InkIqTables*`!)
//     - Decode (`B = 1..15`): 16-lane half-warp, 2 (gate, up) pairs/half-warp
//     - Prefill Grouped (`T >= 16`, `BT = 32`): 4-SG 32x32 Apple7 MMA
//       (`16` gate rows + `16` up rows x `32` tokens of expert `e`, fused SiTU!)
// =============================================================================

template <uint FMT, bool ORA_OPT = false>
static inline void ink_dequant16_sb(
    const device uchar*       blk,
    constant InkIqTables*     tbl,
    uint                      l16,
    thread float4&            w0,
    thread float4&            w1,
    thread float4&            w2,
    thread float4&            w3)
{
    const uint sub_l = l16 >> 1u;
    const uint hlf   = l16 & 1u;

    if (FMT == INK_MOE_FMT_IQ2XXS) {
        const float d = float(ink_ld_half(blk + 0u));
        const device uchar* p8 = blk + 2u + sub_l * 8u;
        const uint aux1 = ink_ld_u32_unaligned(p8 + 4u);
        const float db  = d * (0.5f + float(aux1 >> 28u)) * 0.25f;
        const ushort q2 = ink_ld_u16(p8 + hlf * 2u);
        const uint ash  = hlf * 14u;
        const uint2 g0  = tbl->iq2xxs_grid[q2 & 0xFFu];
        const uint2 g1  = tbl->iq2xxs_grid[q2 >> 8u];
        const uint s0   = ink_parity_signs((aux1 >> ash) & 127u);
        const uint s1   = ink_parity_signs((aux1 >> (ash + 7u)) & 127u);
        if (ORA_OPT) {
            w0 = ink_iq_dequant4_signed_ora_f4(g0.x, s0,       db);
            w1 = ink_iq_dequant4_signed_ora_f4(g0.y, s0 >> 4u, db);
            w2 = ink_iq_dequant4_signed_ora_f4(g1.x, s1,       db);
            w3 = ink_iq_dequant4_signed_ora_f4(g1.y, s1 >> 4u, db);
        } else {
            w0 = ink_iq_dequant4_signed_f4(g0.x, s0,       db);
            w1 = ink_iq_dequant4_signed_f4(g0.y, s0 >> 4u, db);
            w2 = ink_iq_dequant4_signed_f4(g1.x, s1,       db);
            w3 = ink_iq_dequant4_signed_f4(g1.y, s1 >> 4u, db);
        }
        return;
    }

    if (FMT == INK_MOE_FMT_IQ2XS) {
        const float d = float(ink_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[66u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl = d * (0.5f + float(sc_nib)) * 0.25f;
        const ushort2 qs = ink_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const uint2 g0 = tbl->iq2xs_grid[qs.x & 511u];
        const uint2 g1 = tbl->iq2xs_grid[qs.y & 511u];
        const uint s0  = ink_parity_signs(uint(qs.x) >> 9u);
        const uint s1  = ink_parity_signs(uint(qs.y) >> 9u);
        if (ORA_OPT) {
            w0 = ink_iq_dequant4_signed_ora_f4(g0.x, s0,       dl);
            w1 = ink_iq_dequant4_signed_ora_f4(g0.y, s0 >> 4u, dl);
            w2 = ink_iq_dequant4_signed_ora_f4(g1.x, s1,       dl);
            w3 = ink_iq_dequant4_signed_ora_f4(g1.y, s1 >> 4u, dl);
        } else {
            w0 = ink_iq_dequant4_signed_f4(g0.x, s0,       dl);
            w1 = ink_iq_dequant4_signed_f4(g0.y, s0 >> 4u, dl);
            w2 = ink_iq_dequant4_signed_f4(g1.x, s1,       dl);
            w3 = ink_iq_dequant4_signed_f4(g1.y, s1 >> 4u, dl);
        }
        return;
    }

    if (FMT == INK_MOE_FMT_IQ2S) {
        const float d = float(ink_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[74u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl = d * (0.5f + float(sc_nib)) * 0.25f;
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort qs = ink_ld_u16(blk + 2u + sub_l * 4u + hlf * 2u);
        const ushort sg = ink_ld_u16(blk + 34u + sub_l * 4u + hlf * 2u);
        const uint2 g0 = tbl->iq2s_grid[(qs & 0xFFu) | ((qh_b & 3u) << 8u)];
        const uint2 g1 = tbl->iq2s_grid[(qs >> 8u)   | (((qh_b >> 2u) & 3u) << 8u)];
        const uint s0  = uint(sg & 0xFFu);
        const uint s1  = uint(sg >> 8u);
        if (ORA_OPT) {
            w0 = ink_iq_dequant4_signed_ora_f4(g0.x, s0,       dl);
            w1 = ink_iq_dequant4_signed_ora_f4(g0.y, s0 >> 4u, dl);
            w2 = ink_iq_dequant4_signed_ora_f4(g1.x, s1,       dl);
            w3 = ink_iq_dequant4_signed_ora_f4(g1.y, s1 >> 4u, dl);
        } else {
            w0 = ink_iq_dequant4_signed_f4(g0.x, s0,       dl);
            w1 = ink_iq_dequant4_signed_f4(g0.y, s0 >> 4u, dl);
            w2 = ink_iq_dequant4_signed_f4(g1.x, s1,       dl);
            w3 = ink_iq_dequant4_signed_f4(g1.y, s1 >> 4u, dl);
        }
        return;
    }

    if (FMT == INK_MOE_FMT_IQ1S) {
        const float d   = float(ink_ld_half(blk + 0u));
        const uint qh_w = uint(ink_ld_u16(blk + 34u + sub_l * 2u));
        const float dl  = d * float(2u * ((qh_w >> 12u) & 7u) + 1u);
        const float dm  = ((qh_w & 0x8000u) != 0u) ? -1.125f : -0.875f;
        const ushort qs2 = ink_ld_u16(blk + 2u + sub_l * 4u + hlf * 2u);
        const uint l0    = hlf * 2u;
        const uint l1    = l0 + 1u;
        const uint idx0  = (uint(qs2) & 0xFFu) | (((qh_w >> (3u * l0)) & 7u) << 8u);
        const uint idx1  = (uint(qs2) >> 8u)   | (((qh_w >> (3u * l1)) & 7u) << 8u);
        ink_iq1_dequant8_f4x2(tbl->iq1s_grid[idx0], dl, dm, w0, w1);
        ink_iq1_dequant8_f4x2(tbl->iq1s_grid[idx1], dl, dm, w2, w3);
        return;
    }

    if (FMT == INK_MOE_FMT_IQ1M) {
        const ushort sc0 = ink_ld_u16(blk + 48u);
        const ushort sc1 = ink_ld_u16(blk + 50u);
        const ushort sc2 = ink_ld_u16(blk + 52u);
        const ushort sc3 = ink_ld_u16(blk + 54u);
        const ushort d_u16 = ushort((sc0 >> 12u) | ((sc1 >> 8u) & 0x00F0u)
                                  | ((sc2 >> 4u) & 0x0F00u) | (sc3 & 0xF000u));
        const float d = float(as_type<half>(d_u16));
        const uint sc_pair = uint(ink_ld_u16(blk + 48u + (sub_l >> 1u) * 2u));
        const uint sh = (sub_l & 1u) * 6u + hlf * 3u;
        const float dl = d * float(2u * ((sc_pair >> sh) & 7u) + 1u);
        const ushort qs2 = ink_ld_u16(blk + sub_l * 4u + hlf * 2u);
        const uint qh    = uint(blk[32u + sub_l * 2u + hlf]);
        const uint idx0  = (uint(qs2) & 0xFFu) | ((qh << 8u) & 0x700u);
        const uint idx1  = (uint(qs2) >> 8u)   | ((qh << 4u) & 0x700u);
        const float dm0  = ((qh & 0x08u) != 0u) ? -1.125f : -0.875f;
        const float dm1  = ((qh & 0x80u) != 0u) ? -1.125f : -0.875f;
        ink_iq1_dequant8_f4x2(tbl->iq1s_grid[idx0], dl, dm0, w0, w1);
        ink_iq1_dequant8_f4x2(tbl->iq1s_grid[idx1], dl, dm1, w2, w3);
        return;
    }

    if (FMT == INK_MOE_FMT_Q4K) {
        (void)tbl;
        const half2 dm   = *(reinterpret_cast<const device half2*>(blk));
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        uint sc, mn;
        if (sub_l < 4u) {
            sc = uint(blk[4u + sub_l]) & 63u;
            mn = uint(blk[8u + sub_l]) & 63u;
        } else {
            sc = (uint(blk[8u + sub_l]) & 0x0Fu) | ((uint(blk[sub_l]) >> 6u) << 4u);
            mn = (uint(blk[8u + sub_l]) >> 4u)   | ((uint(blk[4u + sub_l]) >> 6u) << 4u);
        }
        const float4 dl = float4(d * float(sc));
        const float4 ml = float4(-dmin * float(mn));
        const uint j     = sub_l >> 1u;
        const uint is_hi = sub_l & 1u;
        const device uchar* ql_p = blk + 16u + j * 32u + hlf * 16u;
        if (ORA_OPT) {
            w0 = metal::fma(ink_uzu_unpack4_nibbles_f4(ink_ld_u32_unaligned(ql_p +  0u), is_hi), dl, ml);
            w1 = metal::fma(ink_uzu_unpack4_nibbles_f4(ink_ld_u32_unaligned(ql_p +  4u), is_hi), dl, ml);
            w2 = metal::fma(ink_uzu_unpack4_nibbles_f4(ink_ld_u32_unaligned(ql_p +  8u), is_hi), dl, ml);
            w3 = metal::fma(ink_uzu_unpack4_nibbles_f4(ink_ld_u32_unaligned(ql_p + 12u), is_hi), dl, ml);
        } else {
            const uint ql_sh = is_hi * 4u;
            w0 = metal::fma(float4(as_type<uchar4>((ink_ld_u32_unaligned(ql_p +  0u) >> ql_sh) & 0x0F0F0F0Fu)), dl, ml);
            w1 = metal::fma(float4(as_type<uchar4>((ink_ld_u32_unaligned(ql_p +  4u) >> ql_sh) & 0x0F0F0F0Fu)), dl, ml);
            w2 = metal::fma(float4(as_type<uchar4>((ink_ld_u32_unaligned(ql_p +  8u) >> ql_sh) & 0x0F0F0F0Fu)), dl, ml);
            w3 = metal::fma(float4(as_type<uchar4>((ink_ld_u32_unaligned(ql_p + 12u) >> ql_sh) & 0x0F0F0F0Fu)), dl, ml);
        }
        return;
    }

    if (FMT == INK_MOE_FMT_Q5K) {
        (void)tbl;
        const half2 dm   = *(reinterpret_cast<const device half2*>(blk));
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        uint sc, mn;
        if (sub_l < 4u) {
            sc = uint(blk[4u + sub_l]) & 63u;
            mn = uint(blk[8u + sub_l]) & 63u;
        } else {
            sc = (uint(blk[8u + sub_l]) & 0x0Fu) | ((uint(blk[sub_l]) >> 6u) << 4u);
            mn = (uint(blk[8u + sub_l]) >> 4u)   | ((uint(blk[4u + sub_l]) >> 6u) << 4u);
        }
        const float4 dl = float4(d * float(sc));
        const float4 ml = float4(-dmin * float(mn));
        const uint j     = sub_l >> 1u;
        const uint ql_sh = (sub_l & 1u) * 4u;
        const uint off   = hlf * 16u;
        const device uchar* qh_p = blk + 16u + off;
        const device uchar* ql_p = blk + 48u + j * 32u + off;
        const uint q0 = ((ink_ld_u32_unaligned(ql_p +  0u) >> ql_sh) & 0x0F0F0F0Fu) | (((ink_ld_u32_unaligned(qh_p +  0u) >> sub_l) & 0x01010101u) << 4u);
        const uint q1 = ((ink_ld_u32_unaligned(ql_p +  4u) >> ql_sh) & 0x0F0F0F0Fu) | (((ink_ld_u32_unaligned(qh_p +  4u) >> sub_l) & 0x01010101u) << 4u);
        const uint q2 = ((ink_ld_u32_unaligned(ql_p +  8u) >> ql_sh) & 0x0F0F0F0Fu) | (((ink_ld_u32_unaligned(qh_p +  8u) >> sub_l) & 0x01010101u) << 4u);
        const uint q3 = ((ink_ld_u32_unaligned(ql_p + 12u) >> ql_sh) & 0x0F0F0F0Fu) | (((ink_ld_u32_unaligned(qh_p + 12u) >> sub_l) & 0x01010101u) << 4u);
        w0 = metal::fma(float4(as_type<uchar4>(q0)), dl, ml);
        w1 = metal::fma(float4(as_type<uchar4>(q1)), dl, ml);
        w2 = metal::fma(float4(as_type<uchar4>(q2)), dl, ml);
        w3 = metal::fma(float4(as_type<uchar4>(q3)), dl, ml);
        return;
    }

    if (FMT == INK_MOE_FMT_IQ4XS) {
        (void)tbl;
        const float d = float(ink_ld_half(blk + 0u));
        const uint scales_h = uint(ink_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (sub_l >> 1u)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu)
                      | (((scales_h >> (sub_l * 2u)) & 3u) << 4u);
        const float dl = d * float(int(ls) - 32);
        const uint sh  = hlf * 4u;
        const device uchar* qs_p = blk + 8u + sub_l * 16u;
        if (ORA_OPT) {
            w0 = ink_iq4nl_reg_f4(ink_ld_u32_unaligned(qs_p +  0u) >> sh) * dl;
            w1 = ink_iq4nl_reg_f4(ink_ld_u32_unaligned(qs_p +  4u) >> sh) * dl;
            w2 = ink_iq4nl_reg_f4(ink_ld_u32_unaligned(qs_p +  8u) >> sh) * dl;
            w3 = ink_iq4nl_reg_f4(ink_ld_u32_unaligned(qs_p + 12u) >> sh) * dl;
        } else {
            const uchar4 b0 = as_type<uchar4>((ink_ld_u32_unaligned(qs_p +  0u) >> sh) & 0x0F0F0F0Fu);
            const uchar4 b1 = as_type<uchar4>((ink_ld_u32_unaligned(qs_p +  4u) >> sh) & 0x0F0F0F0Fu);
            const uchar4 b2 = as_type<uchar4>((ink_ld_u32_unaligned(qs_p +  8u) >> sh) & 0x0F0F0F0Fu);
            const uchar4 b3 = as_type<uchar4>((ink_ld_u32_unaligned(qs_p + 12u) >> sh) & 0x0F0F0F0Fu);
            w0 = float4(ink_kvalues_iq4nl_f[b0.x], ink_kvalues_iq4nl_f[b0.y], ink_kvalues_iq4nl_f[b0.z], ink_kvalues_iq4nl_f[b0.w]) * dl;
            w1 = float4(ink_kvalues_iq4nl_f[b1.x], ink_kvalues_iq4nl_f[b1.y], ink_kvalues_iq4nl_f[b1.z], ink_kvalues_iq4nl_f[b1.w]) * dl;
            w2 = float4(ink_kvalues_iq4nl_f[b2.x], ink_kvalues_iq4nl_f[b2.y], ink_kvalues_iq4nl_f[b2.z], ink_kvalues_iq4nl_f[b2.w]) * dl;
            w3 = float4(ink_kvalues_iq4nl_f[b3.x], ink_kvalues_iq4nl_f[b3.y], ink_kvalues_iq4nl_f[b3.z], ink_kvalues_iq4nl_f[b3.w]) * dl;
        }
        return;
    }

    // INK_MOE_FMT_Q6K (210 B)
    {
        (void)tbl;
        const float d = float(ink_ld_half(blk + 208u));
        const uint half_idx = sub_l >> 2u;
        const uint quad     = sub_l & 3u;
        const uint off      = hlf * 16u;
        const device uchar* ql = blk + half_idx * 64u + (quad & 1u) * 32u + off;
        const device uchar* qh = blk + 128u + half_idx * 32u + off;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
        const uint ql_sh = (quad >> 1u) * 4u;
        const uint qh_sh = quad * 2u;
        const float dl   = d * float(sc[quad * 2u + hlf]);
        const uint q0 = ((ink_ld_u32_unaligned(ql +  0u) >> ql_sh) & 0x0F0F0F0Fu) | (((ink_ld_u32_unaligned(qh +  0u) >> qh_sh) & 0x03030303u) << 4u);
        const uint q1 = ((ink_ld_u32_unaligned(ql +  4u) >> ql_sh) & 0x0F0F0F0Fu) | (((ink_ld_u32_unaligned(qh +  4u) >> qh_sh) & 0x03030303u) << 4u);
        const uint q2 = ((ink_ld_u32_unaligned(ql +  8u) >> ql_sh) & 0x0F0F0F0Fu) | (((ink_ld_u32_unaligned(qh +  8u) >> qh_sh) & 0x03030303u) << 4u);
        const uint q3 = ((ink_ld_u32_unaligned(ql + 12u) >> ql_sh) & 0x0F0F0F0Fu) | (((ink_ld_u32_unaligned(qh + 12u) >> qh_sh) & 0x03030303u) << 4u);
        w0 = (float4(as_type<uchar4>(q0)) - 32.0f) * dl;
        w1 = (float4(as_type<uchar4>(q1)) - 32.0f) * dl;
        w2 = (float4(as_type<uchar4>(q2)) - 32.0f) * dl;
        w3 = (float4(as_type<uchar4>(q3)) - 32.0f) * dl;
    }
}

template <uint FMT, bool ORA_OPT = false>
static inline void ink_moe_gate_up_situ_decode_impl(
    const device bfloat*      x,
    const device uchar*       w_exps,
    constant InkIqTables*     tbl,
    const device uint*        topk_ids,
    device uchar*             h_out_raw,
    constant InkMoeParams&    p,
    uint3 tgid,
    uint  sg,
    uint  lane)
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint r0  = (tgid.x * 4u + sg * 2u + sub) * 2u;
    const uint k_i = tgid.y;
    const uint t   = tgid.z;
    if (r0 >= p.N_out || k_i >= p.k_used || t >= p.T) return;
    const uint r1 = metal::min(r0 + 1u, p.N_out - 1u);

    const uint exp_id = topk_ids[ulong(t) * ulong(p.k_used) + ulong(k_i)];
    const uint n_sb   = p.K >> 8u;
    const uint blk_u  = ink_moe_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const ulong exp_b = ulong(2u * p.N_out) * row_b;
    const device uchar* ew = w_exps + ulong(exp_id) * exp_b;

    const device uchar* wg0 = ew + ulong(r0) * row_b;
    const device uchar* wg1 = ew + ulong(r1) * row_b;
    const device uchar* wu0 = ew + ulong(p.N_out + r0) * row_b;
    const device uchar* wu1 = ew + ulong(p.N_out + r1) * row_b;
    const device bfloat* xr = x + ulong(t) * ulong(p.K);

    float ag0 = 0.0f, ag1 = 0.0f;
    float au0 = 0.0f, au1 = 0.0f;

    for (uint sb = 0u; sb < n_sb; ++sb) {
        const uint sb_off = sb * blk_u;
        const device bfloat* xb = xr + sb * 256u + l16 * 16u;
        const float4 x0 = ink_ld_bf4(xb +  0u);
        const float4 x1 = ink_ld_bf4(xb +  4u);
        const float4 x2 = ink_ld_bf4(xb +  8u);
        const float4 x3 = ink_ld_bf4(xb + 12u);

        float4 w0, w1, w2, w3;
        ink_dequant16_sb<FMT, ORA_OPT>(wg0 + sb_off, tbl, l16, w0, w1, w2, w3);
        ag0 += metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);

        ink_dequant16_sb<FMT, ORA_OPT>(wg1 + sb_off, tbl, l16, w0, w1, w2, w3);
        ag1 += metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);

        ink_dequant16_sb<FMT, ORA_OPT>(wu0 + sb_off, tbl, l16, w0, w1, w2, w3);
        au0 += metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);

        ink_dequant16_sb<FMT, ORA_OPT>(wu1 + sb_off, tbl, l16, w0, w1, w2, w3);
        au1 += metal::dot(w0, x0) + metal::dot(w1, x1) + metal::dot(w2, x2) + metal::dot(w3, x3);
    }

    ag0 = ink_hw_sum(ag0);
    ag1 = ink_hw_sum(ag1);
    au0 = ink_hw_sum(au0);
    au1 = ink_hw_sum(au1);

    if (l16 == 0u) {
        const ulong out_base = (ulong(t) * ulong(p.k_used) + ulong(k_i)) * ulong(p.N_out);
        const float v0 = ink_situ_f32(ag0, au0, p.situ_beta, p.situ_lb);
        if (p.act_bf16 != 0u) {
            device bfloat* h_out = reinterpret_cast<device bfloat*>(h_out_raw);
            h_out[out_base + ulong(r0)] = bfloat(v0);
            if (r0 + 1u < p.N_out) {
                h_out[out_base + ulong(r1)] = bfloat(ink_situ_f32(ag1, au1, p.situ_beta, p.situ_lb));
            }
        } else {
            device float* h_out = reinterpret_cast<device float*>(h_out_raw);
            h_out[out_base + ulong(r0)] = v0;
            if (r0 + 1u < p.N_out) {
                h_out[out_base + ulong(r1)] = ink_situ_f32(ag1, au1, p.situ_beta, p.situ_lb);
            }
        }
    }
}

// Prefill BT=32 Grouped Apple7 MMA `gate_up` + Fused SiTU (`rem < 48`)!
// Each TG (128 threads, 4 SGs) computes `16` gate rows (sW rows 0..16) + `16` up rows
// (sW rows 16..32) across `BT <= 32` tokens of expert `e`!
// Grid: ((N_out + 15) / 16, max_tiles_32, 1), TG: (128, 1, 1)
template <uint FMT, bool ORA_OPT = false>
static inline void ink_moe_gate_up_situ_grouped_impl(
    const device bfloat*          x,
    const device uchar*           w_exps,
    constant InkIqTables*         tbl,
    const device uint*            sorted_slots,
    const device uint*            sorted_toks,
    const device uint*            tile_expert,
    const device uint*            tile_start,
    const device uint*            tile_count,
    const device uint*            meta_in,
    device uchar*                 h_out_raw,
    constant InkMoeParams&        p,
    uint2                         tgid,
    uint                          tid,
    uint                          sg,
    threadgroup InkMma32x32Shared& sh,
    threadgroup uint*             sTok,
    threadgroup uint*             sSlot)
{
    const uint total_tiles = meta_in[0];
    const uint ti = tgid.y;
    if (ti >= total_tiles) return;

    const uint r0 = tgid.x * 16u;
    if (r0 >= p.N_out) return;

    const uint exp_id = tile_expert[ti];
    const uint st     = tile_start[ti];
    const uint tc     = tile_count[ti];

    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u; // 0 = gate[0..16], 16 = up[0..16]

    if (tid < 32u) {
        if (tid < tc) {
            sTok[tid]  = sorted_toks[st + tid];
            sSlot[tid] = sorted_slots[st + tid];
        } else {
            sTok[tid]  = 0u;
            sSlot[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint  n_sb  = p.K >> 8u;
    const uint  blk_u = ink_moe_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const ulong exp_b = ulong(2u * p.N_out) * row_b;
    const device uchar* ew = w_exps + ulong(exp_id) * exp_b;

    const uint ld_r  = tid >> 2u;       // 0..31 (token or weight row)
    const uint ld_c  = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint w_row = tid >> 1u;       // 0..31 for tid < 64
    const uint w_hlf = tid & 1u;        // 0..1 (16 weights per thread -> 32 weights per row)

    const bool x_in = (ld_r < tc);
    const device bfloat* x_base = x_in ? (x + ulong(sTok[ld_r]) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const uint is_up = w_row >> 4u;
    const uint abs_r = r0 + (w_row & 15u);
    const bool w_in  = (tid < 64u) && (abs_r < p.N_out);
    const device uchar* w_base = w_in ? (ew + ulong(is_up * p.N_out + abs_r) * row_b) : nullptr;

    for (uint sb = 0u; sb < n_sb; ++sb) {
        const uint sb_off = sb * blk_u;
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint k0  = sb * 256u + sub * 32u;
            const uint l16 = sub * 2u + w_hlf;

            // Load sX[32][32] as FP16
            if (x_in) {
                const device bfloat* xp = x_base + k0;
                const half4 v0 = half4(ink_ld_bf4(xp + 0u));
                const half4 v1 = half4(ink_ld_bf4(xp + 4u));
                sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
                sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
                sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
                sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
            }

            // Dequant sW[32][32] as FP16
            if (tid < 64u) {
                if (w_in) {
                    float4 d0, d1, d2, d3;
                    ink_dequant16_sb<FMT, ORA_OPT>(w_base + sb_off, tbl, l16, d0, d1, d2, d3);
                    const uint c0 = w_hlf * 16u;
                    const half4 h0 = half4(d0), h1 = half4(d1), h2 = half4(d2), h3 = half4(d3);
                    sh.ab.sW[w_row][c0 +  0u] = h0.x; sh.ab.sW[w_row][c0 +  1u] = h0.y;
                    sh.ab.sW[w_row][c0 +  2u] = h0.z; sh.ab.sW[w_row][c0 +  3u] = h0.w;
                    sh.ab.sW[w_row][c0 +  4u] = h1.x; sh.ab.sW[w_row][c0 +  5u] = h1.y;
                    sh.ab.sW[w_row][c0 +  6u] = h1.z; sh.ab.sW[w_row][c0 +  7u] = h1.w;
                    sh.ab.sW[w_row][c0 +  8u] = h2.x; sh.ab.sW[w_row][c0 +  9u] = h2.y;
                    sh.ab.sW[w_row][c0 + 10u] = h2.z; sh.ab.sW[w_row][c0 + 11u] = h2.w;
                    sh.ab.sW[w_row][c0 + 12u] = h3.x; sh.ab.sW[w_row][c0 + 13u] = h3.y;
                    sh.ab.sW[w_row][c0 + 14u] = h3.z; sh.ab.sW[w_row][c0 + 15u] = h3.w;
                } else {
                    const uint c0 = w_hlf * 16u;
                    #pragma unroll
                    for (uint j = 0u; j < 16u; ++j) sh.ab.sW[w_row][c0 + j] = half(0.0h);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint out_t = tid >> 2u;
    const uint out_c = (tid & 3u) * 4u;
    if (out_t < tc) {
        const ulong base_out = ulong(sSlot[out_t]) * ulong(p.N_out) + ulong(r0 + out_c);
        if (p.act_bf16 != 0u) {
            device bfloat* h_out = reinterpret_cast<device bfloat*>(h_out_raw);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (r0 + out_c + j < p.N_out) {
                    const float g_val = sh.sOut[out_t][out_c + j];
                    const float u_val = sh.sOut[out_t][16u + out_c + j];
                    h_out[base_out + ulong(j)] = bfloat(ink_situ_f32(g_val, u_val, p.situ_beta, p.situ_lb));
                }
            }
        } else {
            device float* h_out = reinterpret_cast<device float*>(h_out_raw);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (r0 + out_c + j < p.N_out) {
                    const float g_val = sh.sOut[out_t][out_c + j];
                    const float u_val = sh.sOut[out_t][16u + out_c + j];
                    h_out[base_out + ulong(j)] = ink_situ_f32(g_val, u_val, p.situ_beta, p.situ_lb);
                }
            }
        }
    }
}

// Prefill BM=64, BN=32 Grouped Apple7 MMA `gate_up` + Fused SiTU (`cnt >= 48`):
// Halves IQ1/IQ2/QK dequant ALU per token at 0 extra RAM (< 7.5 KB TG SRAM)!
// Grid: ((N_out + 15) / 16, max_tiles_64, 1), TG: (128, 1, 1)
template <uint FMT, bool ORA_OPT = false>
static inline void ink_moe_gate_up_situ_grouped_64x32_impl(
    const device bfloat*          x,
    const device uchar*           w_exps,
    constant InkIqTables*         tbl,
    const device uint*            sorted_slots,
    const device uint*            sorted_toks,
    const device uint*            tile_expert,
    const device uint*            tile_start,
    const device uint*            tile_count,
    const device uint*            meta_in,
    device uchar*                 h_out_raw,
    constant InkMoeParams&        p,
    uint2                         tgid,
    uint                          tid,
    uint                          sg,
    threadgroup InkMma64x32Shared& sh,
    threadgroup uint*             sTok,
    threadgroup uint*             sSlot)
{
    const uint base64 = meta_in[0];
    const uint n64    = meta_in[1];
    const uint ti     = tgid.y;
    if (ti >= n64) return;

    const uint r0 = tgid.x * 16u;
    if (r0 >= p.N_out) return;

    const uint tile_idx = base64 + ti;
    const uint exp_id   = tile_expert[tile_idx];
    const uint st       = tile_start[tile_idx];
    const uint tc       = tile_count[tile_idx];

    const uint sg_t = (sg >> 1u) * 32u;
    const uint sg_m = (sg & 1u) * 16u; // 0 = gate[0..16], 16 = up[0..16]

    if (tid < 64u) {
        if (tid < tc) {
            sTok[tid]  = sorted_toks[st + tid];
            sSlot[tid] = sorted_slots[st + tid];
        } else {
            sTok[tid]  = 0u;
            sSlot[tid] = 0u;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint  n_sb  = p.K >> 8u;
    const uint  blk_u = ink_moe_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const ulong exp_b = ulong(2u * p.N_out) * row_b;
    const device uchar* ew = w_exps + ulong(exp_id) * exp_b;

    const uint ld_r  = tid >> 2u;       // 0..31
    const uint ld_c  = (tid & 3u) * 8u; // 0, 8, 16, 24
    const uint w_row = tid >> 1u;       // 0..31 for tid < 64
    const uint w_hlf = tid & 1u;        // 0..1

    const bool x0_in = (ld_r < tc);
    const bool x1_in = (ld_r + 32u < tc);
    const device bfloat* x_base0 = x0_in ? (x + ulong(sTok[ld_r]) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device bfloat* x_base1 = x1_in ? (x + ulong(sTok[ld_r + 32u]) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const uint is_up = w_row >> 4u;
    const uint abs_r = r0 + (w_row & 15u);
    const bool w_in  = (tid < 64u) && (abs_r < p.N_out);
    const device uchar* w_base = w_in ? (ew + ulong(is_up * p.N_out + abs_r) * row_b) : nullptr;

    for (uint sb = 0u; sb < n_sb; ++sb) {
        const uint sb_off = sb * blk_u;
        for (uint sub = 0u; sub < 8u; ++sub) {
            const uint k0  = sb * 256u + sub * 32u;
            const uint l16 = sub * 2u + w_hlf;

            // Load sX[64][32] as FP16 (2 rows per thread)
            if (x0_in) {
                const device bfloat* xp = x_base0 + k0;
                const half4 v0 = half4(ink_ld_bf4(xp + 0u));
                const half4 v1 = half4(ink_ld_bf4(xp + 4u));
                sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
                sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
                sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
                sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
            }
            if (x1_in) {
                const device bfloat* xp = x_base1 + k0;
                const half4 v0 = half4(ink_ld_bf4(xp + 0u));
                const half4 v1 = half4(ink_ld_bf4(xp + 4u));
                sh.ab.sX[ld_r + 32u][ld_c + 0u] = v0.x; sh.ab.sX[ld_r + 32u][ld_c + 1u] = v0.y;
                sh.ab.sX[ld_r + 32u][ld_c + 2u] = v0.z; sh.ab.sX[ld_r + 32u][ld_c + 3u] = v0.w;
                sh.ab.sX[ld_r + 32u][ld_c + 4u] = v1.x; sh.ab.sX[ld_r + 32u][ld_c + 5u] = v1.y;
                sh.ab.sX[ld_r + 32u][ld_c + 6u] = v1.z; sh.ab.sX[ld_r + 32u][ld_c + 7u] = v1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r + 32u][ld_c + j] = half(0.0h);
            }

            // Dequant sW[32][32] ONCE for all 64 tokens!
            if (tid < 64u) {
                if (w_in) {
                    float4 d0, d1, d2, d3;
                    ink_dequant16_sb<FMT, ORA_OPT>(w_base + sb_off, tbl, l16, d0, d1, d2, d3);
                    const uint c0 = w_hlf * 16u;
                    const half4 h0 = half4(d0), h1 = half4(d1), h2 = half4(d2), h3 = half4(d3);
                    sh.ab.sW[w_row][c0 +  0u] = h0.x; sh.ab.sW[w_row][c0 +  1u] = h0.y;
                    sh.ab.sW[w_row][c0 +  2u] = h0.z; sh.ab.sW[w_row][c0 +  3u] = h0.w;
                    sh.ab.sW[w_row][c0 +  4u] = h1.x; sh.ab.sW[w_row][c0 +  5u] = h1.y;
                    sh.ab.sW[w_row][c0 +  6u] = h1.z; sh.ab.sW[w_row][c0 +  7u] = h1.w;
                    sh.ab.sW[w_row][c0 +  8u] = h2.x; sh.ab.sW[w_row][c0 +  9u] = h2.y;
                    sh.ab.sW[w_row][c0 + 10u] = h2.z; sh.ab.sW[w_row][c0 + 11u] = h2.w;
                    sh.ab.sW[w_row][c0 + 12u] = h3.x; sh.ab.sW[w_row][c0 + 13u] = h3.y;
                    sh.ab.sW[w_row][c0 + 14u] = h3.z; sh.ab.sW[w_row][c0 + 15u] = h3.w;
                } else {
                    const uint c0 = w_hlf * 16u;
                    #pragma unroll
                    for (uint j = 0u; j < 16u; ++j) sh.ab.sW[w_row][c0 + j] = half(0.0h);
                }
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_mma_64x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint out_sg_t = (sg >> 1u) * 16u;
    const uint out_r    = tid >> 2u;
    const uint out_c    = (tid & 3u) * 4u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ai = pass * 2u;
        simdgroup_store(acc[ai + 0u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 0u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 1u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 8u), false);
        simdgroup_store(acc[ai + 1u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 8u), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint loc_t = ((out_r & 16u) << 1u) + pass * 16u + (out_r & 15u);
        if (loc_t < tc) {
            const ulong base_out = ulong(sSlot[loc_t]) * ulong(p.N_out) + ulong(r0 + out_c);
            if (p.act_bf16 != 0u) {
                device bfloat* h_out = reinterpret_cast<device bfloat*>(h_out_raw);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (r0 + out_c + j < p.N_out) {
                        const float g_val = sh.sOut[out_r][out_c + j];
                        const float u_val = sh.sOut[out_r][16u + out_c + j];
                        h_out[base_out + ulong(j)] = bfloat(ink_situ_f32(g_val, u_val, p.situ_beta, p.situ_lb));
                    }
                }
            } else {
                device float* h_out = reinterpret_cast<device float*>(h_out_raw);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    if (r0 + out_c + j < p.N_out) {
                        const float g_val = sh.sOut[out_r][out_c + j];
                        const float u_val = sh.sOut[out_r][16u + out_c + j];
                        h_out[base_out + ulong(j)] = ink_situ_f32(g_val, u_val, p.situ_beta, p.situ_lb);
                    }
                }
            }
        }
        if (pass == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define DEFINE_INK_MOE_GU_KERNELS(NAME, FMT)                                      \
kernel void ink_moe_gu_situ_##NAME##_decode(                                      \
    const device bfloat*      x        [[buffer(0)]],                             \
    const device uchar*       w_exps   [[buffer(1)]],                             \
    constant InkIqTables*     tbl      [[buffer(2)]],                             \
    const device uint*        topk_ids [[buffer(3)]],                             \
    device uchar*             h_out    [[buffer(4)]],                             \
    constant InkMoeParams&    p        [[buffer(5)]],                             \
    uint3 tgid [[threadgroup_position_in_grid]],                                  \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                \
    uint  lane [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    ink_moe_gate_up_situ_decode_impl<FMT>(x, w_exps, tbl, topk_ids, h_out, p, tgid, sg, lane); \
}                                                                                 \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void ink_moe_gu_situ_##NAME##_grouped(                                     \
    const device bfloat*      x            [[buffer(0)]],                         \
    const device uchar*       w_exps       [[buffer(1)]],                         \
    constant InkIqTables*     tbl          [[buffer(2)]],                         \
    const device uint*        sorted_slots [[buffer(3)]],                         \
    const device uint*        sorted_toks  [[buffer(4)]],                         \
    const device uint*        tile_expert  [[buffer(5)]],                         \
    const device uint*        tile_start   [[buffer(6)]],                         \
    const device uint*        tile_count   [[buffer(7)]],                         \
    const device uint*        meta_in      [[buffer(8)]],                         \
    device uchar*             h_out        [[buffer(9)]],                         \
    constant InkMoeParams&    p            [[buffer(10)]],                        \
    uint2 tgid [[threadgroup_position_in_grid]],                                  \
    uint  tid  [[thread_index_in_threadgroup]],                                   \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                \
{                                                                                 \
    threadgroup InkMma32x32Shared sh;                                             \
    threadgroup uint sTok[32];                                                    \
    threadgroup uint sSlot[32];                                                   \
    ink_moe_gate_up_situ_grouped_impl<FMT>(                                       \
        x, w_exps, tbl, sorted_slots, sorted_toks, tile_expert, tile_start,       \
        tile_count, meta_in, h_out, p, tgid, tid, sg, sh, sTok, sSlot);           \
}                                                                                 \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void ink_moe_gu_situ_##NAME##_grouped_64x32(                               \
    const device bfloat*      x            [[buffer(0)]],                         \
    const device uchar*       w_exps       [[buffer(1)]],                         \
    constant InkIqTables*     tbl          [[buffer(2)]],                         \
    const device uint*        sorted_slots [[buffer(3)]],                         \
    const device uint*        sorted_toks  [[buffer(4)]],                         \
    const device uint*        tile_expert  [[buffer(5)]],                         \
    const device uint*        tile_start   [[buffer(6)]],                         \
    const device uint*        tile_count   [[buffer(7)]],                         \
    const device uint*        meta_in      [[buffer(8)]],                         \
    device uchar*             h_out        [[buffer(9)]],                         \
    constant InkMoeParams&    p            [[buffer(10)]],                        \
    uint2 tgid [[threadgroup_position_in_grid]],                                  \
    uint  tid  [[thread_index_in_threadgroup]],                                   \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                \
{                                                                                 \
    threadgroup InkMma64x32Shared sh;                                             \
    threadgroup uint sTok[64];                                                    \
    threadgroup uint sSlot[64];                                                   \
    ink_moe_gate_up_situ_grouped_64x32_impl<FMT>(                                 \
        x, w_exps, tbl, sorted_slots, sorted_toks, tile_expert, tile_start,       \
        tile_count, meta_in, h_out, p, tgid, tid, sg, sh, sTok, sSlot);           \
}

DEFINE_INK_MOE_GU_KERNELS(iq2xxs, INK_MOE_FMT_IQ2XXS)
DEFINE_INK_MOE_GU_KERNELS(iq2xs,  INK_MOE_FMT_IQ2XS)
DEFINE_INK_MOE_GU_KERNELS(iq2s,   INK_MOE_FMT_IQ2S)
DEFINE_INK_MOE_GU_KERNELS(iq1s,   INK_MOE_FMT_IQ1S)
DEFINE_INK_MOE_GU_KERNELS(iq1m,   INK_MOE_FMT_IQ1M)
DEFINE_INK_MOE_GU_KERNELS(q4k,    INK_MOE_FMT_Q4K)
DEFINE_INK_MOE_GU_KERNELS(q5k,    INK_MOE_FMT_Q5K)
DEFINE_INK_MOE_GU_KERNELS(iq4xs,  INK_MOE_FMT_IQ4XS)
DEFINE_INK_MOE_GU_KERNELS(q6k,    INK_MOE_FMT_Q6K)

// Ora-vLLM / Uzu optimized MoE gate_up variants (`INKLING_ORA_IQ_OPT=1`, 0-ULP bit-exact!)
#define DEFINE_INK_MOE_GU_ORA_KERNELS(NAME, FMT)                                  \
kernel void ink_moe_gu_situ_##NAME##_ora_decode(                                  \
    const device bfloat*      x        [[buffer(0)]],                             \
    const device uchar*       w_exps   [[buffer(1)]],                             \
    constant InkIqTables*     tbl      [[buffer(2)]],                             \
    const device uint*        topk_ids [[buffer(3)]],                             \
    device uchar*             h_out    [[buffer(4)]],                             \
    constant InkMoeParams&    p        [[buffer(5)]],                             \
    uint3 tgid [[threadgroup_position_in_grid]],                                  \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                \
    uint  lane [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    ink_moe_gate_up_situ_decode_impl<FMT, true>(x, w_exps, tbl, topk_ids, h_out, p, tgid, sg, lane); \
}                                                                                 \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void ink_moe_gu_situ_##NAME##_ora_grouped(                                 \
    const device bfloat*      x            [[buffer(0)]],                         \
    const device uchar*       w_exps       [[buffer(1)]],                         \
    constant InkIqTables*     tbl          [[buffer(2)]],                         \
    const device uint*        sorted_slots [[buffer(3)]],                         \
    const device uint*        sorted_toks  [[buffer(4)]],                         \
    const device uint*        tile_expert  [[buffer(5)]],                         \
    const device uint*        tile_start   [[buffer(6)]],                         \
    const device uint*        tile_count   [[buffer(7)]],                         \
    const device uint*        meta_in      [[buffer(8)]],                         \
    device uchar*             h_out        [[buffer(9)]],                         \
    constant InkMoeParams&    p            [[buffer(10)]],                        \
    uint2 tgid [[threadgroup_position_in_grid]],                                  \
    uint  tid  [[thread_index_in_threadgroup]],                                   \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                \
{                                                                                 \
    threadgroup InkMma32x32Shared sh;                                             \
    threadgroup uint sTok[32];                                                    \
    threadgroup uint sSlot[32];                                                   \
    ink_moe_gate_up_situ_grouped_impl<FMT, true>(                                 \
        x, w_exps, tbl, sorted_slots, sorted_toks, tile_expert, tile_start,       \
        tile_count, meta_in, h_out, p, tgid, tid, sg, sh, sTok, sSlot);           \
}                                                                                 \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void ink_moe_gu_situ_##NAME##_ora_grouped_64x32(                           \
    const device bfloat*      x            [[buffer(0)]],                         \
    const device uchar*       w_exps       [[buffer(1)]],                         \
    constant InkIqTables*     tbl          [[buffer(2)]],                         \
    const device uint*        sorted_slots [[buffer(3)]],                         \
    const device uint*        sorted_toks  [[buffer(4)]],                         \
    const device uint*        tile_expert  [[buffer(5)]],                         \
    const device uint*        tile_start   [[buffer(6)]],                         \
    const device uint*        tile_count   [[buffer(7)]],                         \
    const device uint*        meta_in      [[buffer(8)]],                         \
    device uchar*             h_out        [[buffer(9)]],                         \
    constant InkMoeParams&    p            [[buffer(10)]],                        \
    uint2 tgid [[threadgroup_position_in_grid]],                                  \
    uint  tid  [[thread_index_in_threadgroup]],                                   \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                \
{                                                                                 \
    threadgroup InkMma64x32Shared sh;                                             \
    threadgroup uint sTok[64];                                                    \
    threadgroup uint sSlot[64];                                                   \
    ink_moe_gate_up_situ_grouped_64x32_impl<FMT, true>(                           \
        x, w_exps, tbl, sorted_slots, sorted_toks, tile_expert, tile_start,       \
        tile_count, meta_in, h_out, p, tgid, tid, sg, sh, sTok, sSlot);           \
}

DEFINE_INK_MOE_GU_ORA_KERNELS(iq2xxs, INK_MOE_FMT_IQ2XXS)
DEFINE_INK_MOE_GU_ORA_KERNELS(iq2xs,  INK_MOE_FMT_IQ2XS)
DEFINE_INK_MOE_GU_ORA_KERNELS(iq2s,   INK_MOE_FMT_IQ2S)
DEFINE_INK_MOE_GU_ORA_KERNELS(q4k,    INK_MOE_FMT_Q4K)
DEFINE_INK_MOE_GU_ORA_KERNELS(iq4xs,  INK_MOE_FMT_IQ4XS)
#undef DEFINE_INK_MOE_GU_ORA_KERNELS

// =============================================================================
// 11. MoE `ffn_down_exps` for Q2_0 (18B/64w) & IQ4_NL (18B/32w)
//     - Decode: 8-lane sub-warp wide-load (`uint` loads), 4 rows/SG, 8 rows/TG (TG=64)
//     - Prefill Grouped (BT=32): 4-SG 32x32 Apple7 MMA with ZERO register spills!
// =============================================================================

static inline float ink_dot_q2_0_blk(const device uchar* blk, const device float* x) {
    const float d = float(ink_ld_half(blk));
    const device uchar* qs = blk + 2u;
    float s = 0.0f;
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        const uint q32 = ink_ld_u32_unaligned(qs + w * 4u);
        #pragma unroll
        for (uint bi = 0u; bi < 4u; ++bi) {
            const uint b = (q32 >> (bi * 8u)) & 0xFFu;
            const float4 qf = float4(
                float(int( b        & 3u) - 1),
                float(int((b >> 2u) & 3u) - 1),
                float(int((b >> 4u) & 3u) - 1),
                float(int((b >> 6u) & 3u) - 1)
            );
            const float4 xv = *(reinterpret_cast<const device float4*>(x + (w * 4u + bi) * 4u));
            s += metal::dot(qf, xv);
        }
    }
    return s * d;
}

static inline float ink_dot_q2_0_blk_bf16(const device uchar* blk, const device bfloat* x) {
    const float d = float(ink_ld_half(blk));
    const device uchar* qs = blk + 2u;
    float s = 0.0f;
    #pragma unroll
    for (uint w = 0u; w < 4u; ++w) {
        const uint q32 = ink_ld_u32_unaligned(qs + w * 4u);
        #pragma unroll
        for (uint bi = 0u; bi < 4u; ++bi) {
            const uint b = (q32 >> (bi * 8u)) & 0xFFu;
            const float4 qf = float4(
                float(int( b        & 3u) - 1),
                float(int((b >> 2u) & 3u) - 1),
                float(int((b >> 4u) & 3u) - 1),
                float(int((b >> 6u) & 3u) - 1)
            );
            const float4 xv = ink_ld_bf4(x + (w * 4u + bi) * 4u);
            s += metal::dot(qf, xv);
        }
    }
    return s * d;
}

static inline float ink_dot_iq4nl_blk(const device uchar* blk, const device float* x) {
    const float d = float(ink_ld_half(blk));
    const device uchar* qs = blk + 2u;
    float s = 0.0f;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uint qv = ink_ld_u32_unaligned(qs + g * 4u);
        const uchar4 lo = as_type<uchar4>(qv & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((qv >> 4u) & 0x0F0F0F0Fu);
        const float4 wl = float4(ink_kvalues_iq4nl_f[lo.x], ink_kvalues_iq4nl_f[lo.y],
                                 ink_kvalues_iq4nl_f[lo.z], ink_kvalues_iq4nl_f[lo.w]);
        const float4 wh = float4(ink_kvalues_iq4nl_f[hi.x], ink_kvalues_iq4nl_f[hi.y],
                                 ink_kvalues_iq4nl_f[hi.z], ink_kvalues_iq4nl_f[hi.w]);
        const float4 xl = *(reinterpret_cast<const device float4*>(x + g * 4u));
        const float4 xh = *(reinterpret_cast<const device float4*>(x + 16u + g * 4u));
        s += metal::dot(wl, xl) + metal::dot(wh, xh);
    }
    return s * d;
}

static inline float ink_dot_iq4nl_blk_bf16(const device uchar* blk, const device bfloat* x) {
    const float d = float(ink_ld_half(blk));
    const device uchar* qs = blk + 2u;
    float s = 0.0f;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uint qv = ink_ld_u32_unaligned(qs + g * 4u);
        const uchar4 lo = as_type<uchar4>(qv & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((qv >> 4u) & 0x0F0F0F0Fu);
        const float4 wl = float4(ink_kvalues_iq4nl_f[lo.x], ink_kvalues_iq4nl_f[lo.y],
                                 ink_kvalues_iq4nl_f[lo.z], ink_kvalues_iq4nl_f[lo.w]);
        const float4 wh = float4(ink_kvalues_iq4nl_f[hi.x], ink_kvalues_iq4nl_f[hi.y],
                                 ink_kvalues_iq4nl_f[hi.z], ink_kvalues_iq4nl_f[hi.w]);
        const float4 xl = ink_ld_bf4(x + g * 4u);
        const float4 xh = ink_ld_bf4(x + 16u + g * 4u);
        s += metal::dot(wl, xl) + metal::dot(wh, xh);
    }
    return s * d;
}

// Grid: ((N_out + 7) / 8, T, 1), TG: (64, 1, 1) -> 8 lanes/row, 4 rows/SG, 8 rows/TG!
kernel void ink_moe_down_q2_0_decode(
    const device uchar*    h_in_raw [[buffer(0)]],
    const device uchar*    w_exps   [[buffer(1)]],
    const device uint*     topk_ids [[buffer(2)]],
    const device float*    topk_w   [[buffer(3)]],
    device uchar*          out_raw  [[buffer(4)]],
    constant InkMoeParams& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 3u; // 0..3
    const uint l8  = lane & 7u;  // 0..7
    const uint row = tgid.x * 8u + sg * 4u + sub;
    const uint t   = tgid.y;
    if (row >= p.N_out || t >= p.T) return;

    const uint  n_blk = p.K >> 6u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;

    float total = 0.0f;
    if (p.act_bf16 != 0u) {
        const device bfloat* h_in = reinterpret_cast<const device bfloat*>(h_in_raw);
        for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
            const ulong tk = ulong(t) * ulong(p.k_used) + ulong(k_i);
            const uint  e  = topk_ids[tk];
            const float rw = topk_w[tk];
            const device uchar*  wr = w_exps + ulong(e) * exp_b + ulong(row) * row_b;
            const device bfloat* hr = h_in + tk * ulong(p.K);
            float acc = 0.0f;
            for (uint b = l8; b < n_blk; b += 8u) {
                acc += ink_dot_q2_0_blk_bf16(wr + b * 18u, hr + b * 64u);
            }
            total = metal::fma(rw, acc, total);
        }
        total = ink_sw8_sum(total);
        if (l8 == 0u) {
            reinterpret_cast<device bfloat*>(out_raw)[ulong(t) * ulong(p.N_out) + ulong(row)] = bfloat(total);
        }
    } else {
        const device float* h_in = reinterpret_cast<const device float*>(h_in_raw);
        for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
            const ulong tk = ulong(t) * ulong(p.k_used) + ulong(k_i);
            const uint  e  = topk_ids[tk];
            const float rw = topk_w[tk];
            const device uchar* wr = w_exps + ulong(e) * exp_b + ulong(row) * row_b;
            const device float* hr = h_in + tk * ulong(p.K);
            float acc = 0.0f;
            for (uint b = l8; b < n_blk; b += 8u) {
                acc += ink_dot_q2_0_blk(wr + b * 18u, hr + b * 64u);
            }
            total = metal::fma(rw, acc, total);
        }
        total = ink_sw8_sum(total);
        if (l8 == 0u) {
            reinterpret_cast<device float*>(out_raw)[ulong(t) * ulong(p.N_out) + ulong(row)] = total;
        }
    }
}

kernel void ink_moe_down_iq4nl_decode(
    const device uchar*    h_in_raw [[buffer(0)]],
    const device uchar*    w_exps   [[buffer(1)]],
    const device uint*     topk_ids [[buffer(2)]],
    const device float*    topk_w   [[buffer(3)]],
    device uchar*          out_raw  [[buffer(4)]],
    constant InkMoeParams& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 3u;
    const uint l8  = lane & 7u;
    const uint row = tgid.x * 8u + sg * 4u + sub;
    const uint t   = tgid.y;
    if (row >= p.N_out || t >= p.T) return;

    const uint  n_blk = p.K >> 5u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;

    float total = 0.0f;
    if (p.act_bf16 != 0u) {
        const device bfloat* h_in = reinterpret_cast<const device bfloat*>(h_in_raw);
        for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
            const ulong tk = ulong(t) * ulong(p.k_used) + ulong(k_i);
            const uint  e  = topk_ids[tk];
            const float rw = topk_w[tk];
            const device uchar*  wr = w_exps + ulong(e) * exp_b + ulong(row) * row_b;
            const device bfloat* hr = h_in + tk * ulong(p.K);
            float acc = 0.0f;
            for (uint b = l8; b < n_blk; b += 8u) {
                acc += ink_dot_iq4nl_blk_bf16(wr + b * 18u, hr + b * 32u);
            }
            total = metal::fma(rw, acc, total);
        }
        total = ink_sw8_sum(total);
        if (l8 == 0u) {
            reinterpret_cast<device bfloat*>(out_raw)[ulong(t) * ulong(p.N_out) + ulong(row)] = bfloat(total);
        }
    } else {
        const device float* h_in = reinterpret_cast<const device float*>(h_in_raw);
        for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
            const ulong tk = ulong(t) * ulong(p.k_used) + ulong(k_i);
            const uint  e  = topk_ids[tk];
            const float rw = topk_w[tk];
            const device uchar* wr = w_exps + ulong(e) * exp_b + ulong(row) * row_b;
            const device float* hr = h_in + tk * ulong(p.K);
            float acc = 0.0f;
            for (uint b = l8; b < n_blk; b += 8u) {
                acc += ink_dot_iq4nl_blk(wr + b * 18u, hr + b * 32u);
            }
            total = metal::fma(rw, acc, total);
        }
        total = ink_sw8_sum(total);
        if (l8 == 0u) {
            reinterpret_cast<device float*>(out_raw)[ulong(t) * ulong(p.N_out) + ulong(row)] = total;
        }
    }
}

// Prefill BT=32 Grouped Apple7 32x32 MMA `down_exps` (Q2_0): ZERO register spills!
// Grid: ((N_out + 31) / 32, max_tiles_32, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_down_q2_0_grouped(
    const device uchar*    h_in_raw     [[buffer(0)]],
    const device uchar*    w_exps       [[buffer(1)]],
    const device uint*     sorted_slots [[buffer(2)]],
    const device uint*     tile_expert  [[buffer(3)]],
    const device uint*     tile_start   [[buffer(4)]],
    const device uint*     tile_count   [[buffer(5)]],
    const device uint*     meta_in      [[buffer(6)]],
    device uchar*          y_slot_raw   [[buffer(7)]],
    constant InkMoeParams& p            [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint total_tiles = meta_in[0];
    const uint ti = tgid.y;
    if (ti >= total_tiles) return;

    const uint m0 = tgid.x * 32u;
    if (m0 >= p.N_out) return;

    const uint exp_id = tile_expert[ti];
    const uint st     = tile_start[ti];
    const uint tc     = tile_count[ti];

    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma32x32Shared sh;
    threadgroup uint sSlot[32];

    if (tid < 32u) {
        sSlot[tid] = (tid < tc) ? sorted_slots[st + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint  n_blk = p.K >> 6u; // 18 for K=1152
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;
    const device uchar* ew = w_exps + ulong(exp_id) * exp_b;

    const uint ld_r = tid >> 2u;       // 0..31
    const uint ld_q = tid & 3u;        // 0..3 (8 weights per thread!)
    const uint ld_c = ld_q * 8u;       // 0, 8, 16, 24

    const device float*  h_f32  = reinterpret_cast<const device float*>(h_in_raw);
    const device bfloat* h_bf16 = reinterpret_cast<const device bfloat*>(h_in_raw);
    const bool h_in_ok = (ld_r < tc);
    const bool w_in_ok = (m0 + ld_r < p.N_out);
    const ulong h_row_base = h_in_ok ? (ulong(sSlot[ld_r]) * ulong(p.K) + ulong(ld_c)) : 0ul;
    const device uchar* w_row_base = w_in_ok ? (ew + ulong(m0 + ld_r) * row_b) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const device uchar* blk_b = w_in_ok ? (w_row_base + b * 18u) : nullptr;
        for (uint hlf = 0u; hlf < 2u; ++hlf) {
            const uint k0 = b * 64u + hlf * 32u;
            if (h_in_ok) {
                const ulong h_off = h_row_base + ulong(k0);
                half4 v0, v1;
                if (p.act_bf16 != 0u) {
                    v0 = half4(ink_ld_bf4(h_bf16 + h_off + 0u));
                    v1 = half4(ink_ld_bf4(h_bf16 + h_off + 4u));
                } else {
                    v0 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 0u)));
                    v1 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 4u)));
                }
                sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
                sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
                sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
                sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
            }

            if (w_in_ok) {
                const device uchar* blk = blk_b;
                const half d = ink_ld_half(blk);
                const uint b_off = 2u + hlf * 8u + ld_q * 2u;
                const uint b0 = uint(blk[b_off + 0u]);
                const uint b1 = uint(blk[b_off + 1u]);
                sh.ab.sW[ld_r][ld_c + 0u] = half(int( b0        & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 1u] = half(int((b0 >> 2u) & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 2u] = half(int((b0 >> 4u) & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 3u] = half(int((b0 >> 6u) & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 4u] = half(int( b1        & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 5u] = half(int((b1 >> 2u) & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 6u] = half(int((b1 >> 4u) & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 7u] = half(int((b1 >> 6u) & 3u) - 1) * d;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ld_r < tc) {
        const ulong y_off = ulong(sSlot[ld_r]) * ulong(p.N_out) + ulong(m0 + ld_c);
        if (p.act_bf16 != 0u) {
            device bfloat* yp = reinterpret_cast<device bfloat*>(y_slot_raw) + y_off;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.N_out) {
                    yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
                }
            }
        } else {
            device float* yp = reinterpret_cast<device float*>(y_slot_raw) + y_off;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.N_out) {
                    yp[j] = sh.sOut[ld_r][ld_c + j];
                }
            }
        }
    }
}

// Prefill BM=64, BN=32 Grouped Apple7 MMA `down_exps` (Q2_0, `cnt >= 48`):
// Halves Q2_0 dequant ALU at 0 extra RAM (< 7.2 KB TG SRAM)!
// Grid: ((N_out + 31) / 32, max_tiles_64, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_down_q2_0_grouped_64x32(
    const device uchar*    h_in_raw     [[buffer(0)]],
    const device uchar*    w_exps       [[buffer(1)]],
    const device uint*     sorted_slots [[buffer(2)]],
    const device uint*     tile_expert  [[buffer(3)]],
    const device uint*     tile_start   [[buffer(4)]],
    const device uint*     tile_count   [[buffer(5)]],
    const device uint*     meta_in      [[buffer(6)]],
    device uchar*          y_slot_raw   [[buffer(7)]],
    constant InkMoeParams& p            [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint base64 = meta_in[0];
    const uint n64    = meta_in[1];
    const uint ti     = tgid.y;
    if (ti >= n64) return;

    const uint m0 = tgid.x * 32u;
    if (m0 >= p.N_out) return;

    const uint tile_idx = base64 + ti;
    const uint exp_id   = tile_expert[tile_idx];
    const uint st       = tile_start[tile_idx];
    const uint tc       = tile_count[tile_idx];

    const uint sg_t = (sg >> 1u) * 32u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma64x32Shared sh;
    threadgroup uint sSlot[64];

    if (tid < 64u) {
        sSlot[tid] = (tid < tc) ? sorted_slots[st + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint  n_blk = p.K >> 6u; // 18 for K=1152
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;
    const device uchar* ew = w_exps + ulong(exp_id) * exp_b;

    const uint ld_r = tid >> 2u;       // 0..31
    const uint ld_q = tid & 3u;        // 0..3
    const uint ld_c = ld_q * 8u;       // 0, 8, 16, 24

    const device float*  h_f32  = reinterpret_cast<const device float*>(h_in_raw);
    const device bfloat* h_bf16 = reinterpret_cast<const device bfloat*>(h_in_raw);
    const bool h0_in = (ld_r < tc);
    const bool h1_in = (ld_r + 32u < tc);
    const bool w_in  = (m0 + ld_r < p.N_out);
    const ulong h_row0 = h0_in ? (ulong(sSlot[ld_r]) * ulong(p.K) + ulong(ld_c)) : 0ul;
    const ulong h_row1 = h1_in ? (ulong(sSlot[ld_r + 32u]) * ulong(p.K) + ulong(ld_c)) : 0ul;
    const device uchar* w_row_base = w_in ? (ew + ulong(m0 + ld_r) * row_b) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const device uchar* blk_b = w_in ? (w_row_base + b * 18u) : nullptr;
        for (uint hlf = 0u; hlf < 2u; ++hlf) {
            const uint k0 = b * 64u + hlf * 32u;
            if (h0_in) {
                const ulong h_off = h_row0 + ulong(k0);
                half4 v0, v1;
                if (p.act_bf16 != 0u) {
                    v0 = half4(ink_ld_bf4(h_bf16 + h_off + 0u));
                    v1 = half4(ink_ld_bf4(h_bf16 + h_off + 4u));
                } else {
                    v0 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 0u)));
                    v1 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 4u)));
                }
                sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
                sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
                sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
                sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
            }
            if (h1_in) {
                const ulong h_off = h_row1 + ulong(k0);
                half4 v0, v1;
                if (p.act_bf16 != 0u) {
                    v0 = half4(ink_ld_bf4(h_bf16 + h_off + 0u));
                    v1 = half4(ink_ld_bf4(h_bf16 + h_off + 4u));
                } else {
                    v0 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 0u)));
                    v1 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 4u)));
                }
                sh.ab.sX[ld_r + 32u][ld_c + 0u] = v0.x; sh.ab.sX[ld_r + 32u][ld_c + 1u] = v0.y;
                sh.ab.sX[ld_r + 32u][ld_c + 2u] = v0.z; sh.ab.sX[ld_r + 32u][ld_c + 3u] = v0.w;
                sh.ab.sX[ld_r + 32u][ld_c + 4u] = v1.x; sh.ab.sX[ld_r + 32u][ld_c + 5u] = v1.y;
                sh.ab.sX[ld_r + 32u][ld_c + 6u] = v1.z; sh.ab.sX[ld_r + 32u][ld_c + 7u] = v1.w;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r + 32u][ld_c + j] = half(0.0h);
            }

            if (w_in) {
                const device uchar* blk = blk_b;
                const half d = ink_ld_half(blk);
                const uint b_off = 2u + hlf * 8u + ld_q * 2u;
                const uint b0 = uint(blk[b_off + 0u]);
                const uint b1 = uint(blk[b_off + 1u]);
                sh.ab.sW[ld_r][ld_c + 0u] = half(int( b0        & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 1u] = half(int((b0 >> 2u) & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 2u] = half(int((b0 >> 4u) & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 3u] = half(int((b0 >> 6u) & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 4u] = half(int( b1        & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 5u] = half(int((b1 >> 2u) & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 6u] = half(int((b1 >> 4u) & 3u) - 1) * d;
                sh.ab.sW[ld_r][ld_c + 7u] = half(int((b1 >> 6u) & 3u) - 1) * d;
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
            }

            threadgroup_barrier(mem_flags::mem_threadgroup);
            ink_mma_64x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint out_sg_t = (sg >> 1u) * 16u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ai = pass * 2u;
        simdgroup_store(acc[ai + 0u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 0u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 1u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 8u), false);
        simdgroup_store(acc[ai + 1u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 8u), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint loc_t = ((ld_r & 16u) << 1u) + pass * 16u + (ld_r & 15u);
        if (loc_t < tc) {
            const ulong y_off = ulong(sSlot[loc_t]) * ulong(p.N_out) + ulong(m0 + ld_c);
            if (p.act_bf16 != 0u) {
                device bfloat* yp = reinterpret_cast<device bfloat*>(y_slot_raw) + y_off;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (m0 + ld_c + j < p.N_out) {
                        yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
                    }
                }
            } else {
                device float* yp = reinterpret_cast<device float*>(y_slot_raw) + y_off;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (m0 + ld_c + j < p.N_out) {
                        yp[j] = sh.sOut[ld_r][ld_c + j];
                    }
                }
            }
        }
        if (pass == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Prefill BT=32 Grouped Apple7 32x32 MMA `down_exps` (IQ4_NL): ZERO register spills!
// Grid: ((N_out + 31) / 32, max_tiles_32, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_down_iq4nl_grouped(
    const device uchar*    h_in_raw     [[buffer(0)]],
    const device uchar*    w_exps       [[buffer(1)]],
    const device uint*     sorted_slots [[buffer(2)]],
    const device uint*     tile_expert  [[buffer(3)]],
    const device uint*     tile_start   [[buffer(4)]],
    const device uint*     tile_count   [[buffer(5)]],
    const device uint*     meta_in      [[buffer(6)]],
    device uchar*          y_slot_raw   [[buffer(7)]],
    constant InkMoeParams& p            [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint total_tiles = meta_in[0];
    const uint ti = tgid.y;
    if (ti >= total_tiles) return;

    const uint m0 = tgid.x * 32u;
    if (m0 >= p.N_out) return;

    const uint exp_id = tile_expert[ti];
    const uint st     = tile_start[ti];
    const uint tc     = tile_count[ti];

    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma32x32Shared sh;
    threadgroup uint sSlot[32];

    if (tid < 32u) {
        sSlot[tid] = (tid < tc) ? sorted_slots[st + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint  n_blk = p.K >> 5u; // 36 for K=1152
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;
    const device uchar* ew = w_exps + ulong(exp_id) * exp_b;

    const uint ld_r = tid >> 2u;
    const uint ld_q = tid & 3u;
    const uint ld_c = ld_q * 8u;

    const device float*  h_f32  = reinterpret_cast<const device float*>(h_in_raw);
    const device bfloat* h_bf16 = reinterpret_cast<const device bfloat*>(h_in_raw);
    const bool h_in_ok = (ld_r < tc);
    const bool w_in_ok = (m0 + ld_r < p.N_out);
    const ulong h_row_base = h_in_ok ? (ulong(sSlot[ld_r]) * ulong(p.K) + ulong(ld_c)) : 0ul;
    const device uchar* w_row_base = w_in_ok ? (ew + ulong(m0 + ld_r) * row_b) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const uint k0 = b * 32u;
        if (h_in_ok) {
            const ulong h_off = h_row_base + ulong(k0);
            half4 v0, v1;
            if (p.act_bf16 != 0u) {
                v0 = half4(ink_ld_bf4(h_bf16 + h_off + 0u));
                v1 = half4(ink_ld_bf4(h_bf16 + h_off + 4u));
            } else {
                v0 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 0u)));
                v1 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 4u)));
            }
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }

        if (w_in_ok) {
            const device uchar* blk = w_row_base + b * 18u;
            const float d = float(ink_ld_half(blk));
            const uint is_hi = ld_q >> 1u;
            const uint q_off = (ld_q & 1u) * 8u;
            const uint sh_n  = is_hi * 4u;
            const device uchar* qs = blk + 2u + q_off;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                sh.ab.sW[ld_r][ld_c + j] = half(ink_kvalues_iq4nl_f[(uint(qs[j]) >> sh_n) & 0x0Fu] * d);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ld_r < tc) {
        const ulong y_off = ulong(sSlot[ld_r]) * ulong(p.N_out) + ulong(m0 + ld_c);
        if (p.act_bf16 != 0u) {
            device bfloat* yp = reinterpret_cast<device bfloat*>(y_slot_raw) + y_off;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.N_out) {
                    yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
                }
            }
        } else {
            device float* yp = reinterpret_cast<device float*>(y_slot_raw) + y_off;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.N_out) {
                    yp[j] = sh.sOut[ld_r][ld_c + j];
                }
            }
        }
    }
}

// Prefill BM=64, BN=32 Grouped Apple7 MMA `down_exps` (IQ4_NL, `cnt >= 48`):
// Halves IQ4_NL dequant ALU at 0 extra RAM (< 7.2 KB TG SRAM)!
// Grid: ((N_out + 31) / 32, max_tiles_64, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_down_iq4nl_grouped_64x32(
    const device uchar*    h_in_raw     [[buffer(0)]],
    const device uchar*    w_exps       [[buffer(1)]],
    const device uint*     sorted_slots [[buffer(2)]],
    const device uint*     tile_expert  [[buffer(3)]],
    const device uint*     tile_start   [[buffer(4)]],
    const device uint*     tile_count   [[buffer(5)]],
    const device uint*     meta_in      [[buffer(6)]],
    device uchar*          y_slot_raw   [[buffer(7)]],
    constant InkMoeParams& p            [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint base64 = meta_in[0];
    const uint n64    = meta_in[1];
    const uint ti     = tgid.y;
    if (ti >= n64) return;

    const uint m0 = tgid.x * 32u;
    if (m0 >= p.N_out) return;

    const uint tile_idx = base64 + ti;
    const uint exp_id   = tile_expert[tile_idx];
    const uint st       = tile_start[tile_idx];
    const uint tc       = tile_count[tile_idx];

    const uint sg_t = (sg >> 1u) * 32u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma64x32Shared sh;
    threadgroup uint sSlot[64];

    if (tid < 64u) {
        sSlot[tid] = (tid < tc) ? sorted_slots[st + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint  n_blk = p.K >> 5u; // 36 for K=1152
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;
    const device uchar* ew = w_exps + ulong(exp_id) * exp_b;

    const uint ld_r = tid >> 2u;
    const uint ld_q = tid & 3u;
    const uint ld_c = ld_q * 8u;

    const device float*  h_f32  = reinterpret_cast<const device float*>(h_in_raw);
    const device bfloat* h_bf16 = reinterpret_cast<const device bfloat*>(h_in_raw);
    const bool h0_in = (ld_r < tc);
    const bool h1_in = (ld_r + 32u < tc);
    const bool w_in  = (m0 + ld_r < p.N_out);
    const ulong h_row0 = h0_in ? (ulong(sSlot[ld_r]) * ulong(p.K) + ulong(ld_c)) : 0ul;
    const ulong h_row1 = h1_in ? (ulong(sSlot[ld_r + 32u]) * ulong(p.K) + ulong(ld_c)) : 0ul;
    const device uchar* w_row_base = w_in ? (ew + ulong(m0 + ld_r) * row_b) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const uint k0 = b * 32u;
        if (h0_in) {
            const ulong h_off = h_row0 + ulong(k0);
            half4 v0, v1;
            if (p.act_bf16 != 0u) {
                v0 = half4(ink_ld_bf4(h_bf16 + h_off + 0u));
                v1 = half4(ink_ld_bf4(h_bf16 + h_off + 4u));
            } else {
                v0 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 0u)));
                v1 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 4u)));
            }
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (h1_in) {
            const ulong h_off = h_row1 + ulong(k0);
            half4 v0, v1;
            if (p.act_bf16 != 0u) {
                v0 = half4(ink_ld_bf4(h_bf16 + h_off + 0u));
                v1 = half4(ink_ld_bf4(h_bf16 + h_off + 4u));
            } else {
                v0 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 0u)));
                v1 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 4u)));
            }
            sh.ab.sX[ld_r + 32u][ld_c + 0u] = v0.x; sh.ab.sX[ld_r + 32u][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r + 32u][ld_c + 2u] = v0.z; sh.ab.sX[ld_r + 32u][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r + 32u][ld_c + 4u] = v1.x; sh.ab.sX[ld_r + 32u][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r + 32u][ld_c + 6u] = v1.z; sh.ab.sX[ld_r + 32u][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r + 32u][ld_c + j] = half(0.0h);
        }

        if (w_in) {
            const device uchar* blk = w_row_base + b * 18u;
            const float d = float(ink_ld_half(blk));
            const uint is_hi = ld_q >> 1u;
            const uint q_off = (ld_q & 1u) * 8u;
            const uint sh_n  = is_hi * 4u;
            const device uchar* qs = blk + 2u + q_off;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                sh.ab.sW[ld_r][ld_c + j] = half(ink_kvalues_iq4nl_f[(uint(qs[j]) >> sh_n) & 0x0Fu] * d);
            }
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_64x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_sg_t = (sg >> 1u) * 16u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ai = pass * 2u;
        simdgroup_store(acc[ai + 0u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 0u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 1u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 8u), false);
        simdgroup_store(acc[ai + 1u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 8u), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint loc_t = ((ld_r & 16u) << 1u) + pass * 16u + (ld_r & 15u);
        if (loc_t < tc) {
            const ulong y_off = ulong(sSlot[loc_t]) * ulong(p.N_out) + ulong(m0 + ld_c);
            if (p.act_bf16 != 0u) {
                device bfloat* yp = reinterpret_cast<device bfloat*>(y_slot_raw) + y_off;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (m0 + ld_c + j < p.N_out) {
                        yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
                    }
                }
            } else {
                device float* yp = reinterpret_cast<device float*>(y_slot_raw) + y_off;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (m0 + ld_c + j < p.N_out) {
                        yp[j] = sh.sOut[ld_r][ld_c + j];
                    }
                }
            }
        }
        if (pass == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void ink_moe_weighted_sum(
    const device uchar*    y_slot_raw  [[buffer(0)]],
    const device float*    topk_w      [[buffer(1)]],
    device uchar*          moe_out_raw [[buffer(2)]],
    constant InkMoeParams& p           [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d = gid.x;
    const uint t = gid.y;
    if (d >= p.N_out || t >= p.T) return;

    float sum = 0.0f;
    const ulong base_slot = ulong(t) * ulong(p.k_used);
    if (p.act_bf16 != 0u) {
        const device bfloat* y_slot = reinterpret_cast<const device bfloat*>(y_slot_raw);
        for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
            sum = metal::fma(topk_w[base_slot + ulong(k_i)],
                             float(y_slot[(base_slot + ulong(k_i)) * ulong(p.N_out) + ulong(d)]),
                             sum);
        }
        reinterpret_cast<device bfloat*>(moe_out_raw)[ulong(t) * ulong(p.N_out) + ulong(d)] = bfloat(sum);
    } else {
        const device float* y_slot = reinterpret_cast<const device float*>(y_slot_raw);
        for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
            sum = metal::fma(topk_w[base_slot + ulong(k_i)],
                             y_slot[(base_slot + ulong(k_i)) * ulong(p.N_out) + ulong(d)],
                             sum);
        }
        reinterpret_cast<device float*>(moe_out_raw)[ulong(t) * ulong(p.N_out) + ulong(d)] = sum;
    }
}

// =============================================================================
// 12. Fast GPU Argmax over `vocab_unpadded`
// =============================================================================

kernel void ink_argmax_f32(
    const device float*       logits [[buffer(0)]],
    device uint*              out_id [[buffer(1)]],
    constant InkArgmaxParams& p      [[buffer(2)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    float best_v = -1e30f;
    uint  best_i = 0u;
    for (uint i = tid; i < p.vocab_unpadded; i += 256u) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    const float sg_max = metal::simd_max(best_v);
    const uint  sg_id  = metal::simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (ln == 0u) {
        tg_v[sg] = sg_max;
        tg_i[sg] = sg_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (ln < 8u) ? tg_v[ln] : -1e30f;
        const uint  i = (ln < 8u) ? tg_i[ln] : 0xFFFFFFFFu;
        const float m = metal::simd_max(v);
        const uint  w = metal::simd_min((v == m) ? i : 0xFFFFFFFFu);
        if (ln == 0u) {
            out_id[0] = w;
        }
    }
}

// =============================================================================
// 13. Short-Vocab Self-Speculative LM Head (`koshibatRL/dram-per-token` 141c02db)
//     - Zero-RAM row-indexed shortlist GEMV over `shortlist_ids[K_short]`
//     - Batched full-vocab `M = 1..8` Q8_0 LM head (companion to `iq_*`/`q4k_*`)
//     - Shortlist GPU argmax (maps winning slot -> vocab ID)
//     - Batched per-row GPU argmax (`M = 1..16` rows in one dispatch, 0-ULP parity)
// =============================================================================

template <uint FMT, bool ORA_OPT = false>
static inline void ink_lm_head_shortlist_impl(
    const device bfloat*          x,
    const device uchar*           w,
    const device uint*            shortlist_ids,
    constant InkIqTables*         tbl,
    device float*                 out_logits,
    constant InkShortlistLmParams& p,
    uint tgid,
    uint sg,
    uint lane)
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint s0  = (tgid * 4u + sg * 2u + sub) * 2u;
    if (s0 >= p.K_short) return;
    const uint s1  = metal::min(s0 + 1u, p.K_short - 1u);

    const uint row0 = shortlist_ids[s0];
    const uint row1 = shortlist_ids[s1];

    const uint  n_sb  = p.H >> 8u;
    const uint  blk_u = ink_moe_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const device uchar* w0 = w + ulong(row0) * row_b;
    const device uchar* w1 = w + ulong(row1) * row_b;

    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        const uint sb_off = sb * blk_u;
        const device bfloat* xb = x + sb * 256u + l16 * 16u;
        const float4 x0 = ink_ld_bf4(xb +  0u);
        const float4 x1 = ink_ld_bf4(xb +  4u);
        const float4 x2 = ink_ld_bf4(xb +  8u);
        const float4 x3 = ink_ld_bf4(xb + 12u);

        float4 d0, d1, d2, d3;
        ink_dequant16_sb<FMT, ORA_OPT>(w0 + sb_off, tbl, l16, d0, d1, d2, d3);
        a0 += metal::dot(d0, x0) + metal::dot(d1, x1) + metal::dot(d2, x2) + metal::dot(d3, x3);

        ink_dequant16_sb<FMT, ORA_OPT>(w1 + sb_off, tbl, l16, d0, d1, d2, d3);
        a1 += metal::dot(d0, x0) + metal::dot(d1, x1) + metal::dot(d2, x2) + metal::dot(d3, x3);
    }

    a0 = ink_hw_sum(a0);
    a1 = ink_hw_sum(a1);
    if (l16 == 0u) {
        out_logits[s0] = ink_apply_softcap(a0, p.softcap);
        if (s0 + 1u < p.K_short) {
            out_logits[s1] = ink_apply_softcap(a1, p.softcap);
        }
    }
}

#define DEFINE_INK_LM_SHORTLIST_KERNEL(NAME, FMT)                                 \
kernel void ink_lm_head_shortlist_##NAME(                                         \
    const device bfloat*           x             [[buffer(0)]],                   \
    const device uchar*            w             [[buffer(1)]],                   \
    const device uint*             shortlist_ids [[buffer(2)]],                   \
    constant InkIqTables*          tbl           [[buffer(3)]],                   \
    device float*                  out_logits    [[buffer(4)]],                   \
    constant InkShortlistLmParams& p             [[buffer(5)]],                   \
    uint tgid [[threadgroup_position_in_grid]],                                   \
    uint sg   [[simdgroup_index_in_threadgroup]],                                 \
    uint lane [[thread_index_in_simdgroup]])                                      \
{                                                                                 \
    ink_lm_head_shortlist_impl<FMT, false>(x, w, shortlist_ids, tbl, out_logits, p, tgid, sg, lane); \
}

#define DEFINE_INK_LM_SHORTLIST_ORA_KERNEL(NAME, FMT)                             \
kernel void ink_lm_head_shortlist_##NAME##_ora(                                   \
    const device bfloat*           x             [[buffer(0)]],                   \
    const device uchar*            w             [[buffer(1)]],                   \
    const device uint*             shortlist_ids [[buffer(2)]],                   \
    constant InkIqTables*          tbl           [[buffer(3)]],                   \
    device float*                  out_logits    [[buffer(4)]],                   \
    constant InkShortlistLmParams& p             [[buffer(5)]],                   \
    uint tgid [[threadgroup_position_in_grid]],                                   \
    uint sg   [[simdgroup_index_in_threadgroup]],                                 \
    uint lane [[thread_index_in_simdgroup]])                                      \
{                                                                                 \
    ink_lm_head_shortlist_impl<FMT, true>(x, w, shortlist_ids, tbl, out_logits, p, tgid, sg, lane); \
}

DEFINE_INK_LM_SHORTLIST_KERNEL(iq2xxs, INK_MOE_FMT_IQ2XXS)
DEFINE_INK_LM_SHORTLIST_KERNEL(iq2xs,  INK_MOE_FMT_IQ2XS)
DEFINE_INK_LM_SHORTLIST_KERNEL(iq2s,   INK_MOE_FMT_IQ2S)
DEFINE_INK_LM_SHORTLIST_KERNEL(iq1s,   INK_MOE_FMT_IQ1S)
DEFINE_INK_LM_SHORTLIST_KERNEL(iq1m,   INK_MOE_FMT_IQ1M)
DEFINE_INK_LM_SHORTLIST_KERNEL(q4k,    INK_MOE_FMT_Q4K)
DEFINE_INK_LM_SHORTLIST_KERNEL(q5k,    INK_MOE_FMT_Q5K)
DEFINE_INK_LM_SHORTLIST_KERNEL(iq4xs,  INK_MOE_FMT_IQ4XS)
DEFINE_INK_LM_SHORTLIST_KERNEL(q6k,    INK_MOE_FMT_Q6K)

DEFINE_INK_LM_SHORTLIST_ORA_KERNEL(iq2xxs, INK_MOE_FMT_IQ2XXS)
DEFINE_INK_LM_SHORTLIST_ORA_KERNEL(iq2xs,  INK_MOE_FMT_IQ2XS)
DEFINE_INK_LM_SHORTLIST_ORA_KERNEL(iq2s,   INK_MOE_FMT_IQ2S)
DEFINE_INK_LM_SHORTLIST_ORA_KERNEL(q4k,    INK_MOE_FMT_Q4K)
DEFINE_INK_LM_SHORTLIST_ORA_KERNEL(iq4xs,  INK_MOE_FMT_IQ4XS)

#undef DEFINE_INK_LM_SHORTLIST_KERNEL
#undef DEFINE_INK_LM_SHORTLIST_ORA_KERNEL

// Zero-RAM row-indexed Q8_0 shortlist LM head: Grid ((K_short + 7) / 8, 1, 1), TG (128, 1, 1)
kernel void ink_lm_head_shortlist_q8_0(
    const device bfloat*           x             [[buffer(0)]],
    const device uchar*            w             [[buffer(1)]],
    const device uint*             shortlist_ids [[buffer(2)]],
    device float*                  out_logits    [[buffer(3)]],
    constant InkShortlistLmParams& p             [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint s   = tgid * 8u + sg * 2u + sub;
    if (s >= p.K_short) return;

    const uint  row   = shortlist_ids[s];
    const uint  n_blk = p.H >> 5u;
    const device uchar* wr = w + ulong(row) * ulong(n_blk) * 34ul;

    float acc = 0.0f;
    for (uint b = l16; b < n_blk; b += 16u) {
        const device uchar* blk = wr + b * 34u;
        const float d = float(ink_ld_half(blk));
        const device char* qs = reinterpret_cast<const device char*>(blk + 2u);
        const device bfloat* xb = x + b * 32u;

        float bsum = 0.0f;
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const float4 xv = ink_ld_bf4(xb + g * 4u);
            const uint o = g * 4u;
            const float4 qv = float4(float(qs[o]), float(qs[o + 1u]), float(qs[o + 2u]), float(qs[o + 3u]));
            bsum += metal::dot(qv, xv);
        }
        acc = metal::fma(d, bsum, acc);
    }
    acc = ink_hw_sum(acc);
    if (l16 == 0u) {
        out_logits[s] = ink_apply_softcap(acc, p.softcap);
    }
}

// Batched full-vocab Q8_0 LM head (`B = 1..8`, exact FP32 accumulation, 0-ULP vs B = 1):
// Reads each Q8_0 weight row ONCE across all `B` tokens!
// Grid: ((M + 7) / 8, 1, 1), TG: (128, 1, 1)
kernel void ink_lm_head_batch_q8_0(
    const device bfloat*       x      [[buffer(0)]],
    const device uchar*        w      [[buffer(1)]],
    device float*              logits [[buffer(2)]],
    constant InkLmBatchParams& p      [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid * 8u + sg * 2u + sub;
    if (row >= p.M || p.B == 0u) return;

    const uint  B     = metal::min(p.B, 8u);
    const uint  n_blk = p.K >> 5u;
    const ulong ks    = ulong(p.K);
    const device uchar* wr = w + ulong(row) * ulong(n_blk) * 34ul;

    float acc[8];
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
    }

    for (uint b = l16; b < n_blk; b += 16u) {
        const device uchar* blk = wr + b * 34u;
        const float d = float(ink_ld_half(blk));
        const device char* qs = reinterpret_cast<const device char*>(blk + 2u);

        float4 qv[8];
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const uint o = g * 4u;
            qv[g] = float4(float(qs[o]), float(qs[o + 1u]), float(qs[o + 2u]), float(qs[o + 3u]));
        }

        const uint b_off = b * 32u;
        for (uint ti = 0u; ti < B; ++ti) {
            const device bfloat* xb = x + ulong(ti) * ks + b_off;
            float bsum = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                bsum += metal::dot(qv[g], ink_ld_bf4(xb + g * 4u));
            }
            acc[ti] = metal::fma(d, bsum, acc[ti]);
        }
    }

    for (uint ti = 0u; ti < B; ++ti) {
        const float s = ink_hw_sum(acc[ti]);
        if (l16 == 0u) {
            logits[ulong(ti) * ulong(p.M) + ulong(row)] = ink_apply_softcap(s, p.softcap);
        }
    }
}

// Fast GPU argmax over shortlist logits -> writes mapped `shortlist_ids[best_slot]` to `out_id[0]`.
// Grid: (1, 1, 1), TG: (256, 1, 1)
kernel void ink_argmax_shortlist_f32(
    const device float*       logits        [[buffer(0)]],
    const device uint*        shortlist_ids [[buffer(1)]],
    device uint*              out_id        [[buffer(2)]],
    constant InkArgmaxParams& p             [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    float best_v = -1e30f;
    uint  best_i = 0u;
    for (uint i = tid; i < p.vocab_unpadded; i += 256u) {
        const float v = logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    const float sg_max = metal::simd_max(best_v);
    const uint  sg_id  = metal::simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (ln == 0u) {
        tg_v[sg] = sg_max;
        tg_i[sg] = sg_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (ln < 8u) ? tg_v[ln] : -1e30f;
        const uint  i = (ln < 8u) ? tg_i[ln] : 0xFFFFFFFFu;
        const float m = metal::simd_max(v);
        const uint  w = metal::simd_min((v == m) ? i : 0xFFFFFFFFu);
        if (ln == 0u) {
            out_id[0] = (w < p.vocab_unpadded) ? shortlist_ids[w] : 0u;
        }
    }
}

// Batched per-row GPU argmax over `[n_rows, vocab_unpadded]` (stride `row_stride`).
// Exact tie-breaking parity (0-ULP) with `ink_argmax_f32`.
// Grid: (n_rows, 1, 1), TG: (256, 1, 1)
kernel void ink_argmax_batch_f32(
    const device float*            logits  [[buffer(0)]],
    device uint*                   out_ids [[buffer(1)]],
    constant InkArgmaxBatchParams& p       [[buffer(2)]],
    uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (row >= p.n_rows) return;
    const device float* r_logits = logits + ulong(row) * ulong(p.row_stride);

    float best_v = -1e30f;
    uint  best_i = 0u;
    for (uint i = tid; i < p.vocab_unpadded; i += 256u) {
        const float v = r_logits[i];
        if (v > best_v) {
            best_v = v;
            best_i = i;
        }
    }
    const float sg_max = metal::simd_max(best_v);
    const uint  sg_id  = metal::simd_min((best_v == sg_max) ? best_i : 0xFFFFFFFFu);

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (ln == 0u) {
        tg_v[sg] = sg_max;
        tg_i[sg] = sg_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v = (ln < 8u) ? tg_v[ln] : -1e30f;
        const uint  i = (ln < 8u) ? tg_i[ln] : 0xFFFFFFFFu;
        const float m = metal::simd_max(v);
        const uint  w = metal::simd_min((v == m) ? i : 0xFFFFFFFFu);
        if (ln == 0u) {
            out_ids[row] = w;
        }
    }
}

// =============================================================================
// 14. Wave 1C: Stacked 4-in-1 Cross-Pass Loop Controller (`zach0028/oxil`)
//     - Single-dispatch `concat_norm`, `ctrl_down`, and fused `gain+forget+apply`
//       over stacked `[4, 64, 4608]` and `[4, 2, 2304, 64]` weight buffers.
//     - 0-ULP bit-exact vs 4 separate dispatches.
// =============================================================================

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_loop_ctrl_concat_norm_stacked(
    const device float*              cur [[buffer(0)]],
    const device float*              msg [[buffer(1)]],
    device float*                    dst [[buffer(2)]],
    constant InkLoopCtrlStackParams& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  ln   [[thread_index_in_simdgroup]])
{
    const uint t = tgid.x;
    const uint j = tgid.y;
    if (t >= p.T || j >= p.n_ctrl) return;

    const uint  H          = p.H;
    const ulong tok_stride = ulong(p.T) * ulong(H);
    const ulong cur_idx    = (p.shared_cur != 0u) ? 0ul : ulong(j);
    const ulong msg_idx    = ulong(p.ctrl_base + j);

    const device float* cr = cur + cur_idx * tok_stride + ulong(t) * ulong(H);
    const device float* mr = msg + msg_idx * tok_stride + ulong(t) * ulong(H);
    device float*       dr = dst + (ulong(j) * ulong(p.T) + ulong(t)) * ulong(2u * H);

    threadgroup float sg_c[8];
    threadgroup float sg_m[8];

    if (H == 2304u) {
        float vc[9];
        float vm[9];
        float ss_c = 0.0f;
        float ss_m = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            const float c = cr[d];
            const float m = mr[d];
            vc[i] = c;
            vm[i] = m;
            ss_c = metal::fma(c, c, ss_c);
            ss_m = metal::fma(m, m, ss_m);
        }
        ss_c = metal::simd_sum(ss_c);
        ss_m = metal::simd_sum(ss_m);
        if (ln == 0u) {
            sg_c[sg] = ss_c;
            sg_m[sg] = ss_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tc = metal::simd_sum((ln < 8u) ? sg_c[ln] : 0.0f);
            const float tm = metal::simd_sum((ln < 8u) ? sg_m[ln] : 0.0f);
            if (ln == 0u) {
                sg_c[0] = metal::precise::rsqrt(tc / 2304.0f + 1e-6f);
                sg_m[0] = metal::precise::rsqrt(tm / 2304.0f + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_c = sg_c[0];
        const float inv_m = sg_m[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            dr[d]         = vc[i] * inv_c;
            dr[2304u + d] = vm[i] * inv_m;
        }
        return;
    }

    float ss_c = 0.0f;
    float ss_m = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float vc = cr[d];
        const float vm = mr[d];
        ss_c = metal::fma(vc, vc, ss_c);
        ss_m = metal::fma(vm, vm, ss_m);
    }
    ss_c = metal::simd_sum(ss_c);
    ss_m = metal::simd_sum(ss_m);
    if (ln == 0u) {
        sg_c[sg] = ss_c;
        sg_m[sg] = ss_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tc = metal::simd_sum((ln < 8u) ? sg_c[ln] : 0.0f);
        const float tm = metal::simd_sum((ln < 8u) ? sg_m[ln] : 0.0f);
        if (ln == 0u) {
            sg_c[0] = metal::precise::rsqrt(tc / float(H) + 1e-6f);
            sg_m[0] = metal::precise::rsqrt(tm / float(H) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_c = sg_c[0];
    const float inv_m = sg_m[0];
    for (uint d = tid; d < H; d += 256u) {
        dr[d]     = cr[d] * inv_c;
        dr[H + d] = mr[d] * inv_m;
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void ink_loop_ctrl_concat_norm_stacked_bf16(
    const device bfloat*             cur [[buffer(0)]],
    const device bfloat*             msg [[buffer(1)]],
    device bfloat*                   dst [[buffer(2)]],
    constant InkLoopCtrlStackParams& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  ln   [[thread_index_in_simdgroup]])
{
    const uint t = tgid.x;
    const uint j = tgid.y;
    if (t >= p.T || j >= p.n_ctrl) return;

    const uint  H          = p.H;
    const ulong tok_stride = ulong(p.T) * ulong(H);
    const ulong cur_idx    = (p.shared_cur != 0u) ? 0ul : ulong(j);
    const ulong msg_idx    = ulong(p.ctrl_base + j);

    const device bfloat* cr = cur + cur_idx * tok_stride + ulong(t) * ulong(H);
    const device bfloat* mr = msg + msg_idx * tok_stride + ulong(t) * ulong(H);
    device bfloat*       dr = dst + (ulong(j) * ulong(p.T) + ulong(t)) * ulong(2u * H);

    threadgroup float sg_c[8];
    threadgroup float sg_m[8];

    if (H == 2304u) {
        float vc[9];
        float vm[9];
        float ss_c = 0.0f;
        float ss_m = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            const float c = float(cr[d]);
            const float m = float(mr[d]);
            vc[i] = c;
            vm[i] = m;
            ss_c = metal::fma(c, c, ss_c);
            ss_m = metal::fma(m, m, ss_m);
        }
        ss_c = metal::simd_sum(ss_c);
        ss_m = metal::simd_sum(ss_m);
        if (ln == 0u) {
            sg_c[sg] = ss_c;
            sg_m[sg] = ss_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tc = metal::simd_sum((ln < 8u) ? sg_c[ln] : 0.0f);
            const float tm = metal::simd_sum((ln < 8u) ? sg_m[ln] : 0.0f);
            if (ln == 0u) {
                sg_c[0] = metal::precise::rsqrt(tc / 2304.0f + 1e-6f);
                sg_m[0] = metal::precise::rsqrt(tm / 2304.0f + 1e-6f);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_c = sg_c[0];
        const float inv_m = sg_m[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            dr[d]         = bfloat(vc[i] * inv_c);
            dr[2304u + d] = bfloat(vm[i] * inv_m);
        }
        return;
    }

    float ss_c = 0.0f;
    float ss_m = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float vc = float(cr[d]);
        const float vm = float(mr[d]);
        ss_c = metal::fma(vc, vc, ss_c);
        ss_m = metal::fma(vm, vm, ss_m);
    }
    ss_c = metal::simd_sum(ss_c);
    ss_m = metal::simd_sum(ss_m);
    if (ln == 0u) {
        sg_c[sg] = ss_c;
        sg_m[sg] = ss_m;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tc = metal::simd_sum((ln < 8u) ? sg_c[ln] : 0.0f);
        const float tm = metal::simd_sum((ln < 8u) ? sg_m[ln] : 0.0f);
        if (ln == 0u) {
            sg_c[0] = metal::precise::rsqrt(tc / float(H) + 1e-6f);
            sg_m[0] = metal::precise::rsqrt(tm / float(H) + 1e-6f);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv_c = sg_c[0];
    const float inv_m = sg_m[0];
    for (uint d = tid; d < H; d += 256u) {
        dr[d]     = bfloat(float(cr[d]) * inv_c);
        dr[H + d] = bfloat(float(mr[d]) * inv_m);
    }
}

// Single-dispatch stacked `ctrl_down` GEMV (`T < 8`): 0-ULP bit-exact with `ink_f32_gemv_f32_in`.
// Grid: (gate_rank, T, n_ctrl), TG: (32, 1, 1)
kernel void ink_loop_ctrl_down_stacked_gemv(
    const device float*              x        [[buffer(0)]],
    const device float*              w_down4  [[buffer(1)]],
    device float*                    y        [[buffer(2)]],
    constant InkLoopCtrlStackParams& p        [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x;
    const uint t   = tgid.y;
    const uint j   = tgid.z;
    if (row >= p.gate_rank || t >= p.T || j >= p.n_ctrl) return;

    const uint  K = 2u * p.H;
    const ulong c = ulong(p.ctrl_base + j);
    const device float* wr = w_down4 + (c * ulong(p.gate_rank) + ulong(row)) * ulong(K);
    const device float* xr = x + (ulong(j) * ulong(p.T) + ulong(t)) * ulong(K);

    float acc = 0.0f;
    for (uint k = lane * 4u; k < K; k += 128u) {
        acc += metal::dot(
            *(reinterpret_cast<const device float4*>(wr + k)),
            *(reinterpret_cast<const device float4*>(xr + k))
        );
    }
    acc = metal::simd_sum(acc);
    if (lane == 0u) {
        y[(ulong(j) * ulong(p.T) + ulong(t)) * ulong(p.gate_rank) + ulong(row)] = acc;
    }
}

// Single-dispatch fused `ctrl_gain` + `ctrl_forget` + `loop_ctrl_apply` (`T < 8`):
// Reads `ctrl_mid[j, t]` ONCE in registers for both gain & forget, eliminates intermediate DRAM
// writes/reads and 8 dispatches + 2 barriers per looped slot. Uses one full 32-lane simdgroup
// per output row (`metal::simd_sum`), matching `ink_f32_gemv_f32_in` at strictly 0-ULP!
// `w_fg4` layout: `[4, 2, H, gate_rank]` F32 (`0 = gain, 1 = forget`).
// Grid: ((H + 1) / 2, T, n_ctrl), TG: (64, 1, 1)
kernel void ink_loop_ctrl_fg_apply_stacked(
    const device float*              mid   [[buffer(0)]],
    const device float*              w_fg4 [[buffer(1)]],
    const device float*              cur   [[buffer(2)]],
    const device float*              msg   [[buffer(3)]],
    device float*                    out   [[buffer(4)]],
    constant InkLoopCtrlStackParams& p     [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.x * 2u + sg;
    const uint t   = tgid.y;
    const uint j   = tgid.z;
    if (row >= p.H || t >= p.T || j >= p.n_ctrl) return;

    const uint  K = p.gate_rank;
    const ulong c = ulong(p.ctrl_base + j);
    const ulong mat_elems = ulong(p.H) * ulong(K);
    const device float* wg = w_fg4 + (2ul * c + 0ul) * mat_elems + ulong(row) * ulong(K);
    const device float* wf = w_fg4 + (2ul * c + 1ul) * mat_elems + ulong(row) * ulong(K);
    const device float* xr = mid   + (ulong(j) * ulong(p.T) + ulong(t)) * ulong(K);

    float ag = 0.0f;
    float af = 0.0f;
    for (uint k = lane * 4u; k < K; k += 128u) {
        const float4 xv = *(reinterpret_cast<const device float4*>(xr + k));
        ag += metal::dot(*(reinterpret_cast<const device float4*>(wg + k)), xv);
        af += metal::dot(*(reinterpret_cast<const device float4*>(wf + k)), xv);
    }
    ag = metal::simd_sum(ag);
    af = metal::simd_sum(af);

    if (lane == 0u) {
        const ulong tok_stride = ulong(p.T) * ulong(p.H);
        const ulong cur_idx    = (p.shared_cur != 0u) ? 0ul : ulong(j);
        const ulong off_t      = ulong(t) * ulong(p.H) + ulong(row);
        const float cv = cur[cur_idx * tok_stride + off_t];
        const float mv = msg[c * tok_stride + off_t];
        const float gv = ink_tanh_f32(ag);
        const float fv = ink_tanh_f32(af);
        out[ulong(j) * tok_stride + off_t] = (cv - fv * cv) + gv * mv;
    }
}

// Single-dispatch stacked `ctrl_down` / `ctrl_fg` 32x32 MMA GEMM (`T >= 8`):
// `grid.z` indexes `0..n_ctrl` for `down` (or `0..2*n_ctrl` for `fg` where `z/2=j, z%2=g/f`).
// Grid: ((M + 31) / 32, (T + 31) / 32, n_slices), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_loop_ctrl_down_stacked_gemm_bf16(
    const device bfloat*             x       [[buffer(0)]],
    const device float*              w_down4 [[buffer(1)]],
    device bfloat*                   y       [[buffer(2)]],
    constant InkLoopCtrlStackParams& p       [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint j = tgid.z;
    if (j >= p.n_ctrl) return;

    const uint M  = p.gate_rank;
    const uint K  = 2u * p.H;
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    const ulong c = ulong(p.ctrl_base + j);
    const device bfloat* x_s = x + ulong(j) * ulong(p.T) * ulong(K);
    const device float*  w_s = w_down4 + c * ulong(M) * ulong(K);
    device bfloat*       y_s = y + ulong(j) * ulong(p.T) * ulong(M);

    threadgroup InkMma32x32Shared sh;
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        if (t0 + ld_r < p.T) {
            const device bfloat* xp = x_s + ulong(t0 + ld_r) * ulong(K) + ulong(k0 + ld_c);
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sh.ab.sX[ld_r][ld_c + i] = half(0.0h);
        }
        if (m0 + ld_r < M) {
            const device float* wp = w_s + ulong(m0 + ld_r) * ulong(K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(wp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(wp + 4u)));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sh.ab.sW[ld_r][ld_c + i] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device bfloat* yp = y_s + ulong(t0 + ld_r) * ulong(M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (m0 + ld_c + i < M) {
                yp[i] = bfloat(sh.sOut[ld_r][ld_c + i]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_loop_ctrl_down_stacked_gemm_f32(
    const device float*              x       [[buffer(0)]],
    const device float*              w_down4 [[buffer(1)]],
    device float*                    y       [[buffer(2)]],
    constant InkLoopCtrlStackParams& p       [[buffer(3)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint j = tgid.z;
    if (j >= p.n_ctrl) return;

    const uint M  = p.gate_rank;
    const uint K  = 2u * p.H;
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    const ulong c = ulong(p.ctrl_base + j);
    const device float* x_s = x + ulong(j) * ulong(p.T) * ulong(K);
    const device float* w_s = w_down4 + c * ulong(M) * ulong(K);
    device float*       y_s = y + ulong(j) * ulong(p.T) * ulong(M);

    threadgroup InkMma32x32Shared sh;
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        if (t0 + ld_r < p.T) {
            const device float* xp = x_s + ulong(t0 + ld_r) * ulong(K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(xp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(xp + 4u)));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sh.ab.sX[ld_r][ld_c + i] = half(0.0h);
        }
        if (m0 + ld_r < M) {
            const device float* wp = w_s + ulong(m0 + ld_r) * ulong(K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(wp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(wp + 4u)));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sh.ab.sW[ld_r][ld_c + i] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device float* yp = y_s + ulong(t0 + ld_r) * ulong(M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (m0 + ld_c + i < M) {
                yp[i] = sh.sOut[ld_r][ld_c + i];
            }
        }
    }
}

// Single-dispatch stacked `ctrl_gain` + `ctrl_forget` 32x32 MMA GEMM (`T >= 8`):
// Grid: ((H + 31) / 32, (T + 31) / 32, 2 * n_ctrl), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_loop_ctrl_fg_stacked_gemm_bf16(
    const device bfloat*             mid      [[buffer(0)]],
    const device float*              w_fg4    [[buffer(1)]],
    device bfloat*                   y_gain   [[buffer(2)]],
    device bfloat*                   y_forget [[buffer(3)]],
    constant InkLoopCtrlStackParams& p        [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint j  = tgid.z >> 1u;
    const uint fg = tgid.z & 1u;
    if (j >= p.n_ctrl) return;

    const uint M  = p.H;
    const uint K  = p.gate_rank;
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    const ulong c = ulong(p.ctrl_base + j);
    const device bfloat* x_s = mid + ulong(j) * ulong(p.T) * ulong(K);
    const device float*  w_s = w_fg4 + (2ul * c + ulong(fg)) * ulong(M) * ulong(K);
    device bfloat*       y_s = ((fg == 0u) ? y_gain : y_forget) + ulong(j) * ulong(p.T) * ulong(M);

    threadgroup InkMma32x32Shared sh;
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        if (t0 + ld_r < p.T) {
            const device bfloat* xp = x_s + ulong(t0 + ld_r) * ulong(K) + ulong(k0 + ld_c);
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sh.ab.sX[ld_r][ld_c + i] = half(0.0h);
        }
        if (m0 + ld_r < M) {
            const device float* wp = w_s + ulong(m0 + ld_r) * ulong(K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(wp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(wp + 4u)));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sh.ab.sW[ld_r][ld_c + i] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device bfloat* yp = y_s + ulong(t0 + ld_r) * ulong(M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (m0 + ld_c + i < M) {
                yp[i] = bfloat(sh.sOut[ld_r][ld_c + i]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_loop_ctrl_fg_stacked_gemm_f32(
    const device float*              mid      [[buffer(0)]],
    const device float*              w_fg4    [[buffer(1)]],
    device float*                    y_gain   [[buffer(2)]],
    device float*                    y_forget [[buffer(3)]],
    constant InkLoopCtrlStackParams& p        [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint j  = tgid.z >> 1u;
    const uint fg = tgid.z & 1u;
    if (j >= p.n_ctrl) return;

    const uint M  = p.H;
    const uint K  = p.gate_rank;
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    const ulong c = ulong(p.ctrl_base + j);
    const device float* x_s = mid + ulong(j) * ulong(p.T) * ulong(K);
    const device float* w_s = w_fg4 + (2ul * c + ulong(fg)) * ulong(M) * ulong(K);
    device float*       y_s = ((fg == 0u) ? y_gain : y_forget) + ulong(j) * ulong(p.T) * ulong(M);

    threadgroup InkMma32x32Shared sh;
    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;

    for (uint k0 = 0u; k0 < K; k0 += 32u) {
        if (t0 + ld_r < p.T) {
            const device float* xp = x_s + ulong(t0 + ld_r) * ulong(K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(xp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(xp + 4u)));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sh.ab.sX[ld_r][ld_c + i] = half(0.0h);
        }
        if (m0 + ld_r < M) {
            const device float* wp = w_s + ulong(m0 + ld_r) * ulong(K) + ulong(k0 + ld_c);
            const half4 v0 = half4(*(reinterpret_cast<const device float4*>(wp + 0u)));
            const half4 v1 = half4(*(reinterpret_cast<const device float4*>(wp + 4u)));
            sh.ab.sW[ld_r][ld_c + 0u] = v0.x; sh.ab.sW[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = v0.z; sh.ab.sW[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = v1.x; sh.ab.sW[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = v1.z; sh.ab.sW[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) sh.ab.sW[ld_r][ld_c + i] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device float* yp = y_s + ulong(t0 + ld_r) * ulong(M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            if (m0 + ld_c + i < M) {
                yp[i] = sh.sOut[ld_r][ld_c + i];
            }
        }
    }
}

kernel void ink_loop_ctrl_apply_stacked_f32(
    const device float*              cur    [[buffer(0)]],
    const device float*              msg    [[buffer(1)]],
    const device float*              gain   [[buffer(2)]],
    const device float*              forget [[buffer(3)]],
    device float*                    out    [[buffer(4)]],
    constant InkLoopCtrlStackParams& p      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint total = p.T * p.H;
    const uint idx   = gid.x;
    const uint j     = gid.y;
    if (idx >= total || j >= p.n_ctrl) return;
    const ulong tok_stride = ulong(total);
    const ulong cur_idx    = (p.shared_cur != 0u) ? 0ul : ulong(j);
    const ulong msg_idx    = ulong(p.ctrl_base + j);
    const float c = cur[cur_idx * tok_stride + ulong(idx)];
    const float m = msg[msg_idx * tok_stride + ulong(idx)];
    const float g = ink_tanh_f32(gain[ulong(j) * tok_stride + ulong(idx)]);
    const float f = ink_tanh_f32(forget[ulong(j) * tok_stride + ulong(idx)]);
    out[ulong(j) * tok_stride + ulong(idx)] = (c - f * c) + g * m;
}

kernel void ink_loop_ctrl_apply_stacked_bf16(
    const device bfloat*             cur    [[buffer(0)]],
    const device bfloat*             msg    [[buffer(1)]],
    const device bfloat*             gain   [[buffer(2)]],
    const device bfloat*             forget [[buffer(3)]],
    device bfloat*                   out    [[buffer(4)]],
    constant InkLoopCtrlStackParams& p      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint total = p.T * p.H;
    const uint idx   = gid.x;
    const uint j     = gid.y;
    if (idx >= total || j >= p.n_ctrl) return;
    const ulong tok_stride = ulong(total);
    const ulong cur_idx    = (p.shared_cur != 0u) ? 0ul : ulong(j);
    const ulong msg_idx    = ulong(p.ctrl_base + j);
    const float c = float(cur[cur_idx * tok_stride + ulong(idx)]);
    const float m = float(msg[msg_idx * tok_stride + ulong(idx)]);
    const float g = ink_tanh_f32(float(gain[ulong(j) * tok_stride + ulong(idx)]));
    const float f = ink_tanh_f32(float(forget[ulong(j) * tok_stride + ulong(idx)]));
    out[ulong(j) * tok_stride + ulong(idx)] = bfloat((c - f * c) + g * m);
}

// =============================================================================
// 15. Wave 1C: Apple7 Zero-Barrier 128-Slot Scalar `uint64_t` SIMD-Ballot MoE
//     Expert Deduplication (`KyaniteLabs/SandRunes` PR #502 `3d365adc`).
//     - Collision-density-gated (`2 * k_used * T >= n_expert`, `T = 2..31`,
//       `k_used * T <= 128`).
//     - Zero threadgroup memory, zero stack arrays, spill-free on Apple7 (M1),
//       0-ULP bit-exact with `_decode` kernels!
// =============================================================================

static inline bool ink_moe_dedup_128(
    const device uint* topk_ids,
    uint               slot_idx,
    uint               n_slots,
    uint               lane,
    thread uint&       exp_id_out,
    thread ulong&      mask_lo_out,
    thread ulong&      mask_hi_out)
{
    const uint exp_id = topk_ids[slot_idx];
    uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
    {
        const uint s = lane;
        const bool hit = (s < n_slots) && (topk_ids[s] == exp_id);
        m0 = uint(simd_vote::vote_t(metal::simd_ballot(hit)));
    }
    if (n_slots > 32u) {
        const uint s = 32u + lane;
        const bool hit = (s < n_slots) && (topk_ids[s] == exp_id);
        m1 = uint(simd_vote::vote_t(metal::simd_ballot(hit)));
    }
    if (n_slots > 64u) {
        const uint s = 64u + lane;
        const bool hit = (s < n_slots) && (topk_ids[s] == exp_id);
        m2 = uint(simd_vote::vote_t(metal::simd_ballot(hit)));
    }
    if (n_slots > 96u) {
        const uint s = 96u + lane;
        const bool hit = (s < n_slots) && (topk_ids[s] == exp_id);
        m3 = uint(simd_vote::vote_t(metal::simd_ballot(hit)));
    }
    const ulong lo = ulong(m0) | (ulong(m1) << 32ul);
    const ulong hi = ulong(m2) | (ulong(m3) << 32ul);

    if (slot_idx < 64u) {
        const ulong earlier = (slot_idx == 0u) ? 0ul : ((1ul << slot_idx) - 1ul);
        if ((lo & earlier) != 0ul) return false;
    } else {
        const ulong earlier_hi = (slot_idx == 64u) ? 0ul : ((1ul << (slot_idx - 64u)) - 1ul);
        if (lo != 0ul || (hi & earlier_hi) != 0ul) return false;
    }

    exp_id_out  = exp_id;
    mask_lo_out = lo;
    mask_hi_out = hi;
    return true;
}

static inline uint ink_pop_slot_128(thread ulong& lo, thread ulong& hi) {
    if (lo != 0ul) {
        const uint s = uint(metal::ctz(lo));
        lo &= (lo - 1ul);
        return s;
    }
    const uint s = 64u + uint(metal::ctz(hi));
    hi &= (hi - 1ul);
    return s;
}

// Deduplicated `gate_up` + fused SiTU (`T = 2..31`, `total_slots <= 128`):
// Grid: ((N_out + 7) / 8, total_slots, 1), TG: (64, 1, 1)
template <uint FMT, bool ORA_OPT = false>
static inline void ink_moe_gate_up_situ_dedup_impl(
    const device bfloat*   x,
    const device uchar*    w_exps,
    constant InkIqTables*  tbl,
    const device uint*     topk_ids,
    device uchar*          h_out_raw,
    constant InkMoeParams& p,
    uint2                  tgid,
    uint                   sg,
    uint                   lane)
{
    const uint n_slots  = p.T * p.k_used;
    const uint slot_idx = tgid.y;
    if (slot_idx >= n_slots) return;

    uint  exp_id = 0u;
    ulong lo = 0ul, hi = 0ul;
    if (!ink_moe_dedup_128(topk_ids, slot_idx, n_slots, lane, exp_id, lo, hi)) {
        return;
    }

    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint r0  = (tgid.x * 4u + sg * 2u + sub) * 2u;
    if (r0 >= p.N_out) return;

    const uint r1 = metal::min(r0 + 1u, p.N_out - 1u);
    const uint n_sb   = p.K >> 8u;
    const uint blk_u  = ink_moe_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const ulong exp_b = ulong(2u * p.N_out) * row_b;
    const device uchar* ew = w_exps + ulong(exp_id) * exp_b;

    const device uchar* wg0 = ew + ulong(r0) * row_b;
    const device uchar* wg1 = ew + ulong(r1) * row_b;
    const device uchar* wu0 = ew + ulong(p.N_out + r0) * row_b;
    const device uchar* wu1 = ew + ulong(p.N_out + r1) * row_b;

    while (lo != 0ul || hi != 0ul) {
        uint s0 = ink_pop_slot_128(lo, hi);
        uint s1 = s0, s2 = s0, s3 = s0;
        uint cnt = 1u;
        if (lo != 0ul || hi != 0ul) { s1 = ink_pop_slot_128(lo, hi); cnt = 2u; }
        if (lo != 0ul || hi != 0ul) { s2 = ink_pop_slot_128(lo, hi); cnt = 3u; }
        if (lo != 0ul || hi != 0ul) { s3 = ink_pop_slot_128(lo, hi); cnt = 4u; }

        const device bfloat* xr0 = x + ulong(s0 / p.k_used) * ulong(p.K);
        const device bfloat* xr1 = x + ulong(s1 / p.k_used) * ulong(p.K);
        const device bfloat* xr2 = x + ulong(s2 / p.k_used) * ulong(p.K);
        const device bfloat* xr3 = x + ulong(s3 / p.k_used) * ulong(p.K);

        float ag0_0 = 0.0f, ag1_0 = 0.0f, au0_0 = 0.0f, au1_0 = 0.0f;
        float ag0_1 = 0.0f, ag1_1 = 0.0f, au0_1 = 0.0f, au1_1 = 0.0f;
        float ag0_2 = 0.0f, ag1_2 = 0.0f, au0_2 = 0.0f, au1_2 = 0.0f;
        float ag0_3 = 0.0f, ag1_3 = 0.0f, au0_3 = 0.0f, au1_3 = 0.0f;

        for (uint sb = 0u; sb < n_sb; ++sb) {
            const uint sb_off = sb * blk_u;
            const uint x_off  = sb * 256u + l16 * 16u;
            float4 w0, w1, w2, w3;

            // Gate row 0
            ink_dequant16_sb<FMT, ORA_OPT>(wg0 + sb_off, tbl, l16, w0, w1, w2, w3);
            {
                const device bfloat* xb = xr0 + x_off;
                ag0_0 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 2u) {
                const device bfloat* xb = xr1 + x_off;
                ag0_1 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 3u) {
                const device bfloat* xb = xr2 + x_off;
                ag0_2 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 4u) {
                const device bfloat* xb = xr3 + x_off;
                ag0_3 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }

            // Gate row 1
            ink_dequant16_sb<FMT, ORA_OPT>(wg1 + sb_off, tbl, l16, w0, w1, w2, w3);
            {
                const device bfloat* xb = xr0 + x_off;
                ag1_0 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 2u) {
                const device bfloat* xb = xr1 + x_off;
                ag1_1 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 3u) {
                const device bfloat* xb = xr2 + x_off;
                ag1_2 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 4u) {
                const device bfloat* xb = xr3 + x_off;
                ag1_3 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }

            // Up row 0
            ink_dequant16_sb<FMT, ORA_OPT>(wu0 + sb_off, tbl, l16, w0, w1, w2, w3);
            {
                const device bfloat* xb = xr0 + x_off;
                au0_0 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 2u) {
                const device bfloat* xb = xr1 + x_off;
                au0_1 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 3u) {
                const device bfloat* xb = xr2 + x_off;
                au0_2 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 4u) {
                const device bfloat* xb = xr3 + x_off;
                au0_3 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }

            // Up row 1
            ink_dequant16_sb<FMT, ORA_OPT>(wu1 + sb_off, tbl, l16, w0, w1, w2, w3);
            {
                const device bfloat* xb = xr0 + x_off;
                au1_0 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 2u) {
                const device bfloat* xb = xr1 + x_off;
                au1_1 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 3u) {
                const device bfloat* xb = xr2 + x_off;
                au1_2 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
            if (cnt >= 4u) {
                const device bfloat* xb = xr3 + x_off;
                au1_3 += metal::dot(w0, ink_ld_bf4(xb +  0u)) + metal::dot(w1, ink_ld_bf4(xb +  4u))
                       + metal::dot(w2, ink_ld_bf4(xb +  8u)) + metal::dot(w3, ink_ld_bf4(xb + 12u));
            }
        }

        ag0_0 = ink_hw_sum(ag0_0); ag1_0 = ink_hw_sum(ag1_0); au0_0 = ink_hw_sum(au0_0); au1_0 = ink_hw_sum(au1_0);
        if (cnt >= 2u) { ag0_1 = ink_hw_sum(ag0_1); ag1_1 = ink_hw_sum(ag1_1); au0_1 = ink_hw_sum(au0_1); au1_1 = ink_hw_sum(au1_1); }
        if (cnt >= 3u) { ag0_2 = ink_hw_sum(ag0_2); ag1_2 = ink_hw_sum(ag1_2); au0_2 = ink_hw_sum(au0_2); au1_2 = ink_hw_sum(au1_2); }
        if (cnt >= 4u) { ag0_3 = ink_hw_sum(ag0_3); ag1_3 = ink_hw_sum(ag1_3); au0_3 = ink_hw_sum(au0_3); au1_3 = ink_hw_sum(au1_3); }

        if (l16 == 0u) {
            const uint  slots[4] = { s0, s1, s2, s3 };
            const float gs0[4]   = { ag0_0, ag0_1, ag0_2, ag0_3 };
            const float gs1[4]   = { ag1_0, ag1_1, ag1_2, ag1_3 };
            const float us0[4]   = { au0_0, au0_1, au0_2, au0_3 };
            const float us1[4]   = { au1_0, au1_1, au1_2, au1_3 };
            for (uint c = 0u; c < cnt; ++c) {
                const ulong ob = ulong(slots[c]) * ulong(p.N_out);
                const float v0 = ink_situ_f32(gs0[c], us0[c], p.situ_beta, p.situ_lb);
                if (p.act_bf16 != 0u) {
                    device bfloat* h_out = reinterpret_cast<device bfloat*>(h_out_raw);
                    h_out[ob + ulong(r0)] = bfloat(v0);
                    if (r0 + 1u < p.N_out) {
                        h_out[ob + ulong(r1)] = bfloat(ink_situ_f32(gs1[c], us1[c], p.situ_beta, p.situ_lb));
                    }
                } else {
                    device float* h_out = reinterpret_cast<device float*>(h_out_raw);
                    h_out[ob + ulong(r0)] = v0;
                    if (r0 + 1u < p.N_out) {
                        h_out[ob + ulong(r1)] = ink_situ_f32(gs1[c], us1[c], p.situ_beta, p.situ_lb);
                    }
                }
            }
        }
    }
}

#define DEFINE_INK_MOE_GU_DEDUP_KERNEL(NAME, FMT)                                 \
kernel void ink_moe_gu_situ_##NAME##_dedup(                                       \
    const device bfloat*   x        [[buffer(0)]],                                \
    const device uchar*    w_exps   [[buffer(1)]],                                \
    constant InkIqTables*  tbl      [[buffer(2)]],                                \
    const device uint*     topk_ids [[buffer(3)]],                                \
    device uchar*          h_out    [[buffer(4)]],                                \
    constant InkMoeParams& p        [[buffer(5)]],                                \
    uint2 tgid [[threadgroup_position_in_grid]],                                  \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                \
    uint  lane [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    ink_moe_gate_up_situ_dedup_impl<FMT>(x, w_exps, tbl, topk_ids, h_out, p, tgid, sg, lane); \
}

DEFINE_INK_MOE_GU_DEDUP_KERNEL(iq2xxs, INK_MOE_FMT_IQ2XXS)
DEFINE_INK_MOE_GU_DEDUP_KERNEL(iq2xs,  INK_MOE_FMT_IQ2XS)
DEFINE_INK_MOE_GU_DEDUP_KERNEL(iq2s,   INK_MOE_FMT_IQ2S)
DEFINE_INK_MOE_GU_DEDUP_KERNEL(iq1s,   INK_MOE_FMT_IQ1S)
DEFINE_INK_MOE_GU_DEDUP_KERNEL(iq1m,   INK_MOE_FMT_IQ1M)
DEFINE_INK_MOE_GU_DEDUP_KERNEL(q4k,    INK_MOE_FMT_Q4K)
DEFINE_INK_MOE_GU_DEDUP_KERNEL(q5k,    INK_MOE_FMT_Q5K)
DEFINE_INK_MOE_GU_DEDUP_KERNEL(iq4xs,  INK_MOE_FMT_IQ4XS)
DEFINE_INK_MOE_GU_DEDUP_KERNEL(q6k,    INK_MOE_FMT_Q6K)

#define DEFINE_INK_MOE_GU_ORA_DEDUP_KERNEL(NAME, FMT)                             \
kernel void ink_moe_gu_situ_##NAME##_ora_dedup(                                   \
    const device bfloat*   x        [[buffer(0)]],                                \
    const device uchar*    w_exps   [[buffer(1)]],                                \
    constant InkIqTables*  tbl      [[buffer(2)]],                                \
    const device uint*     topk_ids [[buffer(3)]],                                \
    device uchar*          h_out    [[buffer(4)]],                                \
    constant InkMoeParams& p        [[buffer(5)]],                                \
    uint2 tgid [[threadgroup_position_in_grid]],                                  \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                \
    uint  lane [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    ink_moe_gate_up_situ_dedup_impl<FMT, true>(x, w_exps, tbl, topk_ids, h_out, p, tgid, sg, lane); \
}

DEFINE_INK_MOE_GU_ORA_DEDUP_KERNEL(iq2xxs, INK_MOE_FMT_IQ2XXS)
DEFINE_INK_MOE_GU_ORA_DEDUP_KERNEL(iq2xs,  INK_MOE_FMT_IQ2XS)
DEFINE_INK_MOE_GU_ORA_DEDUP_KERNEL(iq2s,   INK_MOE_FMT_IQ2S)
DEFINE_INK_MOE_GU_ORA_DEDUP_KERNEL(q4k,    INK_MOE_FMT_Q4K)
DEFINE_INK_MOE_GU_ORA_DEDUP_KERNEL(iq4xs,  INK_MOE_FMT_IQ4XS)

#undef DEFINE_INK_MOE_GU_DEDUP_KERNEL
#undef DEFINE_INK_MOE_GU_ORA_DEDUP_KERNEL

// Deduplicated `ffn_down_exps` (Q2_0) -> writes `y_slot[slot, row]` for `ink_moe_weighted_sum`.
// Grid: ((N_out + 7) / 8, total_slots, 1), TG: (64, 1, 1)
kernel void ink_moe_down_q2_0_dedup(
    const device uchar*    h_in_raw   [[buffer(0)]],
    const device uchar*    w_exps     [[buffer(1)]],
    const device uint*     topk_ids   [[buffer(2)]],
    device uchar*          y_slot_raw [[buffer(3)]],
    constant InkMoeParams& p          [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint n_slots  = p.T * p.k_used;
    const uint slot_idx = tgid.y;
    if (slot_idx >= n_slots) return;

    uint  exp_id = 0u;
    ulong lo = 0ul, hi = 0ul;
    if (!ink_moe_dedup_128(topk_ids, slot_idx, n_slots, lane, exp_id, lo, hi)) {
        return;
    }

    const uint sub = lane >> 3u;
    const uint l8  = lane & 7u;
    const uint row = tgid.x * 8u + sg * 4u + sub;
    if (row >= p.N_out) return;

    const uint  n_blk = p.K >> 6u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;
    const device uchar* wr = w_exps + ulong(exp_id) * exp_b + ulong(row) * row_b;

    const device float*  h_f32  = reinterpret_cast<const device float*>(h_in_raw);
    const device bfloat* h_bf16 = reinterpret_cast<const device bfloat*>(h_in_raw);

    while (lo != 0ul || hi != 0ul) {
        uint s0 = ink_pop_slot_128(lo, hi);
        uint s1 = s0, s2 = s0, s3 = s0;
        uint cnt = 1u;
        if (lo != 0ul || hi != 0ul) { s1 = ink_pop_slot_128(lo, hi); cnt = 2u; }
        if (lo != 0ul || hi != 0ul) { s2 = ink_pop_slot_128(lo, hi); cnt = 3u; }
        if (lo != 0ul || hi != 0ul) { s3 = ink_pop_slot_128(lo, hi); cnt = 4u; }

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = l8; b < n_blk; b += 8u) {
            const device uchar* blk = wr + b * 18u;
            const float d = float(ink_ld_half(blk));
            const device uchar* qs = blk + 2u;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            #pragma unroll
            for (uint w = 0u; w < 4u; ++w) {
                const uint q32 = ink_ld_u32_unaligned(qs + w * 4u);
                #pragma unroll
                for (uint bi = 0u; bi < 4u; ++bi) {
                    const uint qby = (q32 >> (bi * 8u)) & 0xFFu;
                    const float4 qf = float4(
                        float(int( qby        & 3u) - 1),
                        float(int((qby >> 2u) & 3u) - 1),
                        float(int((qby >> 4u) & 3u) - 1),
                        float(int((qby >> 6u) & 3u) - 1)
                    );
                    const uint x_o = b * 64u + (w * 4u + bi) * 4u;
                    if (p.act_bf16 != 0u) {
                        b0 += metal::dot(qf, ink_ld_bf4(h_bf16 + ulong(s0) * ulong(p.K) + x_o));
                        if (cnt >= 2u) b1 += metal::dot(qf, ink_ld_bf4(h_bf16 + ulong(s1) * ulong(p.K) + x_o));
                        if (cnt >= 3u) b2 += metal::dot(qf, ink_ld_bf4(h_bf16 + ulong(s2) * ulong(p.K) + x_o));
                        if (cnt >= 4u) b3 += metal::dot(qf, ink_ld_bf4(h_bf16 + ulong(s3) * ulong(p.K) + x_o));
                    } else {
                        b0 += metal::dot(qf, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s0) * ulong(p.K) + x_o)));
                        if (cnt >= 2u) b1 += metal::dot(qf, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s1) * ulong(p.K) + x_o)));
                        if (cnt >= 3u) b2 += metal::dot(qf, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s2) * ulong(p.K) + x_o)));
                        if (cnt >= 4u) b3 += metal::dot(qf, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s3) * ulong(p.K) + x_o)));
                    }
                }
            }
            a0 += b0 * d;
            if (cnt >= 2u) a1 += b1 * d;
            if (cnt >= 3u) a2 += b2 * d;
            if (cnt >= 4u) a3 += b3 * d;
        }
        a0 = ink_sw8_sum(a0);
        if (cnt >= 2u) a1 = ink_sw8_sum(a1);
        if (cnt >= 3u) a2 = ink_sw8_sum(a2);
        if (cnt >= 4u) a3 = ink_sw8_sum(a3);

        if (l8 == 0u) {
            const uint  slots[4] = { s0, s1, s2, s3 };
            const float vals[4]  = { a0, a1, a2, a3 };
            for (uint c = 0u; c < cnt; ++c) {
                const ulong idx = ulong(slots[c]) * ulong(p.N_out) + ulong(row);
                if (p.act_bf16 != 0u) {
                    reinterpret_cast<device bfloat*>(y_slot_raw)[idx] = bfloat(vals[c]);
                } else {
                    reinterpret_cast<device float*>(y_slot_raw)[idx] = vals[c];
                }
            }
        }
    }
}

// Deduplicated `ffn_down_exps` (IQ4_NL) -> writes `y_slot[slot, row]` for `ink_moe_weighted_sum`.
// Grid: ((N_out + 7) / 8, total_slots, 1), TG: (64, 1, 1)
kernel void ink_moe_down_iq4nl_dedup(
    const device uchar*    h_in_raw   [[buffer(0)]],
    const device uchar*    w_exps     [[buffer(1)]],
    const device uint*     topk_ids   [[buffer(2)]],
    device uchar*          y_slot_raw [[buffer(3)]],
    constant InkMoeParams& p          [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint n_slots  = p.T * p.k_used;
    const uint slot_idx = tgid.y;
    if (slot_idx >= n_slots) return;

    uint  exp_id = 0u;
    ulong lo = 0ul, hi = 0ul;
    if (!ink_moe_dedup_128(topk_ids, slot_idx, n_slots, lane, exp_id, lo, hi)) {
        return;
    }

    const uint sub = lane >> 3u;
    const uint l8  = lane & 7u;
    const uint row = tgid.x * 8u + sg * 4u + sub;
    if (row >= p.N_out) return;

    const uint  n_blk = p.K >> 5u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;
    const device uchar* wr = w_exps + ulong(exp_id) * exp_b + ulong(row) * row_b;

    const device float*  h_f32  = reinterpret_cast<const device float*>(h_in_raw);
    const device bfloat* h_bf16 = reinterpret_cast<const device bfloat*>(h_in_raw);

    while (lo != 0ul || hi != 0ul) {
        uint s0 = ink_pop_slot_128(lo, hi);
        uint s1 = s0, s2 = s0, s3 = s0;
        uint cnt = 1u;
        if (lo != 0ul || hi != 0ul) { s1 = ink_pop_slot_128(lo, hi); cnt = 2u; }
        if (lo != 0ul || hi != 0ul) { s2 = ink_pop_slot_128(lo, hi); cnt = 3u; }
        if (lo != 0ul || hi != 0ul) { s3 = ink_pop_slot_128(lo, hi); cnt = 4u; }

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = l8; b < n_blk; b += 8u) {
            const device uchar* blk = wr + b * 18u;
            const float d = float(ink_ld_half(blk));
            const device uchar* qs = blk + 2u;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint qv = ink_ld_u32_unaligned(qs + g * 4u);
                const uchar4 lo4 = as_type<uchar4>(qv & 0x0F0F0F0Fu);
                const uchar4 hi4 = as_type<uchar4>((qv >> 4u) & 0x0F0F0F0Fu);
                const float4 wl = float4(ink_kvalues_iq4nl_f[lo4.x], ink_kvalues_iq4nl_f[lo4.y],
                                         ink_kvalues_iq4nl_f[lo4.z], ink_kvalues_iq4nl_f[lo4.w]);
                const float4 wh = float4(ink_kvalues_iq4nl_f[hi4.x], ink_kvalues_iq4nl_f[hi4.y],
                                         ink_kvalues_iq4nl_f[hi4.z], ink_kvalues_iq4nl_f[hi4.w]);
                const uint xl_o = b * 32u + g * 4u;
                const uint xh_o = xl_o + 16u;
                if (p.act_bf16 != 0u) {
                    b0 += metal::dot(wl, ink_ld_bf4(h_bf16 + ulong(s0) * ulong(p.K) + xl_o))
                        + metal::dot(wh, ink_ld_bf4(h_bf16 + ulong(s0) * ulong(p.K) + xh_o));
                    if (cnt >= 2u) {
                        b1 += metal::dot(wl, ink_ld_bf4(h_bf16 + ulong(s1) * ulong(p.K) + xl_o))
                            + metal::dot(wh, ink_ld_bf4(h_bf16 + ulong(s1) * ulong(p.K) + xh_o));
                    }
                    if (cnt >= 3u) {
                        b2 += metal::dot(wl, ink_ld_bf4(h_bf16 + ulong(s2) * ulong(p.K) + xl_o))
                            + metal::dot(wh, ink_ld_bf4(h_bf16 + ulong(s2) * ulong(p.K) + xh_o));
                    }
                    if (cnt >= 4u) {
                        b3 += metal::dot(wl, ink_ld_bf4(h_bf16 + ulong(s3) * ulong(p.K) + xl_o))
                            + metal::dot(wh, ink_ld_bf4(h_bf16 + ulong(s3) * ulong(p.K) + xh_o));
                    }
                } else {
                    b0 += metal::dot(wl, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s0) * ulong(p.K) + xl_o)))
                        + metal::dot(wh, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s0) * ulong(p.K) + xh_o)));
                    if (cnt >= 2u) {
                        b1 += metal::dot(wl, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s1) * ulong(p.K) + xl_o)))
                            + metal::dot(wh, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s1) * ulong(p.K) + xh_o)));
                    }
                    if (cnt >= 3u) {
                        b2 += metal::dot(wl, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s2) * ulong(p.K) + xl_o)))
                            + metal::dot(wh, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s2) * ulong(p.K) + xh_o)));
                    }
                    if (cnt >= 4u) {
                        b3 += metal::dot(wl, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s3) * ulong(p.K) + xl_o)))
                            + metal::dot(wh, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s3) * ulong(p.K) + xh_o)));
                    }
                }
            }
            a0 += b0 * d;
            if (cnt >= 2u) a1 += b1 * d;
            if (cnt >= 3u) a2 += b2 * d;
            if (cnt >= 4u) a3 += b3 * d;
        }
        a0 = ink_sw8_sum(a0);
        if (cnt >= 2u) a1 = ink_sw8_sum(a1);
        if (cnt >= 3u) a2 = ink_sw8_sum(a2);
        if (cnt >= 4u) a3 = ink_sw8_sum(a3);

        if (l8 == 0u) {
            const uint  slots[4] = { s0, s1, s2, s3 };
            const float vals[4]  = { a0, a1, a2, a3 };
            for (uint c = 0u; c < cnt; ++c) {
                const ulong idx = ulong(slots[c]) * ulong(p.N_out) + ulong(row);
                if (p.act_bf16 != 0u) {
                    reinterpret_cast<device bfloat*>(y_slot_raw)[idx] = bfloat(vals[c]);
                } else {
                    reinterpret_cast<device float*>(y_slot_raw)[idx] = vals[c];
                }
            }
        }
    }
}

// =============================================================================
// 16. Wave 1C: MoE + Short-Conv + Attn-Res Decode Fusion (`INKLING_MOE_FUSE`)
//     - Eliminates 188 dispatches + 188 barriers per T=1 decode token at
//       ZERO extra K-loop registers (Apple7 spill-free, 0-ULP bit-exact!).
// =============================================================================

// Fused MoE down (Q2_0) + `ffn_post_conv` + `ffn_post_hist` update + residual add (`T == 1`, F32):
// Grid: ((N_out + 7) / 8, 1, 1), TG: (64, 1, 1)
kernel void ink_moe_down_q2_0_decode_fused_postconv(
    const device float*             h_in     [[buffer(0)]],
    const device uchar*             w_exps   [[buffer(1)]],
    const device uint*              topk_ids [[buffer(2)]],
    const device float*             topk_w   [[buffer(3)]],
    const device float*             conv_w   [[buffer(4)]],
    device float*                   history  [[buffer(5)]],
    const device float*             res_in   [[buffer(6)]],
    device float*                   cur_out  [[buffer(7)]],
    constant InkMoeFusedPostParams& p        [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 3u;
    const uint l8  = lane & 7u;
    const uint row = tgid * 8u + sg * 4u + sub;
    if (row >= p.N_out) return;

    const uint  n_blk = p.K >> 6u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;

    float total = 0.0f;
    for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
        const uint  e  = topk_ids[k_i];
        const float rw = topk_w[k_i];
        const device uchar* wr = w_exps + ulong(e) * exp_b + ulong(row) * row_b;
        const device float* hr = h_in + ulong(k_i) * ulong(p.K);
        float acc = 0.0f;
        for (uint b = l8; b < n_blk; b += 8u) {
            acc += ink_dot_q2_0_blk(wr + b * 18u, hr + b * 64u);
        }
        total = metal::fma(rw, acc, total);
    }
    total = ink_sw8_sum(total);

    if (l8 == 0u) {
        const ulong C  = ulong(p.N_out);
        const float x0 = total;
        const float x3 = history[0ul * C + ulong(row)];
        const float x2 = history[1ul * C + ulong(row)];
        const float x1 = history[2ul * C + ulong(row)];
        const device float* w = conv_w + ulong(row) * 4ul;
        const float c_acc = x3 * w[0] + x2 * w[1] + x1 * w[2] + x0 * w[3];
        float val = (x0 + c_acc) * p.inv_sqrt_n;
        if (p.add_res != 0u) {
            val += res_in[row];
        }
        cur_out[row] = val;
        history[0ul * C + ulong(row)] = x2;
        history[1ul * C + ulong(row)] = x1;
        history[2ul * C + ulong(row)] = x0;
    }
}

// Fused MoE down (IQ4_NL) + `ffn_post_conv` + `ffn_post_hist` update + residual add (`T == 1`, F32):
// Grid: ((N_out + 7) / 8, 1, 1), TG: (64, 1, 1)
kernel void ink_moe_down_iq4nl_decode_fused_postconv(
    const device float*             h_in     [[buffer(0)]],
    const device uchar*             w_exps   [[buffer(1)]],
    const device uint*              topk_ids [[buffer(2)]],
    const device float*             topk_w   [[buffer(3)]],
    const device float*             conv_w   [[buffer(4)]],
    device float*                   history  [[buffer(5)]],
    const device float*             res_in   [[buffer(6)]],
    device float*                   cur_out  [[buffer(7)]],
    constant InkMoeFusedPostParams& p        [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 3u;
    const uint l8  = lane & 7u;
    const uint row = tgid * 8u + sg * 4u + sub;
    if (row >= p.N_out) return;

    const uint  n_blk = p.K >> 5u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;

    float total = 0.0f;
    for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
        const uint  e  = topk_ids[k_i];
        const float rw = topk_w[k_i];
        const device uchar* wr = w_exps + ulong(e) * exp_b + ulong(row) * row_b;
        const device float* hr = h_in + ulong(k_i) * ulong(p.K);
        float acc = 0.0f;
        for (uint b = l8; b < n_blk; b += 8u) {
            acc += ink_dot_iq4nl_blk(wr + b * 18u, hr + b * 32u);
        }
        total = metal::fma(rw, acc, total);
    }
    total = ink_sw8_sum(total);

    if (l8 == 0u) {
        const ulong C  = ulong(p.N_out);
        const float x0 = total;
        const float x3 = history[0ul * C + ulong(row)];
        const float x2 = history[1ul * C + ulong(row)];
        const float x1 = history[2ul * C + ulong(row)];
        const device float* w = conv_w + ulong(row) * 4ul;
        const float c_acc = x3 * w[0] + x2 * w[1] + x1 * w[2] + x0 * w[3];
        float val = (x0 + c_acc) * p.inv_sqrt_n;
        if (p.add_res != 0u) {
            val += res_in[row];
        }
        cur_out[row] = val;
        history[0ul * C + ulong(row)] = x2;
        history[1ul * C + ulong(row)] = x1;
        history[2ul * C + ulong(row)] = x0;
    }
}

// Fused static/dynamic BF16 short-conv + in-place 3-slot history update (`T == 1`, non-verify):
// Grid: ((C + 31) / 32, 1, 1), TG: (32, 1, 1)
kernel void ink_short_conv_bf16_fused_hist(
    const device bfloat*         cur     [[buffer(0)]],
    const device float*          weight  [[buffer(1)]],
    const device float*          dynamic [[buffer(2)]],
    device float*                history [[buffer(3)]],
    const device float*          res_in  [[buffer(4)]],
    device float*                out     [[buffer(5)]],
    constant InkShortConvParams& p       [[buffer(6)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.C) return;
    const ulong C  = ulong(p.C);
    const float x0 = float(cur[c]);
    const float x3 = history[0ul * C + ulong(c)];
    const float x2 = history[1ul * C + ulong(c)];
    const float x1 = history[2ul * C + ulong(c)];

    const device float* w = weight + ulong(c) * 4ul;
    float acc = x3 * w[0] + x2 * w[1] + x1 * w[2] + x0 * w[3];
    if (p.has_dynamic != 0u) {
        const uint h = c / p.head_dim;
        const device float* d = dynamic + ulong(h) * 4ul;
        acc = metal::fma(x0, d[0], acc);
        acc = metal::fma(x1, d[1], acc);
        acc = metal::fma(x2, d[2], acc);
        acc = metal::fma(x3, d[3], acc);
    }
    float val = (x0 + acc) * p.inv_sqrt_n;
    if (p.add_res != 0u) {
        val += res_in[c];
    }
    out[c] = val;
    history[0ul * C + ulong(c)] = x2;
    history[1ul * C + ulong(c)] = x1;
    history[2ul * C + ulong(c)] = x0;
}

// Fused `attn_res_mix` (`n_queries == 1`) + weighted `rms_norm` -> BF16 (F32 inputs):
// Keeps mixed vector in registers (`v[9]` for `H == 2304`), eliminating `sc.mixed` DRAM round-trip
// + 1 dispatch + 1 barrier on all non-looped FFN/SWA/output slots!
// Grid: (T, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_attn_res_mix_rms_norm_f32_to_bf16(
    const device float*    norm_blocks [[buffer(0)]],
    const device float*    cur         [[buffer(1)]],
    const device float*    query       [[buffer(2)]],
    const device float*    norm_w      [[buffer(3)]],
    device bfloat*         out_bf16    [[buffer(4)]],
    constant InkMixParams& p           [[buffer(5)]],
    uint t   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    if (t >= p.T) return;
    const uint  H            = p.H;
    const uint  n_blocks     = p.n_blocks;
    const uint  n_states     = n_blocks + 1u;
    const ulong block_stride = ulong(p.T) * ulong(H);
    const ulong tok_off      = ulong(t) * ulong(H);

    const device float* cur_r = cur + tok_off;
    device bfloat*      out_r = out_bf16 + tok_off;
    threadgroup float sg_tmp[8];
    threadgroup float probs[8];

    if (H == 2304u) {
        float cur_v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const float v = cur_r[tid + i * 256u];
            cur_v[i] = v;
            ss = metal::fma(v, v, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_tmp[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
            if (ln == 0u) sg_tmp[0] = metal::precise::rsqrt(tot / 2304.0f + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float cur_inv = sg_tmp[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) cur_v[i] *= cur_inv;

        for (uint k = 0u; k < n_states; ++k) {
            float dot = 0.0f;
            if (k < n_blocks) {
                const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                #pragma unroll
                for (uint i = 0u; i < 9u; ++i) {
                    const uint d = tid + i * 256u;
                    dot = metal::fma(bk[d], query[d], dot);
                }
            } else {
                #pragma unroll
                for (uint i = 0u; i < 9u; ++i) {
                    const uint d = tid + i * 256u;
                    dot = metal::fma(cur_v[i], query[d], dot);
                }
            }
            dot = metal::simd_sum(dot);
            if (ln == 0u) sg_tmp[sg] = dot;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
                if (ln == 0u) probs[k] = tot * p.inv_sqrt_h;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        if (tid == 0u) {
            float m = probs[0];
            for (uint k = 1u; k < n_states; ++k) m = metal::max(m, probs[k]);
            float sum_e = 0.0f;
            for (uint k = 0u; k < n_states; ++k) {
                const float e = metal::precise::exp(probs[k] - m);
                probs[k] = e;
                sum_e += e;
            }
            const float inv_s = 1.0f / sum_e;
            for (uint k = 0u; k < n_states; ++k) probs[k] *= inv_s;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float p_cur = probs[n_blocks];
        float ss_out = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            float acc = cur_v[i] * p_cur;
            for (uint k = 0u; k < n_blocks; ++k) {
                const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
                acc = metal::fma(bk[d], probs[k], acc);
            }
            cur_v[i] = acc;
            ss_out = metal::fma(acc, acc, ss_out);
        }
        ss_out = metal::simd_sum(ss_out);
        if (ln == 0u) sg_tmp[sg] = ss_out;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
            if (ln == 0u) sg_tmp[0] = metal::precise::rsqrt(tot / 2304.0f + 1e-6f);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float out_inv = sg_tmp[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            out_r[d] = bfloat(cur_v[i] * out_inv * norm_w[d]);
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float v = cur_r[d];
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_tmp[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
        if (ln == 0u) sg_tmp[0] = metal::precise::rsqrt(tot / float(H) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float cur_inv = sg_tmp[0];

    for (uint k = 0u; k < n_states; ++k) {
        float dot = 0.0f;
        if (k < n_blocks) {
            const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
            for (uint d = tid; d < H; d += 256u) dot = metal::fma(bk[d], query[d], dot);
        } else {
            for (uint d = tid; d < H; d += 256u) dot = metal::fma(cur_r[d] * cur_inv, query[d], dot);
        }
        dot = metal::simd_sum(dot);
        if (ln == 0u) sg_tmp[sg] = dot;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
            if (ln == 0u) probs[k] = tot * p.inv_sqrt_h;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float m = probs[0];
        for (uint k = 1u; k < n_states; ++k) m = metal::max(m, probs[k]);
        float sum_e = 0.0f;
        for (uint k = 0u; k < n_states; ++k) {
            const float e = metal::precise::exp(probs[k] - m);
            probs[k] = e;
            sum_e += e;
        }
        const float inv_s = 1.0f / sum_e;
        for (uint k = 0u; k < n_states; ++k) probs[k] *= inv_s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ss_out = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        float acc = (cur_r[d] * cur_inv) * probs[n_blocks];
        for (uint k = 0u; k < n_blocks; ++k) {
            const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
            acc = metal::fma(bk[d], probs[k], acc);
        }
        ss_out = metal::fma(acc, acc, ss_out);
    }
    ss_out = metal::simd_sum(ss_out);
    if (ln == 0u) sg_tmp[sg] = ss_out;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = metal::simd_sum((ln < 8u) ? sg_tmp[ln] : 0.0f);
        if (ln == 0u) sg_tmp[0] = metal::precise::rsqrt(tot / float(H) + 1e-6f);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float out_inv = sg_tmp[0];
    for (uint d = tid; d < H; d += 256u) {
        float acc = (cur_r[d] * cur_inv) * probs[n_blocks];
        for (uint k = 0u; k < n_blocks; ++k) {
            const device float* bk = norm_blocks + ulong(k) * block_stride + tok_off;
            acc = metal::fma(bk[d], probs[k], acc);
        }
        out_r[d] = bfloat(acc * out_inv * norm_w[d]);
    }
}

// =============================================================================
// 17. Wave 1C: GGUF DSpark Companion Drafter (`DeeStiz/quench` PR #246)
//     - 3-layer bidirectional block-diffusion (B=8, Q8_0) + DFlare 4-tap fusion
//       + rank-256 Markov RNN head with zero-copy Q8_0 `markov_w1`/`markov_w2`!
// =============================================================================

// Capture one target layer's `[T, H]` (F32 or BF16) hidden state into `taps[row, tap_idx, H]` BF16.
// Grid: ((H + 255) / 256, T, 1), TG: (256, 1, 1)
kernel void ink_ds_capture_tap(
    const device uchar*    src_raw [[buffer(0)]],
    device bfloat*         taps    [[buffer(1)]],
    constant InkDsTapParams& p     [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d   = gid.x;
    const uint row = gid.y;
    if (d >= p.H || row >= p.T) return;
    const ulong dst_off = (ulong(row) * ulong(p.num_taps) + ulong(p.tap_idx)) * ulong(p.H) + ulong(d);
    if (p.src_bf16 != 0u) {
        const device bfloat* src = reinterpret_cast<const device bfloat*>(src_raw);
        taps[dst_off] = src[ulong(row) * ulong(p.H) + ulong(d)];
    } else {
        const device float* src = reinterpret_cast<const device float*>(src_raw);
        taps[dst_off] = bfloat(src[ulong(row) * ulong(p.H) + ulong(d)]);
    }
}

// Copy row `p.row_idx` of `taps` `[4, H]` -> `last_taps` `[4, H]`.
// Grid: ((4 * H + 255) / 256, 1, 1), TG: (256, 1, 1)
kernel void ink_ds_copy_last_taps(
    const device bfloat*     taps      [[buffer(0)]],
    device bfloat*           last_taps [[buffer(1)]],
    constant InkDsTapParams& p         [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint total = p.num_taps * p.H;
    if (gid >= total) return;
    last_taps[gid] = taps[ulong(p.row_idx) * ulong(total) + ulong(gid)];
}

// DFlare weighted fusion of 4 target taps + RMSNorm (F32 norm_w) -> BF16.
// Grid: (1, rows, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_ds_dflare_mix_norm(
    const device bfloat*     taps   [[buffer(0)]],
    const device float*      norm_w [[buffer(1)]],
    device bfloat*           out    [[buffer(2)]],
    constant InkDsMixParams& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  ln   [[thread_index_in_simdgroup]])
{
    const uint row = tgid.y;
    if (row >= p.rows) return;
    const uint  H    = p.H;
    const ulong base = ulong(p.row_off + row) * 4ul * ulong(H);
    const device bfloat* t0 = taps + base + 0ul * ulong(H);
    const device bfloat* t1 = taps + base + 1ul * ulong(H);
    const device bfloat* t2 = taps + base + 2ul * ulong(H);
    const device bfloat* t3 = taps + base + 3ul * ulong(H);
    device bfloat*       orow = out + ulong(row) * ulong(H);

    threadgroup float sg_sum[8];
    if (H == 2304u) {
        float v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            float val = float(t0[d]) * p.a0;
            val = metal::fma(float(t1[d]), p.a1, val);
            val = metal::fma(float(t2[d]), p.a2, val);
            val = metal::fma(float(t3[d]), p.a3, val);
            v[i] = val;
            ss = metal::fma(val, val, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_sum[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
            if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(tot / 2304.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sum[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            orow[d] = bfloat(v[i] * inv * norm_w[d]);
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        float val = float(t0[d]) * p.a0;
        val = metal::fma(float(t1[d]), p.a1, val);
        val = metal::fma(float(t2[d]), p.a2, val);
        val = metal::fma(float(t3[d]), p.a3, val);
        ss = metal::fma(val, val, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
        if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    for (uint d = tid; d < H; d += 256u) {
        float val = float(t0[d]) * p.a0;
        val = metal::fma(float(t1[d]), p.a1, val);
        val = metal::fma(float(t2[d]), p.a2, val);
        val = metal::fma(float(t3[d]), p.a3, val);
        orow[d] = bfloat(val * inv * norm_w[d]);
    }
}

// Assemble `[B, H]` draft block input: row 0 = anchor_emb, rows `1..B-1` = `mask_embd[row - 1]`.
// Grid: ((H + 255) / 256, B, 1), TG: (256, 1, 1)
kernel void ink_ds_build_block_input(
    const device bfloat*       anchor_emb [[buffer(0)]],
    const device bfloat*       mask_embd  [[buffer(1)]],
    device bfloat*             out        [[buffer(2)]],
    constant InkDsBlockParams& p          [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint d   = gid.x;
    const uint row = gid.y;
    if (d >= p.H || row >= p.B) return;
    const device bfloat* src = (row == 0u) ? anchor_emb : (mask_embd + ulong(row - 1u) * ulong(p.H));
    out[ulong(row) * ulong(p.H) + ulong(d)] = src[d];
}

// Fused residual add + RMSNorm (normalizing UNROUNDED FP32 sum, matching `DraftLayer.__call__`).
// Grid: (1, B, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_ds_add_rmsnorm(
    const device bfloat*       x       [[buffer(0)]],
    const device bfloat*       res_in  [[buffer(1)]],
    const device float*        w       [[buffer(2)]],
    device bfloat*             y       [[buffer(3)]],
    device bfloat*             res_out [[buffer(4)]],
    constant InkDsBlockParams& p       [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  ln   [[thread_index_in_simdgroup]])
{
    const uint row = tgid.y;
    if (row >= p.B) return;
    const uint H = p.H;
    const device bfloat* xr  = x       + ulong(row) * ulong(H);
    const device bfloat* rr  = res_in  + ulong(row) * ulong(H);
    device bfloat*       yr  = y       + ulong(row) * ulong(H);
    device bfloat*       ror = res_out + ulong(row) * ulong(H);

    threadgroup float sg_sum[8];
    if (H == 2304u) {
        float v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            const float s = (p.has_res != 0u) ? (float(xr[d]) + float(rr[d])) : float(xr[d]);
            ror[d] = bfloat(s);
            v[i] = s;
            ss = metal::fma(s, s, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_sum[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
            if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(tot / 2304.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sum[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            yr[d] = bfloat(v[i] * inv * w[d]);
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float s = (p.has_res != 0u) ? (float(xr[d]) + float(rr[d])) : float(xr[d]);
        ror[d] = bfloat(s);
        ss = metal::fma(s, s, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
        if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    for (uint d = tid; d < H; d += 256u) {
        const float s = (p.has_res != 0u) ? (float(xr[d]) + float(rr[d])) : float(xr[d]);
        yr[d] = bfloat(s * inv * w[d]);
    }
}

// Final residual add + RMSNorm on prediction rows `1..=count` -> `pred_x[0..count-1]`.
// Grid: (1, count, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_ds_final_norm_pred(
    const device bfloat*       x      [[buffer(0)]],
    const device bfloat*       res_in [[buffer(1)]],
    const device float*        w      [[buffer(2)]],
    device bfloat*             y      [[buffer(3)]],
    constant InkDsBlockParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  ln   [[thread_index_in_simdgroup]])
{
    const uint out_row = tgid.y;
    if (out_row >= p.B) return;
    const uint src_row = out_row + 1u;
    const uint H = p.H;
    const device bfloat* xr = x      + ulong(src_row) * ulong(H);
    const device bfloat* rr = res_in + ulong(src_row) * ulong(H);
    device bfloat*       yr = y      + ulong(out_row) * ulong(H);

    threadgroup float sg_sum[8];
    if (H == 2304u) {
        float v[9];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            const float s = float(xr[d]) + float(rr[d]);
            v[i] = s;
            ss = metal::fma(s, s, ss);
        }
        ss = metal::simd_sum(ss);
        if (ln == 0u) sg_sum[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float tot = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
            if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(tot / 2304.0f + p.eps);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sum[0];
        #pragma unroll
        for (uint i = 0u; i < 9u; ++i) {
            const uint d = tid + i * 256u;
            yr[d] = bfloat(v[i] * inv * w[d]);
        }
        return;
    }

    float ss = 0.0f;
    for (uint d = tid; d < H; d += 256u) {
        const float s = float(xr[d]) + float(rr[d]);
        ss = metal::fma(s, s, ss);
    }
    ss = metal::simd_sum(ss);
    if (ln == 0u) sg_sum[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float tot = metal::simd_sum((ln < 8u) ? sg_sum[ln] : 0.0f);
        if (ln == 0u) sg_sum[0] = metal::precise::rsqrt(tot / float(H) + p.eps);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];
    for (uint d = tid; d < H; d += 256u) {
        const float s = float(xr[d]) + float(rr[d]);
        yr[d] = bfloat(s * inv * w[d]);
    }
}

// Elementwise SwiGLU: `out[i] = bfloat(silu(gate[i]) * up[i])`.
kernel void ink_ds_swiglu_bf16(
    const device bfloat* gate [[buffer(0)]],
    const device bfloat* up   [[buffer(1)]],
    device bfloat*       out  [[buffer(2)]],
    constant uint&       n    [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= n) return;
    const float g = float(gate[gid]);
    const float u = float(up[gid]);
    out[gid] = bfloat((g * ink_sigmoid_f32(g)) * u);
}

// Context K (RMSNorm + NeoX split-half RoPE) & V append into BF16 KV cache `[cap, n_kv, 128]`.
// Grid: (n_kv, rows, 1), TG: (32, 1, 1)
kernel void ink_ds_k_norm_rope_append_bf16(
    const device bfloat*      k_in    [[buffer(0)]],
    const device bfloat*      v_in    [[buffer(1)]],
    const device float*       kn_w    [[buffer(2)]],
    device bfloat*            k_cache [[buffer(3)]],
    device bfloat*            v_cache [[buffer(4)]],
    constant InkDsRopeParams& p       [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint kv  = tgid.x;
    const uint row = tgid.y;
    if (kv >= p.n_kv || row >= p.rows) return;
    const uint pos_u = p.start_pos + row;
    const uint slot  = (p.is_ring != 0u) ? (pos_u % p.cap) : pos_u;
    if (p.is_ring == 0u && slot >= p.cap) return;

    const ulong src_off = (ulong(row) * ulong(p.n_kv) + ulong(kv)) * 128ul;
    const ulong dst_off = (ulong(slot) * ulong(p.n_kv) + ulong(kv)) * 128ul;
    const device bfloat* ks = k_in + src_off;
    const device bfloat* vs = v_in + src_off;
    device bfloat*       kd = k_cache + dst_off;
    device bfloat*       vd = v_cache + dst_off;

    const uint d0 = lane;
    const uint d1 = lane + 32u;
    float x0 = float(ks[d0]), y0 = float(ks[d0 + 64u]);
    float x1 = float(ks[d1]), y1 = float(ks[d1 + 64u]);
    const float sq = metal::fma(x0, x0, metal::fma(y0, y0, metal::fma(x1, x1, y1 * y1)));
    const float inv = metal::precise::rsqrt(metal::simd_sum(sq) * (1.0f / 128.0f) + p.eps);

    x0 = float(bfloat(x0 * inv * kn_w[d0]));
    y0 = float(bfloat(y0 * inv * kn_w[d0 + 64u]));
    x1 = float(bfloat(x1 * inv * kn_w[d1]));
    y1 = float(bfloat(y1 * inv * kn_w[d1 + 64u]));

    const float pos = float(pos_u);
    const float a0  = pos / metal::precise::pow(p.theta, float(d0) * (1.0f / 64.0f));
    const float c0  = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
    const float a1  = pos / metal::precise::pow(p.theta, float(d1) * (1.0f / 64.0f));
    const float c1  = metal::precise::cos(a1), s1 = metal::precise::sin(a1);

    kd[d0]       = bfloat(metal::fma(x0, c0, -y0 * s0));
    kd[d0 + 64u] = bfloat(metal::fma(y0, c0,  x0 * s0));
    kd[d1]       = bfloat(metal::fma(x1, c1, -y1 * s1));
    kd[d1 + 64u] = bfloat(metal::fma(y1, c1,  x1 * s1));

    vd[d0]       = vs[d0];
    vd[d0 + 64u] = vs[d0 + 64u];
    vd[d1]       = vs[d1];
    vd[d1 + 64u] = vs[d1 + 64u];
}

// Block Q/K RMSNorm + NeoX split-half RoPE at `start_pos + row`.
// Grid: (n_heads + n_kv, B, 1), TG: (32, 1, 1)
kernel void ink_ds_qk_norm_rope_bf16(
    const device bfloat*      q_in  [[buffer(0)]],
    const device bfloat*      k_in  [[buffer(1)]],
    const device float*       qn_w  [[buffer(2)]],
    const device float*       kn_w  [[buffer(3)]],
    device bfloat*            q_out [[buffer(4)]],
    device bfloat*            k_out [[buffer(5)]],
    constant InkDsRopeParams& p     [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint head = tgid.x;
    const uint row  = tgid.y;
    if (row >= p.rows || head >= (p.n_heads + p.n_kv)) return;

    const bool  is_k   = (head >= p.n_heads);
    const uint  h      = is_k ? (head - p.n_heads) : head;
    const uint  stride = is_k ? p.n_kv : p.n_heads;
    const ulong off    = (ulong(row) * ulong(stride) + ulong(h)) * 128ul;
    const device bfloat* src = (is_k ? k_in : q_in) + off;
    const device float*  w   = is_k ? kn_w : qn_w;
    device bfloat*       dst = (is_k ? k_out : q_out) + off;

    const uint d0 = lane;
    const uint d1 = lane + 32u;
    float x0 = float(src[d0]), y0 = float(src[d0 + 64u]);
    float x1 = float(src[d1]), y1 = float(src[d1 + 64u]);
    const float sq = metal::fma(x0, x0, metal::fma(y0, y0, metal::fma(x1, x1, y1 * y1)));
    const float inv = metal::precise::rsqrt(metal::simd_sum(sq) * (1.0f / 128.0f) + p.eps);

    x0 = float(bfloat(x0 * inv * w[d0]));
    y0 = float(bfloat(y0 * inv * w[d0 + 64u]));
    x1 = float(bfloat(x1 * inv * w[d1]));
    y1 = float(bfloat(y1 * inv * w[d1 + 64u]));

    const float pos = float(p.start_pos + row);
    const float a0  = pos / metal::precise::pow(p.theta, float(d0) * (1.0f / 64.0f));
    const float c0  = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
    const float a1  = pos / metal::precise::pow(p.theta, float(d1) * (1.0f / 64.0f));
    const float c1  = metal::precise::cos(a1), s1 = metal::precise::sin(a1);

    dst[d0]       = bfloat(metal::fma(x0, c0, -y0 * s0));
    dst[d0 + 64u] = bfloat(metal::fma(y0, c0,  x0 * s0));
    dst[d1]       = bfloat(metal::fma(x1, c1, -y1 * s1));
    dst[d1 + 64u] = bfloat(metal::fma(y1, c1,  x1 * s1));
}

// Bidirectional GQA attention over context BF16 KV `[ctx_start..prefix_len)` + block BF16 KV `[0..B)`.
// Single-pass (`eff_ctx <= 256`): Grid: (n_head_kv, B, 1), TG: (32, n_head / n_head_kv, 1)
kernel void ink_ds_bidir_attn_single(
    const device bfloat*      q_bf16   [[buffer(0)]],
    const device bfloat*      k_cache  [[buffer(1)]],
    const device bfloat*      v_cache  [[buffer(2)]],
    const device bfloat*      k_blk    [[buffer(3)]],
    const device bfloat*      v_blk    [[buffer(4)]],
    device bfloat*            out_bf16 [[buffer(5)]],
    constant InkDsAttnParams& p        [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    const uint gqa_ratio = p.n_head / p.n_head_kv;
    const uint kv_h      = tgid.x;
    const uint b_row     = tgid.y;
    const uint h         = kv_h * gqa_ratio + ltid.y;
    const uint lane      = ltid.x;
    if (h >= p.n_head || b_row >= p.B) return;

    const ulong q_off = (ulong(b_row) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(lane) * 4ul;
    const float4 q4   = ink_ld_bf4(q_bf16 + q_off);

    const uint ctx_start = (p.is_ring != 0u && p.prefix_len > p.window) ? (p.prefix_len - p.window) : 0u;
    const uint kv_stride = p.n_head_kv * 128u;
    const ulong kv_h_off = ulong(kv_h) * 128ul + ulong(lane) * 4ul;

    float  m   = -1e30f;
    float  l   = 0.0f;
    float4 acc = float4(0.0f);

    // 1. Context KV positions [ctx_start .. prefix_len)
    for (uint pos_k = ctx_start; pos_k < p.prefix_len; ++pos_k) {
        const uint slot = (p.is_ring != 0u) ? (pos_k % p.cap) : pos_k;
        const ulong off = ulong(slot) * ulong(kv_stride) + kv_h_off;
        const float4 k4 = ink_ld_bf4(k_cache + off);
        const float4 v4 = ink_ld_bf4(v_cache + off);
        const float score = metal::simd_sum(metal::dot(q4, k4)) * p.scale;
        if (l == 0.0f) {
            m = score; acc = v4; l = 1.0f;
        } else if (score > m) {
            const float a = metal::precise::exp(m - score);
            acc = acc * a + v4;
            l   = l * a + 1.0f;
            m   = score;
        } else {
            const float b = metal::precise::exp(score - m);
            acc = metal::fma(v4, b, acc);
            l  += b;
        }
    }

    // 2. Bidirectional block KV rows [0 .. B)
    for (uint bk = 0u; bk < p.B; ++bk) {
        const ulong off = ulong(bk) * ulong(kv_stride) + kv_h_off;
        const float4 k4 = ink_ld_bf4(k_blk + off);
        const float4 v4 = ink_ld_bf4(v_blk + off);
        const float score = metal::simd_sum(metal::dot(q4, k4)) * p.scale;
        if (l == 0.0f) {
            m = score; acc = v4; l = 1.0f;
        } else if (score > m) {
            const float a = metal::precise::exp(m - score);
            acc = acc * a + v4;
            l   = l * a + 1.0f;
            m   = score;
        } else {
            const float b = metal::precise::exp(score - m);
            acc = metal::fma(v4, b, acc);
            l  += b;
        }
    }

    const float4 res = (l > 0.0f) ? (acc / l) : float4(0.0f);
    device bfloat* dst = out_bf16 + q_off;
    dst[0] = bfloat(res.x);
    dst[1] = bfloat(res.y);
    dst[2] = bfloat(res.z);
    dst[3] = bfloat(res.w);
}

// Split-K bidirectional GQA attention (`eff_ctx > 256`):
// Grid: (n_head_kv, n_splits, B), TG: (32, gqa_ratio, 1)
kernel void ink_ds_bidir_attn_splitk_part(
    const device bfloat*      q_bf16  [[buffer(0)]],
    const device bfloat*      k_cache [[buffer(1)]],
    const device bfloat*      v_cache [[buffer(2)]],
    const device bfloat*      k_blk   [[buffer(3)]],
    const device bfloat*      v_blk   [[buffer(4)]],
    device float*             part_o  [[buffer(5)]],
    device float2*            part_ml [[buffer(6)]],
    constant InkDsAttnParams& p       [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ltid [[thread_position_in_threadgroup]])
{
    const uint gqa_ratio = p.n_head / p.n_head_kv;
    const uint kv_h      = tgid.x;
    const uint sp        = tgid.y;
    const uint b_row     = tgid.z;
    const uint h         = kv_h * gqa_ratio + ltid.y;
    const uint lane      = ltid.x;
    if (h >= p.n_head || sp >= p.n_splits || b_row >= p.B) return;

    const ulong q_off = (ulong(b_row) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(lane) * 4ul;
    const float4 q4   = ink_ld_bf4(q_bf16 + q_off);

    const uint ctx_start = (p.is_ring != 0u && p.prefix_len > p.window) ? (p.prefix_len - p.window) : 0u;
    const uint total_ctx = p.prefix_len - ctx_start;
    const uint chunk     = (total_ctx + p.n_splits - 1u) / p.n_splits;
    const uint s_begin   = ctx_start + sp * chunk;
    const uint s_end     = metal::min(p.prefix_len, s_begin + chunk);

    const uint kv_stride = p.n_head_kv * 128u;
    const ulong kv_h_off = ulong(kv_h) * 128ul + ulong(lane) * 4ul;

    float  m   = -1e30f;
    float  l   = 0.0f;
    float4 acc = float4(0.0f);

    for (uint pos_k = s_begin; pos_k < s_end; ++pos_k) {
        const uint slot = (p.is_ring != 0u) ? (pos_k % p.cap) : pos_k;
        const ulong off = ulong(slot) * ulong(kv_stride) + kv_h_off;
        const float4 k4 = ink_ld_bf4(k_cache + off);
        const float4 v4 = ink_ld_bf4(v_cache + off);
        const float score = metal::simd_sum(metal::dot(q4, k4)) * p.scale;
        if (l == 0.0f) {
            m = score; acc = v4; l = 1.0f;
        } else if (score > m) {
            const float a = metal::precise::exp(m - score);
            acc = acc * a + v4;
            l   = l * a + 1.0f;
            m   = score;
        } else {
            const float b = metal::precise::exp(score - m);
            acc = metal::fma(v4, b, acc);
            l  += b;
        }
    }

    // Split 0 also attends to the B bidirectional block KV tokens.
    if (sp == 0u) {
        for (uint bk = 0u; bk < p.B; ++bk) {
            const ulong off = ulong(bk) * ulong(kv_stride) + kv_h_off;
            const float4 k4 = ink_ld_bf4(k_blk + off);
            const float4 v4 = ink_ld_bf4(v_blk + off);
            const float score = metal::simd_sum(metal::dot(q4, k4)) * p.scale;
            if (l == 0.0f) {
                m = score; acc = v4; l = 1.0f;
            } else if (score > m) {
                const float a = metal::precise::exp(m - score);
                acc = acc * a + v4;
                l   = l * a + 1.0f;
                m   = score;
            } else {
                const float b = metal::precise::exp(score - m);
                acc = metal::fma(v4, b, acc);
                l  += b;
            }
        }
    }

    const ulong ml_idx = (ulong(b_row) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
    *(reinterpret_cast<device float4*>(part_o + ml_idx * 128ul + ulong(lane) * 4ul)) = acc;
    if (lane == 0u) {
        part_ml[ml_idx] = float2(m, l);
    }
}

// Split-K reduction for DSpark bidirectional attention (no sigmoid gate).
// Grid: (n_head, B, 1), TG: (32, 1, 1)
kernel void ink_ds_bidir_attn_splitk_reduce(
    const device float*       part_o   [[buffer(0)]],
    const device float2*      part_ml  [[buffer(1)]],
    device bfloat*            out_bf16 [[buffer(2)]],
    constant InkDsAttnParams& p        [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h     = tgid.x;
    const uint b_row = tgid.y;
    if (h >= p.n_head || b_row >= p.B) return;

    const ulong base_ml = (ulong(b_row) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits);
    float m_max = -1e30f;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const float2 ml = part_ml[base_ml + ulong(sp)];
        if (ml.y > 0.0f) m_max = metal::max(m_max, ml.x);
    }

    float  l_tot = 0.0f;
    float4 o_tot = float4(0.0f);
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const float2 ml = part_ml[base_ml + ulong(sp)];
        if (ml.y > 0.0f) {
            const float w = metal::precise::exp(ml.x - m_max);
            const float4 po = *(reinterpret_cast<const device float4*>(
                part_o + (base_ml + ulong(sp)) * 128ul + ulong(lane) * 4ul));
            o_tot += po * w;
            l_tot += ml.y * w;
        }
    }

    const float4 res = (l_tot > 0.0f) ? (o_tot / l_tot) : float4(0.0f);
    const ulong q_off = (ulong(b_row) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(lane) * 4ul;
    device bfloat* dst = out_bf16 + q_off;
    dst[0] = bfloat(res.x);
    dst[1] = bfloat(res.y);
    dst[2] = bfloat(res.z);
    dst[3] = bfloat(res.w);
}

// Helper: dot one Q8_0 block (34 B = half scale + 32 int8) with 32 BF16 activations.
static inline float ink_ds_dot_q8_0_bf16(const device uchar* blk, const device bfloat* xb) {
    const float d = float(ink_ld_half(blk));
    const device char* qs = reinterpret_cast<const device char*>(blk + 2u);
    float s = 0.0f;
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        const uint o = g * 4u;
        const float4 qv = float4(float(qs[o]), float(qs[o + 1u]), float(qs[o + 2u]), float(qs[o + 3u]));
        s += metal::dot(qv, ink_ld_bf4(xb + o));
    }
    return s * d;
}

// Helper: dot two Q8_0 blocks (34 B each, e.g. joint_proj cols [R..2R] vs markov_w1[prev_tok]).
static inline float ink_ds_dot_q8_0_q8_0(const device uchar* blk_w, const device uchar* blk_e) {
    const float dw = float(ink_ld_half(blk_w));
    const float de = float(ink_ld_half(blk_e));
    const device char* qw = reinterpret_cast<const device char*>(blk_w + 2u);
    const device char* qe = reinterpret_cast<const device char*>(blk_e + 2u);
    int s = 0;
    #pragma unroll
    for (uint i = 0u; i < 32u; ++i) {
        s += int(qw[i]) * int(qe[i]);
    }
    return float(s) * (dw * de);
}

// Precompute static Markov RNN context for all `count` (1..7) draft slots (Q8_0 `joint_proj.weight`):
//   ctx[i, c] = bias[c] + dot(pred_x[i], W[c, 2*R .. 2*R+H]) + dot(f_rnn, W[c, 2*R+H .. 2*R+2*H])
// Grid: ((3 * rank + 3) / 4, 1, 1), TG: (128, 1, 1)
kernel void ink_ds_markov_context_q8_0(
    const device bfloat*          pred_x  [[buffer(0)]],
    const device bfloat*          f_rnn   [[buffer(1)]],
    const device uchar*           rnn_w   [[buffer(2)]],
    const device float*           rnn_b   [[buffer(3)]],
    device float*                 ctx_out [[buffer(4)]],
    constant InkDsMarkovCtxParams& p      [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n_out = 3u * p.rank;
    const uint c     = tgid * 4u + sg;
    if (c >= n_out) return;

    const uint n_blks_r   = p.rank >> 5u;         // 8 for R=256
    const uint n_blks_h   = p.H >> 5u;            // 72 for H=2304
    const uint n_blks_row = 2u * n_blks_r + 2u * n_blks_h; // 160 for 5120
    const device uchar* row_w = rnn_w + ulong(c) * ulong(n_blks_row) * 34ul;
    const device uchar* wx    = row_w + ulong(2u * n_blks_r) * 34ul;
    const device uchar* wf    = wx    + ulong(n_blks_h) * 34ul;

    float f_dot = 0.0f;
    float x_dot[7] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};

    for (uint b = lane; b < n_blks_h; b += 32u) {
        const uint k_off = b * 32u;
        f_dot += ink_ds_dot_q8_0_bf16(wf + b * 34u, f_rnn + k_off);
        const device uchar* wxb = wx + b * 34u;
        for (uint i = 0u; i < p.count; ++i) {
            x_dot[i] += ink_ds_dot_q8_0_bf16(wxb, pred_x + ulong(i) * ulong(p.H) + k_off);
        }
    }
    const float base = metal::simd_sum(f_dot) + rnn_b[c];
    for (uint i = 0u; i < p.count; ++i) {
        const float tot = metal::simd_sum(x_dot[i]) + base;
        if (lane == 0u) {
            ctx_out[ulong(i) * ulong(n_out) + ulong(c)] = tot;
        }
    }
}

// Single recurrent Markov RNN step (`step = 0..count-1`), reading Q8_0 `markov_w1` & `joint_proj.weight`:
// Grid: ((rank + 3) / 4, 1, 1), TG: (128, 1, 1)
kernel void ink_ds_markov_rnn_step_q8_0(
    const device uint*             draft_ids  [[buffer(0)]],
    const device uchar*            markov_w1  [[buffer(1)]],
    const device uchar*            rnn_w      [[buffer(2)]],
    const device float*            ctx        [[buffer(3)]],
    const device bfloat*           state_in   [[buffer(4)]],
    device bfloat*                 state_out  [[buffer(5)]],
    device bfloat*                 latent_out [[buffer(6)]],
    constant InkDsMarkovStepParams& p         [[buffer(7)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint c = tgid * 4u + sg;
    if (c >= p.rank) return;

    const uint prev_tok = draft_ids[p.step];
    const uint n_blks_r = p.rank >> 5u; // 8 for R=256
    const ulong row_b   = ulong(p.n_blks_row) * 34ul;
    const device uchar* emb_q8 = markov_w1 + ulong(prev_tok) * ulong(n_blks_r) * 34ul;
    const device uchar* wg = rnn_w + ulong(c) * row_b;
    const device uchar* wc = rnn_w + ulong(c + p.rank) * row_b;
    const device uchar* wo = rnn_w + ulong(c + 2u * p.rank) * row_b;

    float dg = 0.0f, dc = 0.0f, do_ = 0.0f;
    if (lane < n_blks_r) {
        const uint b = lane;
        const device uchar* eb = emb_q8 + b * 34u;
        const uint emb_off = (n_blks_r + b) * 34u;
        if (p.step != 0u) {
            const device bfloat* sb = state_in + b * 32u;
            dg  += ink_ds_dot_q8_0_bf16(wg + b * 34u, sb);
            dc  += ink_ds_dot_q8_0_bf16(wc + b * 34u, sb);
            do_ += ink_ds_dot_q8_0_bf16(wo + b * 34u, sb);
        }
        dg  += ink_ds_dot_q8_0_q8_0(wg + emb_off, eb);
        dc  += ink_ds_dot_q8_0_q8_0(wc + emb_off, eb);
        do_ += ink_ds_dot_q8_0_q8_0(wo + emb_off, eb);
    }
    dg  = metal::simd_sum(dg);
    dc  = metal::simd_sum(dc);
    do_ = metal::simd_sum(do_);

    if (lane == 0u) {
        const ulong cbase = ulong(p.step) * ulong(3u * p.rank);
        const float rg = float(bfloat(dg  + ctx[cbase + ulong(c)]));
        const float rc = float(bfloat(dc  + ctx[cbase + ulong(c + p.rank)]));
        const float ro = float(bfloat(do_ + ctx[cbase + ulong(c + 2u * p.rank)]));
        const float gate = float(bfloat(ink_sigmoid_f32(rg)));
        const float cand = float(bfloat(ink_tanh_f32(rc)));
        const float prev_s = (p.step != 0u) ? float(state_in[c]) : 0.0f;
        state_out[c]  = bfloat(gate * prev_s + (1.0f - gate) * cand);
        latent_out[c] = bfloat(ink_tanh_f32(ro));
    }
}

// Fused greedy Markov vocab projection + softcap + argmax + online logsumexp:
// Zero-copy Q8_0 `markov_w2` (8 blocks x 34 B = 272 B/row -> 8 lanes/row = 1 Q8_0 block/lane!).
// Grid: (256, 1, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_ds_markov_vocab_greedy_p1_q8_0(
    const device float*             base_logits [[buffer(0)]],
    const device uchar*             markov_w2   [[buffer(1)]],
    const device float*             w2_bias     [[buffer(2)]],
    const device bfloat*            latent      [[buffer(3)]],
    device float4*                  partials    [[buffer(4)]],
    constant InkDsMarkovVocabParams& p          [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float l_sh[256];
    l_sh[tid]        = float(latent[tid]);
    l_sh[tid + 128u] = float(latent[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qtr    = lane >> 3u;  // 0..3
    const uint qlane  = lane & 7u;   // 0..7 (1 Q8_0 block of 32 weights per lane!)
    const uint worker = sg * 4u + qtr; // 0..15
    const device float* base_row = base_logits + ulong(p.step) * ulong(p.V);

    const float4 l0 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u +  0u));
    const float4 l1 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u +  4u));
    const float4 l2 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u +  8u));
    const float4 l3 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u + 12u));
    const float4 l4 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u + 16u));
    const float4 l5 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u + 20u));
    const float4 l6 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u + 24u));
    const float4 l7 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u + 28u));

    float best_v  = -1e30f;
    uint  best_id = 0xFFFFFFFFu;
    float lse_m   = -1e30f;
    float lse_l   = 0.0f;

    const uint stride_v = 256u * 16u;
    for (uint v = tgid * 16u + worker; v < p.V; v += stride_v) {
        const device uchar* blk = markov_w2 + ulong(v) * 272ul + ulong(qlane) * 34ul;
        const float sc = float(ink_ld_half(blk));
        const device char* qs = reinterpret_cast<const device char*>(blk + 2u);

        float d = 0.0f;
        d += metal::dot(float4(float(qs[ 0]), float(qs[ 1]), float(qs[ 2]), float(qs[ 3])), l0);
        d += metal::dot(float4(float(qs[ 4]), float(qs[ 5]), float(qs[ 6]), float(qs[ 7])), l1);
        d += metal::dot(float4(float(qs[ 8]), float(qs[ 9]), float(qs[10]), float(qs[11])), l2);
        d += metal::dot(float4(float(qs[12]), float(qs[13]), float(qs[14]), float(qs[15])), l3);
        d += metal::dot(float4(float(qs[16]), float(qs[17]), float(qs[18]), float(qs[19])), l4);
        d += metal::dot(float4(float(qs[20]), float(qs[21]), float(qs[22]), float(qs[23])), l5);
        d += metal::dot(float4(float(qs[24]), float(qs[25]), float(qs[26]), float(qs[27])), l6);
        d += metal::dot(float4(float(qs[28]), float(qs[29]), float(qs[30]), float(qs[31])), l7);
        const float dot = ink_sw8_sum(d * sc);

        if (qlane == 0u) {
            const float bias_v = float(bfloat(w2_bias[v] + dot));
            float logit = base_row[v] + bias_v;
            logit = ink_apply_softcap(logit, p.softcap);
            if (logit > best_v || (logit == best_v && v < best_id)) {
                best_v  = logit;
                best_id = v;
            }
            const float nm = metal::max(lse_m, logit);
            lse_l = (lse_l > 0.0f ? lse_l * metal::fast::exp(lse_m - nm) : 0.0f)
                  + metal::fast::exp(logit - nm);
            lse_m = nm;
        }
    }

    threadgroup float tg_v[16];
    threadgroup float tg_m[16];
    threadgroup float tg_l[16];
    threadgroup uint  tg_id[16];
    if (qlane == 0u) {
        tg_v[worker]  = best_v;
        tg_id[worker] = best_id;
        tg_m[worker]  = lse_m;
        tg_l[worker]  = lse_l;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = -1e30f, gm = -1e30f, gl = 0.0f;
        uint bid = 0xFFFFFFFFu;
        for (uint w = 0u; w < 16u; ++w) {
            if (tg_id[w] != 0xFFFFFFFFu) {
                if (tg_v[w] > bv || (tg_v[w] == bv && tg_id[w] < bid)) {
                    bv  = tg_v[w];
                    bid = tg_id[w];
                }
                gm = metal::max(gm, tg_m[w]);
            }
        }
        for (uint w = 0u; w < 16u; ++w) {
            if (tg_l[w] > 0.0f) {
                gl += tg_l[w] * metal::fast::exp(tg_m[w] - gm);
            }
        }
        partials[tgid] = float4(bv, as_type<float>(bid), gm, gl);
    }
}

// Pass 2 reduction of 256 greedy partials -> writes `draft_ids[step + 1]` and `slot_conf[step]`.
// Grid: (1, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_ds_markov_vocab_greedy_p2(
    const device float4*            partials  [[buffer(0)]],
    device uint*                    draft_ids [[buffer(1)]],
    device float*                   slot_conf [[buffer(2)]],
    constant InkDsMarkovVocabParams& p        [[buffer(3)]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]],
    uint ln  [[thread_index_in_simdgroup]])
{
    const float4 pt = partials[tid];
    const float  v  = pt.x;
    const uint   id = as_type<uint>(pt.y);
    const float  m  = pt.z;
    const float  l  = pt.w;

    const float sg_bv  = metal::simd_max(v);
    const uint  sg_bid = metal::simd_min((v == sg_bv) ? id : 0xFFFFFFFFu);
    const float sg_gm  = metal::simd_max(m);
    const float sg_gl  = metal::simd_sum((l > 0.0f) ? (l * metal::fast::exp(m - sg_gm)) : 0.0f);

    threadgroup float sm_v[8], sm_m[8], sm_l[8];
    threadgroup uint  sm_id[8];
    if (ln == 0u) {
        sm_v[sg]  = sg_bv;
        sm_id[sg] = sg_bid;
        sm_m[sg]  = sg_gm;
        sm_l[sg]  = sg_gl;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bv = -1e30f, gm = -1e30f, gl = 0.0f;
        uint bid = 0u;
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_id[s] != 0xFFFFFFFFu) {
                if (sm_v[s] > bv || (sm_v[s] == bv && sm_id[s] < bid)) {
                    bv  = sm_v[s];
                    bid = sm_id[s];
                }
                gm = metal::max(gm, sm_m[s]);
            }
        }
        for (uint s = 0u; s < 8u; ++s) {
            if (sm_l[s] > 0.0f) {
                gl += sm_l[s] * metal::fast::exp(sm_m[s] - gm);
            }
        }
        draft_ids[p.step + 1u] = (bid < p.V) ? bid : 0u;
        slot_conf[p.step]      = (gl > 0.0f) ? metal::clamp(metal::fast::exp(bv - gm) / gl, 0.0f, 1.0f) : 0.0f;
    }
}

// Sampling mode: materialize softcapped FP32 Markov draft logits[V] (Q8_0 `markov_w2`).
// Grid: ((V + 15) / 16, 1, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_ds_markov_vocab_logits_q8_0(
    const device float*             base_logits [[buffer(0)]],
    const device uchar*             markov_w2   [[buffer(1)]],
    const device float*             w2_bias     [[buffer(2)]],
    const device bfloat*            latent      [[buffer(3)]],
    device float*                   logits_out  [[buffer(4)]],
    constant InkDsMarkovVocabParams& p          [[buffer(5)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float l_sh[256];
    l_sh[tid]        = float(latent[tid]);
    l_sh[tid + 128u] = float(latent[tid + 128u]);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint qtr   = lane >> 3u;
    const uint qlane = lane & 7u;
    const uint v     = tgid * 16u + sg * 4u + qtr;
    if (v >= p.V) return;

    const device uchar* blk = markov_w2 + ulong(v) * 272ul + ulong(qlane) * 34ul;
    const float sc = float(ink_ld_half(blk));
    const device char* qs = reinterpret_cast<const device char*>(blk + 2u);

    const float4 l0 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u +  0u));
    const float4 l1 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u +  4u));
    const float4 l2 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u +  8u));
    const float4 l3 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u + 12u));
    const float4 l4 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u + 16u));
    const float4 l5 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u + 20u));
    const float4 l6 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u + 24u));
    const float4 l7 = *(reinterpret_cast<const threadgroup float4*>(l_sh + qlane * 32u + 28u));

    float d = 0.0f;
    d += metal::dot(float4(float(qs[ 0]), float(qs[ 1]), float(qs[ 2]), float(qs[ 3])), l0);
    d += metal::dot(float4(float(qs[ 4]), float(qs[ 5]), float(qs[ 6]), float(qs[ 7])), l1);
    d += metal::dot(float4(float(qs[ 8]), float(qs[ 9]), float(qs[10]), float(qs[11])), l2);
    d += metal::dot(float4(float(qs[12]), float(qs[13]), float(qs[14]), float(qs[15])), l3);
    d += metal::dot(float4(float(qs[16]), float(qs[17]), float(qs[18]), float(qs[19])), l4);
    d += metal::dot(float4(float(qs[20]), float(qs[21]), float(qs[22]), float(qs[23])), l5);
    d += metal::dot(float4(float(qs[24]), float(qs[25]), float(qs[26]), float(qs[27])), l6);
    d += metal::dot(float4(float(qs[28]), float(qs[29]), float(qs[30]), float(qs[31])), l7);
    const float dot = ink_sw8_sum(d * sc);

    if (qlane == 0u) {
        const float bias_v = float(bfloat(w2_bias[v] + dot));
        const float logit  = base_logits[ulong(p.step) * ulong(p.V) + ulong(v)] + bias_v;
        logits_out[v] = ink_apply_softcap(logit, p.softcap);
    }
}

// =============================================================================
// 18. Sprint Batch A3: Register-Only IQ4_NL (`OraLLMCompress/ora-vllm`) MoE Down
//     Zero constant-memory LUT gathers -> 0-ULP bit-exact with `ink_moe_down_iq4nl_*`!
// =============================================================================

static inline float ink_dot_iq4nl_blk_ora(const device uchar* blk, const device float* x) {
    const float d = float(ink_ld_half(blk));
    const device uchar* qs = blk + 2u;
    float s = 0.0f;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uint qv = ink_ld_u32_unaligned(qs + g * 4u);
        const float4 wl = ink_iq4nl_reg_f4(qv);
        const float4 wh = ink_iq4nl_reg_f4(qv >> 4u);
        const float4 xl = *(reinterpret_cast<const device float4*>(x + g * 4u));
        const float4 xh = *(reinterpret_cast<const device float4*>(x + 16u + g * 4u));
        s += metal::dot(wl, xl) + metal::dot(wh, xh);
    }
    return s * d;
}

static inline float ink_dot_iq4nl_blk_bf16_ora(const device uchar* blk, const device bfloat* x) {
    const float d = float(ink_ld_half(blk));
    const device uchar* qs = blk + 2u;
    float s = 0.0f;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uint qv = ink_ld_u32_unaligned(qs + g * 4u);
        const float4 wl = ink_iq4nl_reg_f4(qv);
        const float4 wh = ink_iq4nl_reg_f4(qv >> 4u);
        const float4 xl = ink_ld_bf4(x + g * 4u);
        const float4 xh = ink_ld_bf4(x + 16u + g * 4u);
        s += metal::dot(wl, xl) + metal::dot(wh, xh);
    }
    return s * d;
}

kernel void ink_moe_down_iq4nl_ora_decode(
    const device uchar*    h_in_raw [[buffer(0)]],
    const device uchar*    w_exps   [[buffer(1)]],
    const device uint*     topk_ids [[buffer(2)]],
    const device float*    topk_w   [[buffer(3)]],
    device uchar*          out_raw  [[buffer(4)]],
    constant InkMoeParams& p        [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 3u;
    const uint l8  = lane & 7u;
    const uint row = tgid.x * 8u + sg * 4u + sub;
    const uint t   = tgid.y;
    if (row >= p.N_out || t >= p.T) return;

    const uint  n_blk = p.K >> 5u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;

    float total = 0.0f;
    if (p.act_bf16 != 0u) {
        const device bfloat* h_in = reinterpret_cast<const device bfloat*>(h_in_raw);
        for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
            const ulong tk = ulong(t) * ulong(p.k_used) + ulong(k_i);
            const uint  e  = topk_ids[tk];
            const float rw = topk_w[tk];
            const device uchar*  wr = w_exps + ulong(e) * exp_b + ulong(row) * row_b;
            const device bfloat* hr = h_in + tk * ulong(p.K);
            float acc = 0.0f;
            for (uint b = l8; b < n_blk; b += 8u) {
                acc += ink_dot_iq4nl_blk_bf16_ora(wr + b * 18u, hr + b * 32u);
            }
            total = metal::fma(rw, acc, total);
        }
        total = ink_sw8_sum(total);
        if (l8 == 0u) {
            reinterpret_cast<device bfloat*>(out_raw)[ulong(t) * ulong(p.N_out) + ulong(row)] = bfloat(total);
        }
    } else {
        const device float* h_in = reinterpret_cast<const device float*>(h_in_raw);
        for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
            const ulong tk = ulong(t) * ulong(p.k_used) + ulong(k_i);
            const uint  e  = topk_ids[tk];
            const float rw = topk_w[tk];
            const device uchar* wr = w_exps + ulong(e) * exp_b + ulong(row) * row_b;
            const device float* hr = h_in + tk * ulong(p.K);
            float acc = 0.0f;
            for (uint b = l8; b < n_blk; b += 8u) {
                acc += ink_dot_iq4nl_blk_ora(wr + b * 18u, hr + b * 32u);
            }
            total = metal::fma(rw, acc, total);
        }
        total = ink_sw8_sum(total);
        if (l8 == 0u) {
            reinterpret_cast<device float*>(out_raw)[ulong(t) * ulong(p.N_out) + ulong(row)] = total;
        }
    }
}

kernel void ink_moe_down_iq4nl_ora_decode_fused_postconv(
    const device float*             h_in     [[buffer(0)]],
    const device uchar*             w_exps   [[buffer(1)]],
    const device uint*              topk_ids [[buffer(2)]],
    const device float*             topk_w   [[buffer(3)]],
    const device float*             conv_w   [[buffer(4)]],
    device float*                   history  [[buffer(5)]],
    const device float*             res_in   [[buffer(6)]],
    device float*                   cur_out  [[buffer(7)]],
    constant InkMoeFusedPostParams& p        [[buffer(8)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 3u;
    const uint l8  = lane & 7u;
    const uint row = tgid * 8u + sg * 4u + sub;
    if (row >= p.N_out) return;

    const uint  n_blk = p.K >> 5u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;

    float total = 0.0f;
    for (uint k_i = 0u; k_i < p.k_used; ++k_i) {
        const uint  e  = topk_ids[k_i];
        const float rw = topk_w[k_i];
        const device uchar* wr = w_exps + ulong(e) * exp_b + ulong(row) * row_b;
        const device float* hr = h_in + ulong(k_i) * ulong(p.K);
        float acc = 0.0f;
        for (uint b = l8; b < n_blk; b += 8u) {
            acc += ink_dot_iq4nl_blk_ora(wr + b * 18u, hr + b * 32u);
        }
        total = metal::fma(rw, acc, total);
    }
    total = ink_sw8_sum(total);

    if (l8 == 0u) {
        const ulong C  = ulong(p.N_out);
        const float x0 = total;
        const float x3 = history[0ul * C + ulong(row)];
        const float x2 = history[1ul * C + ulong(row)];
        const float x1 = history[2ul * C + ulong(row)];
        const device float* w = conv_w + ulong(row) * 4ul;
        const float c_acc = x3 * w[0] + x2 * w[1] + x1 * w[2] + x0 * w[3];
        float val = (x0 + c_acc) * p.inv_sqrt_n;
        if (p.add_res != 0u) {
            val += res_in[row];
        }
        cur_out[row] = val;
        history[0ul * C + ulong(row)] = x2;
        history[1ul * C + ulong(row)] = x1;
        history[2ul * C + ulong(row)] = x0;
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_down_iq4nl_ora_grouped(
    const device uchar*    h_in_raw     [[buffer(0)]],
    const device uchar*    w_exps       [[buffer(1)]],
    const device uint*     sorted_slots [[buffer(2)]],
    const device uint*     tile_expert  [[buffer(3)]],
    const device uint*     tile_start   [[buffer(4)]],
    const device uint*     tile_count   [[buffer(5)]],
    const device uint*     meta_in      [[buffer(6)]],
    device uchar*          y_slot_raw   [[buffer(7)]],
    constant InkMoeParams& p            [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint total_tiles = meta_in[0];
    const uint ti = tgid.y;
    if (ti >= total_tiles) return;

    const uint m0 = tgid.x * 32u;
    if (m0 >= p.N_out) return;

    const uint exp_id = tile_expert[ti];
    const uint st     = tile_start[ti];
    const uint tc     = tile_count[ti];

    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma32x32Shared sh;
    threadgroup uint sSlot[32];

    if (tid < 32u) {
        sSlot[tid] = (tid < tc) ? sorted_slots[st + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint  n_blk = p.K >> 5u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;
    const device uchar* ew = w_exps + ulong(exp_id) * exp_b;

    const uint ld_r = tid >> 2u;
    const uint ld_q = tid & 3u;
    const uint ld_c = ld_q * 8u;

    const device float*  h_f32  = reinterpret_cast<const device float*>(h_in_raw);
    const device bfloat* h_bf16 = reinterpret_cast<const device bfloat*>(h_in_raw);
    const bool h_in_ok = (ld_r < tc);
    const bool w_in_ok = (m0 + ld_r < p.N_out);
    const ulong h_row_base = h_in_ok ? (ulong(sSlot[ld_r]) * ulong(p.K) + ulong(ld_c)) : 0ul;
    const device uchar* w_row_base = w_in_ok ? (ew + ulong(m0 + ld_r) * row_b) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const uint k0 = b * 32u;
        if (h_in_ok) {
            const ulong h_off = h_row_base + ulong(k0);
            half4 v0, v1;
            if (p.act_bf16 != 0u) {
                v0 = half4(ink_ld_bf4(h_bf16 + h_off + 0u));
                v1 = half4(ink_ld_bf4(h_bf16 + h_off + 4u));
            } else {
                v0 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 0u)));
                v1 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 4u)));
            }
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }

        if (w_in_ok) {
            const device uchar* blk = w_row_base + b * 18u;
            const float d = float(ink_ld_half(blk));
            const uint is_hi = ld_q >> 1u;
            const uint q_off = (ld_q & 1u) * 8u;
            const uint sh_n  = is_hi * 4u;
            const device uchar* qs = blk + 2u + q_off;
            const uint q0 = ink_ld_u32_unaligned(qs + 0u) >> sh_n;
            const uint q1 = ink_ld_u32_unaligned(qs + 4u) >> sh_n;
            const half4 h0 = half4(ink_iq4nl_reg_f4(q0) * d);
            const half4 h1 = half4(ink_iq4nl_reg_f4(q1) * d);
            sh.ab.sW[ld_r][ld_c + 0u] = h0.x; sh.ab.sW[ld_r][ld_c + 1u] = h0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = h0.z; sh.ab.sW[ld_r][ld_c + 3u] = h0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = h1.x; sh.ab.sW[ld_r][ld_c + 5u] = h1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = h1.z; sh.ab.sW[ld_r][ld_c + 7u] = h1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (ld_r < tc) {
        const ulong y_off = ulong(sSlot[ld_r]) * ulong(p.N_out) + ulong(m0 + ld_c);
        if (p.act_bf16 != 0u) {
            device bfloat* yp = reinterpret_cast<device bfloat*>(y_slot_raw) + y_off;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.N_out) {
                    yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
                }
            }
        } else {
            device float* yp = reinterpret_cast<device float*>(y_slot_raw) + y_off;
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.N_out) {
                    yp[j] = sh.sOut[ld_r][ld_c + j];
                }
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_moe_down_iq4nl_ora_grouped_64x32(
    const device uchar*    h_in_raw     [[buffer(0)]],
    const device uchar*    w_exps       [[buffer(1)]],
    const device uint*     sorted_slots [[buffer(2)]],
    const device uint*     tile_expert  [[buffer(3)]],
    const device uint*     tile_start   [[buffer(4)]],
    const device uint*     tile_count   [[buffer(5)]],
    const device uint*     meta_in      [[buffer(6)]],
    device uchar*          y_slot_raw   [[buffer(7)]],
    constant InkMoeParams& p            [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint base64 = meta_in[0];
    const uint n64    = meta_in[1];
    const uint ti     = tgid.y;
    if (ti >= n64) return;

    const uint m0 = tgid.x * 32u;
    if (m0 >= p.N_out) return;

    const uint tile_idx = base64 + ti;
    const uint exp_id   = tile_expert[tile_idx];
    const uint st       = tile_start[tile_idx];
    const uint tc       = tile_count[tile_idx];

    const uint sg_t = (sg >> 1u) * 32u;
    const uint sg_m = (sg & 1u) * 16u;

    threadgroup InkMma64x32Shared sh;
    threadgroup uint sSlot[64];

    if (tid < 64u) {
        sSlot[tid] = (tid < tc) ? sorted_slots[st + tid] : 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint  n_blk = p.K >> 5u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;
    const device uchar* ew = w_exps + ulong(exp_id) * exp_b;

    const uint ld_r = tid >> 2u;
    const uint ld_q = tid & 3u;
    const uint ld_c = ld_q * 8u;

    const device float*  h_f32  = reinterpret_cast<const device float*>(h_in_raw);
    const device bfloat* h_bf16 = reinterpret_cast<const device bfloat*>(h_in_raw);
    const bool h0_in = (ld_r < tc);
    const bool h1_in = (ld_r + 32u < tc);
    const bool w_in  = (m0 + ld_r < p.N_out);
    const ulong h_row0 = h0_in ? (ulong(sSlot[ld_r]) * ulong(p.K) + ulong(ld_c)) : 0ul;
    const ulong h_row1 = h1_in ? (ulong(sSlot[ld_r + 32u]) * ulong(p.K) + ulong(ld_c)) : 0ul;
    const device uchar* w_row_base = w_in ? (ew + ulong(m0 + ld_r) * row_b) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const uint k0 = b * 32u;
        if (h0_in) {
            const ulong h_off = h_row0 + ulong(k0);
            half4 v0, v1;
            if (p.act_bf16 != 0u) {
                v0 = half4(ink_ld_bf4(h_bf16 + h_off + 0u));
                v1 = half4(ink_ld_bf4(h_bf16 + h_off + 4u));
            } else {
                v0 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 0u)));
                v1 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 4u)));
            }
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (h1_in) {
            const ulong h_off = h_row1 + ulong(k0);
            half4 v0, v1;
            if (p.act_bf16 != 0u) {
                v0 = half4(ink_ld_bf4(h_bf16 + h_off + 0u));
                v1 = half4(ink_ld_bf4(h_bf16 + h_off + 4u));
            } else {
                v0 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 0u)));
                v1 = half4(*(reinterpret_cast<const device float4*>(h_f32 + h_off + 4u)));
            }
            sh.ab.sX[ld_r + 32u][ld_c + 0u] = v0.x; sh.ab.sX[ld_r + 32u][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r + 32u][ld_c + 2u] = v0.z; sh.ab.sX[ld_r + 32u][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r + 32u][ld_c + 4u] = v1.x; sh.ab.sX[ld_r + 32u][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r + 32u][ld_c + 6u] = v1.z; sh.ab.sX[ld_r + 32u][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r + 32u][ld_c + j] = half(0.0h);
        }

        if (w_in) {
            const device uchar* blk = w_row_base + b * 18u;
            const float d = float(ink_ld_half(blk));
            const uint is_hi = ld_q >> 1u;
            const uint q_off = (ld_q & 1u) * 8u;
            const uint sh_n  = is_hi * 4u;
            const device uchar* qs = blk + 2u + q_off;
            const uint q0 = ink_ld_u32_unaligned(qs + 0u) >> sh_n;
            const uint q1 = ink_ld_u32_unaligned(qs + 4u) >> sh_n;
            const half4 h0 = half4(ink_iq4nl_reg_f4(q0) * d);
            const half4 h1 = half4(ink_iq4nl_reg_f4(q1) * d);
            sh.ab.sW[ld_r][ld_c + 0u] = h0.x; sh.ab.sW[ld_r][ld_c + 1u] = h0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = h0.z; sh.ab.sW[ld_r][ld_c + 3u] = h0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = h1.x; sh.ab.sW[ld_r][ld_c + 5u] = h1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = h1.z; sh.ab.sW[ld_r][ld_c + 7u] = h1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_64x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_sg_t = (sg >> 1u) * 16u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ai = pass * 2u;
        simdgroup_store(acc[ai + 0u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 0u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 1u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 8u), false);
        simdgroup_store(acc[ai + 1u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 8u), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint loc_t = ((ld_r & 16u) << 1u) + pass * 16u + (ld_r & 15u);
        if (loc_t < tc) {
            const ulong y_off = ulong(sSlot[loc_t]) * ulong(p.N_out) + ulong(m0 + ld_c);
            if (p.act_bf16 != 0u) {
                device bfloat* yp = reinterpret_cast<device bfloat*>(y_slot_raw) + y_off;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (m0 + ld_c + j < p.N_out) {
                        yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
                    }
                }
            } else {
                device float* yp = reinterpret_cast<device float*>(y_slot_raw) + y_off;
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    if (m0 + ld_c + j < p.N_out) {
                        yp[j] = sh.sOut[ld_r][ld_c + j];
                    }
                }
            }
        }
        if (pass == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void ink_moe_down_iq4nl_ora_dedup(
    const device uchar*    h_in_raw   [[buffer(0)]],
    const device uchar*    w_exps     [[buffer(1)]],
    const device uint*     topk_ids   [[buffer(2)]],
    device uchar*          y_slot_raw [[buffer(3)]],
    constant InkMoeParams& p          [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint n_slots  = p.T * p.k_used;
    const uint slot_idx = tgid.y;
    if (slot_idx >= n_slots) return;

    uint  exp_id = 0u;
    ulong lo = 0ul, hi = 0ul;
    if (!ink_moe_dedup_128(topk_ids, slot_idx, n_slots, lane, exp_id, lo, hi)) {
        return;
    }

    const uint sub = lane >> 3u;
    const uint l8  = lane & 7u;
    const uint row = tgid.x * 8u + sg * 4u + sub;
    if (row >= p.N_out) return;

    const uint  n_blk = p.K >> 5u;
    const ulong row_b = ulong(n_blk) * 18ul;
    const ulong exp_b = ulong(p.N_out) * row_b;
    const device uchar* wr = w_exps + ulong(exp_id) * exp_b + ulong(row) * row_b;

    const device float*  h_f32  = reinterpret_cast<const device float*>(h_in_raw);
    const device bfloat* h_bf16 = reinterpret_cast<const device bfloat*>(h_in_raw);

    while (lo != 0ul || hi != 0ul) {
        uint s0 = ink_pop_slot_128(lo, hi);
        uint s1 = s0, s2 = s0, s3 = s0;
        uint cnt = 1u;
        if (lo != 0ul || hi != 0ul) { s1 = ink_pop_slot_128(lo, hi); cnt = 2u; }
        if (lo != 0ul || hi != 0ul) { s2 = ink_pop_slot_128(lo, hi); cnt = 3u; }
        if (lo != 0ul || hi != 0ul) { s3 = ink_pop_slot_128(lo, hi); cnt = 4u; }

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint b = l8; b < n_blk; b += 8u) {
            const device uchar* blk = wr + b * 18u;
            const float d = float(ink_ld_half(blk));
            const device uchar* qs = blk + 2u;
            float b0 = 0.0f, b1 = 0.0f, b2 = 0.0f, b3 = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint qv = ink_ld_u32_unaligned(qs + g * 4u);
                const float4 wl = ink_iq4nl_reg_f4(qv);
                const float4 wh = ink_iq4nl_reg_f4(qv >> 4u);
                const uint xl_o = b * 32u + g * 4u;
                const uint xh_o = xl_o + 16u;
                if (p.act_bf16 != 0u) {
                    b0 += metal::dot(wl, ink_ld_bf4(h_bf16 + ulong(s0) * ulong(p.K) + xl_o))
                        + metal::dot(wh, ink_ld_bf4(h_bf16 + ulong(s0) * ulong(p.K) + xh_o));
                    if (cnt >= 2u) {
                        b1 += metal::dot(wl, ink_ld_bf4(h_bf16 + ulong(s1) * ulong(p.K) + xl_o))
                            + metal::dot(wh, ink_ld_bf4(h_bf16 + ulong(s1) * ulong(p.K) + xh_o));
                    }
                    if (cnt >= 3u) {
                        b2 += metal::dot(wl, ink_ld_bf4(h_bf16 + ulong(s2) * ulong(p.K) + xl_o))
                            + metal::dot(wh, ink_ld_bf4(h_bf16 + ulong(s2) * ulong(p.K) + xh_o));
                    }
                    if (cnt >= 4u) {
                        b3 += metal::dot(wl, ink_ld_bf4(h_bf16 + ulong(s3) * ulong(p.K) + xl_o))
                            + metal::dot(wh, ink_ld_bf4(h_bf16 + ulong(s3) * ulong(p.K) + xh_o));
                    }
                } else {
                    b0 += metal::dot(wl, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s0) * ulong(p.K) + xl_o)))
                        + metal::dot(wh, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s0) * ulong(p.K) + xh_o)));
                    if (cnt >= 2u) {
                        b1 += metal::dot(wl, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s1) * ulong(p.K) + xl_o)))
                            + metal::dot(wh, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s1) * ulong(p.K) + xh_o)));
                    }
                    if (cnt >= 3u) {
                        b2 += metal::dot(wl, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s2) * ulong(p.K) + xl_o)))
                            + metal::dot(wh, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s2) * ulong(p.K) + xh_o)));
                    }
                    if (cnt >= 4u) {
                        b3 += metal::dot(wl, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s3) * ulong(p.K) + xl_o)))
                            + metal::dot(wh, *(reinterpret_cast<const device float4*>(h_f32 + ulong(s3) * ulong(p.K) + xh_o)));
                    }
                }
            }
            a0 += b0 * d;
            if (cnt >= 2u) a1 += b1 * d;
            if (cnt >= 3u) a2 += b2 * d;
            if (cnt >= 4u) a3 += b3 * d;
        }
        a0 = ink_sw8_sum(a0);
        if (cnt >= 2u) a1 = ink_sw8_sum(a1);
        if (cnt >= 3u) a2 = ink_sw8_sum(a2);
        if (cnt >= 4u) a3 = ink_sw8_sum(a3);

        if (l8 == 0u) {
            const uint  slots[4] = { s0, s1, s2, s3 };
            const float vals[4]  = { a0, a1, a2, a3 };
            for (uint c = 0u; c < cnt; ++c) {
                const ulong idx = ulong(slots[c]) * ulong(p.N_out) + ulong(row);
                if (p.act_bf16 != 0u) {
                    reinterpret_cast<device bfloat*>(y_slot_raw)[idx] = bfloat(vals[c]);
                } else {
                    reinterpret_cast<device float*>(y_slot_raw)[idx] = vals[c];
                }
            }
        }
    }
}

// =============================================================================
// 19. Sprint Batch A3: Planar Split-Q8_0 (`Kryzern/ember-engine`)
//     Row layout (`K % 256 == 0`, 0 extra bytes, 16-byte aligned rows):
//       [0 .. K)               : K signed int8 quants (100% coalesced `uint4` loads!)
//       [K .. K + (K/32) * 2)  : (K/32) FP16 block scales
//     Strictly 0-ULP bit-exact with interleaved 34-byte Q8_0 kernels!
// =============================================================================

kernel void ink_q8_0_split_gemv_bf16(
    const device bfloat*   x [[buffer(0)]],
    const device uchar*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid.x * 8u + sg * 2u + sub;
    const uint t   = tgid.y;
    if (row >= p.M || t >= p.T) return;

    const uint  n_blk = p.K >> 5u;
    const ulong row_b = ulong(n_blk) * 34ul;
    const device uchar*  wr     = w + ulong(row) * row_b;
    const device uint4*  qs16   = reinterpret_cast<const device uint4*>(wr);
    const device half*   scales = reinterpret_cast<const device half*>(wr + ulong(p.K));
    const device bfloat* xr     = x + ulong(t) * ulong(p.K);

    float acc = 0.0f;
    for (uint b = l16; b < n_blk; b += 16u) {
        const float d   = float(scales[b]);
        const uint4 q0  = qs16[b * 2u + 0u];
        const uint4 q1  = qs16[b * 2u + 1u];
        const device bfloat* xb = xr + b * 32u;

        float bsum = 0.0f;
        bsum += metal::dot(float4(as_type<char4>(q0.x)), ink_ld_bf4(xb +  0u));
        bsum += metal::dot(float4(as_type<char4>(q0.y)), ink_ld_bf4(xb +  4u));
        bsum += metal::dot(float4(as_type<char4>(q0.z)), ink_ld_bf4(xb +  8u));
        bsum += metal::dot(float4(as_type<char4>(q0.w)), ink_ld_bf4(xb + 12u));
        bsum += metal::dot(float4(as_type<char4>(q1.x)), ink_ld_bf4(xb + 16u));
        bsum += metal::dot(float4(as_type<char4>(q1.y)), ink_ld_bf4(xb + 20u));
        bsum += metal::dot(float4(as_type<char4>(q1.z)), ink_ld_bf4(xb + 24u));
        bsum += metal::dot(float4(as_type<char4>(q1.w)), ink_ld_bf4(xb + 28u));
        acc = metal::fma(d, bsum, acc);
    }
    acc = ink_hw_sum(acc);
    if (l16 == 0u) {
        y[ulong(t) * ulong(p.M) + ulong(row)] = bfloat(acc);
    }
}

// M-invariant planar Split-Q8_0 verify-window GEMV (`T = 1..8`, 0-ULP bit-exact vs `T = 1`!):
// Grid: ((M + 7) / 8, 1, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_q8_0_split_gemv_bf16_m1order(
    const device bfloat*   x [[buffer(0)]],
    const device uchar*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint  tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid * 8u + sg * 2u + sub;
    if (row >= p.M || p.T == 0u) return;

    const uint  T     = metal::min(p.T, 8u);
    const uint  n_blk = p.K >> 5u;
    const ulong ks    = ulong(p.K);
    const ulong row_b = ulong(n_blk) * 34ul;
    const device uchar* wr     = w + ulong(row) * row_b;
    const device uint4* qs16   = reinterpret_cast<const device uint4*>(wr);
    const device half*  scales = reinterpret_cast<const device half*>(wr + ks);

    float acc[8];
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
    }

    for (uint b = l16; b < n_blk; b += 16u) {
        const float d   = float(scales[b]);
        const uint4 q0  = qs16[b * 2u + 0u];
        const uint4 q1  = qs16[b * 2u + 1u];

        const float4 qv[8] = {
            float4(as_type<char4>(q0.x)),
            float4(as_type<char4>(q0.y)),
            float4(as_type<char4>(q0.z)),
            float4(as_type<char4>(q0.w)),
            float4(as_type<char4>(q1.x)),
            float4(as_type<char4>(q1.y)),
            float4(as_type<char4>(q1.z)),
            float4(as_type<char4>(q1.w)),
        };

        const uint b_off = b * 32u;
        for (uint ti = 0u; ti < T; ++ti) {
            const device bfloat* xb = x + ulong(ti) * ks + b_off;
            float bsum = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                bsum += metal::dot(qv[g], ink_ld_bf4(xb + g * 4u));
            }
            acc[ti] = metal::fma(d, bsum, acc[ti]);
        }
    }

    for (uint ti = 0u; ti < T; ++ti) {
        const float s = ink_hw_sum(acc[ti]);
        if (l16 == 0u) {
            y[ulong(ti) * ulong(p.M) + ulong(row)] = bfloat(s);
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_q8_0_split_gemm_bf16(
    const device bfloat*   x [[buffer(0)]],
    const device uchar*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;
    const uint n_blk = p.K >> 5u;

    threadgroup InkMma32x32Shared sh;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;
    const bool x_in = (t0 + ld_r < p.T);
    const bool w_in = (m0 + ld_r < p.M);
    const device bfloat* x_base = x_in ? (x + ulong(t0 + ld_r) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device uchar*  w_base = w_in ? (w + ulong(m0 + ld_r) * ulong(n_blk) * 34ul) : nullptr;
    const device half*   w_sc   = w_in ? reinterpret_cast<const device half*>(w_base + ulong(p.K)) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const uint k0 = b * 32u;
        if (x_in) {
            const device bfloat* xp = x_base + k0;
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (w_in) {
            const float d  = float(w_sc[b]);
            const uint2 q2 = *(reinterpret_cast<const device uint2*>(w_base + k0 + ld_c));
            const char4 c0 = as_type<char4>(q2.x);
            const char4 c1 = as_type<char4>(q2.y);
            sh.ab.sW[ld_r][ld_c + 0u] = half(float(c0.x) * d);
            sh.ab.sW[ld_r][ld_c + 1u] = half(float(c0.y) * d);
            sh.ab.sW[ld_r][ld_c + 2u] = half(float(c0.z) * d);
            sh.ab.sW[ld_r][ld_c + 3u] = half(float(c0.w) * d);
            sh.ab.sW[ld_r][ld_c + 4u] = half(float(c1.x) * d);
            sh.ab.sW[ld_r][ld_c + 5u] = half(float(c1.y) * d);
            sh.ab.sW[ld_r][ld_c + 6u] = half(float(c1.z) * d);
            sh.ab.sW[ld_r][ld_c + 7u] = half(float(c1.w) * d);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device bfloat* yp = y + ulong(t0 + ld_r) * ulong(p.M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (m0 + ld_c + j < p.M) {
                yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void ink_q8_0_split_gemm_bf16_64x32(
    const device bfloat*   x [[buffer(0)]],
    const device uchar*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0   = tgid.x * 32u;
    const uint t0   = tgid.y * 64u;
    const uint sg_t = (sg >> 1u) * 32u;
    const uint sg_m = (sg & 1u) * 16u;
    const uint n_blk = p.K >> 5u;

    threadgroup InkMma64x32Shared sh;

    simdgroup_float8x8 acc[4][2];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        acc[i][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc[i][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint ld_r = tid >> 2u;
    const uint ld_c = (tid & 3u) * 8u;
    const bool x0_in = (t0 + ld_r < p.T);
    const bool x1_in = (t0 + ld_r + 32u < p.T);
    const bool w_in  = (m0 + ld_r < p.M);
    const device bfloat* x_base0 = x0_in ? (x + ulong(t0 + ld_r) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device bfloat* x_base1 = x1_in ? (x + ulong(t0 + ld_r + 32u) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device uchar*  w_base  = w_in  ? (w + ulong(m0 + ld_r) * ulong(n_blk) * 34ul) : nullptr;
    const device half*   w_sc    = w_in  ? reinterpret_cast<const device half*>(w_base + ulong(p.K)) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const uint k0 = b * 32u;
        if (x0_in) {
            const device bfloat* xp = x_base0 + k0;
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (x1_in) {
            const device bfloat* xp = x_base1 + k0;
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r + 32u][ld_c + 0u] = v0.x; sh.ab.sX[ld_r + 32u][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r + 32u][ld_c + 2u] = v0.z; sh.ab.sX[ld_r + 32u][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r + 32u][ld_c + 4u] = v1.x; sh.ab.sX[ld_r + 32u][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r + 32u][ld_c + 6u] = v1.z; sh.ab.sX[ld_r + 32u][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r + 32u][ld_c + j] = half(0.0h);
        }
        if (w_in) {
            const float d  = float(w_sc[b]);
            const uint2 q2 = *(reinterpret_cast<const device uint2*>(w_base + k0 + ld_c));
            const char4 c0 = as_type<char4>(q2.x);
            const char4 c1 = as_type<char4>(q2.y);
            sh.ab.sW[ld_r][ld_c + 0u] = half(float(c0.x) * d);
            sh.ab.sW[ld_r][ld_c + 1u] = half(float(c0.y) * d);
            sh.ab.sW[ld_r][ld_c + 2u] = half(float(c0.z) * d);
            sh.ab.sW[ld_r][ld_c + 3u] = half(float(c0.w) * d);
            sh.ab.sW[ld_r][ld_c + 4u] = half(float(c1.x) * d);
            sh.ab.sW[ld_r][ld_c + 5u] = half(float(c1.y) * d);
            sh.ab.sW[ld_r][ld_c + 6u] = half(float(c1.z) * d);
            sh.ab.sW[ld_r][ld_c + 7u] = half(float(c1.w) * d);
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_64x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint out_sg_t = (sg >> 1u) * 16u;
    #pragma unroll
    for (uint pass = 0u; pass < 2u; ++pass) {
        const uint ai = pass * 2u;
        simdgroup_store(acc[ai + 0u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 0u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 0u), false);
        simdgroup_store(acc[ai + 1u][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, out_sg_t + 8u), false);
        simdgroup_store(acc[ai + 1u][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, out_sg_t + 8u), false);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint loc_t = ((ld_r & 16u) << 1u) + pass * 16u + (ld_r & 15u);
        if (t0 + loc_t < p.T) {
            device bfloat* yp = y + ulong(t0 + loc_t) * ulong(p.M) + ulong(m0 + ld_c);
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) {
                if (m0 + ld_c + j < p.M) {
                    yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
                }
            }
        }
        if (pass == 0u) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void ink_lm_head_shortlist_q8_0_split(
    const device bfloat*           x             [[buffer(0)]],
    const device uchar*            w             [[buffer(1)]],
    const device uint*             shortlist_ids [[buffer(2)]],
    device float*                  out_logits    [[buffer(3)]],
    constant InkShortlistLmParams& p             [[buffer(4)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint s   = tgid * 8u + sg * 2u + sub;
    if (s >= p.K_short) return;

    const uint  row   = shortlist_ids[s];
    const uint  n_blk = p.H >> 5u;
    const device uchar* wr     = w + ulong(row) * ulong(n_blk) * 34ul;
    const device uint4* qs16   = reinterpret_cast<const device uint4*>(wr);
    const device half*  scales = reinterpret_cast<const device half*>(wr + ulong(p.H));

    float acc = 0.0f;
    for (uint b = l16; b < n_blk; b += 16u) {
        const float d   = float(scales[b]);
        const uint4 q0  = qs16[b * 2u + 0u];
        const uint4 q1  = qs16[b * 2u + 1u];
        const device bfloat* xb = x + b * 32u;

        float bsum = 0.0f;
        bsum += metal::dot(float4(as_type<char4>(q0.x)), ink_ld_bf4(xb +  0u));
        bsum += metal::dot(float4(as_type<char4>(q0.y)), ink_ld_bf4(xb +  4u));
        bsum += metal::dot(float4(as_type<char4>(q0.z)), ink_ld_bf4(xb +  8u));
        bsum += metal::dot(float4(as_type<char4>(q0.w)), ink_ld_bf4(xb + 12u));
        bsum += metal::dot(float4(as_type<char4>(q1.x)), ink_ld_bf4(xb + 16u));
        bsum += metal::dot(float4(as_type<char4>(q1.y)), ink_ld_bf4(xb + 20u));
        bsum += metal::dot(float4(as_type<char4>(q1.z)), ink_ld_bf4(xb + 24u));
        bsum += metal::dot(float4(as_type<char4>(q1.w)), ink_ld_bf4(xb + 28u));
        acc = metal::fma(d, bsum, acc);
    }
    acc = ink_hw_sum(acc);
    if (l16 == 0u) {
        out_logits[s] = ink_apply_softcap(acc, p.softcap);
    }
}

kernel void ink_lm_head_batch_q8_0_split(
    const device bfloat*       x      [[buffer(0)]],
    const device uchar*        w      [[buffer(1)]],
    device float*              logits [[buffer(2)]],
    constant InkLmBatchParams& p      [[buffer(3)]],
    uint tgid [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid * 8u + sg * 2u + sub;
    if (row >= p.M || p.B == 0u) return;

    const uint  B     = metal::min(p.B, 8u);
    const uint  n_blk = p.K >> 5u;
    const ulong ks    = ulong(p.K);
    const device uchar* wr     = w + ulong(row) * ulong(n_blk) * 34ul;
    const device uint4* qs16   = reinterpret_cast<const device uint4*>(wr);
    const device half*  scales = reinterpret_cast<const device half*>(wr + ks);

    float acc[8];
    #pragma unroll
    for (uint ti = 0u; ti < 8u; ++ti) {
        acc[ti] = 0.0f;
    }

    for (uint b = l16; b < n_blk; b += 16u) {
        const float d   = float(scales[b]);
        const uint4 q0  = qs16[b * 2u + 0u];
        const uint4 q1  = qs16[b * 2u + 1u];

        const float4 qv[8] = {
            float4(as_type<char4>(q0.x)),
            float4(as_type<char4>(q0.y)),
            float4(as_type<char4>(q0.z)),
            float4(as_type<char4>(q0.w)),
            float4(as_type<char4>(q1.x)),
            float4(as_type<char4>(q1.y)),
            float4(as_type<char4>(q1.z)),
            float4(as_type<char4>(q1.w)),
        };

        const uint b_off = b * 32u;
        for (uint ti = 0u; ti < B; ++ti) {
            const device bfloat* xb = x + ulong(ti) * ks + b_off;
            float bsum = 0.0f;
            #pragma unroll
            for (uint g = 0u; g < 8u; ++g) {
                bsum += metal::dot(qv[g], ink_ld_bf4(xb + g * 4u));
            }
            acc[ti] = metal::fma(d, bsum, acc[ti]);
        }
    }

    for (uint ti = 0u; ti < B; ++ti) {
        const float s = ink_hw_sum(acc[ti]);
        if (l16 == 0u) {
            logits[ulong(ti) * ulong(p.M) + ulong(row)] = ink_apply_softcap(s, p.softcap);
        }
    }
}

// =============================================================================
// 20. Sprint Batch A3: 128K Hybrid KV Cache (`INKLING_KV_QUANT=q4_hybrid`)
//     - Global visits (8): Q4_0 split 72 B/head ([64 B nibbles][8 B = 4 half scales])
//       -> 576 B/pos/visit -> 1.125 GiB @ 128K across all 8 full-attention visits!
//     - SWA visits (40, w=1024): Q8 128 B int8 + 2 B per-head half scale -> ~81 MiB!
//     - Both reuse `ink_attn_splitk_reduce` unchanged!
// =============================================================================

static inline void ink_store_head_q4_0_72b(
    float4        v,
    device uchar* dst_head,
    uint          lane)
{
    const uint g   = lane >> 3u; // 0..3 (4 groups of 32 elems)
    const uint sub = lane & 7u;  // 0..7 (8 lanes per 32-elem group)

    float amax = metal::max(
        metal::max(metal::abs(v.x), metal::abs(v.y)),
        metal::max(metal::abs(v.z), metal::abs(v.w))
    );
    amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
    amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(2)));
    amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(4)));

    const half  d_h   = (amax > 0.0f) ? half(amax / 7.0f) : half(0.0h);
    const float d_f   = float(d_h);
    const float inv_d = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;

    const uint q0 = uint(metal::clamp(int(metal::rint(v.x * inv_d)) + 8, 0, 15));
    const uint q1 = uint(metal::clamp(int(metal::rint(v.y * inv_d)) + 8, 0, 15));
    const uint q2 = uint(metal::clamp(int(metal::rint(v.z * inv_d)) + 8, 0, 15));
    const uint q3 = uint(metal::clamp(int(metal::rint(v.w * inv_d)) + 8, 0, 15));
    const uint lo_word = q0 | (q1 << 8u) | (q2 << 16u) | (q3 << 24u);
    const uint hi_word = metal::simd_shuffle_xor(lo_word, ushort(4));

    if (sub < 4u) {
        *(reinterpret_cast<device uint*>(dst_head + g * 16u + sub * 4u)) = lo_word | (hi_word << 4u);
    }
    if (sub == 0u) {
        *(reinterpret_cast<device half*>(dst_head + 64u + g * 2u)) = d_h;
    }
}

static inline float4 ink_load_head_q4_0_72b(const device uchar* src_head, uint lane) {
    const uint g     = lane >> 3u;
    const uint is_hi = (lane >> 2u) & 1u;
    const uint sub4  = lane & 3u;
    const uint qword = *(reinterpret_cast<const device uint*>(src_head + g * 16u + sub4 * 4u));
    const float d    = float(*(reinterpret_cast<const device half*>(src_head + 64u + g * 2u)));
    return ink_q4_0_unpack4_f4(qword, is_hi, d);
}

kernel void ink_k_clip_and_cache_q4_0(
    const device float*       k_in    [[buffer(0)]],
    device uchar*             k_cache [[buffer(1)]],
    constant InkQkClipParams& p       [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    const ulong src_off = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    const float4 v = *(reinterpret_cast<const device float4*>(k_in + src_off));
    const float norm = metal::precise::sqrt(metal::simd_sum(metal::dot(v, v)));
    const float mul  = (norm > p.threshold) ? (p.threshold / norm) : 1.0f;

    const uint pos  = p.pos_start + t;
    const uint slot = (p.is_swa != 0u) ? (pos % p.k_cap) : pos;
    device uchar* dst_head = k_cache + (ulong(slot) * ulong(p.n_heads) + ulong(h)) * 72ul;
    ink_store_head_q4_0_72b(v * mul, dst_head, lane);
}

kernel void ink_v_norm_and_cache_q4_0(
    const device float*      v_in    [[buffer(0)]],
    device uchar*            v_cache [[buffer(1)]],
    constant InkVNormParams& p       [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_head_kv || t >= p.T) return;

    const ulong src_off = (ulong(t) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    const float4 v = *(reinterpret_cast<const device float4*>(v_in + src_off));
    const float inv = metal::precise::rsqrt(metal::simd_sum(metal::dot(v, v)) / float(p.head_dim) + p.eps);

    const uint pos  = p.pos_start + t;
    const uint slot = (p.is_swa != 0u) ? (pos % p.k_cap) : pos;
    device uchar* dst_head = v_cache + (ulong(slot) * ulong(p.n_head_kv) + ulong(h)) * 72ul;
    ink_store_head_q4_0_72b(v * inv, dst_head, lane);
}

kernel void ink_attn_single_pass_q4_0(
    const device float*     q_f32    [[buffer(0)]],
    const device uchar*     k_cache  [[buffer(1)]],
    const device uchar*     v_cache  [[buffer(2)]],
    const device float*     r_f32    [[buffer(3)]],
    const device float*     rel_bias [[buffer(4)]],
    const device float*     sinks    [[buffer(5)]],
    const device uchar*     gate_raw [[buffer(6)]],
    device bfloat*          out_bf16 [[buffer(7)]],
    constant InkAttnParams& p        [[buffer(8)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    const uint gqa_ratio = p.n_head / p.n_head_kv;
    const uint kv_h      = tgid.x;
    const uint h         = kv_h * gqa_ratio + ltid.y;
    const uint lane      = ltid.x;
    const uint t         = tgid.y;
    if (h >= p.n_head || t >= p.T) return;
    const uint pos_q   = p.pos_start + t;
    const uint k_start = (p.is_swa != 0u && (pos_q + 1u) > p.swa_window) ? (pos_q + 1u - p.swa_window) : 0u;
    const uint k_end   = pos_q + 1u;

    const ulong q_off = (ulong(t) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(lane) * 4ul;
    const float4 q4 = *(reinterpret_cast<const device float4*>(q_f32 + q_off));

    const ulong r_base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.rel_len);
    const float r_val  = (lane < p.rel_len) ? r_f32[r_base + ulong(lane)] : 0.0f;

    float m = sinks[ulong(t) * ulong(p.n_head) + ulong(h)];
    float l = 1.0f;
    float4 acc = float4(0.0f);

    const ulong pos_bytes = ulong(p.n_head_kv) * 72ul;
    const ulong kv_h_off  = ulong(kv_h) * 72ul;
    const device uchar* k_head = k_cache + kv_h_off;
    const device uchar* v_head = v_cache + kv_h_off;

    for (uint pos_k = k_start; pos_k < k_end; ++pos_k) {
        const uint c_slot = (p.is_swa != 0u) ? (pos_k % p.k_cap) : pos_k;
        const ulong kv_off = ulong(c_slot) * pos_bytes;
        const float4 k4 = ink_load_head_q4_0_72b(k_head + kv_off, lane);
        const float4 v4 = ink_load_head_q4_0_72b(v_head + kv_off, lane);

        float score = metal::simd_sum(metal::dot(q4, k4)) * p.scale;
        const uint dist = pos_q - pos_k;
        if (dist < p.rel_extent) {
            const float rb = (lane < p.rel_len) ? rel_bias[dist * p.rel_len + lane] : 0.0f;
            score += metal::simd_sum(r_val * rb);
        }

        if (score > m) {
            const float alpha = metal::precise::exp(m - score);
            acc = acc * alpha + v4;
            l   = l * alpha + 1.0f;
            m   = score;
        } else {
            const float beta = metal::precise::exp(score - m);
            acc = metal::fma(v4, beta, acc);
            l  += beta;
        }
    }

    const float4 attn_o = acc / l;
    float4 g4;
    if (p.gate_is_fp16 != 0u) {
        const device half* gh = reinterpret_cast<const device half*>(gate_raw) + q_off;
        g4 = float4(*(reinterpret_cast<const device half4*>(gh)));
    } else {
        const device bfloat* gb = reinterpret_cast<const device bfloat*>(gate_raw) + q_off;
        g4 = ink_ld_bf4(gb);
    }
    const float4 sig = float4(
        ink_sigmoid_f32(g4.x),
        ink_sigmoid_f32(g4.y),
        ink_sigmoid_f32(g4.z),
        ink_sigmoid_f32(g4.w)
    );
    const float4 res = attn_o * sig;
    device bfloat* dst = out_bf16 + q_off;
    dst[0] = bfloat(res.x);
    dst[1] = bfloat(res.y);
    dst[2] = bfloat(res.z);
    dst[3] = bfloat(res.w);
}

[[max_total_threads_per_threadgroup(384)]]
kernel void ink_attn_splitk_part_q4_0(
    const device float*     q_f32    [[buffer(0)]],
    const device uchar*     k_cache  [[buffer(1)]],
    const device uchar*     v_cache  [[buffer(2)]],
    const device float*     r_f32    [[buffer(3)]],
    const device float*     rel_bias [[buffer(4)]],
    const device float*     sinks    [[buffer(5)]],
    device float*           part_o   [[buffer(6)]],
    device float2*          part_ml  [[buffer(7)]],
    constant InkAttnParams& p        [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ltid [[thread_position_in_threadgroup]],
    uint3 tgs  [[threads_per_threadgroup]])
{
    const uint kv_h   = tgid.x;
    const uint sp     = tgid.y;
    const uint t_tile = tgs.z;
    const uint t_base = tgid.z * t_tile;
    if (kv_h >= p.n_head_kv || sp >= p.n_splits || t_base >= p.T) return;

    const uint gqa_ratio  = p.n_head / p.n_head_kv;
    const uint lane       = ltid.x;
    const uint q_local    = ltid.y;
    const uint t_local    = ltid.z;
    const uint h          = kv_h * gqa_ratio + q_local;
    const uint t          = t_base + t_local;
    const bool active     = (q_local < gqa_ratio && h < p.n_head && t < p.T);
    const uint tg_threads = tgs.x * tgs.y * tgs.z;
    const uint tid        = (t_local * tgs.y + q_local) * tgs.x + lane;

    const uint t_last      = metal::min(p.T, t_base + t_tile) - 1u;
    const uint pos_q_first = p.pos_start + t_base;
    const uint pos_q_last  = p.pos_start + t_last;
    const uint tg_k_start  = (p.is_swa != 0u && (pos_q_first + 1u) > p.swa_window)
                                 ? (pos_q_first + 1u - p.swa_window) : 0u;
    const uint tg_k_end    = pos_q_last + 1u;
    const uint tg_total_k  = tg_k_end - tg_k_start;
    const uint chunk       = (tg_total_k + p.n_splits - 1u) / p.n_splits;
    const uint s_begin     = tg_k_start + sp * chunk;
    const uint s_end       = metal::min(tg_k_end, s_begin + chunk);

    const uint pos_q      = p.pos_start + t;
    const uint my_k_start = (p.is_swa != 0u && (pos_q + 1u) > p.swa_window)
                                ? (pos_q + 1u - p.swa_window) : 0u;
    const uint my_k_end   = pos_q + 1u;

    float4 q4 = float4(0.0f);
    float r_val = 0.0f;
    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    if (active) {
        const ulong q_off = (ulong(t) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(lane) * 4ul;
        q4 = *(reinterpret_cast<const device float4*>(q_f32 + q_off));
        const ulong r_base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.rel_len);
        r_val = (lane < p.rel_len) ? r_f32[r_base + ulong(lane)] : 0.0f;
        if (sp == 0u) {
            m = sinks[ulong(t) * ulong(p.n_head) + ulong(h)];
            l = 1.0f;
        }
    }

    threadgroup half sK[16][128];
    threadgroup half sV[16][128];

    const ulong pos_bytes = ulong(p.n_head_kv) * 72ul;
    const ulong kv_h_off  = ulong(kv_h) * 72ul;
    const device uchar* k_head = k_cache + kv_h_off;
    const device uchar* v_head = v_cache + kv_h_off;

    for (uint tile_k = s_begin; tile_k < s_end; tile_k += 16u) {
        const uint tile_len   = metal::min(16u, s_end - tile_k);
        const uint total_vecs = tile_len * 32u;

        for (uint idx = tid; idx < total_vecs; idx += tg_threads) {
            const uint j      = idx >> 5u;
            const uint l4     = idx & 31u;
            const uint pos_k  = tile_k + j;
            const uint c_slot = (p.is_swa != 0u) ? (pos_k % p.k_cap) : pos_k;
            const ulong kv_off = ulong(c_slot) * pos_bytes;
            *(reinterpret_cast<threadgroup half4*>(&sK[j][l4 * 4u])) =
                half4(ink_load_head_q4_0_72b(k_head + kv_off, l4));
            *(reinterpret_cast<threadgroup half4*>(&sV[j][l4 * 4u])) =
                half4(ink_load_head_q4_0_72b(v_head + kv_off, l4));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint j = 0u; j < tile_len; ++j) {
                const uint pos_k = tile_k + j;
                if (pos_k < my_k_start || pos_k >= my_k_end) continue;

                const float4 k4 = float4(*(reinterpret_cast<const threadgroup half4*>(&sK[j][lane * 4u])));
                const float4 v4 = float4(*(reinterpret_cast<const threadgroup half4*>(&sV[j][lane * 4u])));

                float score = metal::simd_sum(metal::dot(q4, k4)) * p.scale;
                const uint dist = pos_q - pos_k;
                if (dist < p.rel_extent) {
                    const float rb = (lane < p.rel_len) ? rel_bias[dist * p.rel_len + lane] : 0.0f;
                    score += metal::simd_sum(r_val * rb);
                }

                if (l == 0.0f) {
                    m   = score;
                    acc = v4;
                    l   = 1.0f;
                } else if (score > m) {
                    const float alpha = metal::precise::exp(m - score);
                    acc = acc * alpha + v4;
                    l   = l * alpha + 1.0f;
                    m   = score;
                } else {
                    const float beta = metal::precise::exp(score - m);
                    acc = metal::fma(v4, beta, acc);
                    l  += beta;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        const ulong ml_idx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        *(reinterpret_cast<device float4*>(part_o + ml_idx * 128ul + ulong(lane) * 4ul)) = acc;
        if (lane == 0u) {
            part_ml[ml_idx] = float2(m, l);
        }
    }
}

kernel void ink_k_clip_and_cache_q8(
    const device float*       k_in     [[buffer(0)]],
    device char*              k_cache  [[buffer(1)]],
    device half*              k_scales [[buffer(2)]],
    constant InkQkClipParams& p        [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_heads || t >= p.T) return;

    const ulong src_off = (ulong(t) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    const float4 v = *(reinterpret_cast<const device float4*>(k_in + src_off));
    const float norm = metal::precise::sqrt(metal::simd_sum(metal::dot(v, v)));
    const float mul  = (norm > p.threshold) ? (p.threshold / norm) : 1.0f;
    const float4 vc  = v * mul;

    const float amax = metal::simd_max(metal::max(
        metal::max(metal::abs(vc.x), metal::abs(vc.y)),
        metal::max(metal::abs(vc.z), metal::abs(vc.w))
    ));
    const half  d_h   = (amax > 0.0f) ? half(amax / 127.0f) : half(0.0h);
    const float d_f   = float(d_h);
    const float inv_d = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;

    const char4 q4 = char4(
        char(metal::clamp(int(metal::rint(vc.x * inv_d)), -127, 127)),
        char(metal::clamp(int(metal::rint(vc.y * inv_d)), -127, 127)),
        char(metal::clamp(int(metal::rint(vc.z * inv_d)), -127, 127)),
        char(metal::clamp(int(metal::rint(vc.w * inv_d)), -127, 127))
    );

    const uint pos  = p.pos_start + t;
    const uint slot = (p.is_swa != 0u) ? (pos % p.k_cap) : pos;
    const ulong dst_off = (ulong(slot) * ulong(p.n_heads) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    *(reinterpret_cast<device char4*>(k_cache + dst_off)) = q4;
    if (lane == 0u) {
        k_scales[ulong(slot) * ulong(p.n_heads) + ulong(h)] = d_h;
    }
}

kernel void ink_v_norm_and_cache_q8(
    const device float*      v_in     [[buffer(0)]],
    device char*             v_cache  [[buffer(1)]],
    device half*             v_scales [[buffer(2)]],
    constant InkVNormParams& p        [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint t = tgid.y;
    if (h >= p.n_head_kv || t >= p.T) return;

    const ulong src_off = (ulong(t) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    const float4 v = *(reinterpret_cast<const device float4*>(v_in + src_off));
    const float inv = metal::precise::rsqrt(metal::simd_sum(metal::dot(v, v)) / float(p.head_dim) + p.eps);
    const float4 vn = v * inv;

    const float amax = metal::simd_max(metal::max(
        metal::max(metal::abs(vn.x), metal::abs(vn.y)),
        metal::max(metal::abs(vn.z), metal::abs(vn.w))
    ));
    const half  d_h   = (amax > 0.0f) ? half(amax / 127.0f) : half(0.0h);
    const float d_f   = float(d_h);
    const float inv_d = (d_f > 0.0f) ? (1.0f / d_f) : 0.0f;

    const char4 q4 = char4(
        char(metal::clamp(int(metal::rint(vn.x * inv_d)), -127, 127)),
        char(metal::clamp(int(metal::rint(vn.y * inv_d)), -127, 127)),
        char(metal::clamp(int(metal::rint(vn.z * inv_d)), -127, 127)),
        char(metal::clamp(int(metal::rint(vn.w * inv_d)), -127, 127))
    );

    const uint pos  = p.pos_start + t;
    const uint slot = (p.is_swa != 0u) ? (pos % p.k_cap) : pos;
    const ulong dst_off = (ulong(slot) * ulong(p.n_head_kv) + ulong(h)) * ulong(p.head_dim) + ulong(lane) * 4ul;
    *(reinterpret_cast<device char4*>(v_cache + dst_off)) = q4;
    if (lane == 0u) {
        v_scales[ulong(slot) * ulong(p.n_head_kv) + ulong(h)] = d_h;
    }
}

kernel void ink_attn_single_pass_q8(
    const device float*     q_f32    [[buffer(0)]],
    const device char*      k_cache  [[buffer(1)]],
    const device char*      v_cache  [[buffer(2)]],
    const device half*      k_scales [[buffer(3)]],
    const device half*      v_scales [[buffer(4)]],
    const device float*     r_f32    [[buffer(5)]],
    const device float*     rel_bias [[buffer(6)]],
    const device float*     sinks    [[buffer(7)]],
    const device uchar*     gate_raw [[buffer(8)]],
    device bfloat*          out_bf16 [[buffer(9)]],
    constant InkAttnParams& p        [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ltid [[thread_position_in_threadgroup]])
{
    const uint gqa_ratio = p.n_head / p.n_head_kv;
    const uint kv_h      = tgid.x;
    const uint h         = kv_h * gqa_ratio + ltid.y;
    const uint lane      = ltid.x;
    const uint t         = tgid.y;
    if (h >= p.n_head || t >= p.T) return;
    const uint pos_q   = p.pos_start + t;
    const uint k_start = (p.is_swa != 0u && (pos_q + 1u) > p.swa_window) ? (pos_q + 1u - p.swa_window) : 0u;
    const uint k_end   = pos_q + 1u;

    const ulong q_off = (ulong(t) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(lane) * 4ul;
    const float4 q4 = *(reinterpret_cast<const device float4*>(q_f32 + q_off));

    const ulong r_base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.rel_len);
    const float r_val  = (lane < p.rel_len) ? r_f32[r_base + ulong(lane)] : 0.0f;

    float m = sinks[ulong(t) * ulong(p.n_head) + ulong(h)];
    float l = 1.0f;
    float4 acc = float4(0.0f);

    const ulong kv_stride = ulong(p.n_head_kv) * 128ul;
    const ulong kv_h_off  = ulong(kv_h) * 128ul + ulong(lane) * 4ul;
    const device char* k_head = k_cache + kv_h_off;
    const device char* v_head = v_cache + kv_h_off;

    for (uint pos_k = k_start; pos_k < k_end; ++pos_k) {
        const uint  c_slot = (p.is_swa != 0u) ? (pos_k % p.k_cap) : pos_k;
        const ulong kv_off = ulong(c_slot) * kv_stride;
        const ulong sc_idx = ulong(c_slot) * ulong(p.n_head_kv) + ulong(kv_h);
        const float ks = float(k_scales[sc_idx]);
        const float vs = float(v_scales[sc_idx]);
        const float4 k4 = float4(*(reinterpret_cast<const device char4*>(k_head + kv_off))) * ks;
        const float4 v4 = float4(*(reinterpret_cast<const device char4*>(v_head + kv_off))) * vs;

        float score = metal::simd_sum(metal::dot(q4, k4)) * p.scale;
        const uint dist = pos_q - pos_k;
        if (dist < p.rel_extent) {
            const float rb = (lane < p.rel_len) ? rel_bias[dist * p.rel_len + lane] : 0.0f;
            score += metal::simd_sum(r_val * rb);
        }

        if (score > m) {
            const float alpha = metal::precise::exp(m - score);
            acc = acc * alpha + v4;
            l   = l * alpha + 1.0f;
            m   = score;
        } else {
            const float beta = metal::precise::exp(score - m);
            acc = metal::fma(v4, beta, acc);
            l  += beta;
        }
    }

    const float4 attn_o = acc / l;
    float4 g4;
    if (p.gate_is_fp16 != 0u) {
        const device half* gh = reinterpret_cast<const device half*>(gate_raw) + q_off;
        g4 = float4(*(reinterpret_cast<const device half4*>(gh)));
    } else {
        const device bfloat* gb = reinterpret_cast<const device bfloat*>(gate_raw) + q_off;
        g4 = ink_ld_bf4(gb);
    }
    const float4 sig = float4(
        ink_sigmoid_f32(g4.x),
        ink_sigmoid_f32(g4.y),
        ink_sigmoid_f32(g4.z),
        ink_sigmoid_f32(g4.w)
    );
    const float4 res = attn_o * sig;
    device bfloat* dst = out_bf16 + q_off;
    dst[0] = bfloat(res.x);
    dst[1] = bfloat(res.y);
    dst[2] = bfloat(res.z);
    dst[3] = bfloat(res.w);
}

[[max_total_threads_per_threadgroup(384)]]
kernel void ink_attn_splitk_part_q8(
    const device float*     q_f32    [[buffer(0)]],
    const device char*      k_cache  [[buffer(1)]],
    const device char*      v_cache  [[buffer(2)]],
    const device half*      k_scales [[buffer(3)]],
    const device half*      v_scales [[buffer(4)]],
    const device float*     r_f32    [[buffer(5)]],
    const device float*     rel_bias [[buffer(6)]],
    const device float*     sinks    [[buffer(7)]],
    device float*           part_o   [[buffer(8)]],
    device float2*          part_ml  [[buffer(9)]],
    constant InkAttnParams& p        [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 ltid [[thread_position_in_threadgroup]],
    uint3 tgs  [[threads_per_threadgroup]])
{
    const uint kv_h   = tgid.x;
    const uint sp     = tgid.y;
    const uint t_tile = tgs.z;
    const uint t_base = tgid.z * t_tile;
    if (kv_h >= p.n_head_kv || sp >= p.n_splits || t_base >= p.T) return;

    const uint gqa_ratio  = p.n_head / p.n_head_kv;
    const uint lane       = ltid.x;
    const uint q_local    = ltid.y;
    const uint t_local    = ltid.z;
    const uint h          = kv_h * gqa_ratio + q_local;
    const uint t          = t_base + t_local;
    const bool active     = (q_local < gqa_ratio && h < p.n_head && t < p.T);
    const uint tg_threads = tgs.x * tgs.y * tgs.z;
    const uint tid        = (t_local * tgs.y + q_local) * tgs.x + lane;

    const uint t_last      = metal::min(p.T, t_base + t_tile) - 1u;
    const uint pos_q_first = p.pos_start + t_base;
    const uint pos_q_last  = p.pos_start + t_last;
    const uint tg_k_start  = (p.is_swa != 0u && (pos_q_first + 1u) > p.swa_window)
                                 ? (pos_q_first + 1u - p.swa_window) : 0u;
    const uint tg_k_end    = pos_q_last + 1u;
    const uint tg_total_k  = tg_k_end - tg_k_start;
    const uint chunk       = (tg_total_k + p.n_splits - 1u) / p.n_splits;
    const uint s_begin     = tg_k_start + sp * chunk;
    const uint s_end       = metal::min(tg_k_end, s_begin + chunk);

    const uint pos_q      = p.pos_start + t;
    const uint my_k_start = (p.is_swa != 0u && (pos_q + 1u) > p.swa_window)
                                ? (pos_q + 1u - p.swa_window) : 0u;
    const uint my_k_end   = pos_q + 1u;

    float4 q4 = float4(0.0f);
    float r_val = 0.0f;
    float m = -1e30f;
    float l = 0.0f;
    float4 acc = float4(0.0f);
    if (active) {
        const ulong q_off = (ulong(t) * ulong(p.n_head) + ulong(h)) * 128ul + ulong(lane) * 4ul;
        q4 = *(reinterpret_cast<const device float4*>(q_f32 + q_off));
        const ulong r_base = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.rel_len);
        r_val = (lane < p.rel_len) ? r_f32[r_base + ulong(lane)] : 0.0f;
        if (sp == 0u) {
            m = sinks[ulong(t) * ulong(p.n_head) + ulong(h)];
            l = 1.0f;
        }
    }

    threadgroup half sK[16][128];
    threadgroup half sV[16][128];

    const ulong kv_stride  = ulong(p.n_head_kv) * 128ul;
    const ulong kv_head_off = ulong(kv_h) * 128ul;
    const device char* k_head = k_cache + kv_head_off;
    const device char* v_head = v_cache + kv_head_off;

    for (uint tile_k = s_begin; tile_k < s_end; tile_k += 16u) {
        const uint tile_len   = metal::min(16u, s_end - tile_k);
        const uint total_vecs = tile_len * 32u;

        for (uint idx = tid; idx < total_vecs; idx += tg_threads) {
            const uint j      = idx >> 5u;
            const uint l4     = idx & 31u;
            const uint pos_k  = tile_k + j;
            const uint c_slot = (p.is_swa != 0u) ? (pos_k % p.k_cap) : pos_k;
            const ulong kv_off = ulong(c_slot) * kv_stride + ulong(l4) * 4ul;
            const ulong sc_idx = ulong(c_slot) * ulong(p.n_head_kv) + ulong(kv_h);
            const half ks = k_scales[sc_idx];
            const half vs = v_scales[sc_idx];
            *(reinterpret_cast<threadgroup half4*>(&sK[j][l4 * 4u])) =
                half4(*(reinterpret_cast<const device char4*>(k_head + kv_off))) * ks;
            *(reinterpret_cast<threadgroup half4*>(&sV[j][l4 * 4u])) =
                half4(*(reinterpret_cast<const device char4*>(v_head + kv_off))) * vs;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (active) {
            for (uint j = 0u; j < tile_len; ++j) {
                const uint pos_k = tile_k + j;
                if (pos_k < my_k_start || pos_k >= my_k_end) continue;

                const float4 k4 = float4(*(reinterpret_cast<const threadgroup half4*>(&sK[j][lane * 4u])));
                const float4 v4 = float4(*(reinterpret_cast<const threadgroup half4*>(&sV[j][lane * 4u])));

                float score = metal::simd_sum(metal::dot(q4, k4)) * p.scale;
                const uint dist = pos_q - pos_k;
                if (dist < p.rel_extent) {
                    const float rb = (lane < p.rel_len) ? rel_bias[dist * p.rel_len + lane] : 0.0f;
                    score += metal::simd_sum(r_val * rb);
                }

                if (l == 0.0f) {
                    m   = score;
                    acc = v4;
                    l   = 1.0f;
                } else if (score > m) {
                    const float alpha = metal::precise::exp(m - score);
                    acc = acc * alpha + v4;
                    l   = l * alpha + 1.0f;
                    m   = score;
                } else {
                    const float beta = metal::precise::exp(score - m);
                    acc = metal::fma(v4, beta, acc);
                    l  += beta;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (active) {
        const ulong ml_idx = (ulong(t) * ulong(p.n_head) + ulong(h)) * ulong(p.n_splits) + ulong(sp);
        *(reinterpret_cast<device float4*>(part_o + ml_idx * 128ul + ulong(lane) * 4ul)) = acc;
        if (lane == 0u) {
            part_ml[ml_idx] = float2(m, l);
        }
    }
}

// =============================================================================
// 21. Sprint Batch A3: 5-Layer IQ4_NL DFlash-2 Drafter (`Kryzern/ember-engine`)
//     - Dense IQ4_NL GEMV (`T < 8`) and 32x32 MMA GEMM (`T >= 8`)
//     - 2-tap grouped dynamic depthwise convolution (`ink_d2_grouped_conv_bf16`)
//     - Exact 2-stage Top-16 over full vocab (`ink_d2_topk16_stage1/2`)
//     - Rank-256 Q8_0 CandidateSelector sequential walk (`ink_d2_selector_walk`)
// =============================================================================

// Dense IQ4_NL decode GEMV (`T < 8`): Grid ((M+7)/8, T, 1), TG (128, 1, 1)
kernel void ink_iq4nl_gemv_bf16(
    const device bfloat*   x [[buffer(0)]],
    const device uchar*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint sub = lane >> 4u;
    const uint l16 = lane & 15u;
    const uint row = tgid.x * 8u + sg * 2u + sub;
    const uint t   = tgid.y;
    if (row >= p.M || t >= p.T) return;

    const uint  n_blk = p.K >> 5u;
    const device uchar*  wr = w + ulong(row) * ulong(n_blk) * 18ul;
    const device bfloat* xr = x + ulong(t) * ulong(p.K);

    float acc = 0.0f;
    for (uint b = l16; b < n_blk; b += 16u) {
        acc += ink_dot_iq4nl_blk_bf16_ora(wr + b * 18u, xr + b * 32u);
    }
    acc = ink_hw_sum(acc);
    if (l16 == 0u) {
        y[ulong(t) * ulong(p.M) + ulong(row)] = bfloat(acc);
    }
}

// Dense IQ4_NL 32x32 Apple7 MMA GEMM (`T >= 8`): BK = 32 == QK_IQ4_NL!
// Grid: ((M + 31) / 32, (T + 31) / 32, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void ink_iq4nl_gemm_bf16(
    const device bfloat*   x [[buffer(0)]],
    const device uchar*    w [[buffer(1)]],
    device bfloat*         y [[buffer(2)]],
    constant InkMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint m0 = tgid.x * 32u;
    const uint t0 = tgid.y * 32u;
    const uint sg_t = (sg >> 1u) * 16u;
    const uint sg_m = (sg & 1u) * 16u;
    const uint n_blk = p.K >> 5u;

    threadgroup InkMma32x32Shared sh;

    simdgroup_float8x8 acc[2][2];
    acc[0][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[0][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    acc[1][1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint ld_r = tid >> 2u;
    const uint ld_q = tid & 3u;
    const uint ld_c = ld_q * 8u;
    const bool x_in = (t0 + ld_r < p.T);
    const bool w_in = (m0 + ld_r < p.M);
    const device bfloat* x_base = x_in ? (x + ulong(t0 + ld_r) * ulong(p.K) + ulong(ld_c)) : nullptr;
    const device uchar*  w_base = w_in ? (w + ulong(m0 + ld_r) * ulong(n_blk) * 18ul) : nullptr;

    for (uint b = 0u; b < n_blk; ++b) {
        const uint k0 = b * 32u;
        if (x_in) {
            const device bfloat* xp = x_base + k0;
            const half4 v0 = half4(ink_ld_bf4(xp + 0u));
            const half4 v1 = half4(ink_ld_bf4(xp + 4u));
            sh.ab.sX[ld_r][ld_c + 0u] = v0.x; sh.ab.sX[ld_r][ld_c + 1u] = v0.y;
            sh.ab.sX[ld_r][ld_c + 2u] = v0.z; sh.ab.sX[ld_r][ld_c + 3u] = v0.w;
            sh.ab.sX[ld_r][ld_c + 4u] = v1.x; sh.ab.sX[ld_r][ld_c + 5u] = v1.y;
            sh.ab.sX[ld_r][ld_c + 6u] = v1.z; sh.ab.sX[ld_r][ld_c + 7u] = v1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sX[ld_r][ld_c + j] = half(0.0h);
        }
        if (w_in) {
            const device uchar* blk = w_base + b * 18u;
            const float d = float(ink_ld_half(blk));
            const uint is_hi = ld_q >> 1u;
            const uint q_off = (ld_q & 1u) * 8u;
            const uint sh_n  = is_hi * 4u;
            const device uchar* qs = blk + 2u + q_off;
            const uint q0 = ink_ld_u32_unaligned(qs + 0u) >> sh_n;
            const uint q1 = ink_ld_u32_unaligned(qs + 4u) >> sh_n;
            const half4 h0 = half4(ink_iq4nl_reg_f4(q0) * d);
            const half4 h1 = half4(ink_iq4nl_reg_f4(q1) * d);
            sh.ab.sW[ld_r][ld_c + 0u] = h0.x; sh.ab.sW[ld_r][ld_c + 1u] = h0.y;
            sh.ab.sW[ld_r][ld_c + 2u] = h0.z; sh.ab.sW[ld_r][ld_c + 3u] = h0.w;
            sh.ab.sW[ld_r][ld_c + 4u] = h1.x; sh.ab.sW[ld_r][ld_c + 5u] = h1.y;
            sh.ab.sW[ld_r][ld_c + 6u] = h1.z; sh.ab.sW[ld_r][ld_c + 7u] = h1.w;
        } else {
            #pragma unroll
            for (uint j = 0u; j < 8u; ++j) sh.ab.sW[ld_r][ld_c + j] = half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        ink_mma_32x32_k32_h(sh.ab.sX, sh.ab.sW, sg_t, sg_m, acc);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(acc[0][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 0u), false);
    simdgroup_store(acc[0][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 0u), false);
    simdgroup_store(acc[1][0], &sh.sOut[0][0], 36ul, ulong2(sg_m + 0u, sg_t + 8u), false);
    simdgroup_store(acc[1][1], &sh.sOut[0][0], 36ul, ulong2(sg_m + 8u, sg_t + 8u), false);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (t0 + ld_r < p.T) {
        device bfloat* yp = y + ulong(t0 + ld_r) * ulong(p.M) + ulong(m0 + ld_c);
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            if (m0 + ld_c + j < p.M) {
                yp[j] = bfloat(sh.sOut[ld_r][ld_c + j]);
            }
        }
    }
}

// 2-tap grouped dynamic depthwise conv across one DFlash-2 block [B, H]:
//   coeff:       [B, 2(side), 2(taps), H/16] BF16 (576 for H=2304)
//   base_kernel: [2(side), 2(taps), H]       F32
// Grid: ((H + 255) / 256, B, 1), TG: (256, 1, 1)
kernel void ink_d2_grouped_conv_bf16(
    const device bfloat*    x           [[buffer(0)]],
    const device bfloat*    coeff       [[buffer(1)]],
    const device float*     base_kernel [[buffer(2)]],
    device bfloat*          out         [[buffer(3)]],
    constant InkD2ConvParams& p         [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.H || r >= p.B) return;

    const uint groups   = p.H >> 4u; // 144 for H=2304
    const uint proj_out = groups * 4u;
    const uint g        = c >> 4u;

    const device float*  base0 = base_kernel + ulong(p.side * 2u) * ulong(p.H);
    const device float*  base1 = base0 + ulong(p.H);
    const device bfloat* cf0   = coeff + ulong(r) * ulong(proj_out) + ulong(p.side * 2u * groups);
    const device bfloat* cf1   = cf0 + ulong(groups);

    const ulong idx = ulong(r) * ulong(p.H) + ulong(c);
    float v = (base0[c] + float(cf0[g])) * float(x[idx]);
    if (r >= 1u) {
        v = metal::fma(base1[c] + float(cf1[g]), float(x[idx - ulong(p.H)]), v);
    }
    if (p.add_to_out != 0u) {
        out[idx] = bfloat(float(out[idx]) + v);
    } else {
        out[idx] = bfloat(v);
    }
}

// Stage 1: Exact per-block top-16 over `n_vocab` across 128 blocks per row.
// Grid: (128, K, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_d2_topk16_stage1(
    const device float*       logits   [[buffer(0)]],
    device uint*              blk_ids  [[buffer(1)]],
    device float*             blk_vals [[buffer(2)]],
    constant InkD2TopkParams& p        [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x;
    const uint row = tgid.y;
    if (row >= p.K || blk >= 128u) return;

    const device float* row_l = logits + ulong(row) * ulong(p.row_stride);
    const uint chunk = (p.n_vocab + 127u) / 128u;
    const uint lo    = blk * chunk;
    const uint hi    = metal::min(lo + chunk, p.n_vocab);

    float lv[8];
    uint  li[8];
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        lv[j] = -1e30f;
        li[j] = 0u;
    }

    for (uint i = lo + tid; i < hi; i += 256u) {
        const float v = row_l[i];
        if (v > lv[7]) {
            uint slot = 7u;
            #pragma unroll
            for (int j = 6; j >= 0; --j) {
                if (v > lv[j]) {
                    lv[j + 1] = lv[j];
                    li[j + 1] = li[j];
                    slot = uint(j);
                }
            }
            lv[slot] = v;
            li[slot] = i;
        }
    }

    threadgroup float sv[2048];
    threadgroup uint  si[2048];
    threadgroup float wtop_v[128];
    threadgroup uint  wtop_i[128];

    const uint woff = sg * 256u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        sv[woff + lane * 8u + j] = lv[j];
        si[woff + lane * 8u + j] = li[j];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < 16u; ++k) {
        float bv = -1e30f;
        uint  bi = woff + lane * 8u;
        #pragma unroll
        for (uint j = 0u; j < 8u; ++j) {
            const uint idx = woff + lane * 8u + j;
            const float v  = sv[idx];
            if (v > bv) {
                bv = v;
                bi = idx;
            }
        }
        const float smax = metal::simd_max(bv);
        const uint  win  = metal::simd_min((bv == smax) ? bi : 0xFFFFFFFFu);
        if (lane == 0u) {
            wtop_v[sg * 16u + k] = smax;
            wtop_i[sg * 16u + k] = (win < 2048u) ? si[win] : 0u;
            if (win < 2048u) sv[win] = -1e30f;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        device uint*  oi = blk_ids  + (ulong(row) * 128ul + ulong(blk)) * 16ul;
        device float* ov = blk_vals + (ulong(row) * 128ul + ulong(blk)) * 16ul;
        float tv[4];
        uint  ti[4];
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            tv[j] = wtop_v[lane + 32u * j];
            ti[j] = wtop_i[lane + 32u * j];
        }
        for (uint k = 0u; k < 16u; ++k) {
            float bv = -1e30f;
            uint  bj = 0u;
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                if (tv[j] > bv) {
                    bv = tv[j];
                    bj = j;
                }
            }
            const float smax  = metal::simd_max(bv);
            const uint  wlane = metal::simd_min((bv == smax) ? lane : 0xFFFFFFFFu);
            const uint  wid   = metal::simd_broadcast(ti[bj], ushort(wlane & 31u));
            if (lane == 0u) {
                ov[k] = smax;
                oi[k] = wid;
            }
            if (lane == wlane) {
                tv[bj] = -1e30f;
            }
        }
    }
}

// Stage 2: Merge 128 * 16 = 2048 block candidates -> exact global top-16 per row.
// Grid: (K, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ink_d2_topk16_stage2(
    const device uint*        blk_ids  [[buffer(0)]],
    const device float*       blk_vals [[buffer(1)]],
    device uint*              out_ids  [[buffer(2)]],
    device float*             out_vals [[buffer(3)]],
    constant InkD2TopkParams& p        [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.K) return;
    const uint N = 2048u;
    const device uint*  bi = blk_ids  + ulong(row) * ulong(N);
    const device float* bv = blk_vals + ulong(row) * ulong(N);

    threadgroup float sv[2048];
    threadgroup uint  si[2048];
    for (uint i = tid; i < N; i += 256u) {
        sv[i] = bv[i];
        si[i] = bi[i];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    threadgroup float wv[8];
    threadgroup uint  wi[8];

    for (uint k = 0u; k < 16u; ++k) {
        float lv = -1e30f;
        uint  li = 0xFFFFFFFFu;
        for (uint i = tid; i < N; i += 256u) {
            if (sv[i] > lv) {
                lv = sv[i];
                li = i;
            }
        }
        const float smax = metal::simd_max(lv);
        const uint  sidx = metal::simd_min((lv == smax) ? li : 0xFFFFFFFFu);
        if (lane == 0u) {
            wv[sg] = smax;
            wi[sg] = sidx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) {
            float gbest = -1e30f;
            uint  gidx  = 0u;
            for (uint s = 0u; s < 8u; ++s) {
                if (wv[s] > gbest || (wv[s] == gbest && wi[s] < gidx)) {
                    gbest = wv[s];
                    gidx  = wi[s];
                }
            }
            out_vals[row * 16u + k] = gbest;
            out_ids[row * 16u + k]  = (gidx < N) ? si[gidx] : 0u;
            if (gidx < N) sv[gidx] = -1e30f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

static inline float ink_d2_q8_elem(const device uchar* row_ptr, uint col) {
    const uint blk = col >> 5u;
    const uint sub = col & 31u;
    const device uchar* b = row_ptr + blk * 34u;
    const float d = float(ink_ld_half(b));
    const char  q = reinterpret_cast<const device char*>(b + 2u)[sub];
    return d * float(q);
}

static inline float ink_d2_splitmix_u01(ulong x) {
    x += 0x9e3779b97f4a7c15ul;
    x = (x ^ (x >> 30u)) * 0xbf58476d1ce4e5b9ul;
    x = (x ^ (x >> 27u)) * 0x94d049bb133111ebul;
    x = x ^ (x >> 31u);
    return (float(x >> 40u) + 0.5f) * (1.0f / 16777216.0f);
}

// Sequential rank-256 CandidateSelector walk over `K` draft slots:
//   - 16 simdgroups (512 threads), 1 simdgroup per top-16 candidate `c = 0..15`
//   - Scores `unary_softcap(unary) + dot(pred_cb[prev] * h_proj[s], succ_cb[cand])`
//   - Outputs `out_drafts[K]`, `out_conf[K]`, `out_q_ids[K*16]`, `out_q_probs[K*16]`
// Grid: (1, 1, 1), TG: (512, 1, 1)
[[max_total_threads_per_threadgroup(512)]]
kernel void ink_d2_selector_walk(
    const device uint*             cand_ids    [[buffer(0)]],
    const device float*            unary_vals  [[buffer(1)]],
    const device bfloat*           h_proj      [[buffer(2)]],
    const device uchar*            pred_cb     [[buffer(3)]],
    const device uchar*            succ_cb     [[buffer(4)]],
    device uint*                   out_drafts  [[buffer(5)]],
    device float*                  out_conf    [[buffer(6)]],
    device uint*                   out_q_ids   [[buffer(7)]],
    device float*                  out_q_probs [[buffer(8)]],
    constant InkD2SelectorParams&  p           [[buffer(9)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint  c     = sg; // 0..15
    const ulong cb_rb = ulong(p.rank >> 5u) * 34ul; // 272 bytes for rank=256

    threadgroup uint  s_prev;
    threadgroup float s_scores[16];
    threadgroup float s_probs[16];
    if (tid == 0u) {
        s_prev = p.anchor_tok;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const bool  stochastic = (p.use_sampling != 0u) && (p.temperature > 0.0f);
    const float inv_t      = stochastic ? (1.0f / metal::max(p.temperature, 1e-5f)) : 1.0f;

    for (uint s = 0u; s < p.K; ++s) {
        const uint prev = s_prev;
        const uint cid  = cand_ids[s * 16u + c];
        const device uchar*  p_row = pred_cb + ulong(prev) * cb_rb;
        const device uchar*  s_row = succ_cb + ulong(cid)  * cb_rb;
        const device bfloat* hp    = h_proj  + ulong(s) * ulong(p.rank);

        float dot = 0.0f;
        for (uint r = lane; r < p.rank; r += 32u) {
            dot = metal::fma(ink_d2_q8_elem(p_row, r) * float(hp[r]), ink_d2_q8_elem(s_row, r), dot);
        }
        dot = metal::simd_sum(dot);

        if (lane == 0u) {
            const float unary = ink_apply_softcap(unary_vals[s * 16u + c], p.unary_softcap);
            s_scores[c] = unary + dot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float mx = -1e30f;
            float bv = -1e30f;
            uint  bc = 0u;
            for (uint j = 0u; j < 16u; ++j) {
                mx = metal::max(mx, s_scores[j]);
                if (s_scores[j] > bv) {
                    bv = s_scores[j];
                    bc = j;
                }
            }

            float sum = 0.0f;
            for (uint j = 0u; j < 16u; ++j) {
                sum += metal::precise::exp((s_scores[j] - mx) * inv_t);
            }
            const float inv_sum = (sum > 0.0f) ? (1.0f / sum) : 0.0f;

            uint  win_c = bc;
            float conf  = metal::clamp(metal::precise::exp((bv - mx) * inv_t) * inv_sum, 0.0f, 1.0f);

            if (stochastic) {
                for (uint j = 0u; j < 16u; ++j) {
                    s_probs[j] = metal::precise::exp((s_scores[j] - mx) * inv_t) * inv_sum;
                }
                if (p.min_p > 0.0f && p.min_p < 1.0f) {
                    const float qmax = s_probs[bc];
                    float keep_sum = 0.0f;
                    for (uint j = 0u; j < 16u; ++j) {
                        if (s_probs[j] < p.min_p * qmax) s_probs[j] = 0.0f;
                        keep_sum += s_probs[j];
                    }
                    if (keep_sum > 0.0f) {
                        const float inv_k = 1.0f / keep_sum;
                        for (uint j = 0u; j < 16u; ++j) s_probs[j] *= inv_k;
                    }
                }
                const float u = ink_d2_splitmix_u01(p.seed ^ (ulong(s) * 0x517cc1b727220a95ul));
                float cdf_sum = 0.0f;
                for (uint j = 0u; j < 16u; ++j) cdf_sum += s_probs[j];
                const float cutoff = u * cdf_sum;
                float acc = 0.0f;
                uint last_nonzero = bc;
                for (uint j = 0u; j < 16u; ++j) {
                    if (s_probs[j] > 0.0f) last_nonzero = j;
                    acc += s_probs[j];
                    if (cutoff <= acc && s_probs[j] > 0.0f) {
                        win_c = j;
                        break;
                    }
                    if (j == 15u) win_c = last_nonzero;
                }
                conf = s_probs[win_c];
            } else {
                for (uint j = 0u; j < 16u; ++j) s_probs[j] = 0.0f;
                s_probs[bc] = 1.0f;
            }

            const uint win = cand_ids[s * 16u + win_c];
            s_prev = win;
            out_drafts[s] = win;
            out_conf[s]   = conf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid < 16u) {
            out_q_ids[s * 16u + tid]   = cand_ids[s * 16u + tid];
            out_q_probs[s * 16u + tid] = s_probs[tid];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}
