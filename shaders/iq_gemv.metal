// =============================================================================
// iq_gemv.metal — Native Apple Silicon Metal 3.1 / 4.0 GEMV & MMA GEMM Suite
// for GGML Superblock Quantization Formats (QK_K = 256):
//   - Q5_K    (type 13, 176 B)
//   - IQ4_XS  (type 23, 136 B)
//   - IQ3_S   (type 21, 110 B)
//   - IQ3_XXS (type 18,  98 B)
//   - IQ2_S   (type 22,  82 B)
//   - IQ2_XS  (type 17,  74 B)
//   - IQ2_XXS (type 16,  66 B)
//   - IQ1_M   (type 29,  56 B)
//   - Q6_K    (type 14, 210 B)
//
// Roofline-tuned for Apple7+ (M1 Pro G13 / M2 / M3 / M4) using ggml_fast16 + XT_h16:
//   - Half-warp (`l16 = lane & 15`, `sub_id = lane >> 4`, 4-cycle XOR reduction) with 2x L1 x-broadcast:
//       * T=1 (`NR=4`/half-warp = 8 rows/SG): `TG=64` (16 rows/TG, 0 B LUT, 0 barriers) for Q5_K/IQ4_XS/Q6_K,
//         `TG=128` (32 rows/TG, 2x LUT amortization) for IQ3_S/IQ3_XXS/IQ2_XS/IQ2_XXS/IQ1_M,
//         `TG=256` (64 rows/TG) for IQ2_S (16.5 KB `half4[2048]` LUT)
//       * T=2..4 (`NR=2`/half-warp = 4 rows/SG): halves live header + accumulator registers vs NR=4
//         (`TG=64` -> 8 rows/TG for non-LUT, `TG=128` -> 16 rows/TG, `TG=256` -> 32 rows/TG for IQ2_S)
//   - Cooperative per-TG `threadgroup half4` grid LUTs + 128 B `tg_sxor[16]` + 1-cycle `popcount` signs
//   - Mixed-precision `fma(float4(w_h4), x_f4, acc)` with full 24-bit FP32 accumulation (<1e-5 parity)
//   - Zero-conversion subnormal FP16 unpack in T=1 for `IQ1_M`, `Q5_K`, `Q6_K`, and `-ffast-math`-safe
//     bit-exact `0x54005400u` (`64.0h`) zero-conversion `IQ1_M` unpack in `T=2..4` / `XT_h16` / MMA
//   - Compile-time specialized `t1`, `t2`/`t2_xt`, `t3`/`t3_xt`, `t4`/`t4_xt` streaming micro-tiles
//     (ZERO local-array stack spills across B=1..4 for both projections and lm_head!)
//   - Hybrid Apple7 Hardware MMA `smallb` / `lm_head_batch` with column-major non-transposed `sW`:
//       * 1-SG (`TG=32`, BN=32, 0 B LUT, `simdgroup_barrier` only -> 9 TGs/core) for L1-hot IQ2_XXS/IQ2_XS/IQ1_M
//       * 4-SG (`TG=128`, BN=64, `tg_lut`) for IQ3_XXS/IQ3_S/IQ2_S/IQ4_XS/Q5_K/Q6_K
//   - 4-SG (`TG=128`, 0 B LUT -> 4 TGs/core) `gemm_prefill` for full Apple7 MMA compute throughput
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Parameter & Codebook Table Structs
// =============================================================================

struct IqGemvParams {
    uint  M;           // output rows
    uint  N;           // input cols (multiple of 256)
    uint  B;           // batch / tokens
    uint  out_f32;     // optional flag
    float logit_scale; // applied when != 0.0f && != 1.0f (lm_head kernels)
    float softcap;     // applied when > 0.0f: softcap * tanh(val / softcap)
    uint  pad0;
    uint  pad1;
};

struct IqShortlistParams {
    uint  B;           // batch / tokens (1..16)
    uint  N;           // input cols (multiple of 256)
    uint  m_active;    // number of 16-row tiles in tile_ids
    uint  valid_vocab; // valid vocab entries (rows >= valid_vocab emit -INFINITY)
    float logit_scale; // applied when != 0.0f && != 1.0f
    float softcap;     // applied when > 0.0f: softcap * tanh(val / softcap)
    uint  pad0;
    uint  pad1;
};

// Packed 21,504-byte (21.0 KB) GPU lookup buffer uploaded once on engine load.
// Layout matches `gguf::build_iq_tables_gpu_bytes()` byte-for-byte.
struct IqTables {
    uint2  iq2xxs_grid[256];  // offset     0, size 2048 B (512 uints)
    uint2  iq2xs_grid[512];   // offset  2048, size 4096 B (1024 uints)
    uint2  iq2s_grid[1024];   // offset  6144, size 8192 B (2048 uints)
    uint   iq3xxs_grid[256];  // offset 14336, size 1024 B
    uint   iq3s_grid[512];    // offset 15360, size 2048 B
    ushort iq1s_grid[2048];   // offset 17408, size 4096 B (8 x 2-bit codes: 0=-1, 1=0, 2=+1)
};

constant half iq_kvalues_iq4nl_h[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

constant uint IQ_FMT_Q5K    = 0u;
constant uint IQ_FMT_IQ4XS  = 1u;
constant uint IQ_FMT_IQ3S   = 2u;
constant uint IQ_FMT_IQ3XXS = 3u;
constant uint IQ_FMT_IQ2S   = 4u;
constant uint IQ_FMT_IQ2XS  = 5u;
constant uint IQ_FMT_IQ2XXS = 6u;
constant uint IQ_FMT_IQ1M   = 7u;
constant uint IQ_FMT_Q6K    = 8u;

static inline uint iq_block_bytes(uint fmt) {
    if (fmt == IQ_FMT_Q5K)    return 176u;
    if (fmt == IQ_FMT_IQ4XS)  return 136u;
    if (fmt == IQ_FMT_IQ3S)   return 110u;
    if (fmt == IQ_FMT_IQ3XXS) return  98u;
    if (fmt == IQ_FMT_IQ2S)   return  82u;
    if (fmt == IQ_FMT_IQ2XS)  return  74u;
    if (fmt == IQ_FMT_IQ2XXS) return  66u;
    if (fmt == IQ_FMT_IQ1M)   return  56u;
    return 210u; // IQ_FMT_Q6K
}

// =============================================================================
// Alignment-Safe Loads, Fast Sign-XOR & Mixed-Precision FMA Primitives
// =============================================================================

static inline ushort iq_ld_u16(const device uchar* p) {
    return *(reinterpret_cast<const device ushort*>(p));
}

static inline half iq_ld_half(const device uchar* p) {
    return as_type<half>(iq_ld_u16(p));
}

static inline ushort2 iq_ld_u16x2(const device uchar* p) {
    return ushort2(*(reinterpret_cast<const device packed_ushort2*>(p)));
}

static inline uint iq_ld_u32_unaligned(const device uchar* p) {
    const ushort2 v = iq_ld_u16x2(p);
    return uint(v.x) | (uint(v.y) << 16u);
}

static inline uint iq_parity_signs(uint s7) {
    return s7 | ((metal::popcount(s7) & 1u) << 7u);
}

static inline half4 iq_sxor_h4(half4 v, uint snib, const threadgroup ushort4* sxor) {
    return as_type<half4>(as_type<ushort4>(v) ^ sxor[snib]);
}

// Zero-conversion, `-ffast-math`-safe IQ1_M 4-weight unpack (`dm = -65.125h` or `-64.875h`).
// 0x5400 = 64.0h (ULP = 0.0625h), so `64.0h + {0, 1, 2} + dm` is 100% bit-exact in FP16!
static inline half4 iq_iq1_h4(uint p, uint sh, half dm) {
    const uint q = p >> sh;
    const half2 w02 = as_type<half2>(((q << 4u) & 0x0030u) | ((q << 16u) & 0x00300000u) | 0x54005400u) + half2(dm);
    const half2 w13 = as_type<half2>(((q << 2u) & 0x0030u) | ((q << 14u) & 0x00300000u) | 0x54005400u) + half2(dm);
    return half4(w02.x, w13.x, w02.y, w13.y);
}

static inline float iq_hw_sum(float v) {
    v += metal::simd_shuffle_xor(v, ushort(1));
    v += metal::simd_shuffle_xor(v, ushort(2));
    v += metal::simd_shuffle_xor(v, ushort(4));
    v += metal::simd_shuffle_xor(v, ushort(8));
    return v;
}

static inline float2 iq_hw_sum2(float2 v) {
    return float2(iq_hw_sum(v.x), iq_hw_sum(v.y));
}

static inline float3 iq_hw_sum3(float3 v) {
    return float3(iq_hw_sum(v.x), iq_hw_sum(v.y), iq_hw_sum(v.z));
}

static inline float4 iq_hw_sum4(float4 v) {
    return float4(iq_hw_sum(v.x), iq_hw_sum(v.y), iq_hw_sum(v.z), iq_hw_sum(v.w));
}

static inline float iq_dot4_subnorm_f32(uint g, uint s4, float4 xv, float acc) {
    const uint smx = ((s4 &  5u) * 0x20008000u) & 0x80008000u;
    const uint smy = ((s4 & 10u) * 0x10004000u) & 0x80008000u;
    const half2 w02 = as_type<half2>((g        & 0x00FF00FFu) | smx);
    const half2 w13 = as_type<half2>(((g >> 8u) & 0x00FF00FFu) | smy);
    acc = metal::fma(float(w02.x), xv.x, acc);
    acc = metal::fma(float(w13.x), xv.y, acc);
    acc = metal::fma(float(w02.y), xv.z, acc);
    acc = metal::fma(float(w13.y), xv.w, acc);
    return acc;
}

static inline float iq_dot8_iq1_subnorm(ushort g16, float4 x0, float4 x1, float acc) {
    const uint g = uint(g16);
    const half2 c02 = as_type<half2>((g & 0x0003u)          | ((g & 0x0030u) << 12u));
    const half2 c13 = as_type<half2>(((g >> 2u) & 0x0003u)  | ((g & 0x00C0u) << 10u));
    const half2 c46 = as_type<half2>(((g >> 8u) & 0x0003u)  | ((g & 0x3000u) <<  4u));
    const half2 c57 = as_type<half2>(((g >> 10u) & 0x0003u) | ((g & 0xC000u) <<  2u));
    acc = metal::fma(float(c02.x), x0.x, acc);
    acc = metal::fma(float(c13.x), x0.y, acc);
    acc = metal::fma(float(c02.y), x0.z, acc);
    acc = metal::fma(float(c13.y), x0.w, acc);
    acc = metal::fma(float(c46.x), x1.x, acc);
    acc = metal::fma(float(c57.x), x1.y, acc);
    acc = metal::fma(float(c46.y), x1.z, acc);
    acc = metal::fma(float(c57.y), x1.w, acc);
    return acc;
}

static inline float4 iq_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16u),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16u),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

static inline float4 iq_ld_bf4(const device bfloat* p) {
    const uint2 u2 = *(reinterpret_cast<const device uint2*>(p));
    return iq_bf4_to_f4(u2);
}

static inline half4 iq_bf4_u2_to_half4(uint2 u2) {
    return half4(
        half(as_type<float>(u2.x << 16u)),
        half(as_type<float>(u2.x & 0xFFFF0000u)),
        half(as_type<float>(u2.y << 16u)),
        half(as_type<float>(u2.y & 0xFFFF0000u))
    );
}

static inline float iq_apply_logit_post(float val, float logit_scale, float softcap) {
    if (logit_scale != 0.0f && logit_scale != 1.0f) {
        val *= logit_scale;
    }
    if (softcap > 0.0f) {
        val = softcap * metal::precise::tanh(metal::clamp(val / softcap, -20.0f, 20.0f));
    }
    return val;
}

static inline float iq_dot4_h4f4(
    half4 w0, float4 x0, half4 w1, float4 x1,
    half4 w2, float4 x2, half4 w3, float4 x3)
{
    float4 acc = float4(w0) * x0;
    acc = metal::fma(float4(w1), x1, acc);
    acc = metal::fma(float4(w2), x2, acc);
    acc = metal::fma(float4(w3), x3, acc);
    return (acc.x + acc.y) + (acc.z + acc.w);
}

static inline void iq_store4_h4_col(half4 w, threadgroup half* dst, uint stride) {
    dst[0u * stride] = w.x;
    dst[1u * stride] = w.y;
    dst[2u * stride] = w.z;
    dst[3u * stride] = w.w;
}

// Subnormal FP16 dequant for 0 B LUT 4-TG/core prefill GEMM (`scale_24 = scale * 16777216.0f`).
static inline void iq_dequant4_u32_signed_col(
    uint g, uint s4, float scale_24, threadgroup half* dst, uint stride)
{
    const uint smx = ((s4 &  5u) * 0x20008000u) & 0x80008000u;
    const uint smy = ((s4 & 10u) * 0x10004000u) & 0x80008000u;
    const half2 w02 = as_type<half2>((g        & 0x00FF00FFu) | smx);
    const half2 w13 = as_type<half2>(((g >> 8) & 0x00FF00FFu) | smy);
    dst[0u * stride] = half(float(w02.x) * scale_24);
    dst[1u * stride] = half(float(w13.x) * scale_24);
    dst[2u * stride] = half(float(w02.y) * scale_24);
    dst[3u * stride] = half(float(w13.y) * scale_24);
}

// =============================================================================
// ORA FP16-Magic + Register-Only IQ4_NL LUT + UZU High-Nibble Helpers
//   - `OraLLMCompress/ora-vllm` 8566afb: 3-op `0x6400` FP16-magic unpack + `odd_scale`
//   - Register-only `IQ4_NL` 16-entry LUT (zero constant-cache serialization on Apple7)
//   - `trymirai/uzu` 12debca3: branchless `0x54005400u` high-nibble + `0x64006400u` low-nibble unpack
// =============================================================================

static inline uint iq4nl_u8_biased(uint q) {
    // Biased by +128: {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113} + 128
    const uint w_lo = metal::select(0x3F2D1801u, 0x766A5D4Fu, (q & 4u) != 0u);
    const uint w_hi = metal::select(0xA6998D81u, 0xF1D9C5B5u, (q & 4u) != 0u);
    const uint w    = metal::select(w_lo, w_hi, (q & 8u) != 0u);
    return (w >> ((q & 3u) << 3u)) & 0xFFu;
}

// Register-only 4-weight IQ4_NL LUT decode from 4 low-nibble bytes in `uint q4` (0-ULP bit-exact).
static inline half4 iq4nl_reg_lut_h4(uint q4) {
    const uint u0 = iq4nl_u8_biased( q4        & 0xFu);
    const uint u1 = iq4nl_u8_biased((q4 >>  8u) & 0xFu);
    const uint u2 = iq4nl_u8_biased((q4 >> 16u) & 0xFu);
    const uint u3 = iq4nl_u8_biased( q4 >> 24u);
    const half2 bias = half2(1152.0h); // 1024.0h + 128.0h
    const half2 v02 = as_type<half2>(u0 | (u2 << 16u) | 0x64006400u) - bias;
    const half2 v13 = as_type<half2>(u1 | (u3 << 16u) | 0x64006400u) - bias;
    return half4(v02.x, v13.x, v02.y, v13.y);
}

// 3-op FP16-magic odd scale (`OraLLMCompress/ora-vllm` 8566afb `iq3s_f16::odd_scale`):
// `s2 * 0x10001u + 0x64016401u - 1024.0h` -> exact `half2(1 + 2 * sc_nib)` for sc_nib in 0..15.
static inline half2 iq_odd_scale_h2(uint sc_nib) {
    const uint s2 = sc_nib << 1u;
    return as_type<half2>(s2 * 0x10001u + 0x64016401u) - half2(1024.0h);
}

// 3-op `0x6400`/`0x5C00`/`0x5800` FP16-magic scaled unpack (`OraLLMCompress/ora-vllm` 8566afb):
// Direct normal FP16 unpack -> sign XOR -> `half2` scale multiply (zero subnormal FTZ, zero FP32 roundtrip).
// `SCALE_SHIFT`: 0 => *1.0h (0x6400, 1024h), 2 => *0.25h (0x5C00, 256h), 3 => *0.125h (0x5800, 128h).
// Folding 0.25h/0.125h into the magic exponent removes one multiply AND prevents Apple7 FP16 FTZ on small `d`.
template <uint SCALE_SHIFT = 0u>
static inline void iq_dequant4_u32_signed_col_ora(
    uint g, uint s4, half2 scale_h2, threadgroup half* dst, uint stride)
{
    const uint smx = ((s4 &  5u) * 0x20008000u) & 0x80008000u;
    const uint smy = ((s4 & 10u) * 0x10004000u) & 0x80008000u;
    const uint  magic = (SCALE_SHIFT == 3u) ? 0x58005800u : ((SCALE_SHIFT == 2u) ? 0x5C005C00u : 0x64006400u);
    const half2 bias  = (SCALE_SHIFT == 3u) ? half2(128.0h) : ((SCALE_SHIFT == 2u) ? half2(256.0h) : half2(1024.0h));
    const half2 u02 = as_type<half2>(( g        & 0x00FF00FFu) | magic) - bias;
    const half2 u13 = as_type<half2>(((g >> 8u) & 0x00FF00FFu) | magic) - bias;
    const half2 w02 = as_type<half2>(as_type<uint>(u02) ^ smx) * scale_h2;
    const half2 w13 = as_type<half2>(as_type<uint>(u13) ^ smy) * scale_h2;
    dst[0u * stride] = w02.x;
    dst[1u * stride] = w13.x;
    dst[2u * stride] = w02.y;
    dst[3u * stride] = w13.y;
}

// Branchless UZU IEEE-754 half unpack for Q5_K (5-bit q in 0..31):
// `hi_nib == false`: `0x64006400u` (`1024.0h + q`);
// `hi_nib == true`:  `0x54005400u` (`64.0h + q_hi + 16*qh`, zero `>> 4` shift!).
static inline void iq_q5k_dequant4_col_uzu(
    uint ql, uint qh_sh, bool hi_nib, half2 dl2, half2 ml2, threadgroup half* dst, uint stride)
{
    half2 v02, v13;
    if (hi_nib) {
        const half2 bias = half2(64.0h);
        v02 = metal::fma(as_type<half2>(( ql        & 0x00F000F0u) | (( qh_sh        & 0x00010001u) << 8u) | 0x54005400u) - bias, dl2, ml2);
        v13 = metal::fma(as_type<half2>(((ql >> 8u) & 0x00F000F0u) | (((qh_sh >> 8u) & 0x00010001u) << 8u) | 0x54005400u) - bias, dl2, ml2);
    } else {
        const half2 bias = half2(1024.0h);
        v02 = metal::fma(as_type<half2>(( ql        & 0x000F000Fu) | (( qh_sh        & 0x00010001u) << 4u) | 0x64006400u) - bias, dl2, ml2);
        v13 = metal::fma(as_type<half2>(((ql >> 8u) & 0x000F000Fu) | (((qh_sh >> 8u) & 0x00010001u) << 4u) | 0x64006400u) - bias, dl2, ml2);
    }
    dst[0u * stride] = v02.x;
    dst[1u * stride] = v13.x;
    dst[2u * stride] = v02.y;
    dst[3u * stride] = v13.y;
}

// Branchless UZU IEEE-754 half unpack for Q6_K (6-bit q in 0..63, fuses -32.0h bias!):
// `hi_nib == false`: `0x64006400u - 1056.0h` = `q - 32.0h`;
// `hi_nib == true`:  `0x54005400u - 96.0h`   = `q - 32.0h` (zero `>> 4` shift!).
static inline void iq_q6k_dequant4_col_uzu(
    uint ql, uint qh_sh, bool hi_nib, half2 dl2, threadgroup half* dst, uint stride)
{
    half2 v02, v13;
    if (hi_nib) {
        const half2 bias = half2(96.0h);
        v02 = (as_type<half2>(( ql        & 0x00F000F0u) | (( qh_sh        & 0x00030003u) << 8u) | 0x54005400u) - bias) * dl2;
        v13 = (as_type<half2>(((ql >> 8u) & 0x00F000F0u) | (((qh_sh >> 8u) & 0x00030003u) << 8u) | 0x54005400u) - bias) * dl2;
    } else {
        const half2 bias = half2(1056.0h);
        v02 = (as_type<half2>(( ql        & 0x000F000Fu) | (( qh_sh        & 0x00030003u) << 4u) | 0x64006400u) - bias) * dl2;
        v13 = (as_type<half2>(((ql >> 8u) & 0x000F000Fu) | (((qh_sh >> 8u) & 0x00030003u) << 4u) | 0x64006400u) - bias) * dl2;
    }
    dst[0u * stride] = v02.x;
    dst[1u * stride] = v13.x;
    dst[2u * stride] = v02.y;
    dst[3u * stride] = v13.y;
}

static inline void iq_dequant8_iq1_col(
    ushort g16, float dl_24, float dl_bias, threadgroup half* dst, uint stride)
{
    const uint g = uint(g16);
    const half2 c02 = as_type<half2>((g & 0x0003u)         | ((g & 0x0030u) << 12u));
    const half2 c13 = as_type<half2>(((g >> 2u) & 0x0003u) | ((g & 0x00C0u) << 10u));
    const half2 c46 = as_type<half2>(((g >> 8u) & 0x0003u) | ((g & 0x3000u) <<  4u));
    const half2 c57 = as_type<half2>(((g >> 10u) & 0x0003u)| ((g & 0xC000u) <<  2u));
    dst[0u * stride] = half(metal::fma(float(c02.x), dl_24, dl_bias));
    dst[1u * stride] = half(metal::fma(float(c13.x), dl_24, dl_bias));
    dst[2u * stride] = half(metal::fma(float(c02.y), dl_24, dl_bias));
    dst[3u * stride] = half(metal::fma(float(c13.y), dl_24, dl_bias));
    dst[4u * stride] = half(metal::fma(float(c46.x), dl_24, dl_bias));
    dst[5u * stride] = half(metal::fma(float(c57.x), dl_24, dl_bias));
    dst[6u * stride] = half(metal::fma(float(c46.y), dl_24, dl_bias));
    dst[7u * stride] = half(metal::fma(float(c57.y), dl_24, dl_bias));
}

// =============================================================================
// Pre-Transpose Kernels (`XT_h16`):
//   - iq_transpose_x2: `[2, K]` BF16 -> `[K, 2]` clamped FP16 (`half2`)
//   - iq_transpose_x3: `[3, K]` BF16 -> `[K, 4]` clamped FP16 (`half4`, `.w=0`)
//   - iq_transpose_x4: `[4, K]` BF16 -> `[K, 4]` clamped FP16 (`half4`)
// Runs in ~1.5 us and keeps XT L1/L2-resident across multi-consumer projections.
// =============================================================================

kernel void iq_transpose_x2(
    const device bfloat* x  [[buffer(0)]],
    device half2*        xt [[buffer(1)]],
    constant uint&       K  [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= K) {
        return;
    }
    const float2 v = float2(float(x[tid]), float(x[K + tid]));
    xt[tid] = half2(metal::clamp(v, -65504.0f, 65504.0f));
}

kernel void iq_transpose_x3(
    const device bfloat* x  [[buffer(0)]],
    device half4*        xt [[buffer(1)]],
    constant uint&       K  [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= K) {
        return;
    }
    const float3 v = float3(
        float(x[tid]),
        float(x[K + tid]),
        float(x[2u * K + tid]));
    const half3 h = half3(metal::clamp(v, -65504.0f, 65504.0f));
    xt[tid] = half4(h.x, h.y, h.z, 0.0h);
}

kernel void iq_transpose_x4(
    const device bfloat* x  [[buffer(0)]],
    device half4*        xt [[buffer(1)]],
    constant uint&       K  [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= K) {
        return;
    }
    const float4 v = float4(
        float(x[tid]),
        float(x[K + tid]),
        float(x[2u * K + tid]),
        float(x[3u * K + tid]));
    xt[tid] = half4(metal::clamp(v, -65504.0f, 65504.0f));
}

// =============================================================================
// Unified Per-Format LUT Bundle (Zero-Cost Compile-Time Specialization)
// =============================================================================

struct IqLutRef {
    const threadgroup half4*   h4;
    const threadgroup uint*    u32;
    const threadgroup ushort*  u16;
    const threadgroup half*    h1;
    const threadgroup ushort4* sxor;
};

// =============================================================================
// Pre-Loaded 16-Element FP32 Activation Bundle for T=1 Decode
// =============================================================================

struct IqX16 {
    float4 x0, x1, x2, x3;
    float  sx01, sx23;
};

template <uint FMT>
static inline IqX16 iq_load_x16(const device bfloat* x, uint sb, uint l16) {
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const uint xb = sb * 32u + l16 * 2u;
    const uint4 u0 = x4[xb + 0u];
    const uint4 u1 = x4[xb + 1u];
    IqX16 r;
    r.x0 = iq_bf4_to_f4(u0.xy);
    r.x1 = iq_bf4_to_f4(u0.zw);
    r.x2 = iq_bf4_to_f4(u1.xy);
    r.x3 = iq_bf4_to_f4(u1.zw);
    if (FMT == IQ_FMT_Q5K || FMT == IQ_FMT_Q6K || FMT == IQ_FMT_IQ1M) {
        const float4 s01 = r.x0 + r.x1;
        const float4 s23 = r.x2 + r.x3;
        r.sx01 = (s01.x + s01.y) + (s01.z + s01.w);
        r.sx23 = (s23.x + s23.y) + (s23.z + s23.w);
    } else {
        r.sx01 = 0.0f;
        r.sx23 = 0.0f;
    }
    return r;
}

// =============================================================================
// 1. Per-Format 16-Weight FP32 Dot Product (`ggml_fast16`, T=1)
// =============================================================================

template <uint FMT, bool ORA_OPT = false>
static inline float iq_fast_dot16(
    const device uchar*     blk,
    uint                    l16,
    IqLutRef                lut,
    const device IqTables*  tbl,
    IqX16                   xv)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;

    if (FMT == IQ_FMT_IQ3S) {
        const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
        const float db = float(iq_ld_half(blk)) * float(1u + 2u * ((sc_b >> ((ib32 & 1u) * 4u)) & 0xFu));
        const uint qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
        const uint q4 = iq_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint sg = uint(iq_ld_u16(blk + 74u + l16 * 2u));
        return db * iq_dot4_h4f4(
            iq_sxor_h4(lut.h4[(q4 & 0xFFu)          | ((qh << 8u) & 256u)], sg & 0xFu,         lut.sxor), xv.x0,
            iq_sxor_h4(lut.h4[((q4 >> 8u)  & 0xFFu) | ((qh << 7u) & 256u)], (sg >> 4u) & 0xFu, lut.sxor), xv.x1,
            iq_sxor_h4(lut.h4[((q4 >> 16u) & 0xFFu) | ((qh << 6u) & 256u)], (sg >> 8u) & 0xFu, lut.sxor), xv.x2,
            iq_sxor_h4(lut.h4[(q4 >> 24u)           | ((qh << 5u) & 256u)], sg >> 12u,         lut.sxor), xv.x3);
    }

    if (FMT == IQ_FMT_IQ3XXS) {
        const uint aux = iq_ld_u32_unaligned(blk + 66u + ib32 * 4u);
        const float db = float(iq_ld_half(blk)) * (0.5f + float(aux >> 28u)) * 0.5f;
        const uint q4  = iq_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint a14 = aux >> (hi16 * 14u);
        const uint s0  = iq_parity_signs(a14 & 127u);
        const uint s1  = iq_parity_signs((a14 >> 7u) & 127u);
        return db * iq_dot4_h4f4(
            iq_sxor_h4(lut.h4[q4 & 0xFFu],          s0 & 0xFu, lut.sxor), xv.x0,
            iq_sxor_h4(lut.h4[(q4 >> 8u)  & 0xFFu], s0 >> 4u,  lut.sxor), xv.x1,
            iq_sxor_h4(lut.h4[(q4 >> 16u) & 0xFFu], s1 & 0xFu, lut.sxor), xv.x2,
            iq_sxor_h4(lut.h4[q4 >> 24u],           s1 >> 4u,  lut.sxor), xv.x3);
    }

    if (FMT == IQ_FMT_IQ2XS) {
        const uint sc_b = uint(blk[66u + ib32]);
        const float dl = float(iq_ld_half(blk)) * (0.5f + float((sc_b >> (hi16 * 4u)) & 0xFu)) * 0.25f;
        const uint q32 = iq_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint qa  = q32 & 0xFFFFu;
        const uint qb  = q32 >> 16u;
        const uint ia  = (qa & 511u) * 2u;
        const uint ib  = (qb & 511u) * 2u;
        const uint sa  = iq_parity_signs(qa >> 9u);
        const uint sb8 = iq_parity_signs(qb >> 9u);
        return dl * iq_dot4_h4f4(
            iq_sxor_h4(lut.h4[ia],      sa  & 0xFu, lut.sxor), xv.x0,
            iq_sxor_h4(lut.h4[ia + 1u], sa  >> 4u,  lut.sxor), xv.x1,
            iq_sxor_h4(lut.h4[ib],      sb8 & 0xFu, lut.sxor), xv.x2,
            iq_sxor_h4(lut.h4[ib + 1u], sb8 >> 4u,  lut.sxor), xv.x3);
    }

    if (FMT == IQ_FMT_IQ2XXS) {
        // 2 KB iq2xxs_grid stays 100% L1-hot on Apple7 -> 0 B TG LUT & 0 barriers beats TG LUT at T=1!
        const device uchar* p8 = blk + 2u + ib32 * 8u;
        const uint aux = iq_ld_u32_unaligned(p8 + 4u);
        const float db = (float(iq_ld_half(blk)) * 4194304.0f) * (0.5f + float(aux >> 28u));
        const uint q16 = uint(iq_ld_u16(p8 + hi16 * 2u));
        const uint a14 = aux >> (hi16 * 14u);
        const uint sa  = iq_parity_signs(a14 & 127u);
        const uint sb8 = iq_parity_signs((a14 >> 7u) & 127u);
        const uint2 g0 = tbl->iq2xxs_grid[q16 & 0xFFu];
        const uint2 g1 = tbl->iq2xxs_grid[q16 >> 8u];
        float acc = 0.0f;
        acc = iq_dot4_subnorm_f32(g0.x, sa,        xv.x0, acc);
        acc = iq_dot4_subnorm_f32(g0.y, sa  >> 4u, xv.x1, acc);
        acc = iq_dot4_subnorm_f32(g1.x, sb8,       xv.x2, acc);
        acc = iq_dot4_subnorm_f32(g1.y, sb8 >> 4u, xv.x3, acc);
        return db * acc;
    }

    if (FMT == IQ_FMT_IQ2S) {
        // Decode GEMV uses pre-unpacked `threadgroup half4 tg_lut[2048]` at TG=256 (+55% over device LUT).
        const uint sc_b = uint(blk[74u + ib32]);
        const float dl = float(iq_ld_half(blk)) * (0.5f + float((sc_b >> (hi16 * 4u)) & 0xFu)) * 0.25f;
        const uint qh  = uint(blk[66u + ib32]) >> (hi16 * 4u);
        const uint q16 = uint(iq_ld_u16(blk + 2u + l16 * 2u));
        const uint sg  = uint(iq_ld_u16(blk + 34u + l16 * 2u));
        const uint ia  = ((q16 & 0xFFu) | ((qh << 8u) & 0x300u)) * 2u;
        const uint ib  = ((q16 >> 8u)   | ((qh << 6u) & 0x300u)) * 2u;
        return dl * iq_dot4_h4f4(
            iq_sxor_h4(lut.h4[ia],      sg & 0xFu,         lut.sxor), xv.x0,
            iq_sxor_h4(lut.h4[ia + 1u], (sg >> 4u) & 0xFu, lut.sxor), xv.x1,
            iq_sxor_h4(lut.h4[ib],      (sg >> 8u) & 0xFu, lut.sxor), xv.x2,
            iq_sxor_h4(lut.h4[ib + 1u], sg >> 12u,         lut.sxor), xv.x3);
    }

    if (FMT == IQ_FMT_IQ1M) {
        const ushort4 sc = *(reinterpret_cast<const device ushort4*>(blk + 48u));
        const ushort d_bits = ushort((sc.x >> 12u)
                                   | ((sc.y >> 8u) & 0x00F0u)
                                   | ((sc.z >> 4u) & 0x0F00u)
                                   | (sc.w & 0xF000u));
        const uint sc_pair = uint(sc[ib32 >> 1u]);
        const float dl = float(as_type<half>(d_bits))
                       * float(2u * ((sc_pair >> (6u * (ib32 & 1u) + hi16 * 3u)) & 7u) + 1u);
        const uint qh_b = uint(blk[32u + l16]);
        const uint q16  = uint(iq_ld_u16(blk + l16 * 2u));
        const uint i0   = (q16 & 0xFFu) | ((qh_b << 8u) & 0x700u);
        const uint i1   = (q16 >> 8u)   | ((qh_b << 4u) & 0x700u);
        const float dm0 = ((qh_b & 0x08u) != 0u) ? -1.125f : -0.875f;
        const float dm1 = ((qh_b & 0x80u) != 0u) ? -1.125f : -0.875f;
        float acc = 0.0f;
        acc = iq_dot8_iq1_subnorm(lut.u16[i0], xv.x0, xv.x1, acc);
        acc = iq_dot8_iq1_subnorm(lut.u16[i1], xv.x2, xv.x3, acc);
        return dl * metal::fma(16777216.0f, acc, metal::fma(dm0, xv.sx01, dm1 * xv.sx23));
    }

    if (FMT == IQ_FMT_IQ4XS) {
        const uint scales_h = uint(iq_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (ib32 >> 1u)]) >> (4u * (ib32 & 1u))) & 0xFu)
                      | (((scales_h >> (2u * ib32)) & 3u) << 4u);
        const float dl = float(iq_ld_half(blk)) * float(int(ls) - 32);
        const uint sh = hi16 * 4u;
        const device uint* qs = reinterpret_cast<const device uint*>(blk + 8u + ib32 * 16u);
        if (ORA_OPT) {
            const half4 w0 = iq4nl_reg_lut_h4((qs[0] >> sh) & 0x0F0F0F0Fu);
            const half4 w1 = iq4nl_reg_lut_h4((qs[1] >> sh) & 0x0F0F0F0Fu);
            const half4 w2 = iq4nl_reg_lut_h4((qs[2] >> sh) & 0x0F0F0F0Fu);
            const half4 w3 = iq4nl_reg_lut_h4((qs[3] >> sh) & 0x0F0F0F0Fu);
            return dl * iq_dot4_h4f4(w0, xv.x0, w1, xv.x1, w2, xv.x2, w3, xv.x3);
        }
        const uchar4 b0 = as_type<uchar4>((qs[0] >> sh) & 0x0F0F0F0Fu);
        const uchar4 b1 = as_type<uchar4>((qs[1] >> sh) & 0x0F0F0F0Fu);
        const uchar4 b2 = as_type<uchar4>((qs[2] >> sh) & 0x0F0F0F0Fu);
        const uchar4 b3 = as_type<uchar4>((qs[3] >> sh) & 0x0F0F0F0Fu);
        const half4 w0 = half4(iq_kvalues_iq4nl_h[b0.x], iq_kvalues_iq4nl_h[b0.y], iq_kvalues_iq4nl_h[b0.z], iq_kvalues_iq4nl_h[b0.w]);
        const half4 w1 = half4(iq_kvalues_iq4nl_h[b1.x], iq_kvalues_iq4nl_h[b1.y], iq_kvalues_iq4nl_h[b1.z], iq_kvalues_iq4nl_h[b1.w]);
        const half4 w2 = half4(iq_kvalues_iq4nl_h[b2.x], iq_kvalues_iq4nl_h[b2.y], iq_kvalues_iq4nl_h[b2.z], iq_kvalues_iq4nl_h[b2.w]);
        const half4 w3 = half4(iq_kvalues_iq4nl_h[b3.x], iq_kvalues_iq4nl_h[b3.y], iq_kvalues_iq4nl_h[b3.z], iq_kvalues_iq4nl_h[b3.w]);
        return dl * iq_dot4_h4f4(w0, xv.x0, w1, xv.x1, w2, xv.x2, w3, xv.x3);
    }

    if (FMT == IQ_FMT_Q5K) {
        const half2 dm = *(reinterpret_cast<const device half2*>(blk));
        const float d = float(dm.x), dmin = float(dm.y);
        uint sc, mn;
        if (ib32 < 4u) {
            sc = uint(blk[4u + ib32]) & 63u;
            mn = uint(blk[8u + ib32]) & 63u;
        } else {
            sc = (uint(blk[8u + ib32]) & 0x0Fu) | ((uint(blk[ib32]) >> 6u) << 4u);
            mn = (uint(blk[8u + ib32]) >> 4u)   | ((uint(blk[4u + ib32]) >> 6u) << 4u);
        }
        const float dl = (d * 16777216.0f) * float(sc);
        const float ml = -dmin * float(mn);
        const uint ql_sh = (ib32 & 1u) * 4u;
        const uint off   = hi16 * 16u;
        const uint4 qh4  = *(reinterpret_cast<const device uint4*>(blk + 16u + off));
        const uint4 ql4  = *(reinterpret_cast<const device uint4*>(blk + 48u + (ib32 >> 1u) * 32u + off));
        float dq = 0.0f;
        #define Q5K_SUB4(QL, QH, XV) { \
            const uint q = (((QL) >> ql_sh) & 0x0F0F0F0Fu) | ((((QH) >> ib32) & 0x01010101u) << 4u); \
            const half2 w02 = as_type<half2>(q & 0x001F001Fu); \
            const half2 w13 = as_type<half2>((q >> 8u) & 0x001F001Fu); \
            dq = metal::fma(float(w02.x), (XV).x, dq); \
            dq = metal::fma(float(w13.x), (XV).y, dq); \
            dq = metal::fma(float(w02.y), (XV).z, dq); \
            dq = metal::fma(float(w13.y), (XV).w, dq); \
        }
        Q5K_SUB4(ql4.x, qh4.x, xv.x0);
        Q5K_SUB4(ql4.y, qh4.y, xv.x1);
        Q5K_SUB4(ql4.z, qh4.z, xv.x2);
        Q5K_SUB4(ql4.w, qh4.w, xv.x3);
        #undef Q5K_SUB4
        return metal::fma(dl, dq, ml * (xv.sx01 + xv.sx23));
    }

    // IQ_FMT_Q6K (210 B)
    {
        const float d = float(iq_ld_half(blk + 208u));
        const uint half_i = ib32 >> 2u;
        const uint quad   = ib32 & 3u;
        const device uchar* ql = blk + half_i * 64u + ((quad & 1u) ? 32u : 0u) + hi16 * 16u;
        const device uchar* qh = blk + 128u + half_i * 32u + hi16 * 16u;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_i * 8u);
        const float ds = d * float(sc[hi16 + quad * 2u]);
        const uint ql_sh = (quad >= 2u) ? 4u : 0u;
        const uint qh_sh = quad * 2u;
        float dq = 0.0f;
        #define Q6K_SUB4(OFF, XV) { \
            const uint q = ((iq_ld_u32_unaligned(ql + (OFF)) >> ql_sh) & 0x0F0F0F0Fu) \
                         | (((iq_ld_u32_unaligned(qh + (OFF)) >> qh_sh) & 0x03030303u) << 4u); \
            const half2 w02 = as_type<half2>(q & 0x003F003Fu); \
            const half2 w13 = as_type<half2>((q >> 8u) & 0x003F003Fu); \
            dq = metal::fma(float(w02.x), (XV).x, dq); \
            dq = metal::fma(float(w13.x), (XV).y, dq); \
            dq = metal::fma(float(w02.y), (XV).z, dq); \
            dq = metal::fma(float(w13.y), (XV).w, dq); \
        }
        Q6K_SUB4( 0u, xv.x0);
        Q6K_SUB4( 4u, xv.x1);
        Q6K_SUB4( 8u, xv.x2);
        Q6K_SUB4(12u, xv.x3);
        #undef Q6K_SUB4
        return ds * metal::fma(16777216.0f, dq, -32.0f * (xv.sx01 + xv.sx23));
    }
}

// =============================================================================
// 2. Compact 16-Weight Header + Zero-Spill Streaming Micro-Tiles (T=2, 3, 4 & XT)
// =============================================================================

struct IqW16Hdr {
    float sc, m0;
    uint  q0, q1, sg, qh;
};

template <uint FMT>
static inline IqW16Hdr iq_load_w16_hdr(const device uchar* blk, uint l16) {
    IqW16Hdr h;
    h.sc = 1.0f; h.m0 = 0.0f;
    h.q0 = 0u; h.q1 = 0u; h.sg = 0u; h.qh = 0u;
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;

    if (FMT == IQ_FMT_IQ3S) {
        const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
        h.sc = float(iq_ld_half(blk)) * float(1u + 2u * ((sc_b >> ((ib32 & 1u) * 4u)) & 0xFu));
        h.qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
        h.q0 = iq_ld_u32_unaligned(blk + 2u + l16 * 4u);
        h.sg = uint(iq_ld_u16(blk + 74u + l16 * 2u));
        return h;
    }
    if (FMT == IQ_FMT_IQ3XXS) {
        const uint aux = iq_ld_u32_unaligned(blk + 66u + ib32 * 4u);
        h.sc = float(iq_ld_half(blk)) * (0.5f + float(aux >> 28u)) * 0.5f;
        h.q0 = iq_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint a14 = aux >> (hi16 * 14u);
        h.sg = iq_parity_signs(a14 & 127u) | (iq_parity_signs((a14 >> 7u) & 127u) << 8u);
        return h;
    }
    if (FMT == IQ_FMT_IQ2XS) {
        const uint sc_b = uint(blk[66u + ib32]);
        h.sc = float(iq_ld_half(blk)) * (0.5f + float((sc_b >> (hi16 * 4u)) & 0xFu)) * 0.25f;
        const uint q32 = iq_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint qa = q32 & 0xFFFFu, qb = q32 >> 16u;
        h.q0 = (qa & 511u) | ((qb & 511u) << 16u);
        h.sg = iq_parity_signs(qa >> 9u) | (iq_parity_signs(qb >> 9u) << 8u);
        return h;
    }
    if (FMT == IQ_FMT_IQ2XXS) {
        const uint aux = iq_ld_u32_unaligned(blk + 6u + ib32 * 8u);
        h.sc = float(iq_ld_half(blk)) * (0.5f + float(aux >> 28u)) * 0.25f;
        const uint q16 = uint(iq_ld_u16(blk + 2u + ib32 * 8u + hi16 * 2u));
        const uint a14 = aux >> (hi16 * 14u);
        h.q0 = (q16 & 0xFFu) | ((q16 >> 8u) << 16u);
        h.sg = iq_parity_signs(a14 & 127u) | (iq_parity_signs((a14 >> 7u) & 127u) << 8u);
        return h;
    }
    if (FMT == IQ_FMT_IQ2S) {
        const uint sc_b = uint(blk[74u + ib32]);
        h.sc = float(iq_ld_half(blk)) * (0.5f + float((sc_b >> (hi16 * 4u)) & 0xFu)) * 0.25f;
        const uint qh  = uint(blk[66u + ib32]) >> (hi16 * 4u);
        const uint q16 = uint(iq_ld_u16(blk + 2u + l16 * 2u));
        h.q0 = ((q16 & 0xFFu) | ((qh << 8u) & 0x300u)) | (((q16 >> 8u) | ((qh << 6u) & 0x300u)) << 16u);
        h.sg = uint(iq_ld_u16(blk + 34u + l16 * 2u));
        return h;
    }
    if (FMT == IQ_FMT_IQ1M) {
        const ushort4 sc = *(reinterpret_cast<const device ushort4*>(blk + 48u));
        const ushort d_bits = ushort((sc.x >> 12u)
                                   | ((sc.y >> 8u) & 0x00F0u)
                                   | ((sc.z >> 4u) & 0x0F00u)
                                   | (sc.w & 0xF000u));
        const uint sc_pair = uint(sc[ib32 >> 1u]);
        h.sc = float(as_type<half>(d_bits))
             * float(2u * ((sc_pair >> (6u * (ib32 & 1u) + hi16 * 3u)) & 7u) + 1u);
        const uint qh_b = uint(blk[32u + l16]);
        const uint q16  = uint(iq_ld_u16(blk + l16 * 2u));
        h.q0 = (q16 & 0xFFu) | ((qh_b << 8u) & 0x700u);
        h.q1 = (q16 >> 8u)   | ((qh_b << 4u) & 0x700u);
        h.qh = (((qh_b & 0x08u) != 0u) ? 1u : 0u) | (((qh_b & 0x80u) != 0u) ? 2u : 0u);
        return h;
    }
    if (FMT == IQ_FMT_IQ4XS) {
        const uint scales_h = uint(iq_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (ib32 >> 1u)]) >> (4u * (ib32 & 1u))) & 0xFu)
                      | (((scales_h >> (2u * ib32)) & 3u) << 4u);
        h.sc = float(iq_ld_half(blk)) * float(int(ls) - 32);
        const uint sh = hi16 * 4u;
        const device uint* qs = reinterpret_cast<const device uint*>(blk + 8u + ib32 * 16u);
        h.q0 = (qs[0] >> sh) & 0x0F0F0F0Fu;
        h.q1 = (qs[1] >> sh) & 0x0F0F0F0Fu;
        h.sg = (qs[2] >> sh) & 0x0F0F0F0Fu;
        h.qh = (qs[3] >> sh) & 0x0F0F0F0Fu;
        return h;
    }
    if (FMT == IQ_FMT_Q5K) {
        const half2 dm = *(reinterpret_cast<const device half2*>(blk));
        const float d = float(dm.x), dmin = float(dm.y);
        uint sc, mn;
        if (ib32 < 4u) {
            sc = uint(blk[4u + ib32]) & 63u;
            mn = uint(blk[8u + ib32]) & 63u;
        } else {
            sc = (uint(blk[8u + ib32]) & 0x0Fu) | ((uint(blk[ib32]) >> 6u) << 4u);
            mn = (uint(blk[8u + ib32]) >> 4u)   | ((uint(blk[4u + ib32]) >> 6u) << 4u);
        }
        h.sc = d * float(sc);
        h.m0 = -dmin * float(mn);
        const uint ql_sh = (ib32 & 1u) * 4u;
        const uint off   = hi16 * 16u;
        const uint4 qh4  = *(reinterpret_cast<const device uint4*>(blk + 16u + off));
        const uint4 ql4  = *(reinterpret_cast<const device uint4*>(blk + 48u + (ib32 >> 1u) * 32u + off));
        h.q0 = ((ql4.x >> ql_sh) & 0x0F0F0F0Fu) | (((qh4.x >> ib32) & 0x01010101u) << 4u);
        h.q1 = ((ql4.y >> ql_sh) & 0x0F0F0F0Fu) | (((qh4.y >> ib32) & 0x01010101u) << 4u);
        h.sg = ((ql4.z >> ql_sh) & 0x0F0F0F0Fu) | (((qh4.z >> ib32) & 0x01010101u) << 4u);
        h.qh = ((ql4.w >> ql_sh) & 0x0F0F0F0Fu) | (((qh4.w >> ib32) & 0x01010101u) << 4u);
        return h;
    }
    // IQ_FMT_Q6K
    {
        const float d = float(iq_ld_half(blk + 208u));
        const uint half_i = ib32 >> 2u;
        const uint quad   = ib32 & 3u;
        const device uchar* ql = blk + half_i * 64u + ((quad & 1u) ? 32u : 0u) + hi16 * 16u;
        const device uchar* qh = blk + 128u + half_i * 32u + hi16 * 16u;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_i * 8u);
        const float ds = d * float(sc[hi16 + quad * 2u]);
        h.sc = ds;
        h.m0 = -32.0f * ds;
        const uint ql_sh = (quad >= 2u) ? 4u : 0u;
        const uint qh_sh = quad * 2u;
        h.q0 = ((iq_ld_u32_unaligned(ql +  0u) >> ql_sh) & 0x0F0F0F0Fu) | (((iq_ld_u32_unaligned(qh +  0u) >> qh_sh) & 0x03030303u) << 4u);
        h.q1 = ((iq_ld_u32_unaligned(ql +  4u) >> ql_sh) & 0x0F0F0F0Fu) | (((iq_ld_u32_unaligned(qh +  4u) >> qh_sh) & 0x03030303u) << 4u);
        h.sg = ((iq_ld_u32_unaligned(ql +  8u) >> ql_sh) & 0x0F0F0F0Fu) | (((iq_ld_u32_unaligned(qh +  8u) >> qh_sh) & 0x03030303u) << 4u);
        h.qh = ((iq_ld_u32_unaligned(ql + 12u) >> ql_sh) & 0x0F0F0F0Fu) | (((iq_ld_u32_unaligned(qh + 12u) >> qh_sh) & 0x03030303u) << 4u);
        return h;
    }
}

template <uint FMT, bool ORA_OPT = false>
static inline half4 iq_hdr_w4_h(IqW16Hdr h, uint c, IqLutRef lut) {
    if (FMT == IQ_FMT_IQ3S) {
        const uint idx = ((h.q0 >> (c * 8u)) & 0xFFu) | ((h.qh << (8u - c)) & 256u);
        return iq_sxor_h4(lut.h4[idx], (h.sg >> (c * 4u)) & 0xFu, lut.sxor);
    }
    if (FMT == IQ_FMT_IQ3XXS) {
        return iq_sxor_h4(lut.h4[(h.q0 >> (c * 8u)) & 0xFFu], (h.sg >> (c * 4u)) & 0xFu, lut.sxor);
    }
    if (FMT == IQ_FMT_IQ2XS || FMT == IQ_FMT_IQ2XXS || FMT == IQ_FMT_IQ2S) {
        const uint idx = ((c < 2u) ? (h.q0 & 0xFFFFu) : (h.q0 >> 16u)) * 2u + (c & 1u);
        return iq_sxor_h4(lut.h4[idx], (h.sg >> (c * 4u)) & 0xFu, lut.sxor);
    }
    if (FMT == IQ_FMT_IQ1M) {
        const uint i = (c < 2u) ? h.q0 : h.q1;
        const uint p = uint(lut.u16[i]);
        const half dm = (((h.qh >> (c >> 1u)) & 1u) != 0u) ? -65.125h : -64.875h;
        return iq_iq1_h4(p, (c & 1u) * 8u, dm);
    }
    if (FMT == IQ_FMT_IQ4XS) {
        const uint qw = (c == 0u) ? h.q0 : ((c == 1u) ? h.q1 : ((c == 2u) ? h.sg : h.qh));
        if (ORA_OPT) {
            return iq4nl_reg_lut_h4(qw);
        }
        const uchar4 b = as_type<uchar4>(qw);
        return half4(iq_kvalues_iq4nl_h[b.x], iq_kvalues_iq4nl_h[b.y], iq_kvalues_iq4nl_h[b.z], iq_kvalues_iq4nl_h[b.w]);
    }
    // IQ_FMT_Q5K and IQ_FMT_Q6K
    {
        const uint q = (c == 0u) ? h.q0 : ((c == 1u) ? h.q1 : ((c == 2u) ? h.sg : h.qh));
        return half4(as_type<uchar4>(q));
    }
}

static inline float2 iq_fma2_w4(float4 wf, float2 v0, float2 v1, float2 v2, float2 v3, float2 acc) {
    acc = metal::fma(float2(wf.x), v0, acc);
    acc = metal::fma(float2(wf.y), v1, acc);
    acc = metal::fma(float2(wf.z), v2, acc);
    acc = metal::fma(float2(wf.w), v3, acc);
    return acc;
}

static inline float3 iq_fma3_w4(float4 wf, float3 v0, float3 v1, float3 v2, float3 v3, float3 acc) {
    acc = metal::fma(float3(wf.x), v0, acc);
    acc = metal::fma(float3(wf.y), v1, acc);
    acc = metal::fma(float3(wf.z), v2, acc);
    acc = metal::fma(float3(wf.w), v3, acc);
    return acc;
}

static inline float4 iq_fma4_w4(float4 wf, float4 v0, float4 v1, float4 v2, float4 v3, float4 acc) {
    acc = metal::fma(float4(wf.x), v0, acc);
    acc = metal::fma(float4(wf.y), v1, acc);
    acc = metal::fma(float4(wf.z), v2, acc);
    acc = metal::fma(float4(wf.w), v3, acc);
    return acc;
}

template <uint FMT, bool ORA_OPT = false>
static inline void iq_stream_4rows_t2_xt(
    const device uchar* b0, const device uchar* b1,
    const device uchar* b2, const device uchar* b3,
    uint sb, uint l16,
    const device half2* xt,
    IqLutRef lut,
    thread float2& a0, thread float2& a1, thread float2& a2, thread float2& a3)
{
    const IqW16Hdr h0 = iq_load_w16_hdr<FMT>(b0, l16);
    const IqW16Hdr h1 = iq_load_w16_hdr<FMT>(b1, l16);
    const IqW16Hdr h2 = iq_load_w16_hdr<FMT>(b2, l16);
    const IqW16Hdr h3 = iq_load_w16_hdr<FMT>(b3, l16);
    const uint k_base = sb * 256u + l16 * 16u;

    float2 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint kc = k_base + c * 4u;
        const float2 v0 = float2(xt[kc + 0u]);
        const float2 v1 = float2(xt[kc + 1u]);
        const float2 v2 = float2(xt[kc + 2u]);
        const float2 v3 = float2(xt[kc + 3u]);
        s0 = iq_fma2_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h0, c, lut)), v0, v1, v2, v3, s0);
        s1 = iq_fma2_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h1, c, lut)), v0, v1, v2, v3, s1);
        s2 = iq_fma2_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h2, c, lut)), v0, v1, v2, v3, s2);
        s3 = iq_fma2_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h3, c, lut)), v0, v1, v2, v3, s3);
    }
    a0 = metal::fma(float2(h0.sc), s0, a0);
    a1 = metal::fma(float2(h1.sc), s1, a1);
    a2 = metal::fma(float2(h2.sc), s2, a2);
    a3 = metal::fma(float2(h3.sc), s3, a3);
}

template <uint FMT, bool ORA_OPT = false>
static inline void iq_stream_4rows_t3_xt(
    const device uchar* b0, const device uchar* b1,
    const device uchar* b2, const device uchar* b3,
    uint sb, uint l16,
    const device half4* xt,
    IqLutRef lut,
    thread float3& a0, thread float3& a1, thread float3& a2, thread float3& a3)
{
    const IqW16Hdr h0 = iq_load_w16_hdr<FMT>(b0, l16);
    const IqW16Hdr h1 = iq_load_w16_hdr<FMT>(b1, l16);
    const IqW16Hdr h2 = iq_load_w16_hdr<FMT>(b2, l16);
    const IqW16Hdr h3 = iq_load_w16_hdr<FMT>(b3, l16);
    const uint k_base = sb * 256u + l16 * 16u;

    float3 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint kc = k_base + c * 4u;
        const float3 v0 = float3(xt[kc + 0u].xyz);
        const float3 v1 = float3(xt[kc + 1u].xyz);
        const float3 v2 = float3(xt[kc + 2u].xyz);
        const float3 v3 = float3(xt[kc + 3u].xyz);
        s0 = iq_fma3_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h0, c, lut)), v0, v1, v2, v3, s0);
        s1 = iq_fma3_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h1, c, lut)), v0, v1, v2, v3, s1);
        s2 = iq_fma3_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h2, c, lut)), v0, v1, v2, v3, s2);
        s3 = iq_fma3_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h3, c, lut)), v0, v1, v2, v3, s3);
    }
    a0 = metal::fma(float3(h0.sc), s0, a0);
    a1 = metal::fma(float3(h1.sc), s1, a1);
    a2 = metal::fma(float3(h2.sc), s2, a2);
    a3 = metal::fma(float3(h3.sc), s3, a3);
}

template <uint FMT, bool ORA_OPT = false>
static inline void iq_stream_4rows_t4_xt(
    const device uchar* b0, const device uchar* b1,
    const device uchar* b2, const device uchar* b3,
    uint sb, uint l16,
    const device half4* xt,
    IqLutRef lut,
    thread float4& a0, thread float4& a1, thread float4& a2, thread float4& a3)
{
    const IqW16Hdr h0 = iq_load_w16_hdr<FMT>(b0, l16);
    const IqW16Hdr h1 = iq_load_w16_hdr<FMT>(b1, l16);
    const IqW16Hdr h2 = iq_load_w16_hdr<FMT>(b2, l16);
    const IqW16Hdr h3 = iq_load_w16_hdr<FMT>(b3, l16);
    const uint k_base = sb * 256u + l16 * 16u;

    float4 s0 = 0.0f, s1 = 0.0f, s2 = 0.0f, s3 = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint kc = k_base + c * 4u;
        const float4 v0 = float4(xt[kc + 0u]);
        const float4 v1 = float4(xt[kc + 1u]);
        const float4 v2 = float4(xt[kc + 2u]);
        const float4 v3 = float4(xt[kc + 3u]);
        s0 = iq_fma4_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h0, c, lut)), v0, v1, v2, v3, s0);
        s1 = iq_fma4_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h1, c, lut)), v0, v1, v2, v3, s1);
        s2 = iq_fma4_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h2, c, lut)), v0, v1, v2, v3, s2);
        s3 = iq_fma4_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h3, c, lut)), v0, v1, v2, v3, s3);
    }
    a0 = metal::fma(float4(h0.sc), s0, a0);
    a1 = metal::fma(float4(h1.sc), s1, a1);
    a2 = metal::fma(float4(h2.sc), s2, a2);
    a3 = metal::fma(float4(h3.sc), s3, a3);
}

template <uint FMT, bool ORA_OPT = false>
static inline void iq_stream_2rows_t2_xt(
    const device uchar* b0, const device uchar* b1,
    uint sb, uint l16,
    const device half2* xt,
    IqLutRef lut,
    thread float2& a0, thread float2& a1)
{
    const IqW16Hdr h0 = iq_load_w16_hdr<FMT>(b0, l16);
    const IqW16Hdr h1 = iq_load_w16_hdr<FMT>(b1, l16);
    const uint k_base = sb * 256u + l16 * 16u;

    float2 s0 = 0.0f, s1 = 0.0f;
    float2 sx = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint kc = k_base + c * 4u;
        const float2 v0 = float2(xt[kc + 0u]);
        const float2 v1 = float2(xt[kc + 1u]);
        const float2 v2 = float2(xt[kc + 2u]);
        const float2 v3 = float2(xt[kc + 3u]);
        if (FMT == IQ_FMT_Q5K || FMT == IQ_FMT_Q6K) {
            sx += (v0 + v1) + (v2 + v3);
        }
        s0 = iq_fma2_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h0, c, lut)), v0, v1, v2, v3, s0);
        s1 = iq_fma2_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h1, c, lut)), v0, v1, v2, v3, s1);
    }
    if (FMT == IQ_FMT_Q5K || FMT == IQ_FMT_Q6K) {
        a0 = metal::fma(float2(h0.sc), s0, metal::fma(float2(h0.m0), sx, a0));
        a1 = metal::fma(float2(h1.sc), s1, metal::fma(float2(h1.m0), sx, a1));
    } else {
        a0 = metal::fma(float2(h0.sc), s0, a0);
        a1 = metal::fma(float2(h1.sc), s1, a1);
    }
}

template <uint FMT, bool ORA_OPT = false>
static inline void iq_stream_2rows_t3_xt(
    const device uchar* b0, const device uchar* b1,
    uint sb, uint l16,
    const device half4* xt,
    IqLutRef lut,
    thread float3& a0, thread float3& a1)
{
    const IqW16Hdr h0 = iq_load_w16_hdr<FMT>(b0, l16);
    const IqW16Hdr h1 = iq_load_w16_hdr<FMT>(b1, l16);
    const uint k_base = sb * 256u + l16 * 16u;

    float3 s0 = 0.0f, s1 = 0.0f;
    float3 sx = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint kc = k_base + c * 4u;
        const float3 v0 = float3(xt[kc + 0u].xyz);
        const float3 v1 = float3(xt[kc + 1u].xyz);
        const float3 v2 = float3(xt[kc + 2u].xyz);
        const float3 v3 = float3(xt[kc + 3u].xyz);
        if (FMT == IQ_FMT_Q5K || FMT == IQ_FMT_Q6K) {
            sx += (v0 + v1) + (v2 + v3);
        }
        s0 = iq_fma3_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h0, c, lut)), v0, v1, v2, v3, s0);
        s1 = iq_fma3_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h1, c, lut)), v0, v1, v2, v3, s1);
    }
    if (FMT == IQ_FMT_Q5K || FMT == IQ_FMT_Q6K) {
        a0 = metal::fma(float3(h0.sc), s0, metal::fma(float3(h0.m0), sx, a0));
        a1 = metal::fma(float3(h1.sc), s1, metal::fma(float3(h1.m0), sx, a1));
    } else {
        a0 = metal::fma(float3(h0.sc), s0, a0);
        a1 = metal::fma(float3(h1.sc), s1, a1);
    }
}

template <uint FMT, bool ORA_OPT = false>
static inline void iq_stream_2rows_t4_xt(
    const device uchar* b0, const device uchar* b1,
    uint sb, uint l16,
    const device half4* xt,
    IqLutRef lut,
    thread float4& a0, thread float4& a1)
{
    const IqW16Hdr h0 = iq_load_w16_hdr<FMT>(b0, l16);
    const IqW16Hdr h1 = iq_load_w16_hdr<FMT>(b1, l16);
    const uint k_base = sb * 256u + l16 * 16u;

    float4 s0 = 0.0f, s1 = 0.0f;
    float4 sx = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const uint kc = k_base + c * 4u;
        const float4 v0 = float4(xt[kc + 0u]);
        const float4 v1 = float4(xt[kc + 1u]);
        const float4 v2 = float4(xt[kc + 2u]);
        const float4 v3 = float4(xt[kc + 3u]);
        if (FMT == IQ_FMT_Q5K || FMT == IQ_FMT_Q6K) {
            sx += (v0 + v1) + (v2 + v3);
        }
        s0 = iq_fma4_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h0, c, lut)), v0, v1, v2, v3, s0);
        s1 = iq_fma4_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h1, c, lut)), v0, v1, v2, v3, s1);
    }
    if (FMT == IQ_FMT_Q5K || FMT == IQ_FMT_Q6K) {
        a0 = metal::fma(float4(h0.sc), s0, metal::fma(float4(h0.m0), sx, a0));
        a1 = metal::fma(float4(h1.sc), s1, metal::fma(float4(h1.m0), sx, a1));
    } else {
        a0 = metal::fma(float4(h0.sc), s0, a0);
        a1 = metal::fma(float4(h1.sc), s1, a1);
    }
}

template <uint FMT, uint TC, bool ORA_OPT = false>
static inline void iq_stream_2rows_direct(
    const device uchar* b0, const device uchar* b1,
    uint sb, uint l16,
    const device bfloat* x, uint ks,
    IqLutRef lut,
    thread float4& a0, thread float4& a1)
{
    const IqW16Hdr h0 = iq_load_w16_hdr<FMT>(b0, l16);
    const IqW16Hdr h1 = iq_load_w16_hdr<FMT>(b1, l16);
    const device bfloat* p = x + sb * 256u + l16 * 16u;

    float4 s0 = 0.0f, s1 = 0.0f;
    float4 sx = 0.0f;
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        const device bfloat* pc = p + c * 4u;
        const float4 t0 = iq_ld_bf4(pc);
        const float4 t1 = iq_ld_bf4(pc + ks);
        const float4 t2 = (TC > 2u) ? iq_ld_bf4(pc + 2u * ks) : float4(0.0f);
        const float4 t3 = (TC > 3u) ? iq_ld_bf4(pc + 3u * ks) : float4(0.0f);
        const float4 v0 = float4(t0.x, t1.x, t2.x, t3.x);
        const float4 v1 = float4(t0.y, t1.y, t2.y, t3.y);
        const float4 v2 = float4(t0.z, t1.z, t2.z, t3.z);
        const float4 v3 = float4(t0.w, t1.w, t2.w, t3.w);
        if (FMT == IQ_FMT_Q5K || FMT == IQ_FMT_Q6K) {
            sx += (v0 + v1) + (v2 + v3);
        }
        s0 = iq_fma4_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h0, c, lut)), v0, v1, v2, v3, s0);
        s1 = iq_fma4_w4(float4(iq_hdr_w4_h<FMT, ORA_OPT>(h1, c, lut)), v0, v1, v2, v3, s1);
    }
    if (FMT == IQ_FMT_Q5K || FMT == IQ_FMT_Q6K) {
        a0 = metal::fma(float4(h0.sc), s0, metal::fma(float4(h0.m0), sx, a0));
        a1 = metal::fma(float4(h1.sc), s1, metal::fma(float4(h1.m0), sx, a1));
    } else {
        a0 = metal::fma(float4(h0.sc), s0, a0);
        a1 = metal::fma(float4(h1.sc), s1, a1);
    }
}

// =============================================================================
// 3. Per-Format 16-Element Half Dequant Helpers
//    (a) `iq_dequant16_col_tg`: cooperative TG LUT -> column-major sW[32*72]
//        (used by `smallb`, `lm_head_batch`, `lm_head_shortlist` for non-transposed MMA)
//    (b) `iq_dequant16_col_dev`: 0 B LUT `const device IqTables*` -> column-major sW[32*72]
//        (used by `gemm_prefill` so 4 TGs/core saturate Apple7 MMA pipes on pp512!)
// =============================================================================

template <uint FMT, bool ORA_OPT = false>
static inline void iq_dequant16_col_tg(
    const device uchar* blk,
    uint                ib32,
    uint                hi16,
    IqLutRef            lut,
    threadgroup half*   dst,
    uint                stride)
{
    const uint l16 = (ib32 << 1u) | hi16;

    if (FMT == IQ_FMT_IQ3S) {
        const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
        const uint sc_nib = (sc_b >> ((ib32 & 1u) * 4u)) & 0xFu;
        const half db_h = ORA_OPT
            ? (iq_odd_scale_h2(sc_nib).x * iq_ld_half(blk))
            : half(float(iq_ld_half(blk)) * float(1u + 2u * sc_nib));
        const uint qh   = uint(blk[66u + ib32]) >> (hi16 * 4u);
        const uint q4   = iq_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint sg   = uint(iq_ld_u16(blk + 74u + l16 * 2u));
        iq_store4_h4_col(iq_sxor_h4(lut.h4[(q4 & 0xFFu)          | ((qh << 8u) & 256u)], sg & 0xFu,         lut.sxor) * db_h, dst +  0u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[((q4 >> 8u)  & 0xFFu) | ((qh << 7u) & 256u)], (sg >> 4u) & 0xFu, lut.sxor) * db_h, dst +  4u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[((q4 >> 16u) & 0xFFu) | ((qh << 6u) & 256u)], (sg >> 8u) & 0xFu, lut.sxor) * db_h, dst +  8u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[(q4 >> 24u)           | ((qh << 5u) & 256u)], sg >> 12u,         lut.sxor) * db_h, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ3XXS) {
        const uint aux  = iq_ld_u32_unaligned(blk + 66u + ib32 * 4u);
        const uint q4   = iq_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint a14  = aux >> (hi16 * 14u);
        const uint s0   = iq_parity_signs(a14 & 127u);
        const uint s1   = iq_parity_signs((a14 >> 7u) & 127u);
        if (ORA_OPT) {
            const half db_raw = iq_odd_scale_h2(aux >> 28u).x * iq_ld_half(blk);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[q4 & 0xFFu],          s0 & 0xFu, lut.sxor) * 0.25h) * db_raw, dst +  0u * stride, stride);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[(q4 >> 8u)  & 0xFFu], s0 >> 4u,  lut.sxor) * 0.25h) * db_raw, dst +  4u * stride, stride);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[(q4 >> 16u) & 0xFFu], s1 & 0xFu, lut.sxor) * 0.25h) * db_raw, dst +  8u * stride, stride);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[q4 >> 24u],           s1 >> 4u,  lut.sxor) * 0.25h) * db_raw, dst + 12u * stride, stride);
            return;
        }
        const half db_h = half(float(iq_ld_half(blk)) * (0.5f + float(aux >> 28u)) * 0.5f);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[q4 & 0xFFu],          s0 & 0xFu, lut.sxor) * db_h, dst +  0u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[(q4 >> 8u)  & 0xFFu], s0 >> 4u,  lut.sxor) * db_h, dst +  4u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[(q4 >> 16u) & 0xFFu], s1 & 0xFu, lut.sxor) * db_h, dst +  8u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[q4 >> 24u],           s1 >> 4u,  lut.sxor) * db_h, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2XS) {
        const uint sc_b = uint(blk[66u + ib32]);
        const uint sc_nib = (sc_b >> (hi16 * 4u)) & 0xFu;
        const uint q32  = iq_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint qa   = q32 & 0xFFFFu;
        const uint qb   = q32 >> 16u;
        const uint ia   = (qa & 511u) * 2u;
        const uint ib   = (qb & 511u) * 2u;
        const uint sa   = iq_parity_signs(qa >> 9u);
        const uint sb8  = iq_parity_signs(qb >> 9u);
        if (ORA_OPT) {
            const half dl_raw = iq_odd_scale_h2(sc_nib).x * iq_ld_half(blk);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[ia],      sa  & 0xFu, lut.sxor) * 0.125h) * dl_raw, dst +  0u * stride, stride);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[ia + 1u], sa  >> 4u,  lut.sxor) * 0.125h) * dl_raw, dst +  4u * stride, stride);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[ib],      sb8 & 0xFu, lut.sxor) * 0.125h) * dl_raw, dst +  8u * stride, stride);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[ib + 1u], sb8 >> 4u,  lut.sxor) * 0.125h) * dl_raw, dst + 12u * stride, stride);
            return;
        }
        const half dl_h = half(float(iq_ld_half(blk)) * (0.5f + float(sc_nib)) * 0.25f);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[ia],      sa  & 0xFu, lut.sxor) * dl_h, dst +  0u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[ia + 1u], sa  >> 4u,  lut.sxor) * dl_h, dst +  4u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[ib],      sb8 & 0xFu, lut.sxor) * dl_h, dst +  8u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[ib + 1u], sb8 >> 4u,  lut.sxor) * dl_h, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2XXS) {
        const uint aux  = iq_ld_u32_unaligned(blk + 6u + ib32 * 8u);
        const uint q16  = uint(iq_ld_u16(blk + 2u + ib32 * 8u + hi16 * 2u));
        const uint a14  = aux >> (hi16 * 14u);
        const uint sa   = iq_parity_signs(a14 & 127u);
        const uint sb8  = iq_parity_signs((a14 >> 7u) & 127u);
        const uint ia   = (q16 & 0xFFu) * 2u;
        const uint ib   = (q16 >> 8u) * 2u;
        if (ORA_OPT) {
            const half db_raw = iq_odd_scale_h2(aux >> 28u).x * iq_ld_half(blk);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[ia],      sa  & 0xFu, lut.sxor) * 0.125h) * db_raw, dst +  0u * stride, stride);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[ia + 1u], sa  >> 4u,  lut.sxor) * 0.125h) * db_raw, dst +  4u * stride, stride);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[ib],      sb8 & 0xFu, lut.sxor) * 0.125h) * db_raw, dst +  8u * stride, stride);
            iq_store4_h4_col((iq_sxor_h4(lut.h4[ib + 1u], sb8 >> 4u,  lut.sxor) * 0.125h) * db_raw, dst + 12u * stride, stride);
            return;
        }
        const half db_h = half(float(iq_ld_half(blk)) * (0.5f + float(aux >> 28u)) * 0.25f);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[ia],      sa  & 0xFu, lut.sxor) * db_h, dst +  0u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[ia + 1u], sa  >> 4u,  lut.sxor) * db_h, dst +  4u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[ib],      sb8 & 0xFu, lut.sxor) * db_h, dst +  8u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(lut.h4[ib + 1u], sb8 >> 4u,  lut.sxor) * db_h, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2S) {
        // MMA uses compact `threadgroup uint tg_lut[2048]` (8.3 KB -> 14 KB total = 2 TGs/core!).
        const uint sc_b = uint(blk[74u + ib32]);
        const uint sc_nib = (sc_b >> (hi16 * 4u)) & 0xFu;
        const uint qh   = uint(blk[66u + ib32]) >> (hi16 * 4u);
        const uint q16  = uint(iq_ld_u16(blk + 2u + l16 * 2u));
        const uint sg   = uint(iq_ld_u16(blk + 34u + l16 * 2u));
        const uint ia   = ((q16 & 0xFFu) | ((qh << 8u) & 0x300u)) * 2u;
        const uint ib   = ((q16 >> 8u)   | ((qh << 6u) & 0x300u)) * 2u;
        if (ORA_OPT) {
            const half2 dl_h2 = iq_odd_scale_h2(sc_nib) * half2(iq_ld_half(blk));
            iq_dequant4_u32_signed_col_ora<3u>(lut.u32[ia],      sg,         dl_h2, dst +  0u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(lut.u32[ia + 1u], sg >> 4u,   dl_h2, dst +  4u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(lut.u32[ib],      sg >> 8u,   dl_h2, dst +  8u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(lut.u32[ib + 1u], sg >> 12u,  dl_h2, dst + 12u * stride, stride);
            return;
        }
        const half dl_h = half(float(iq_ld_half(blk)) * (0.5f + float(sc_nib)) * 0.25f);
        iq_store4_h4_col(iq_sxor_h4(half4(as_type<uchar4>(lut.u32[ia])),      sg & 0xFu,         lut.sxor) * dl_h, dst +  0u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(half4(as_type<uchar4>(lut.u32[ia + 1u])), (sg >> 4u) & 0xFu, lut.sxor) * dl_h, dst +  4u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(half4(as_type<uchar4>(lut.u32[ib])),      (sg >> 8u) & 0xFu, lut.sxor) * dl_h, dst +  8u * stride, stride);
        iq_store4_h4_col(iq_sxor_h4(half4(as_type<uchar4>(lut.u32[ib + 1u])), sg >> 12u,         lut.sxor) * dl_h, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ1M) {
        const ushort4 sc = *(reinterpret_cast<const device ushort4*>(blk + 48u));
        const ushort d_bits = ushort((sc.x >> 12u)
                                   | ((sc.y >> 8u) & 0x00F0u)
                                   | ((sc.z >> 4u) & 0x0F00u)
                                   | (sc.w & 0xF000u));
        const uint sc_pair = uint(sc[ib32 >> 1u]);
        const half dl_h = half(float(as_type<half>(d_bits))
                             * float(2u * ((sc_pair >> (6u * (ib32 & 1u) + hi16 * 3u)) & 7u) + 1u));
        const uint qh_b = uint(blk[32u + l16]);
        const uint q16  = uint(iq_ld_u16(blk + l16 * 2u));
        const uint i0   = (q16 & 0xFFu) | ((qh_b << 8u) & 0x700u);
        const uint i1   = (q16 >> 8u)   | ((qh_b << 4u) & 0x700u);
        const half d0   = ((qh_b & 0x08u) != 0u) ? -65.125h : -64.875h;
        const half d1   = ((qh_b & 0x80u) != 0u) ? -65.125h : -64.875h;
        const uint p0   = uint(lut.u16[i0]);
        const uint p1   = uint(lut.u16[i1]);
        iq_store4_h4_col(iq_iq1_h4(p0, 0u, d0) * dl_h, dst +  0u * stride, stride);
        iq_store4_h4_col(iq_iq1_h4(p0, 8u, d0) * dl_h, dst +  4u * stride, stride);
        iq_store4_h4_col(iq_iq1_h4(p1, 0u, d1) * dl_h, dst +  8u * stride, stride);
        iq_store4_h4_col(iq_iq1_h4(p1, 8u, d1) * dl_h, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ4XS) {
        const uint scales_h = uint(iq_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (ib32 >> 1u)]) >> (4u * (ib32 & 1u))) & 0xFu)
                      | (((scales_h >> (2u * ib32)) & 3u) << 4u);
        const half dl = half(float(iq_ld_half(blk)) * float(int(ls) - 32));
        const uint sh = hi16 * 4u;
        const device uint* qs = reinterpret_cast<const device uint*>(blk + 8u + ib32 * 16u);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint qw = (qs[g] >> sh) & 0x0F0F0F0Fu;
            if (ORA_OPT) {
                iq_store4_h4_col(iq4nl_reg_lut_h4(qw) * dl, dst + (g * 4u) * stride, stride);
            } else {
                const uchar4 qb = as_type<uchar4>(qw);
                const half4 w = half4(iq_kvalues_iq4nl_h[qb.x], iq_kvalues_iq4nl_h[qb.y],
                                      iq_kvalues_iq4nl_h[qb.z], iq_kvalues_iq4nl_h[qb.w]) * dl;
                iq_store4_h4_col(w, dst + (g * 4u) * stride, stride);
            }
        }
        return;
    }

    if (FMT == IQ_FMT_Q5K) {
        const half2 dm = *(reinterpret_cast<const device half2*>(blk));
        const float d = float(dm.x), dmin = float(dm.y);
        uint sc, mn;
        if (ib32 < 4u) {
            sc = uint(blk[4u + ib32]) & 63u;
            mn = uint(blk[8u + ib32]) & 63u;
        } else {
            sc = (uint(blk[8u + ib32]) & 0x0Fu) | ((uint(blk[ib32]) >> 6u) << 4u);
            mn = (uint(blk[8u + ib32]) >> 4u)   | ((uint(blk[4u + ib32]) >> 6u) << 4u);
        }
        const half dl_s = half(d * float(sc));
        const half ml_s = half(-dmin * float(mn));
        const uint ql_sh = (ib32 & 1u) * 4u;
        const uint off   = hi16 * 16u;
        const device uint* qh4 = reinterpret_cast<const device uint*>(blk + 16u + off);
        const device uint* ql4 = reinterpret_cast<const device uint*>(blk + 48u + (ib32 >> 1u) * 32u + off);
        if (ORA_OPT) {
            const half2 dl2 = half2(dl_s);
            const half2 ml2 = half2(ml_s);
            const bool hi_nib = (ql_sh != 0u);
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                iq_q5k_dequant4_col_uzu(ql4[g], qh4[g] >> ib32, hi_nib, dl2, ml2, dst + (g * 4u) * stride, stride);
            }
            return;
        }
        const half4 dl_h = half4(dl_s);
        const half4 ml_h = half4(ml_s);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint q = ((ql4[g] >> ql_sh) & 0x0F0F0F0Fu) | (((qh4[g] >> ib32) & 0x01010101u) << 4u);
            iq_store4_h4_col(metal::fma(half4(as_type<uchar4>(q)), dl_h, ml_h), dst + (g * 4u) * stride, stride);
        }
        return;
    }

    // IQ_FMT_Q6K (210 B)
    {
        const float d = float(iq_ld_half(blk + 208u));
        const uint half_i = ib32 >> 2u;
        const uint quad   = ib32 & 3u;
        const device uchar* ql = blk + half_i * 64u + ((quad & 1u) ? 32u : 0u) + hi16 * 16u;
        const device uchar* qh = blk + 128u + half_i * 32u + hi16 * 16u;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_i * 8u);
        const half dl = half(d * float(sc[hi16 + quad * 2u]));
        const uint ql_sh = (quad >= 2u) ? 4u : 0u;
        const uint qh_sh = quad * 2u;
        if (ORA_OPT) {
            const half2 dl2 = half2(dl);
            const bool hi_nib = (ql_sh != 0u);
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint b0 = g * 4u;
                iq_q6k_dequant4_col_uzu(
                    iq_ld_u32_unaligned(ql + b0),
                    iq_ld_u32_unaligned(qh + b0) >> qh_sh,
                    hi_nib, dl2, dst + b0 * stride, stride);
            }
            return;
        }
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint b0 = g * 4u;
            const uint q = ((iq_ld_u32_unaligned(ql + b0) >> ql_sh) & 0x0F0F0F0Fu)
                         | (((iq_ld_u32_unaligned(qh + b0) >> qh_sh) & 0x03030303u) << 4u);
            iq_store4_h4_col((half4(as_type<uchar4>(q)) - half4(32.0h)) * dl, dst + b0 * stride, stride);
        }
    }
}

template <uint FMT, bool ORA_OPT = false>
static inline void iq_dequant16_col_dev(
    const device uchar*     blk,
    uint                    sub_l,
    uint                    hlf,
    const device IqTables*  tbl,
    threadgroup half*       dst,
    uint                    stride)
{
    if (FMT == IQ_FMT_Q5K) {
        const half2 dm = *(reinterpret_cast<const device half2*>(blk));
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        uchar sc, mn;
        if (sub_l < 4u) {
            sc = blk[4u + sub_l] & 63u;
            mn = blk[8u + sub_l] & 63u;
        } else {
            sc = (blk[8u + sub_l] & 0x0Fu) | ((blk[sub_l] >> 6) << 4);
            mn = (blk[8u + sub_l] >> 4)    | ((blk[4u + sub_l] >> 6) << 4);
        }
        const half dl_s = half(d * float(sc));
        const half ml_s = half(-dmin * float(mn));
        const uint j = sub_l >> 1;
        const uint ql_sh = (sub_l & 1u) * 4u;
        const uint qh_sh = sub_l;
        const uint off = hlf * 16u;
        const device uint* qh4 = reinterpret_cast<const device uint*>(blk + 16u + off);
        const device uint* ql4 = reinterpret_cast<const device uint*>(blk + 48u + j * 32u + off);

        if (ORA_OPT) {
            const half2 dl2 = half2(dl_s);
            const half2 ml2 = half2(ml_s);
            const bool hi_nib = (ql_sh != 0u);
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                iq_q5k_dequant4_col_uzu(ql4[g], qh4[g] >> qh_sh, hi_nib, dl2, ml2, dst + (g * 4u) * stride, stride);
            }
            return;
        }
        const half4 dl_h = half4(dl_s);
        const half4 ml_h = half4(ml_s);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint q = ((ql4[g] >> ql_sh) & 0x0F0F0F0Fu)
                         | (((qh4[g] >> qh_sh) & 0x01010101u) << 4);
            const half4 w = metal::fma(half4(as_type<uchar4>(q)), dl_h, ml_h);
            iq_store4_h4_col(w, dst + (g * 4u) * stride, stride);
        }
        return;
    }

    if (FMT == IQ_FMT_IQ4XS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint scales_h = uint(iq_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu)
                      | (((scales_h >> (sub_l * 2u)) & 3u) << 4);
        const half dl = half(d * float(int(ls) - 32));
        const device uint* q4 = reinterpret_cast<const device uint*>(blk + 8u + sub_l * 16u);
        const uint sh = hlf * 4u;

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint qw = (q4[g] >> sh) & 0x0F0F0F0Fu;
            if (ORA_OPT) {
                iq_store4_h4_col(iq4nl_reg_lut_h4(qw) * dl, dst + (g * 4u) * stride, stride);
            } else {
                const uchar4 qb = as_type<uchar4>(qw);
                const half4 w = half4(iq_kvalues_iq4nl_h[qb.x], iq_kvalues_iq4nl_h[qb.y],
                                      iq_kvalues_iq4nl_h[qb.z], iq_kvalues_iq4nl_h[qb.w]) * dl;
                iq_store4_h4_col(w, dst + (g * 4u) * stride, stride);
            }
        }
        return;
    }

    if (FMT == IQ_FMT_IQ3S) {
        const uint sc_nib = (uint(blk[106u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu;
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const ushort sg = iq_ld_u16(blk + 74u + sub_l * 4u + hlf * 2u);

        const uint g0 = tbl->iq3s_grid[(qs.x & 0xFFu) | ((qh_b & 1u) << 8)];
        const uint g1 = tbl->iq3s_grid[(qs.x >> 8)    | (((qh_b >> 1) & 1u) << 8)];
        const uint g2 = tbl->iq3s_grid[(qs.y & 0xFFu) | (((qh_b >> 2) & 1u) << 8)];
        const uint g3 = tbl->iq3s_grid[(qs.y >> 8)    | (((qh_b >> 3) & 1u) << 8)];
        const uint s0 = uint(sg & 0xFFu);
        const uint s1 = uint(sg >> 8);
        if (ORA_OPT) {
            const half2 db_h2 = iq_odd_scale_h2(sc_nib) * half2(iq_ld_half(blk + 0u));
            iq_dequant4_u32_signed_col_ora(g0, s0,      db_h2, dst +  0u * stride, stride);
            iq_dequant4_u32_signed_col_ora(g1, s0 >> 4, db_h2, dst +  4u * stride, stride);
            iq_dequant4_u32_signed_col_ora(g2, s1,      db_h2, dst +  8u * stride, stride);
            iq_dequant4_u32_signed_col_ora(g3, s1 >> 4, db_h2, dst + 12u * stride, stride);
            return;
        }
        const float d = float(iq_ld_half(blk + 0u));
        const float db24 = (d * 16777216.0f) * float(1u + 2u * sc_nib);
        iq_dequant4_u32_signed_col(g0, s0,      db24, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_col(g1, s0 >> 4, db24, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_col(g2, s1,      db24, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_col(g3, s1 >> 4, db24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ3XXS) {
        const uint aux32 = iq_ld_u32_unaligned(blk + 66u + sub_l * 4u);
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const uint ash = hlf * 14u;

        const uint g0 = tbl->iq3xxs_grid[qs.x & 0xFFu];
        const uint g1 = tbl->iq3xxs_grid[qs.x >> 8];
        const uint g2 = tbl->iq3xxs_grid[qs.y & 0xFFu];
        const uint g3 = tbl->iq3xxs_grid[qs.y >> 8];
        const uint s0 = iq_parity_signs((aux32 >> ash) & 127u);
        const uint s1 = iq_parity_signs((aux32 >> (ash + 7u)) & 127u);
        if (ORA_OPT) {
            const half2 db_h2 = iq_odd_scale_h2(aux32 >> 28u) * half2(iq_ld_half(blk + 0u));
            iq_dequant4_u32_signed_col_ora<2u>(g0, s0,      db_h2, dst +  0u * stride, stride);
            iq_dequant4_u32_signed_col_ora<2u>(g1, s0 >> 4, db_h2, dst +  4u * stride, stride);
            iq_dequant4_u32_signed_col_ora<2u>(g2, s1,      db_h2, dst +  8u * stride, stride);
            iq_dequant4_u32_signed_col_ora<2u>(g3, s1 >> 4, db_h2, dst + 12u * stride, stride);
            return;
        }
        const float d = float(iq_ld_half(blk + 0u));
        const float db24 = (d * 8388608.0f) * (0.5f + float(aux32 >> 28));
        iq_dequant4_u32_signed_col(g0, s0,      db24, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_col(g1, s0 >> 4, db24, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_col(g2, s1,      db24, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_col(g3, s1 >> 4, db24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2S) {
        const uint sc_nib = (uint(blk[74u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort qs = iq_ld_u16(blk + 2u + sub_l * 4u + hlf * 2u);
        const ushort sg = iq_ld_u16(blk + 34u + sub_l * 4u + hlf * 2u);

        const uint2 g0 = tbl->iq2s_grid[(qs & 0xFFu) | ((qh_b & 3u) << 8)];
        const uint2 g1 = tbl->iq2s_grid[(qs >> 8)    | (((qh_b >> 2) & 3u) << 8)];
        const uint s0  = uint(sg & 0xFFu);
        const uint s1  = uint(sg >> 8);
        if (ORA_OPT) {
            const half2 dl_h2 = iq_odd_scale_h2(sc_nib) * half2(iq_ld_half(blk + 0u));
            iq_dequant4_u32_signed_col_ora<3u>(g0.x, s0,      dl_h2, dst +  0u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(g0.y, s0 >> 4, dl_h2, dst +  4u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(g1.x, s1,      dl_h2, dst +  8u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(g1.y, s1 >> 4, dl_h2, dst + 12u * stride, stride);
            return;
        }
        const float d = float(iq_ld_half(blk + 0u));
        const float dl24 = (d * 4194304.0f) * (0.5f + float(sc_nib));
        iq_dequant4_u32_signed_col(g0.x, s0,      dl24, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_col(g0.y, s0 >> 4, dl24, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_col(g1.x, s1,      dl24, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_col(g1.y, s1 >> 4, dl24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2XS) {
        const uint sc_nib = (uint(blk[66u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);

        const uint2 g0 = tbl->iq2xs_grid[qs.x & 511u];
        const uint2 g1 = tbl->iq2xs_grid[qs.y & 511u];
        const uint s0  = iq_parity_signs(uint(qs.x) >> 9);
        const uint s1  = iq_parity_signs(uint(qs.y) >> 9);
        if (ORA_OPT) {
            const half2 dl_h2 = iq_odd_scale_h2(sc_nib) * half2(iq_ld_half(blk + 0u));
            iq_dequant4_u32_signed_col_ora<3u>(g0.x, s0,      dl_h2, dst +  0u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(g0.y, s0 >> 4, dl_h2, dst +  4u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(g1.x, s1,      dl_h2, dst +  8u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(g1.y, s1 >> 4, dl_h2, dst + 12u * stride, stride);
            return;
        }
        const float d = float(iq_ld_half(blk + 0u));
        const float dl24 = (d * 4194304.0f) * (0.5f + float(sc_nib));
        iq_dequant4_u32_signed_col(g0.x, s0,      dl24, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_col(g0.y, s0 >> 4, dl24, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_col(g1.x, s1,      dl24, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_col(g1.y, s1 >> 4, dl24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2XXS) {
        const device uchar* p8 = blk + 2u + sub_l * 8u;
        const uint aux1 = iq_ld_u32_unaligned(p8 + 4u);
        const ushort q2 = iq_ld_u16(p8 + hlf * 2u);
        const uint ash = hlf * 14u;

        const uint2 g0 = tbl->iq2xxs_grid[q2 & 0xFFu];
        const uint2 g1 = tbl->iq2xxs_grid[q2 >> 8];
        const uint s0  = iq_parity_signs((aux1 >> ash) & 127u);
        const uint s1  = iq_parity_signs((aux1 >> (ash + 7u)) & 127u);
        if (ORA_OPT) {
            const half2 db_h2 = iq_odd_scale_h2(aux1 >> 28u) * half2(iq_ld_half(blk + 0u));
            iq_dequant4_u32_signed_col_ora<3u>(g0.x, s0,      db_h2, dst +  0u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(g0.y, s0 >> 4, db_h2, dst +  4u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(g1.x, s1,      db_h2, dst +  8u * stride, stride);
            iq_dequant4_u32_signed_col_ora<3u>(g1.y, s1 >> 4, db_h2, dst + 12u * stride, stride);
            return;
        }
        const float d = float(iq_ld_half(blk + 0u));
        const float db24 = (d * 4194304.0f) * (0.5f + float(aux1 >> 28));
        iq_dequant4_u32_signed_col(g0.x, s0,      db24, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_col(g0.y, s0 >> 4, db24, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_col(g1.x, s1,      db24, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_col(g1.y, s1 >> 4, db24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ1M) {
        const ushort4 sc = *(reinterpret_cast<const device ushort4*>(blk + 48u));
        const ushort d_u16 = (sc.x >> 12)
                           | ((sc.y >> 8) & 0x00F0u)
                           | ((sc.z >> 4) & 0x0F00u)
                           | (sc.w & 0xF000u);
        const float d = float(as_type<half>(d_u16));
        const uint sc_w = uint(sc[sub_l >> 1]);
        const uint sh   = (sub_l & 1u) * 6u + hlf * 3u;
        const float dl_f  = d * float(2u * ((sc_w >> sh) & 7u) + 1u);
        const float dl_24 = dl_f * 16777216.0f;

        const ushort qs2 = iq_ld_u16(blk + sub_l * 4u + hlf * 2u);
        const uint qh    = uint(blk[32u + sub_l * 2u + hlf]);
        const uint idx0  = (uint(qs2) & 0xFFu) | ((qh << 8) & 0x700u);
        const uint idx1  = (uint(qs2) >> 8)    | ((qh << 4) & 0x700u);
        const ushort g0  = tbl->iq1s_grid[idx0];
        const ushort g1  = tbl->iq1s_grid[idx1];
        const float dm0  = ((qh & 0x08u) != 0u) ? -1.125f : -0.875f;
        const float dm1  = ((qh & 0x80u) != 0u) ? -1.125f : -0.875f;

        iq_dequant8_iq1_col(g0, dl_24, dl_f * dm0, dst + 0u * stride, stride);
        iq_dequant8_iq1_col(g1, dl_24, dl_f * dm1, dst + 8u * stride, stride);
        return;
    }

    // IQ_FMT_Q6K (210 B)
    {
        const float d = float(iq_ld_half(blk + 208u));
        const uint half_idx = sub_l >> 2;
        const uint quad     = sub_l & 3u;
        const uint off      = hlf * 16u;
        const device uchar* ql = blk + half_idx * 64u + (quad & 1u) * 32u + off;
        const device uchar* qh = blk + 128u + half_idx * 32u + off;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
        const uint ql_sh = (quad >> 1) * 4u;
        const uint qh_sh = quad * 2u;
        const half dl = half(d * float(sc[quad * 2u + hlf]));

        if (ORA_OPT) {
            const half2 dl2 = half2(dl);
            const bool hi_nib = (ql_sh != 0u);
            #pragma unroll
            for (uint g = 0u; g < 4u; ++g) {
                const uint b0 = g * 4u;
                iq_q6k_dequant4_col_uzu(
                    iq_ld_u32_unaligned(ql + b0),
                    iq_ld_u32_unaligned(qh + b0) >> qh_sh,
                    hi_nib, dl2, dst + b0 * stride, stride);
            }
            return;
        }
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint b0 = g * 4u;
            const uint q = ((iq_ld_u32_unaligned(ql + b0) >> ql_sh) & 0x0F0F0F0Fu)
                         | (((iq_ld_u32_unaligned(qh + b0) >> qh_sh) & 0x03030303u) << 4);
            const half4 w = (half4(as_type<uchar4>(q)) - half4(32.0h)) * dl;
            iq_store4_h4_col(w, dst + b0 * stride, stride);
        }
    }
}

// =============================================================================
// 4. High-Occupancy Half-Warp Decode GEMV Implementations
//    - T=1:     NR = 4 rows / half-warp (8 rows/SG, 2x L1 x-broadcast, 4-cycle XOR sum)
//    - T=2..4:  NR = 2 rows / half-warp (4 rows/SG, half header + acc registers)
// =============================================================================

template <uint FMT, uint TGS, bool T1_SPLIT_SB, bool IS_LM_HEAD, bool ORA_OPT = false>
static inline void iq_gemv_t1_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device void*            out_ptr,
    IqLutRef                lut,
    const device IqTables*  tbl,
    constant IqGemvParams&  p,
    uint tg_id, uint sg, uint lane)
{
    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint r0 = T1_SPLIT_SB
        ? (tg_id * ((TGS / 32u) * 4u) + sg * 4u)
        : (tg_id * ((TGS / 32u) * 8u) + (sg * 2u + sub_id) * 4u);
    if (r0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(r0 + 1u, p.M - 1u);
    const uint r2 = metal::min(r0 + 2u, p.M - 1u);
    const uint r3 = metal::min(r0 + 3u, p.M - 1u);
    const uint  n_sb  = p.N >> 8u;
    const uint  blk_u = iq_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const device uchar* w0 = w + ulong(r0) * row_b;
    const device uchar* w1 = w + ulong(r1) * row_b;
    const device uchar* w2 = w + ulong(r2) * row_b;
    const device uchar* w3 = w + ulong(r3) * row_b;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;

    if (T1_SPLIT_SB) {
        for (uint sb = sub_id; sb < n_sb; sb += 2u) {
            const IqX16 xv = iq_load_x16<FMT>(x, sb, l16);
            const uint boff = sb * blk_u;
            a0 += iq_fast_dot16<FMT, ORA_OPT>(w0 + boff, l16, lut, tbl, xv);
            a1 += iq_fast_dot16<FMT, ORA_OPT>(w1 + boff, l16, lut, tbl, xv);
            a2 += iq_fast_dot16<FMT, ORA_OPT>(w2 + boff, l16, lut, tbl, xv);
            a3 += iq_fast_dot16<FMT, ORA_OPT>(w3 + boff, l16, lut, tbl, xv);
        }
        a0 = metal::simd_sum(a0);
        a1 = metal::simd_sum(a1);
        a2 = metal::simd_sum(a2);
        a3 = metal::simd_sum(a3);
    } else {
        for (uint sb = 0u; sb < n_sb; ++sb) {
            const IqX16 xv = iq_load_x16<FMT>(x, sb, l16);
            const uint boff = sb * blk_u;
            a0 += iq_fast_dot16<FMT, ORA_OPT>(w0 + boff, l16, lut, tbl, xv);
            a1 += iq_fast_dot16<FMT, ORA_OPT>(w1 + boff, l16, lut, tbl, xv);
            a2 += iq_fast_dot16<FMT, ORA_OPT>(w2 + boff, l16, lut, tbl, xv);
            a3 += iq_fast_dot16<FMT, ORA_OPT>(w3 + boff, l16, lut, tbl, xv);
        }
        a0 = iq_hw_sum(a0);
        a1 = iq_hw_sum(a1);
        a2 = iq_hw_sum(a2);
        a3 = iq_hw_sum(a3);
    }

    if (T1_SPLIT_SB ? (lane == 0u) : (l16 == 0u)) {
        if (IS_LM_HEAD) {
            device float* logits = reinterpret_cast<device float*>(out_ptr);
            logits[r0] = iq_apply_logit_post(a0, p.logit_scale, p.softcap);
            if (r0 + 1u < p.M) logits[r0 + 1u] = iq_apply_logit_post(a1, p.logit_scale, p.softcap);
            if (r0 + 2u < p.M) logits[r0 + 2u] = iq_apply_logit_post(a2, p.logit_scale, p.softcap);
            if (r0 + 3u < p.M) logits[r0 + 3u] = iq_apply_logit_post(a3, p.logit_scale, p.softcap);
        } else {
            device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr);
            y[r0] = bfloat(a0);
            if (r0 + 1u < p.M) y[r0 + 1u] = bfloat(a1);
            if (r0 + 2u < p.M) y[r0 + 2u] = bfloat(a2);
            if (r0 + 3u < p.M) y[r0 + 3u] = bfloat(a3);
        }
    }
}

template <uint FMT, uint TGS, bool T24_NR4, bool IS_LM_HEAD, bool ORA_OPT = false>
static inline void iq_gemv_t2_xt_impl(
    const device half2*     xt,
    const device uchar*     w,
    device void*            out_ptr,
    IqLutRef                lut,
    constant IqGemvParams&  p,
    uint tg_id, uint sg, uint lane)
{
    constexpr uint ROWS_PER_TG = (TGS / 32u) * 4u;
    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint  n_sb  = p.N >> 8u;
    const uint  blk_u = iq_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const ulong ms    = ulong(p.M);

    if (T24_NR4) {
        const uint r0 = tg_id * ROWS_PER_TG + sg * 4u;
        if (r0 >= p.M) return;
        const uint nr = metal::min(4u, p.M - r0);
        const device uchar* w0 = w + ulong(r0) * row_b;
        const device uchar* w1 = w0 + ((nr > 1u) ? row_b : 0ul);
        const device uchar* w2 = w0 + ((nr > 2u) ? (2ul * row_b) : 0ul);
        const device uchar* w3 = w0 + ((nr > 3u) ? (3ul * row_b) : 0ul);
        float2 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint sb = sub_id; sb < n_sb; sb += 2u) {
            const uint boff = sb * blk_u;
            iq_stream_4rows_t2_xt<FMT, ORA_OPT>(w0 + boff, w1 + boff, w2 + boff, w3 + boff, sb, l16, xt, lut, a0, a1, a2, a3);
        }
        const float2 s[4] = {
            float2(metal::simd_sum(a0.x), metal::simd_sum(a0.y)),
            float2(metal::simd_sum(a1.x), metal::simd_sum(a1.y)),
            float2(metal::simd_sum(a2.x), metal::simd_sum(a2.y)),
            float2(metal::simd_sum(a3.x), metal::simd_sum(a3.y))
        };
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r < nr) {
                    if (IS_LM_HEAD) {
                        device float* logits = reinterpret_cast<device float*>(out_ptr);
                        logits[0ul * ms + ulong(r0 + r)] = iq_apply_logit_post(s[r].x, p.logit_scale, p.softcap);
                        logits[1ul * ms + ulong(r0 + r)] = iq_apply_logit_post(s[r].y, p.logit_scale, p.softcap);
                    } else {
                        device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr);
                        y[0ul * ms + ulong(r0 + r)] = bfloat(s[r].x);
                        y[1ul * ms + ulong(r0 + r)] = bfloat(s[r].y);
                    }
                }
            }
        }
        return;
    }

    const uint r0 = tg_id * ROWS_PER_TG + (sg * 2u + sub_id) * 2u;
    if (r0 >= p.M) return;
    const uint nr = metal::min(2u, p.M - r0);
    const device uchar* w0 = w + ulong(r0) * row_b;
    const device uchar* w1 = w0 + ((nr > 1u) ? row_b : 0ul);
    float2 a0 = 0.0f, a1 = 0.0f;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        const uint boff = sb * blk_u;
        iq_stream_2rows_t2_xt<FMT, ORA_OPT>(w0 + boff, w1 + boff, sb, l16, xt, lut, a0, a1);
    }
    const float2 s0 = iq_hw_sum2(a0);
    const float2 s1 = iq_hw_sum2(a1);
    if (l16 == 0u) {
        if (IS_LM_HEAD) {
            device float* logits = reinterpret_cast<device float*>(out_ptr);
            logits[0ul * ms + ulong(r0)] = iq_apply_logit_post(s0.x, p.logit_scale, p.softcap);
            logits[1ul * ms + ulong(r0)] = iq_apply_logit_post(s0.y, p.logit_scale, p.softcap);
            if (nr > 1u) {
                logits[0ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.x, p.logit_scale, p.softcap);
                logits[1ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.y, p.logit_scale, p.softcap);
            }
        } else {
            device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr);
            y[0ul * ms + ulong(r0)] = bfloat(s0.x);
            y[1ul * ms + ulong(r0)] = bfloat(s0.y);
            if (nr > 1u) {
                y[0ul * ms + ulong(r0 + 1u)] = bfloat(s1.x);
                y[1ul * ms + ulong(r0 + 1u)] = bfloat(s1.y);
            }
        }
    }
}

template <uint FMT, uint TGS, bool T24_NR4, bool IS_LM_HEAD, bool ORA_OPT = false>
static inline void iq_gemv_t3_xt_impl(
    const device half4*     xt,
    const device uchar*     w,
    device void*            out_ptr,
    IqLutRef                lut,
    constant IqGemvParams&  p,
    uint tg_id, uint sg, uint lane)
{
    constexpr uint ROWS_PER_TG = (TGS / 32u) * 4u;
    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint  n_sb  = p.N >> 8u;
    const uint  blk_u = iq_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const ulong ms    = ulong(p.M);

    if (T24_NR4) {
        const uint r0 = tg_id * ROWS_PER_TG + sg * 4u;
        if (r0 >= p.M) return;
        const uint nr = metal::min(4u, p.M - r0);
        const device uchar* w0 = w + ulong(r0) * row_b;
        const device uchar* w1 = w0 + ((nr > 1u) ? row_b : 0ul);
        const device uchar* w2 = w0 + ((nr > 2u) ? (2ul * row_b) : 0ul);
        const device uchar* w3 = w0 + ((nr > 3u) ? (3ul * row_b) : 0ul);
        float3 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint sb = sub_id; sb < n_sb; sb += 2u) {
            const uint boff = sb * blk_u;
            iq_stream_4rows_t3_xt<FMT, ORA_OPT>(w0 + boff, w1 + boff, w2 + boff, w3 + boff, sb, l16, xt, lut, a0, a1, a2, a3);
        }
        const float3 s[4] = {
            float3(metal::simd_sum(a0.x), metal::simd_sum(a0.y), metal::simd_sum(a0.z)),
            float3(metal::simd_sum(a1.x), metal::simd_sum(a1.y), metal::simd_sum(a1.z)),
            float3(metal::simd_sum(a2.x), metal::simd_sum(a2.y), metal::simd_sum(a2.z)),
            float3(metal::simd_sum(a3.x), metal::simd_sum(a3.y), metal::simd_sum(a3.z))
        };
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r < nr) {
                    if (IS_LM_HEAD) {
                        device float* logits = reinterpret_cast<device float*>(out_ptr);
                        logits[0ul * ms + ulong(r0 + r)] = iq_apply_logit_post(s[r].x, p.logit_scale, p.softcap);
                        logits[1ul * ms + ulong(r0 + r)] = iq_apply_logit_post(s[r].y, p.logit_scale, p.softcap);
                        logits[2ul * ms + ulong(r0 + r)] = iq_apply_logit_post(s[r].z, p.logit_scale, p.softcap);
                    } else {
                        device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr);
                        y[0ul * ms + ulong(r0 + r)] = bfloat(s[r].x);
                        y[1ul * ms + ulong(r0 + r)] = bfloat(s[r].y);
                        y[2ul * ms + ulong(r0 + r)] = bfloat(s[r].z);
                    }
                }
            }
        }
        return;
    }

    const uint r0 = tg_id * ROWS_PER_TG + (sg * 2u + sub_id) * 2u;
    if (r0 >= p.M) return;
    const uint nr = metal::min(2u, p.M - r0);
    const device uchar* w0 = w + ulong(r0) * row_b;
    const device uchar* w1 = w0 + ((nr > 1u) ? row_b : 0ul);
    float3 a0 = 0.0f, a1 = 0.0f;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        const uint boff = sb * blk_u;
        iq_stream_2rows_t3_xt<FMT, ORA_OPT>(w0 + boff, w1 + boff, sb, l16, xt, lut, a0, a1);
    }
    const float3 s0 = iq_hw_sum3(a0);
    const float3 s1 = iq_hw_sum3(a1);
    if (l16 == 0u) {
        if (IS_LM_HEAD) {
            device float* logits = reinterpret_cast<device float*>(out_ptr);
            logits[0ul * ms + ulong(r0)] = iq_apply_logit_post(s0.x, p.logit_scale, p.softcap);
            logits[1ul * ms + ulong(r0)] = iq_apply_logit_post(s0.y, p.logit_scale, p.softcap);
            logits[2ul * ms + ulong(r0)] = iq_apply_logit_post(s0.z, p.logit_scale, p.softcap);
            if (nr > 1u) {
                logits[0ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.x, p.logit_scale, p.softcap);
                logits[1ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.y, p.logit_scale, p.softcap);
                logits[2ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.z, p.logit_scale, p.softcap);
            }
        } else {
            device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr);
            y[0ul * ms + ulong(r0)] = bfloat(s0.x);
            y[1ul * ms + ulong(r0)] = bfloat(s0.y);
            y[2ul * ms + ulong(r0)] = bfloat(s0.z);
            if (nr > 1u) {
                y[0ul * ms + ulong(r0 + 1u)] = bfloat(s1.x);
                y[1ul * ms + ulong(r0 + 1u)] = bfloat(s1.y);
                y[2ul * ms + ulong(r0 + 1u)] = bfloat(s1.z);
            }
        }
    }
}

template <uint FMT, uint TGS, bool T24_NR4, bool IS_LM_HEAD, bool ORA_OPT = false>
static inline void iq_gemv_t4_xt_impl(
    const device half4*     xt,
    const device uchar*     w,
    device void*            out_ptr,
    IqLutRef                lut,
    constant IqGemvParams&  p,
    uint tg_id, uint sg, uint lane)
{
    constexpr uint ROWS_PER_TG = (TGS / 32u) * 4u;
    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint  n_sb  = p.N >> 8u;
    const uint  blk_u = iq_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const ulong ms    = ulong(p.M);

    if (T24_NR4) {
        const uint r0 = tg_id * ROWS_PER_TG + sg * 4u;
        if (r0 >= p.M) return;
        const uint nr = metal::min(4u, p.M - r0);
        const device uchar* w0 = w + ulong(r0) * row_b;
        const device uchar* w1 = w0 + ((nr > 1u) ? row_b : 0ul);
        const device uchar* w2 = w0 + ((nr > 2u) ? (2ul * row_b) : 0ul);
        const device uchar* w3 = w0 + ((nr > 3u) ? (3ul * row_b) : 0ul);
        float4 a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint sb = sub_id; sb < n_sb; sb += 2u) {
            const uint boff = sb * blk_u;
            iq_stream_4rows_t4_xt<FMT, ORA_OPT>(w0 + boff, w1 + boff, w2 + boff, w3 + boff, sb, l16, xt, lut, a0, a1, a2, a3);
        }
        const float4 s[4] = {
            float4(metal::simd_sum(a0.x), metal::simd_sum(a0.y), metal::simd_sum(a0.z), metal::simd_sum(a0.w)),
            float4(metal::simd_sum(a1.x), metal::simd_sum(a1.y), metal::simd_sum(a1.z), metal::simd_sum(a1.w)),
            float4(metal::simd_sum(a2.x), metal::simd_sum(a2.y), metal::simd_sum(a2.z), metal::simd_sum(a2.w)),
            float4(metal::simd_sum(a3.x), metal::simd_sum(a3.y), metal::simd_sum(a3.z), metal::simd_sum(a3.w))
        };
        if (lane == 0u) {
            #pragma unroll
            for (uint r = 0u; r < 4u; ++r) {
                if (r < nr) {
                    if (IS_LM_HEAD) {
                        device float* logits = reinterpret_cast<device float*>(out_ptr);
                        logits[0ul * ms + ulong(r0 + r)] = iq_apply_logit_post(s[r].x, p.logit_scale, p.softcap);
                        logits[1ul * ms + ulong(r0 + r)] = iq_apply_logit_post(s[r].y, p.logit_scale, p.softcap);
                        logits[2ul * ms + ulong(r0 + r)] = iq_apply_logit_post(s[r].z, p.logit_scale, p.softcap);
                        logits[3ul * ms + ulong(r0 + r)] = iq_apply_logit_post(s[r].w, p.logit_scale, p.softcap);
                    } else {
                        device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr);
                        y[0ul * ms + ulong(r0 + r)] = bfloat(s[r].x);
                        y[1ul * ms + ulong(r0 + r)] = bfloat(s[r].y);
                        y[2ul * ms + ulong(r0 + r)] = bfloat(s[r].z);
                        y[3ul * ms + ulong(r0 + r)] = bfloat(s[r].w);
                    }
                }
            }
        }
        return;
    }

    const uint r0 = tg_id * ROWS_PER_TG + (sg * 2u + sub_id) * 2u;
    if (r0 >= p.M) return;
    const uint nr = metal::min(2u, p.M - r0);
    const device uchar* w0 = w + ulong(r0) * row_b;
    const device uchar* w1 = w0 + ((nr > 1u) ? row_b : 0ul);
    float4 a0 = 0.0f, a1 = 0.0f;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        const uint boff = sb * blk_u;
        iq_stream_2rows_t4_xt<FMT, ORA_OPT>(w0 + boff, w1 + boff, sb, l16, xt, lut, a0, a1);
    }
    const float4 s0 = iq_hw_sum4(a0);
    const float4 s1 = iq_hw_sum4(a1);
    if (l16 == 0u) {
        if (IS_LM_HEAD) {
            device float* logits = reinterpret_cast<device float*>(out_ptr);
            logits[0ul * ms + ulong(r0)] = iq_apply_logit_post(s0.x, p.logit_scale, p.softcap);
            logits[1ul * ms + ulong(r0)] = iq_apply_logit_post(s0.y, p.logit_scale, p.softcap);
            logits[2ul * ms + ulong(r0)] = iq_apply_logit_post(s0.z, p.logit_scale, p.softcap);
            logits[3ul * ms + ulong(r0)] = iq_apply_logit_post(s0.w, p.logit_scale, p.softcap);
            if (nr > 1u) {
                logits[0ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.x, p.logit_scale, p.softcap);
                logits[1ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.y, p.logit_scale, p.softcap);
                logits[2ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.z, p.logit_scale, p.softcap);
                logits[3ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.w, p.logit_scale, p.softcap);
            }
        } else {
            device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr);
            y[0ul * ms + ulong(r0)] = bfloat(s0.x);
            y[1ul * ms + ulong(r0)] = bfloat(s0.y);
            y[2ul * ms + ulong(r0)] = bfloat(s0.z);
            y[3ul * ms + ulong(r0)] = bfloat(s0.w);
            if (nr > 1u) {
                y[0ul * ms + ulong(r0 + 1u)] = bfloat(s1.x);
                y[1ul * ms + ulong(r0 + 1u)] = bfloat(s1.y);
                y[2ul * ms + ulong(r0 + 1u)] = bfloat(s1.z);
                y[3ul * ms + ulong(r0 + 1u)] = bfloat(s1.w);
            }
        }
    }
}

template <uint FMT, uint TGS, uint TC, bool IS_LM_HEAD, bool ORA_OPT = false>
static inline void iq_gemv_tc_direct_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device void*            out_ptr,
    IqLutRef                lut,
    constant IqGemvParams&  p,
    uint tg_id, uint sg, uint lane)
{
    constexpr uint ROWS_PER_TG = (TGS / 32u) * 4u;
    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint r0     = tg_id * ROWS_PER_TG + (sg * 2u + sub_id) * 2u;
    if (r0 >= p.M) {
        return;
    }
    const uint nr = metal::min(2u, p.M - r0);
    const uint  n_sb  = p.N >> 8u;
    const uint  blk_u = iq_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const uint  ks    = p.N;
    const device uchar* w0 = w + ulong(r0) * row_b;
    const device uchar* w1 = w0 + ((nr > 1u) ? row_b : 0ul);

    float4 a0 = 0.0f, a1 = 0.0f;

    for (uint sb = 0u; sb < n_sb; ++sb) {
        const uint boff = sb * blk_u;
        iq_stream_2rows_direct<FMT, TC, ORA_OPT>(w0 + boff, w1 + boff, sb, l16, x, ks, lut, a0, a1);
    }

    const float4 s0 = float4(iq_hw_sum(a0.x), iq_hw_sum(a0.y), (TC > 2u) ? iq_hw_sum(a0.z) : 0.0f, (TC > 3u) ? iq_hw_sum(a0.w) : 0.0f);
    const float4 s1 = (nr > 1u)
        ? float4(iq_hw_sum(a1.x), iq_hw_sum(a1.y), (TC > 2u) ? iq_hw_sum(a1.z) : 0.0f, (TC > 3u) ? iq_hw_sum(a1.w) : 0.0f)
        : float4(0.0f);
    if (l16 == 0u) {
        const ulong ms = ulong(p.M);
        if (IS_LM_HEAD) {
            device float* logits = reinterpret_cast<device float*>(out_ptr);
            logits[0ul * ms + ulong(r0)] = iq_apply_logit_post(s0.x, p.logit_scale, p.softcap);
            logits[1ul * ms + ulong(r0)] = iq_apply_logit_post(s0.y, p.logit_scale, p.softcap);
            if (TC > 2u) logits[2ul * ms + ulong(r0)] = iq_apply_logit_post(s0.z, p.logit_scale, p.softcap);
            if (TC > 3u) logits[3ul * ms + ulong(r0)] = iq_apply_logit_post(s0.w, p.logit_scale, p.softcap);
            if (nr > 1u) {
                logits[0ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.x, p.logit_scale, p.softcap);
                logits[1ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.y, p.logit_scale, p.softcap);
                if (TC > 2u) logits[2ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.z, p.logit_scale, p.softcap);
                if (TC > 3u) logits[3ul * ms + ulong(r0 + 1u)] = iq_apply_logit_post(s1.w, p.logit_scale, p.softcap);
            }
        } else {
            device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr);
            y[0ul * ms + ulong(r0)] = bfloat(s0.x);
            y[1ul * ms + ulong(r0)] = bfloat(s0.y);
            if (TC > 2u) y[2ul * ms + ulong(r0)] = bfloat(s0.z);
            if (TC > 3u) y[3ul * ms + ulong(r0)] = bfloat(s0.w);
            if (nr > 1u) {
                y[0ul * ms + ulong(r0 + 1u)] = bfloat(s1.x);
                y[1ul * ms + ulong(r0 + 1u)] = bfloat(s1.y);
                if (TC > 2u) y[2ul * ms + ulong(r0 + 1u)] = bfloat(s1.z);
                if (TC > 3u) y[3ul * ms + ulong(r0 + 1u)] = bfloat(s1.w);
            }
        }
    }
}

// =============================================================================
// 5a. 1-SG Zero-TG-Barrier Hardware MMA Small-Batch (B = 5..16)
//     Optimal for L1-hot 2-4 KB grid formats (IQ2_XXS, IQ2_XS, IQ1_M):
//     BN = 32 rows/TG, BK = 32, TG = 32 (1 SG -> 9 TGs/core, `simdgroup_barrier` only,
//     column-major non-transposed `sW[32*36]`).
//     Grid: ((M + 31) / 32, 1, 1), TG: (32, 1, 1)
// =============================================================================

template <uint FMT, bool IS_LM_HEAD, bool ORA_OPT = false>
static inline void iq_gemv_smallb_1sg_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device void*            out_ptr,
    const device IqTables*  tbl,
    constant IqGemvParams&  p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint tg_id, uint lane)
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    const uint  n_blocks = p.N >> 8u;
    const uint  n_sub32  = p.N >> 5u;
    const uint  blk_u    = iq_block_bytes(FMT);
    const ulong row_b    = ulong(n_blocks) * ulong(blk_u);
    const ulong x_row_u4 = ulong(p.N >> 3u);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint w_row_idx = metal::min(r0 + lane, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row_idx) * row_b;
    threadgroup half* sw_col0 = sW +  0u * 36u + lane;
    threadgroup half* sw_col1 = sW + 16u * 36u + lane;

    const uint x_tok = lane >> 2u; // 0..7
    const uint x_qtr = lane & 3u;  // 0..3

    if (B <= 8u) {
        const device uint4* x4_row = x4 + ulong(metal::min(x_tok, B - 1u)) * x_row_u4 + ulong(x_qtr);
        threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);
        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            const uint4 xv = x4_row[sub * 4u];
            sx_dst4[0] = iq_bf4_u2_to_half4(xv.xy);
            sx_dst4[1] = iq_bf4_u2_to_half4(xv.zw);

            const device uchar* blk = w_row_ptr + (sub >> 3u) * blk_u;
            const uint ib32 = sub & 7u;
            iq_dequant16_col_dev<FMT, ORA_OPT>(blk, ib32, 0u, tbl, sw_col0, 36u);
            iq_dequant16_col_dev<FMT, ORA_OPT>(blk, ib32, 1u, tbl, sw_col1, 36u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, B0, B1, B2, B3;
                simdgroup_load(A0, sX + ks, 36ul);
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul);
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul);
                simdgroup_multiply_accumulate(C0, A0, B0, C0);
                simdgroup_multiply_accumulate(C1, A0, B1, C1);
                simdgroup_multiply_accumulate(C2, A0, B2, C2);
                simdgroup_multiply_accumulate(C3, A0, B3, C3);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(C0, c_out +  0u, 32ul);
        simdgroup_store(C1, c_out +  8u, 32ul);
        simdgroup_store(C2, c_out + 16u, 32ul);
        simdgroup_store(C3, c_out + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (r0 + lane < p.M) {
            for (uint t = 0u; t < B; ++t) {
                const float val = c_out[t * 32u + lane];
                if (IS_LM_HEAD) {
                    reinterpret_cast<device float*>(out_ptr)[ulong(t) * ulong(p.M) + ulong(r0 + lane)] =
                        iq_apply_logit_post(val, p.logit_scale, p.softcap);
                } else {
                    reinterpret_cast<device bfloat*>(out_ptr)[ulong(t) * ulong(p.M) + ulong(r0 + lane)] =
                        bfloat(val);
                }
            }
        }
        return;
    }

    for (uint b0 = 0u; b0 < B; b0 += 16u) {
        const uint nb = metal::min(16u, B - b0);
        const device uint4* x4_row0 = x4 + ulong(b0 + metal::min(x_tok, nb - 1u)) * x_row_u4 + ulong(x_qtr);
        const device uint4* x4_row1 = x4 + ulong(b0 + metal::min(x_tok + 8u, nb - 1u)) * x_row_u4 + ulong(x_qtr);
        threadgroup half4* sx_dst0 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);
        threadgroup half4* sx_dst1 = reinterpret_cast<threadgroup half4*>(sX + (x_tok + 8u) * 36u + x_qtr * 8u);

        simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            const uint4 xv0 = x4_row0[sub * 4u];
            sx_dst0[0] = iq_bf4_u2_to_half4(xv0.xy);
            sx_dst0[1] = iq_bf4_u2_to_half4(xv0.zw);
            const uint4 xv1 = x4_row1[sub * 4u];
            sx_dst1[0] = iq_bf4_u2_to_half4(xv1.xy);
            sx_dst1[1] = iq_bf4_u2_to_half4(xv1.zw);

            const device uchar* blk = w_row_ptr + (sub >> 3u) * blk_u;
            const uint ib32 = sub & 7u;
            iq_dequant16_col_dev<FMT, ORA_OPT>(blk, ib32, 0u, tbl, sw_col0, 36u);
            iq_dequant16_col_dev<FMT, ORA_OPT>(blk, ib32, 1u, tbl, sw_col1, 36u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul);
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul);
                simdgroup_multiply_accumulate(C00, A0, B0, C00);
                simdgroup_multiply_accumulate(C01, A0, B1, C01);
                simdgroup_multiply_accumulate(C02, A0, B2, C02);
                simdgroup_multiply_accumulate(C03, A0, B3, C03);
                simdgroup_multiply_accumulate(C10, A1, B0, C10);
                simdgroup_multiply_accumulate(C11, A1, B1, C11);
                simdgroup_multiply_accumulate(C12, A1, B2, C12);
                simdgroup_multiply_accumulate(C13, A1, B3, C13);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(C00, c_out +  0u, 32ul);
        simdgroup_store(C01, c_out +  8u, 32ul);
        simdgroup_store(C02, c_out + 16u, 32ul);
        simdgroup_store(C03, c_out + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (r0 + lane < p.M) {
            const uint n0 = metal::min(8u, nb);
            for (uint t = 0u; t < n0; ++t) {
                const float val = c_out[t * 32u + lane];
                if (IS_LM_HEAD) {
                    reinterpret_cast<device float*>(out_ptr)[ulong(b0 + t) * ulong(p.M) + ulong(r0 + lane)] =
                        iq_apply_logit_post(val, p.logit_scale, p.softcap);
                } else {
                    reinterpret_cast<device bfloat*>(out_ptr)[ulong(b0 + t) * ulong(p.M) + ulong(r0 + lane)] =
                        bfloat(val);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C10, c_out +  0u, 32ul);
        simdgroup_store(C11, c_out +  8u, 32ul);
        simdgroup_store(C12, c_out + 16u, 32ul);
        simdgroup_store(C13, c_out + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (nb > 8u && (r0 + lane < p.M)) {
            const uint n1 = nb - 8u;
            for (uint t = 0u; t < n1; ++t) {
                const float val = c_out[t * 32u + lane];
                if (IS_LM_HEAD) {
                    reinterpret_cast<device float*>(out_ptr)[ulong(b0 + 8u + t) * ulong(p.M) + ulong(r0 + lane)] =
                        iq_apply_logit_post(val, p.logit_scale, p.softcap);
                } else {
                    reinterpret_cast<device bfloat*>(out_ptr)[ulong(b0 + 8u + t) * ulong(p.M) + ulong(r0 + lane)] =
                        bfloat(val);
                }
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 5. 4-SG TG-LUT Hardware MMA Small-Batch (B >= 1, optimal B = 5..16)
//    BN = 64 rows/TG, BK = 32, TG = 128 (4 SGs x 16 rows/SG, column-major sW[32*72]
//    for non-transposed Apple7 `simdgroup_load`).
//    Grid: ((M + 63) / 64, 1, 1), TG: (128, 1, 1)
// =============================================================================

template <uint FMT, bool IS_LM_HEAD, bool ORA_OPT = false>
static inline void iq_gemv_smallb_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device void*            out_ptr,
    IqLutRef                lut,
    constant IqGemvParams&  p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint tg_id, uint tid, uint sg, uint lane)
{
    const uint B  = p.B;
    const uint r0 = tg_id * 64u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    const uint  n_blocks = p.N >> 8u;
    const uint  n_sub32  = p.N >> 5u;
    const uint  blk_u    = iq_block_bytes(FMT);
    const ulong row_b    = ulong(n_blocks) * ulong(blk_u);
    const ulong x_row_u4 = ulong(p.N >> 3u);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint w_loc     = tid >> 1u; // 0..63
    const uint w_hlf     = tid & 1u;  // 0..1
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row_idx) * row_b;
    threadgroup half* sw_col = sW + (w_hlf * 16u) * 72u + w_loc;

    const uint x_tok = tid >> 2u; // 0..31
    const uint x_qtr = tid & 3u;  // 0..3
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    threadgroup float* myC = c_out + sg * 128u;
    const uint cb = r0 + sg * 16u;

    if (B <= 8u) {
        const bool load_x = (x_tok < 8u);
        const device uint4* x4_row = x4 + ulong(metal::min(x_tok, B - 1u)) * x_row_u4 + ulong(x_qtr);
        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            if (load_x) {
                const uint4 xv = x4_row[sub * 4u];
                sx_dst4[0] = iq_bf4_u2_to_half4(xv.xy);
                sx_dst4[1] = iq_bf4_u2_to_half4(xv.zw);
            }
            iq_dequant16_col_tg<FMT, ORA_OPT>(w_row_ptr + (sub >> 3u) * blk_u, sub & 7u, w_hlf, lut, sw_col, 72u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, B0, B1;
                simdgroup_load(A0, sX + ks, 36ul);
                simdgroup_load(B0, sW + ks * 72u + sg * 16u + 0u, 72ul);
                simdgroup_load(B1, sW + ks * 72u + sg * 16u + 8u, 72ul);
                simdgroup_multiply_accumulate(C0, A0, B0, C0);
                simdgroup_multiply_accumulate(C1, A0, B1, C1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(C0, myC + 0u, 16ul);
        simdgroup_store(C1, myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4u);
            const uint lc = lane & 15u;
            if (lr < B && (cb + lc) < p.M) {
                const float val = myC[lr * 16u + lc];
                if (IS_LM_HEAD) {
                    reinterpret_cast<device float*>(out_ptr)[ulong(lr) * ulong(p.M) + ulong(cb + lc)] =
                        iq_apply_logit_post(val, p.logit_scale, p.softcap);
                } else {
                    reinterpret_cast<device bfloat*>(out_ptr)[ulong(lr) * ulong(p.M) + ulong(cb + lc)] =
                        bfloat(val);
                }
            }
        }
        return;
    }

    const bool load_x = (x_tok < 16u);
    for (uint b0 = 0u; b0 < B; b0 += 16u) {
        const uint nb = metal::min(16u, B - b0);
        const device uint4* x4_row = x4 + ulong(b0 + metal::min(x_tok, nb - 1u)) * x_row_u4 + ulong(x_qtr);
        simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            if (load_x) {
                const uint4 xv = x4_row[sub * 4u];
                sx_dst4[0] = iq_bf4_u2_to_half4(xv.xy);
                sx_dst4[1] = iq_bf4_u2_to_half4(xv.zw);
            }
            iq_dequant16_col_tg<FMT, ORA_OPT>(w_row_ptr + (sub >> 3u) * blk_u, sub & 7u, w_hlf, lut, sw_col, 72u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 72u + sg * 16u + 0u, 72ul);
                simdgroup_load(B1, sW + ks * 72u + sg * 16u + 8u, 72ul);
                simdgroup_multiply_accumulate(C00, A0, B0, C00);
                simdgroup_multiply_accumulate(C01, A0, B1, C01);
                simdgroup_multiply_accumulate(C10, A1, B0, C10);
                simdgroup_multiply_accumulate(C11, A1, B1, C11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(C00, myC + 0u, 16ul);
        simdgroup_store(C01, myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4u);
            const uint lc = lane & 15u;
            if (lr < nb && (cb + lc) < p.M) {
                const float val = myC[lr * 16u + lc];
                if (IS_LM_HEAD) {
                    reinterpret_cast<device float*>(out_ptr)[ulong(b0 + lr) * ulong(p.M) + ulong(cb + lc)] =
                        iq_apply_logit_post(val, p.logit_scale, p.softcap);
                } else {
                    reinterpret_cast<device bfloat*>(out_ptr)[ulong(b0 + lr) * ulong(p.M) + ulong(cb + lc)] =
                        bfloat(val);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C10, myC + 0u, 16ul);
        simdgroup_store(C11, myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (nb > 8u) {
            const uint n1 = nb - 8u;
            for (uint r = 0u; r < 8u; r += 2u) {
                const uint lr = r + (lane >> 4u);
                const uint lc = lane & 15u;
                if (lr < n1 && (cb + lc) < p.M) {
                    const float val = myC[lr * 16u + lc];
                    if (IS_LM_HEAD) {
                        reinterpret_cast<device float*>(out_ptr)[ulong(b0 + 8u + lr) * ulong(p.M) + ulong(cb + lc)] =
                            iq_apply_logit_post(val, p.logit_scale, p.softcap);
                    } else {
                        reinterpret_cast<device bfloat*>(out_ptr)[ulong(b0 + 8u + lr) * ulong(p.M) + ulong(cb + lc)] =
                            bfloat(val);
                    }
                }
            }
        }
        if (b0 + 16u < B) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 5a2. Dedicated B <= 8 1-SG Zero-TG-Barrier MMA Small-Batch (B = 5..8)
//      Eliminates B=9..16 C10..C13 register allocation + halves sX SRAM (2,880 B)!
//      Grid: ((M + 31) / 32, 1, 1), TG: (32, 1, 1)
// =============================================================================

template <uint FMT, bool IS_LM_HEAD, bool ORA_OPT = false>
static inline void iq_gemv_smallb_b8_1sg_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device void*            out_ptr,
    const device IqTables*  tbl,
    constant IqGemvParams&  p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint tg_id, uint lane)
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || B > 8u || r0 >= p.M) {
        return;
    }

    const uint  n_blocks = p.N >> 8u;
    const uint  n_sub32  = p.N >> 5u;
    const uint  blk_u    = iq_block_bytes(FMT);
    const ulong row_b    = ulong(n_blocks) * ulong(blk_u);
    const ulong x_row_u4 = ulong(p.N >> 3u);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint w_row_idx = metal::min(r0 + lane, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row_idx) * row_b;
    threadgroup half* sw_col0 = sW +  0u * 36u + lane;
    threadgroup half* sw_col1 = sW + 16u * 36u + lane;

    const uint x_tok = lane >> 2u;
    const uint x_qtr = lane & 3u;
    const device uint4* x4_row = x4 + ulong(metal::min(x_tok, B - 1u)) * x_row_u4 + ulong(x_qtr);
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sub = 0u; sub < n_sub32; ++sub) {
        const uint4 xv = x4_row[sub * 4u];
        sx_dst4[0] = iq_bf4_u2_to_half4(xv.xy);
        sx_dst4[1] = iq_bf4_u2_to_half4(xv.zw);

        const device uchar* blk = w_row_ptr + (sub >> 3u) * blk_u;
        const uint ib32 = sub & 7u;
        iq_dequant16_col_dev<FMT, ORA_OPT>(blk, ib32, 0u, tbl, sw_col0, 36u);
        iq_dequant16_col_dev<FMT, ORA_OPT>(blk, ib32, 1u, tbl, sw_col1, 36u);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 A0, B0, B1, B2, B3;
            simdgroup_load(A0, sX + ks, 36ul);
            simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
            simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
            simdgroup_load(B2, sW + ks * 36u + 16u, 36ul);
            simdgroup_load(B3, sW + ks * 36u + 24u, 36ul);
            simdgroup_multiply_accumulate(C0, A0, B0, C0);
            simdgroup_multiply_accumulate(C1, A0, B1, C1);
            simdgroup_multiply_accumulate(C2, A0, B2, C2);
            simdgroup_multiply_accumulate(C3, A0, B3, C3);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C0, c_out +  0u, 32ul);
    simdgroup_store(C1, c_out +  8u, 32ul);
    simdgroup_store(C2, c_out + 16u, 32ul);
    simdgroup_store(C3, c_out + 24u, 32ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    if (r0 + lane < p.M) {
        for (uint t = 0u; t < B; ++t) {
            const float val = c_out[t * 32u + lane];
            if (IS_LM_HEAD) {
                reinterpret_cast<device float*>(out_ptr)[ulong(t) * ulong(p.M) + ulong(r0 + lane)] =
                    iq_apply_logit_post(val, p.logit_scale, p.softcap);
            } else {
                reinterpret_cast<device bfloat*>(out_ptr)[ulong(t) * ulong(p.M) + ulong(r0 + lane)] =
                    bfloat(val);
            }
        }
    }
}

// =============================================================================
// 5b. Dedicated B <= 8 4-SG TG-LUT MMA Small-Batch (B = 5..8)
//     Eliminates B=9..16 C10/C11 register allocation + halves sX SRAM!
//     Grid: ((M + 63) / 64, 1, 1), TG: (128, 1, 1)
// =============================================================================

template <uint FMT, bool IS_LM_HEAD, bool ORA_OPT = false>
static inline void iq_gemv_smallb_b8_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device void*            out_ptr,
    IqLutRef                lut,
    constant IqGemvParams&  p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint tg_id, uint tid, uint sg, uint lane)
{
    const uint B  = p.B;
    const uint r0 = tg_id * 64u;
    if (B == 0u || B > 8u || r0 >= p.M) {
        return;
    }

    const uint  n_blocks = p.N >> 8u;
    const uint  n_sub32  = p.N >> 5u;
    const uint  blk_u    = iq_block_bytes(FMT);
    const ulong row_b    = ulong(n_blocks) * ulong(blk_u);
    const ulong x_row_u4 = ulong(p.N >> 3u);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint w_loc     = tid >> 1u;
    const uint w_hlf     = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row_idx) * row_b;
    threadgroup half* sw_col = sW + (w_hlf * 16u) * 72u + w_loc;

    const uint x_tok = tid >> 2u;
    const uint x_qtr = tid & 3u;
    const bool load_x = (x_tok < 8u);
    const device uint4* x4_row = x4 + ulong(metal::min(x_tok, B - 1u)) * x_row_u4 + ulong(x_qtr);
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    threadgroup float* myC = c_out + sg * 128u;
    const uint cb = r0 + sg * 16u;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint sub = 0u; sub < n_sub32; ++sub) {
        if (load_x) {
            const uint4 xv = x4_row[sub * 4u];
            sx_dst4[0] = iq_bf4_u2_to_half4(xv.xy);
            sx_dst4[1] = iq_bf4_u2_to_half4(xv.zw);
        }
        iq_dequant16_col_tg<FMT, ORA_OPT>(w_row_ptr + (sub >> 3u) * blk_u, sub & 7u, w_hlf, lut, sw_col, 72u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 A0, B0, B1;
            simdgroup_load(A0, sX + ks, 36ul);
            simdgroup_load(B0, sW + ks * 72u + sg * 16u + 0u, 72ul);
            simdgroup_load(B1, sW + ks * 72u + sg * 16u + 8u, 72ul);
            simdgroup_multiply_accumulate(C0, A0, B0, C0);
            simdgroup_multiply_accumulate(C1, A0, B1, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    simdgroup_store(C0, myC + 0u, 16ul);
    simdgroup_store(C1, myC + 8u, 16ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint r = 0u; r < 8u; r += 2u) {
        const uint lr = r + (lane >> 4u);
        const uint lc = lane & 15u;
        if (lr < B && (cb + lc) < p.M) {
            const float val = myC[lr * 16u + lc];
            if (IS_LM_HEAD) {
                reinterpret_cast<device float*>(out_ptr)[ulong(lr) * ulong(p.M) + ulong(cb + lc)] =
                    iq_apply_logit_post(val, p.logit_scale, p.softcap);
            } else {
                reinterpret_cast<device bfloat*>(out_ptr)[ulong(lr) * ulong(p.M) + ulong(cb + lc)] =
                    bfloat(val);
            }
        }
    }
}

// =============================================================================
// 6. High-Throughput Prefill MMA GEMM (BM = 32, BN = 64, BK = 32, 2D L2 Swizzle)
//    0 B LUT SRAM (6.9 KB total -> 4 TGs/core!) to saturate Apple7 MMA pipelines.
//    Grid: ((M + 63) / 64, (B + 31) / 32, 1), TG: (128, 1, 1)
// =============================================================================

template <uint FMT, bool ORA_OPT = false>
static inline void iq_gemm_prefill_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device bfloat*          y,
    const device IqTables*  tbl,
    constant IqGemvParams&  p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint2 tgid, uint2 ntg, uint tid, uint sg, uint lane)
{
    const uint linear     = tgid.y * ntg.x + tgid.x;
    const uint panel_size = 4u * ntg.y;
    const uint panel      = linear / panel_size;
    const uint in_panel   = linear % panel_size;
    const uint n_start    = panel * 4u;
    const uint group_w    = metal::min(4u, ntg.x - n_start);
    const uint m_blk      = in_panel / group_w;
    const uint n_blk      = n_start + (in_panel % group_w);

    const uint t0 = m_blk * 32u;
    const uint r0 = n_blk * 64u;
    if (t0 >= p.B || r0 >= p.M) {
        return;
    }

    // Partial prefill tile trimming (`oxinfer` fbaf1517, `GLIMMER_PARTIAL_TILE_TRIM`):
    const bool trim     = (p.pad1 & 1u) != 0u;
    const uint rem_rows = metal::min(32u, p.B - t0);
    const uint n_m8     = trim ? ((rem_rows + 7u) >> 3u) : 4u;
    const uint x_lim    = n_m8 * 8u;

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint  n_blocks = p.N >> 8u;
    const uint  n_sub32  = p.N >> 5u;
    const uint  blk_u    = iq_block_bytes(FMT);
    const ulong row_b    = ulong(n_blocks) * ulong(blk_u);

    const uint x_tok     = tid >> 2u;
    const uint x_qtr     = tid & 3u;
    const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row_idx) * ulong(p.N >> 3u) + ulong(x_qtr);
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    const uint w_loc     = tid >> 1u;
    const uint w_hlf     = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row_idx) * row_b;
    threadgroup half* sw_col = sW + (w_hlf * 16u) * 72u + w_loc;

    for (uint sub = 0u; sub < n_sub32; ++sub) {
        if (!trim || x_tok < x_lim) {
            const uint4 xv = x4_row[sub * 4u];
            sx_dst4[0] = iq_bf4_u2_to_half4(xv.xy);
            sx_dst4[1] = iq_bf4_u2_to_half4(xv.zw);
        }
        iq_dequant16_col_dev<FMT, ORA_OPT>(w_row_ptr + (sub >> 3u) * blk_u, sub & 7u, w_hlf, tbl, sw_col, 72u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 B0, B1, A0, A1;
            simdgroup_load(B0, sW + ks * 72u + sg * 16u + 0u, 72ul);
            simdgroup_load(B1, sW + ks * 72u + sg * 16u + 8u, 72ul);
            simdgroup_load(A0, sX +  0u * 36u + ks, 36ul);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            if (n_m8 > 1u) {
                simdgroup_load(A1, sX +  8u * 36u + ks, 36ul);
                simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
                simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            }
            if (n_m8 > 2u) {
                simdgroup_load(A0, sX + 16u * 36u + ks, 36ul);
                simdgroup_multiply_accumulate(C[2][0], A0, B0, C[2][0]);
                simdgroup_multiply_accumulate(C[2][1], A0, B1, C[2][1]);
            }
            if (n_m8 > 3u) {
                simdgroup_load(A1, sX + 24u * 36u + ks, 36ul);
                simdgroup_multiply_accumulate(C[3][0], A1, B0, C[3][0]);
                simdgroup_multiply_accumulate(C[3][1], A1, B1, C[3][1]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint y_stride = (p.pad0 != 0u) ? p.pad0 : p.M;
    threadgroup float* myC = c_out + sg * 128u;
    const uint cb = r0 + sg * 16u;
    for (uint bi = 0u; bi < n_m8; ++bi) {
        const uint t_base = t0 + bi * 8u;
        simdgroup_store(C[bi][0], myC + 0u, 16ul);
        simdgroup_store(C[bi][1], myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4u);
            const uint lc = lane & 15u;
            if ((t_base + lr) < p.B && (cb + lc) < p.M) {
                y[ulong(t_base + lr) * ulong(y_stride) + ulong(cb + lc)] = bfloat(myC[lr * 16u + lc]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 6b. High-Throughput Prefill MMA GEMM (BM = 64, BN = 32, BK = 32, 2D L2 Swizzle)
//     Halves quantized weight dequantization ALU for T >= 48 (2x token reuse per
//     dequantized weight tile) at identical 6.9 KB TG SRAM (0 extra RAM, 4 TGs/core)
//     and identical K-reduction order (0-ULP bit-exact with BM=32, BN=64).
//     Grid: ((M + 31) / 32, (B + 63) / 64, 1), TG: (128, 1, 1)
// =============================================================================

template <uint FMT, bool ORA_OPT = false>
static inline void iq_gemm_prefill_bm64_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device bfloat*          y,
    const device IqTables*  tbl,
    constant IqGemvParams&  p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint2 tgid, uint2 ntg, uint tid, uint sg, uint lane)
{
    // 2D L2 panel swizzle (GROUP_N = 8 -> 256 weight rows/panel, matching 4*64).
    const uint linear     = tgid.y * ntg.x + tgid.x;
    const uint panel_size = 8u * ntg.y;
    const uint panel      = linear / panel_size;
    const uint in_panel   = linear % panel_size;
    const uint n_start    = panel * 8u;
    const uint group_w    = metal::min(8u, ntg.x - n_start);
    const uint m_blk      = in_panel / group_w;
    const uint n_blk      = n_start + (in_panel % group_w);

    const uint t0 = m_blk * 64u;
    const uint r0 = n_blk * 32u;
    if (t0 >= p.B || r0 >= p.M) {
        return;
    }

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint  n_blocks = p.N >> 8u;
    const uint  n_sub32  = p.N >> 5u;
    const uint  blk_u    = iq_block_bytes(FMT);
    const ulong row_b    = ulong(n_blocks) * ulong(blk_u);
    const ulong x_row_u4 = ulong(p.N >> 3u);

    // Warp-specialized cooperative tile load (100% simdgroup-uniform, zero divergence):
    //   sg 0..1 (tid  0..63): dequantize 32 weight rows x 32 K into sW[32 * 36] (half the ALU!)
    //   sg 2..3 (tid 64..127): load 64 token rows x 32 K (2x32 coalesced passes) into sX[64 * 36]
    const uint w_loc     = (tid & 63u) >> 1u; // 0..31
    const uint w_hlf     = tid & 1u;          // 0..1
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row_idx) * row_b;
    threadgroup half* sw_col = sW + (w_hlf * 16u) * 36u + w_loc;

    const uint x_loc  = (tid & 63u) >> 1u; // 0..31
    const uint x_hlf  = tid & 1u;          // 0..1 (16 BF16 = 2x uint4)
    const uint x_row0 = metal::min(t0 + x_loc, p.B - 1u);
    const uint x_row1 = metal::min(t0 + x_loc + 32u, p.B - 1u);
    const device uint4* x4_row0 = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row0) * x_row_u4 + ulong(x_hlf * 2u);
    const device uint4* x4_row1 = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row1) * x_row_u4 + ulong(x_hlf * 2u);
    threadgroup half4* sx_dst4_0 = reinterpret_cast<threadgroup half4*>(sX + x_loc * 36u + x_hlf * 16u);
    threadgroup half4* sx_dst4_1 = reinterpret_cast<threadgroup half4*>(sX + (x_loc + 32u) * 36u + x_hlf * 16u);

    const uint sg_m      = sg >> 1u;          // 0 -> rows 0..31,  1 -> rows 32..63
    const uint sg_n      = sg & 1u;           // 0 -> cols 0..15,  1 -> cols 16..31
    const uint x_sg_base = sg_m * 32u * 36u;
    const uint w_sg_col  = sg_n * 16u;

    // Partial prefill tile trimming (`oxinfer` fbaf1517, `GLIMMER_PARTIAL_TILE_TRIM`):
    const bool trim     = (p.pad1 & 1u) != 0u;
    const uint tg_rem   = metal::min(64u, p.B - t0);
    const uint sg_t0    = t0 + sg_m * 32u;
    const uint sg_rem   = (sg_t0 < p.B) ? metal::min(32u, p.B - sg_t0) : 0u;
    const uint n_m8     = trim ? ((sg_rem + 7u) >> 3u) : 4u;
    const uint x_lim_lo = trim ? (((metal::min(32u, tg_rem) + 7u) >> 3u) * 8u) : 32u;
    const uint x_lim_hi = trim ? ((tg_rem > 32u) ? (((tg_rem - 32u + 7u) >> 3u) * 8u) : 0u) : 32u;

    for (uint sub = 0u; sub < n_sub32; ++sub) {
        if (sg < 2u) {
            iq_dequant16_col_dev<FMT, ORA_OPT>(w_row_ptr + (sub >> 3u) * blk_u, sub & 7u, w_hlf, tbl, sw_col, 36u);
        } else {
            const uint s_off = sub * 4u;
            if (!trim || x_loc < x_lim_lo) {
                const uint4 xv00 = x4_row0[s_off + 0u];
                const uint4 xv01 = x4_row0[s_off + 1u];
                sx_dst4_0[0] = iq_bf4_u2_to_half4(xv00.xy);
                sx_dst4_0[1] = iq_bf4_u2_to_half4(xv00.zw);
                sx_dst4_0[2] = iq_bf4_u2_to_half4(xv01.xy);
                sx_dst4_0[3] = iq_bf4_u2_to_half4(xv01.zw);
            }
            if (x_lim_hi > 0u && (!trim || x_loc < x_lim_hi)) {
                const uint4 xv10 = x4_row1[s_off + 0u];
                const uint4 xv11 = x4_row1[s_off + 1u];
                sx_dst4_1[0] = iq_bf4_u2_to_half4(xv10.xy);
                sx_dst4_1[1] = iq_bf4_u2_to_half4(xv10.zw);
                sx_dst4_1[2] = iq_bf4_u2_to_half4(xv11.xy);
                sx_dst4_1[3] = iq_bf4_u2_to_half4(xv11.zw);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (n_m8 > 0u) {
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 B0, B1, A0, A1;
                simdgroup_load(B0, sW + ks * 36u + w_sg_col + 0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u + w_sg_col + 8u, 36ul);
                simdgroup_load(A0, sX + x_sg_base +  0u * 36u + ks, 36ul);
                simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
                simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                if (n_m8 > 1u) {
                    simdgroup_load(A1, sX + x_sg_base +  8u * 36u + ks, 36ul);
                    simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
                    simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
                }
                if (n_m8 > 2u) {
                    simdgroup_load(A0, sX + x_sg_base + 16u * 36u + ks, 36ul);
                    simdgroup_multiply_accumulate(C[2][0], A0, B0, C[2][0]);
                    simdgroup_multiply_accumulate(C[2][1], A0, B1, C[2][1]);
                }
                if (n_m8 > 3u) {
                    simdgroup_load(A1, sX + x_sg_base + 24u * 36u + ks, 36ul);
                    simdgroup_multiply_accumulate(C[3][0], A1, B0, C[3][0]);
                    simdgroup_multiply_accumulate(C[3][1], A1, B1, C[3][1]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint y_stride = (p.pad0 != 0u) ? p.pad0 : p.M;
    threadgroup float* myC = c_out + sg * 128u;
    const uint cb = r0 + sg_n * 16u;
    for (uint bi = 0u; bi < n_m8; ++bi) {
        const uint t_base = t0 + sg_m * 32u + bi * 8u;
        simdgroup_store(C[bi][0], myC + 0u, 16ul);
        simdgroup_store(C[bi][1], myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4u);
            const uint lc = lane & 15u;
            if ((t_base + lr) < p.B && (cb + lc) < p.M) {
                y[ulong(t_base + lr) * ulong(y_stride) + ulong(cb + lc)] = bfloat(myC[lr * 16u + lc]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 7. 4-SG TG-LUT LM Head Shortlist (16-row tiles, DFlash-2) -> FP32 Logits
//    BN = 64 rows/TG (4 tiles/TG), BK = 32, TG = 128, column-major sW[32*72]
//    Grid: ((m_active * 16 + 63) / 64, 1, 1), TG: (128, 1, 1)
// =============================================================================

template <uint FMT, bool ORA_OPT = false>
static inline void iq_lm_head_shortlist_impl(
    const device bfloat*         x,
    const device uchar*          w,
    const device uint*           tile_ids,
    device float*                out,
    IqLutRef                     lut,
    constant IqShortlistParams&  p,
    threadgroup half*            sX,
    threadgroup half*            sW,
    threadgroup float*           c_out,
    uint tg_id, uint tid, uint sg, uint lane)
{
    const uint out_rows = p.m_active * 16u;
    const uint B  = p.B;
    const uint r0 = tg_id * 64u;
    if (B == 0u || out_rows == 0u || r0 >= out_rows) {
        return;
    }

    const uint  n_blocks = p.N >> 8u;
    const uint  n_sub32  = p.N >> 5u;
    const uint  blk_u    = iq_block_bytes(FMT);
    const ulong row_b    = ulong(n_blocks) * ulong(blk_u);
    const ulong x_row_u4 = ulong(p.N >> 3u);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint w_loc   = tid >> 1u; // 0..63
    const uint w_hlf   = tid & 1u;  // 0..1
    const uint dst_w   = r0 + w_loc;
    const uint src_w   = (dst_w < out_rows)
        ? (tile_ids[dst_w >> 4u] * 16u + (w_loc & 15u))
        : p.valid_vocab;
    const uint w_row   = metal::min(src_w, p.valid_vocab - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row) * row_b;
    threadgroup half* sw_col = sW + (w_hlf * 16u) * 72u + w_loc;

    const uint x_tok = tid >> 2u;
    const uint x_qtr = tid & 3u;
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    threadgroup float* myC = c_out + sg * 128u;
    const uint cb = r0 + sg * 16u;
    const uint lc = lane & 15u;
    const uint dst_out = cb + lc;
    const uint src_out = (dst_out < out_rows)
        ? (tile_ids[dst_out >> 4u] * 16u + lc)
        : p.valid_vocab;
    const bool valid_out = (dst_out < out_rows) && (src_out < p.valid_vocab);

    if (B <= 8u) {
        const bool load_x = (x_tok < 8u);
        const device uint4* x4_row = x4 + ulong(metal::min(x_tok, B - 1u)) * x_row_u4 + ulong(x_qtr);
        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            if (load_x) {
                const uint4 xv = x4_row[sub * 4u];
                sx_dst4[0] = iq_bf4_u2_to_half4(xv.xy);
                sx_dst4[1] = iq_bf4_u2_to_half4(xv.zw);
            }
            iq_dequant16_col_tg<FMT, ORA_OPT>(w_row_ptr + (sub >> 3u) * blk_u, sub & 7u, w_hlf, lut, sw_col, 72u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, B0, B1;
                simdgroup_load(A0, sX + ks, 36ul);
                simdgroup_load(B0, sW + ks * 72u + sg * 16u + 0u, 72ul);
                simdgroup_load(B1, sW + ks * 72u + sg * 16u + 8u, 72ul);
                simdgroup_multiply_accumulate(C0, A0, B0, C0);
                simdgroup_multiply_accumulate(C1, A0, B1, C1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(C0, myC + 0u, 16ul);
        simdgroup_store(C1, myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4u);
            if (lr < B && dst_out < out_rows) {
                const float val = valid_out
                    ? iq_apply_logit_post(myC[lr * 16u + lc], p.logit_scale, p.softcap)
                    : -INFINITY;
                out[ulong(lr) * ulong(out_rows) + ulong(dst_out)] = val;
            }
        }
        return;
    }

    const bool load_x = (x_tok < 16u);
    for (uint b0 = 0u; b0 < B; b0 += 16u) {
        const uint nb = metal::min(16u, B - b0);
        const device uint4* x4_row = x4 + ulong(b0 + metal::min(x_tok, nb - 1u)) * x_row_u4 + ulong(x_qtr);
        simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            if (load_x) {
                const uint4 xv = x4_row[sub * 4u];
                sx_dst4[0] = iq_bf4_u2_to_half4(xv.xy);
                sx_dst4[1] = iq_bf4_u2_to_half4(xv.zw);
            }
            iq_dequant16_col_tg<FMT, ORA_OPT>(w_row_ptr + (sub >> 3u) * blk_u, sub & 7u, w_hlf, lut, sw_col, 72u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 72u + sg * 16u + 0u, 72ul);
                simdgroup_load(B1, sW + ks * 72u + sg * 16u + 8u, 72ul);
                simdgroup_multiply_accumulate(C00, A0, B0, C00);
                simdgroup_multiply_accumulate(C01, A0, B1, C01);
                simdgroup_multiply_accumulate(C10, A1, B0, C10);
                simdgroup_multiply_accumulate(C11, A1, B1, C11);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        simdgroup_store(C00, myC + 0u, 16ul);
        simdgroup_store(C01, myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4u);
            if (lr < nb && dst_out < out_rows) {
                const float val = valid_out
                    ? iq_apply_logit_post(myC[lr * 16u + lc], p.logit_scale, p.softcap)
                    : -INFINITY;
                out[ulong(b0 + lr) * ulong(out_rows) + ulong(dst_out)] = val;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C10, myC + 0u, 16ul);
        simdgroup_store(C11, myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (nb > 8u) {
            const uint n1 = nb - 8u;
            for (uint r = 0u; r < 8u; r += 2u) {
                const uint lr = r + (lane >> 4u);
                if (lr < n1 && dst_out < out_rows) {
                    const float val = valid_out
                        ? iq_apply_logit_post(myC[lr * 16u + lc], p.logit_scale, p.softcap)
                        : -INFINITY;
                    out[ulong(b0 + 8u + lr) * ulong(out_rows) + ulong(dst_out)] = val;
                }
            }
        }
        if (b0 + 16u < B) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 8. Per-Format Cooperative Threadgroup LUT Setup Macros
// =============================================================================

#define IQ_LUT_SETUP_NONE(tid, TGS, tbl) \
    (void)(tid); (void)(tbl); \
    IqLutRef lut = { nullptr, nullptr, nullptr, nullptr, nullptr };

#define IQ_LUT_SETUP_IQ3S(tid, TGS, tbl) \
    threadgroup half4 tg_lut[512]; \
    threadgroup ushort4 tg_sxor[16]; \
    for (uint i = (tid); i < 512u; i += (TGS)) { \
        tg_lut[i] = half4(as_type<uchar4>((tbl)->iq3s_grid[i])); \
    } \
    if ((tid) < 16u) { \
        tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    IqLutRef lut = { tg_lut, nullptr, nullptr, nullptr, tg_sxor };

#define IQ_LUT_SETUP_IQ3XXS(tid, TGS, tbl) \
    threadgroup half4 tg_lut[256]; \
    threadgroup ushort4 tg_sxor[16]; \
    for (uint i = (tid); i < 256u; i += (TGS)) { \
        tg_lut[i] = half4(as_type<uchar4>((tbl)->iq3xxs_grid[i])); \
    } \
    if ((tid) < 16u) { \
        tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    IqLutRef lut = { tg_lut, nullptr, nullptr, nullptr, tg_sxor };

#define IQ_LUT_SETUP_IQ2XXS(tid, TGS, tbl) \
    threadgroup half4 tg_lut[512]; \
    threadgroup ushort4 tg_sxor[16]; \
    { \
        const device uint* src = reinterpret_cast<const device uint*>((tbl)->iq2xxs_grid); \
        for (uint i = (tid); i < 512u; i += (TGS)) { \
            tg_lut[i] = half4(as_type<uchar4>(src[i])); \
        } \
    } \
    if ((tid) < 16u) { \
        tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    IqLutRef lut = { tg_lut, nullptr, nullptr, nullptr, tg_sxor };

#define IQ_LUT_SETUP_IQ2XS(tid, TGS, tbl) \
    threadgroup half4 tg_lut[1024]; \
    threadgroup ushort4 tg_sxor[16]; \
    { \
        const device uint* src = reinterpret_cast<const device uint*>((tbl)->iq2xs_grid); \
        for (uint i = (tid); i < 1024u; i += (TGS)) { \
            tg_lut[i] = half4(as_type<uchar4>(src[i])); \
        } \
    } \
    if ((tid) < 16u) { \
        tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    IqLutRef lut = { tg_lut, nullptr, nullptr, nullptr, tg_sxor };

// IQ2_S decode GEMV: 16.5 KB pre-unpacked `half4[2048]` at TG=256 (32 rows/TG, +55% T=1!)
#define IQ_LUT_SETUP_IQ2S_GEMV(tid, TGS, tbl) \
    threadgroup half4 tg_lut[2048]; \
    threadgroup ushort4 tg_sxor[16]; \
    { \
        const device uint* src = reinterpret_cast<const device uint*>((tbl)->iq2s_grid); \
        for (uint i = (tid); i < 2048u; i += (TGS)) { \
            tg_lut[i] = half4(as_type<uchar4>(src[i])); \
        } \
    } \
    if ((tid) < 16u) { \
        tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    IqLutRef lut = { tg_lut, nullptr, nullptr, nullptr, tg_sxor };

// IQ2_S MMA (`smallb`/`batch`/`shortlist`): 8.3 KB packed `uint[2048]` -> 14 KB total = 2 TGs/core!
#define IQ_LUT_SETUP_IQ2S_MMA(tid, TGS, tbl) \
    threadgroup uint tg_lut[2048]; \
    threadgroup ushort4 tg_sxor[16]; \
    { \
        const device uint* src = reinterpret_cast<const device uint*>((tbl)->iq2s_grid); \
        for (uint i = (tid); i < 2048u; i += (TGS)) { \
            tg_lut[i] = src[i]; \
        } \
    } \
    if ((tid) < 16u) { \
        tg_sxor[(tid)] = (ushort4((tid)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u); \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    IqLutRef lut = { nullptr, tg_lut, nullptr, nullptr, tg_sxor };

#define IQ_LUT_SETUP_IQ1M(tid, TGS, tbl) \
    alignas(4) threadgroup ushort tg_lut[2048]; \
    { \
        const device uint* src = reinterpret_cast<const device uint*>((tbl)->iq1s_grid); \
        threadgroup uint* dst = reinterpret_cast<threadgroup uint*>(tg_lut); \
        for (uint i = (tid); i < 1024u; i += (TGS)) { \
            dst[i] = src[i]; \
        } \
    } \
    threadgroup_barrier(mem_flags::mem_threadgroup); \
    IqLutRef lut = { nullptr, nullptr, tg_lut, nullptr, nullptr };

// =============================================================================
// 9. Macro Instantiation for All 9 GGML Superblock Formats (+ ORA/UZU `_ora` A/B Variants)
// =============================================================================

#define DEFINE_IQ_SMALLB_4SG(NAME, SUF, FMT, LUT_MMA, ORA_OPT)                    \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void iq_##NAME##_gemv_smallb_b8##SUF(                                      \
    const device bfloat*    x   [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_MMA(tid, 128u, tbl);                                                      \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[8 * 36];                                          \
            alignas(16) half sW[32 * 72];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[4 * 128];                                         \
    } smem;                                                                       \
    iq_gemv_smallb_b8_impl<FMT, false, ORA_OPT>(x, w, y, lut, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, tid, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void iq_##NAME##_lm_head_batch_b8##SUF(                                    \
    const device bfloat*    x      [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_MMA(tid, 128u, tbl);                                                      \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[8 * 36];                                          \
            alignas(16) half sW[32 * 72];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[4 * 128];                                         \
    } smem;                                                                       \
    iq_gemv_smallb_b8_impl<FMT, true, ORA_OPT>(x, w, logits, lut, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, tid, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void iq_##NAME##_gemv_smallb##SUF(                                         \
    const device bfloat*    x   [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_MMA(tid, 128u, tbl);                                                      \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[16 * 36];                                         \
            alignas(16) half sW[32 * 72];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[4 * 128];                                         \
    } smem;                                                                       \
    iq_gemv_smallb_impl<FMT, false, ORA_OPT>(x, w, y, lut, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, tid, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void iq_##NAME##_lm_head_batch##SUF(                                       \
    const device bfloat*    x      [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_MMA(tid, 128u, tbl);                                                      \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[16 * 36];                                         \
            alignas(16) half sW[32 * 72];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[4 * 128];                                         \
    } smem;                                                                       \
    iq_gemv_smallb_impl<FMT, true, ORA_OPT>(x, w, logits, lut, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, tid, sg, lane); \
}

#define DEFINE_IQ_SMALLB_1SG(NAME, SUF, FMT, LUT_MMA, ORA_OPT)                    \
[[max_total_threads_per_threadgroup(32)]]                                         \
kernel void iq_##NAME##_gemv_smallb_b8##SUF(                                      \
    const device bfloat*    x   [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[8 * 36];                                          \
            alignas(16) half sW[32 * 36];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[8 * 32];                                          \
    } smem;                                                                       \
    iq_gemv_smallb_b8_1sg_impl<FMT, false, ORA_OPT>(x, w, y, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(32)]]                                         \
kernel void iq_##NAME##_lm_head_batch_b8##SUF(                                    \
    const device bfloat*    x      [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[8 * 36];                                          \
            alignas(16) half sW[32 * 36];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[8 * 32];                                          \
    } smem;                                                                       \
    iq_gemv_smallb_b8_1sg_impl<FMT, true, ORA_OPT>(x, w, logits, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(32)]]                                         \
kernel void iq_##NAME##_gemv_smallb##SUF(                                         \
    const device bfloat*    x   [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[16 * 36];                                         \
            alignas(16) half sW[32 * 36];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[8 * 32];                                          \
    } smem;                                                                       \
    iq_gemv_smallb_1sg_impl<FMT, false, ORA_OPT>(x, w, y, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(32)]]                                         \
kernel void iq_##NAME##_lm_head_batch##SUF(                                       \
    const device bfloat*    x      [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[16 * 36];                                         \
            alignas(16) half sW[32 * 36];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[8 * 32];                                          \
    } smem;                                                                       \
    iq_gemv_smallb_1sg_impl<FMT, true, ORA_OPT>(x, w, logits, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}

#define DEFINE_IQ_T14_KERNELS(NAME, SUF, FMT, T1_TGS, T1_SPLIT, T1_LUT, T24_TGS, T24_NR4, LUT_GEMV, ORA_OPT) \
[[max_total_threads_per_threadgroup(T1_TGS)]]                                     \
kernel void iq_##NAME##_gemv_t1##SUF(                                             \
    const device bfloat*    x   [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    T1_LUT(tid, T1_TGS, tbl);                                                     \
    iq_gemv_t1_impl<FMT, T1_TGS, T1_SPLIT, false, ORA_OPT>(x, w, y, lut, tbl, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_gemv_t2##SUF(                                             \
    const device bfloat*    x   [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_tc_direct_impl<FMT, T24_TGS, 2u, false, ORA_OPT>(x, w, y, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_gemv_t3##SUF(                                             \
    const device bfloat*    x   [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_tc_direct_impl<FMT, T24_TGS, 3u, false, ORA_OPT>(x, w, y, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_gemv_t4##SUF(                                             \
    const device bfloat*    x   [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_tc_direct_impl<FMT, T24_TGS, 4u, false, ORA_OPT>(x, w, y, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_gemv_t2_xt##SUF(                                          \
    const device half2*     xt  [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_t2_xt_impl<FMT, T24_TGS, T24_NR4, false, ORA_OPT>(xt, w, y, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_gemv_t3_xt##SUF(                                          \
    const device half4*     xt  [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_t3_xt_impl<FMT, T24_TGS, T24_NR4, false, ORA_OPT>(xt, w, y, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_gemv_t4_xt##SUF(                                          \
    const device half4*     xt  [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_t4_xt_impl<FMT, T24_TGS, T24_NR4, false, ORA_OPT>(xt, w, y, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T1_TGS)]]                                     \
kernel void iq_##NAME##_lm_head_t1##SUF(                                          \
    const device bfloat*    x      [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    T1_LUT(tid, T1_TGS, tbl);                                                     \
    iq_gemv_t1_impl<FMT, T1_TGS, T1_SPLIT, true, ORA_OPT>(x, w, logits, lut, tbl, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_lm_head_t2##SUF(                                          \
    const device bfloat*    x      [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_tc_direct_impl<FMT, T24_TGS, 2u, true, ORA_OPT>(x, w, logits, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_lm_head_t3##SUF(                                          \
    const device bfloat*    x      [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_tc_direct_impl<FMT, T24_TGS, 3u, true, ORA_OPT>(x, w, logits, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_lm_head_t4##SUF(                                          \
    const device bfloat*    x      [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_tc_direct_impl<FMT, T24_TGS, 4u, true, ORA_OPT>(x, w, logits, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_lm_head_t2_xt##SUF(                                       \
    const device half2*     xt     [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_t2_xt_impl<FMT, T24_TGS, T24_NR4, true, ORA_OPT>(xt, w, logits, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_lm_head_t3_xt##SUF(                                       \
    const device half4*     xt     [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_t3_xt_impl<FMT, T24_TGS, T24_NR4, true, ORA_OPT>(xt, w, logits, lut, p, tg_id, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(T24_TGS)]]                                    \
kernel void iq_##NAME##_lm_head_t4_xt##SUF(                                       \
    const device half4*     xt     [[buffer(0)]],                                 \
    const device uchar*     w      [[buffer(1)]],                                 \
    device float*           logits [[buffer(2)]],                                 \
    const device IqTables*  tbl    [[buffer(3)]],                                 \
    constant IqGemvParams&  p      [[buffer(4)]],                                 \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_GEMV(tid, T24_TGS, tbl);                                                  \
    iq_gemv_t4_xt_impl<FMT, T24_TGS, T24_NR4, true, ORA_OPT>(xt, w, logits, lut, p, tg_id, sg, lane); \
}

#define DEFINE_IQ_MMA_KERNELS(NAME, SUF, FMT, LUT_MMA, SMALLB_MACRO, ORA_OPT)     \
SMALLB_MACRO(NAME, SUF, FMT, LUT_MMA, ORA_OPT)                                    \
                                                                                  \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void iq_##NAME##_gemm_prefill##SUF(                                        \
    const device bfloat*    x   [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint2 tgid [[threadgroup_position_in_grid]],                                  \
    uint2 ntg  [[threadgroups_per_grid]],                                         \
    uint  tid  [[thread_index_in_threadgroup]],                                   \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                \
    uint  lane [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[32 * 36];                                         \
            alignas(16) half sW[32 * 72];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[4 * 128];                                         \
    } smem;                                                                       \
    iq_gemm_prefill_impl<FMT, ORA_OPT>(x, w, y, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tgid, ntg, tid, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void iq_##NAME##_gemm_prefill_bm64##SUF(                                   \
    const device bfloat*    x   [[buffer(0)]],                                    \
    const device uchar*     w   [[buffer(1)]],                                    \
    device bfloat*          y   [[buffer(2)]],                                    \
    const device IqTables*  tbl [[buffer(3)]],                                    \
    constant IqGemvParams&  p   [[buffer(4)]],                                    \
    uint2 tgid [[threadgroup_position_in_grid]],                                  \
    uint2 ntg  [[threadgroups_per_grid]],                                         \
    uint  tid  [[thread_index_in_threadgroup]],                                   \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                \
    uint  lane [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[64 * 36];                                         \
            alignas(16) half sW[32 * 36];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[4 * 128];                                         \
    } smem;                                                                       \
    iq_gemm_prefill_bm64_impl<FMT, ORA_OPT>(x, w, y, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tgid, ntg, tid, sg, lane); \
}                                                                                 \
                                                                                  \
[[max_total_threads_per_threadgroup(128)]]                                        \
kernel void iq_##NAME##_lm_head_shortlist##SUF(                                   \
    const device bfloat*        x        [[buffer(0)]],                           \
    const device uchar*         w        [[buffer(1)]],                           \
    const device uint*          tile_ids [[buffer(2)]],                           \
    device float*               out      [[buffer(3)]],                           \
    const device IqTables*      tbl      [[buffer(4)]],                           \
    constant IqShortlistParams& p        [[buffer(5)]],                           \
    uint tg_id [[threadgroup_position_in_grid]],                                  \
    uint tid   [[thread_index_in_threadgroup]],                                   \
    uint sg    [[simdgroup_index_in_threadgroup]],                                \
    uint lane  [[thread_index_in_simdgroup]])                                     \
{                                                                                 \
    LUT_MMA(tid, 128u, tbl);                                                      \
    alignas(16) threadgroup union {                                               \
        struct {                                                                  \
            alignas(16) half sX[16 * 36];                                         \
            alignas(16) half sW[32 * 72];                                         \
        } tiles;                                                                  \
        alignas(16) float c_out[4 * 128];                                         \
    } smem;                                                                       \
    iq_lm_head_shortlist_impl<FMT, ORA_OPT>(x, w, tile_ids, out, lut, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, tid, sg, lane); \
}

#define DEFINE_IQ_KERNELS(NAME, FMT, T1_TGS, T1_SPLIT, T1_LUT, T24_TGS, T24_NR4, LUT_GEMV, LUT_MMA, SMALLB_MACRO) \
    DEFINE_IQ_T14_KERNELS(NAME, , FMT, T1_TGS, T1_SPLIT, T1_LUT, T24_TGS, T24_NR4, LUT_GEMV, false) \
    DEFINE_IQ_MMA_KERNELS(NAME, , FMT, LUT_MMA, SMALLB_MACRO, false)

// Baseline kernels (GLIMMER_ORA_IQ_OPT=0):
//                NAME    FMT            T1_TG  T1_SPL T1_LUT                  T24_TG NR4    T24_LUT                 MMA_LUT                SMALLB
DEFINE_IQ_KERNELS(q5k,    IQ_FMT_Q5K,     64,   false, IQ_LUT_SETUP_NONE,       64,   false, IQ_LUT_SETUP_NONE,      IQ_LUT_SETUP_NONE,     DEFINE_IQ_SMALLB_4SG)
DEFINE_IQ_KERNELS(iq4xs,  IQ_FMT_IQ4XS,   64,   false, IQ_LUT_SETUP_NONE,       64,   false, IQ_LUT_SETUP_NONE,      IQ_LUT_SETUP_NONE,     DEFINE_IQ_SMALLB_4SG)
DEFINE_IQ_KERNELS(iq3s,   IQ_FMT_IQ3S,   128,   true,  IQ_LUT_SETUP_IQ3S,      128,   false, IQ_LUT_SETUP_IQ3S,      IQ_LUT_SETUP_IQ3S,     DEFINE_IQ_SMALLB_4SG)
DEFINE_IQ_KERNELS(iq3xxs, IQ_FMT_IQ3XXS, 128,   true,  IQ_LUT_SETUP_IQ3XXS,    128,   false, IQ_LUT_SETUP_IQ3XXS,    IQ_LUT_SETUP_IQ3XXS,   DEFINE_IQ_SMALLB_4SG)
DEFINE_IQ_KERNELS(iq2s,   IQ_FMT_IQ2S,   256,   true,  IQ_LUT_SETUP_IQ2S_GEMV, 256,   true,  IQ_LUT_SETUP_IQ2S_GEMV, IQ_LUT_SETUP_IQ2S_MMA, DEFINE_IQ_SMALLB_4SG)
DEFINE_IQ_KERNELS(iq2xs,  IQ_FMT_IQ2XS,  128,   true,  IQ_LUT_SETUP_IQ2XS,     128,   true,  IQ_LUT_SETUP_IQ2XS,     IQ_LUT_SETUP_IQ2XS,    DEFINE_IQ_SMALLB_1SG)
DEFINE_IQ_KERNELS(iq2xxs, IQ_FMT_IQ2XXS,  64,   false, IQ_LUT_SETUP_NONE,      128,   false, IQ_LUT_SETUP_IQ2XXS,    IQ_LUT_SETUP_IQ2XXS,   DEFINE_IQ_SMALLB_1SG)
DEFINE_IQ_KERNELS(iq1m,   IQ_FMT_IQ1M,   128,   false, IQ_LUT_SETUP_IQ1M,      128,   false, IQ_LUT_SETUP_IQ1M,      IQ_LUT_SETUP_IQ1M,     DEFINE_IQ_SMALLB_1SG)
DEFINE_IQ_KERNELS(q6k,    IQ_FMT_Q6K,     64,   false, IQ_LUT_SETUP_NONE,       64,   false, IQ_LUT_SETUP_NONE,      IQ_LUT_SETUP_NONE,     DEFINE_IQ_SMALLB_4SG)

// ORA/UZU `_ora` kernels (GLIMMER_ORA_IQ_OPT=1):
//   - IQ4_XS: register-only LUT across ALL decode (T=1..4) and MMA/prefill/shortlist kernels
//   - IQ3_S/IQ3_XXS/IQ2_S/IQ2_XS/IQ2_XXS: 3-op 0x6400 FP16-magic scaled unpack + odd_scale
//   - Q5_K/Q6_K: branchless UZU 0x5400/0x6400 half high/low-nibble unpack
DEFINE_IQ_T14_KERNELS(iq4xs,  _ora, IQ_FMT_IQ4XS,   64, false, IQ_LUT_SETUP_NONE, 64, false, IQ_LUT_SETUP_NONE, true)
DEFINE_IQ_MMA_KERNELS(iq4xs,  _ora, IQ_FMT_IQ4XS,   IQ_LUT_SETUP_NONE,     DEFINE_IQ_SMALLB_4SG, true)
DEFINE_IQ_MMA_KERNELS(q5k,    _ora, IQ_FMT_Q5K,     IQ_LUT_SETUP_NONE,     DEFINE_IQ_SMALLB_4SG, true)
DEFINE_IQ_MMA_KERNELS(iq3s,   _ora, IQ_FMT_IQ3S,    IQ_LUT_SETUP_IQ3S,     DEFINE_IQ_SMALLB_4SG, true)
DEFINE_IQ_MMA_KERNELS(iq3xxs, _ora, IQ_FMT_IQ3XXS,  IQ_LUT_SETUP_IQ3XXS,   DEFINE_IQ_SMALLB_4SG, true)
DEFINE_IQ_MMA_KERNELS(iq2s,   _ora, IQ_FMT_IQ2S,    IQ_LUT_SETUP_IQ2S_MMA, DEFINE_IQ_SMALLB_4SG, true)
DEFINE_IQ_MMA_KERNELS(iq2xs,  _ora, IQ_FMT_IQ2XS,   IQ_LUT_SETUP_IQ2XS,    DEFINE_IQ_SMALLB_1SG, true)
DEFINE_IQ_MMA_KERNELS(iq2xxs, _ora, IQ_FMT_IQ2XXS,  IQ_LUT_SETUP_IQ2XXS,   DEFINE_IQ_SMALLB_1SG, true)
DEFINE_IQ_MMA_KERNELS(q6k,    _ora, IQ_FMT_Q6K,     IQ_LUT_SETUP_NONE,     DEFINE_IQ_SMALLB_4SG, true)

// =============================================================================
// Field-Denormal T=1 GEMV + Zero-LUT Quartic IQ4_XS (`Niko1221/Strata` 9fbc6ab, 32fc2bf)
//   - Startup hardware probe `iq_fd_probe` (1,040 elems: 1,024 FP16 subnormals + 16 IQ4_NL codes)
//   - Zero-LUT 4-FMA FP32 Horner quartic `fd_iq4` + `12582912.0f` RNE under safe fp math
//   - 1 AND + 1 FMA per weight, zero int->float conversion for IQ4_XS / Q5_K / Q6_K
// =============================================================================

static inline float fd_iq4_from_subnorm_lo(half h) {
    #pragma METAL fp math_mode(safe)
    const float x = float(h);
    float y = metal::fma(1.25659258e+26f, x, 1.46801559e+20f);
    y = metal::fma(y, x, -3.86163127e+14f);
    y = metal::fma(y, x, 405569568.0f);
    y = metal::fma(y, x, -126.567009f);
    return (y + 12582912.0f) - 12582912.0f;
}

static inline float fd_iq4_from_subnorm_hi(half h) {
    #pragma METAL fp math_mode(safe)
    const float x = float(h);
    float y = metal::fma(1.9174081e+21f, x, 3.58402243e+16f);
    y = metal::fma(y, x, -1.50844971e+12f);
    y = metal::fma(y, x, 25348098.0f);
    y = metal::fma(y, x, -126.567009f);
    return (y + 12582912.0f) - 12582912.0f;
}

static inline float fd_iq4(uint q) {
    return fd_iq4_from_subnorm_lo(as_type<half>(ushort(q & 0xFu)));
}

// Startup hardware probe (1,040 elements):
//   [0..1023]:    `float(as_type<half>(ushort(tid))) * 2^24` must equal `float(tid)` bit-exactly
//   [1024..1039]: `fd_iq4(tid - 1024)` must equal `float(iq_kvalues_iq4nl_h[q])` bit-exactly
// Grid: threadgroups = (5, 1, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void iq_fd_probe(
    device float* out [[buffer(0)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid < 1024u) {
        out[tid] = float(as_type<half>(ushort(tid))) * 16777216.0f;
    } else if (tid < 1040u) {
        out[tid] = fd_iq4(tid - 1024u);
    }
}

template <uint FMT>
static inline float iq_fast_dot16_fd(
    const device uchar* blk,
    uint                l16,
    IqX16               xv)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;

    if (FMT == IQ_FMT_IQ4XS) {
        const uint scales_h = uint(iq_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (ib32 >> 1u)]) >> (4u * (ib32 & 1u))) & 0xFu)
                      | (((scales_h >> (2u * ib32)) & 3u) << 4u);
        const float dl = float(iq_ld_half(blk)) * float(int(ls) - 32);
        const device uint* qs = reinterpret_cast<const device uint*>(blk + 8u + ib32 * 16u);
        float acc = 0.0f;
        if (hi16 == 0u) {
            #define IQ4XS_FD_LO4(QW, XV) { \
                const half2 h02 = as_type<half2>((QW) & 0x000F000Fu); \
                const half2 h13 = as_type<half2>(((QW) >> 8u) & 0x000F000Fu); \
                acc = metal::fma(fd_iq4_from_subnorm_lo(h02.x), (XV).x, acc); \
                acc = metal::fma(fd_iq4_from_subnorm_lo(h13.x), (XV).y, acc); \
                acc = metal::fma(fd_iq4_from_subnorm_lo(h02.y), (XV).z, acc); \
                acc = metal::fma(fd_iq4_from_subnorm_lo(h13.y), (XV).w, acc); \
            }
            IQ4XS_FD_LO4(qs[0], xv.x0);
            IQ4XS_FD_LO4(qs[1], xv.x1);
            IQ4XS_FD_LO4(qs[2], xv.x2);
            IQ4XS_FD_LO4(qs[3], xv.x3);
            #undef IQ4XS_FD_LO4
        } else {
            #define IQ4XS_FD_HI4(QW, XV) { \
                const half2 h02 = as_type<half2>((QW) & 0x00F000F0u); \
                const half2 h13 = as_type<half2>(((QW) >> 8u) & 0x00F000F0u); \
                acc = metal::fma(fd_iq4_from_subnorm_hi(h02.x), (XV).x, acc); \
                acc = metal::fma(fd_iq4_from_subnorm_hi(h13.x), (XV).y, acc); \
                acc = metal::fma(fd_iq4_from_subnorm_hi(h02.y), (XV).z, acc); \
                acc = metal::fma(fd_iq4_from_subnorm_hi(h13.y), (XV).w, acc); \
            }
            IQ4XS_FD_HI4(qs[0], xv.x0);
            IQ4XS_FD_HI4(qs[1], xv.x1);
            IQ4XS_FD_HI4(qs[2], xv.x2);
            IQ4XS_FD_HI4(qs[3], xv.x3);
            #undef IQ4XS_FD_HI4
        }
        return dl * acc;
    }

    if (FMT == IQ_FMT_Q5K) {
        const half2 dm = *(reinterpret_cast<const device half2*>(blk));
        const float d = float(dm.x), dmin = float(dm.y);
        uint sc, mn;
        if (ib32 < 4u) {
            sc = uint(blk[4u + ib32]) & 63u;
            mn = uint(blk[8u + ib32]) & 63u;
        } else {
            sc = (uint(blk[8u + ib32]) & 0x0Fu) | ((uint(blk[ib32]) >> 6u) << 4u);
            mn = (uint(blk[8u + ib32]) >> 4u)   | ((uint(blk[4u + ib32]) >> 6u) << 4u);
        }
        const float dl = d * float(sc);
        const float ml = -dmin * float(mn);
        const bool  odd32    = (ib32 & 1u) != 0u;
        const uint  ql_mask  = odd32 ? 0x00F000F0u : 0x000F000Fu;
        const uint  qh_mask  = 0x00010001u << ib32;
        const float ql_scale = odd32 ? 1048576.0f : 16777216.0f;
        const float qh_scale = as_type<float>((127u + 28u - ib32) << 23u);
        const uint  off      = hi16 * 16u;
        const uint4 qh4      = *(reinterpret_cast<const device uint4*>(blk + 16u + off));
        const uint4 ql4      = *(reinterpret_cast<const device uint4*>(blk + 48u + (ib32 >> 1u) * 32u + off));
        float dq_lo = 0.0f;
        float dq_hi = 0.0f;
        #define Q5K_FD4(QL, QH, XV) { \
            const half2 lo02 = as_type<half2>((QL) & ql_mask); \
            const half2 lo13 = as_type<half2>(((QL) >> 8u) & ql_mask); \
            const half2 hi02 = as_type<half2>((QH) & qh_mask); \
            const half2 hi13 = as_type<half2>(((QH) >> 8u) & qh_mask); \
            dq_lo = metal::fma(float(lo02.x), (XV).x, dq_lo); \
            dq_lo = metal::fma(float(lo13.x), (XV).y, dq_lo); \
            dq_lo = metal::fma(float(lo02.y), (XV).z, dq_lo); \
            dq_lo = metal::fma(float(lo13.y), (XV).w, dq_lo); \
            dq_hi = metal::fma(float(hi02.x), (XV).x, dq_hi); \
            dq_hi = metal::fma(float(hi13.x), (XV).y, dq_hi); \
            dq_hi = metal::fma(float(hi02.y), (XV).z, dq_hi); \
            dq_hi = metal::fma(float(hi13.y), (XV).w, dq_hi); \
        }
        Q5K_FD4(ql4.x, qh4.x, xv.x0);
        Q5K_FD4(ql4.y, qh4.y, xv.x1);
        Q5K_FD4(ql4.z, qh4.z, xv.x2);
        Q5K_FD4(ql4.w, qh4.w, xv.x3);
        #undef Q5K_FD4
        const float dq = metal::fma(ql_scale, dq_lo, qh_scale * dq_hi);
        return metal::fma(dl, dq, ml * (xv.sx01 + xv.sx23));
    }

    // IQ_FMT_Q6K (210 B)
    {
        const float d = float(iq_ld_half(blk + 208u));
        const uint half_i = ib32 >> 2u;
        const uint quad   = ib32 & 3u;
        const device uchar* ql = blk + half_i * 64u + ((quad & 1u) ? 32u : 0u) + hi16 * 16u;
        const device uchar* qh = blk + 128u + half_i * 32u + hi16 * 16u;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_i * 8u);
        const float ds = d * float(sc[hi16 + quad * 2u]);
        const bool  hi_ql    = (quad >= 2u);
        const uint  ql_mask  = hi_ql ? 0x00F000F0u : 0x000F000Fu;
        const uint  qh_sh    = quad * 2u;
        const uint  qh_mask  = 0x00030003u << qh_sh;
        const float ql_scale = hi_ql ? 1048576.0f : 16777216.0f;
        const float qh_scale = as_type<float>((127u + 28u - qh_sh) << 23u);
        float dq_lo = 0.0f;
        float dq_hi = 0.0f;
        #define Q6K_FD4(OFF, XV) { \
            const uint ql_w = iq_ld_u32_unaligned(ql + (OFF)); \
            const uint qh_w = iq_ld_u32_unaligned(qh + (OFF)); \
            const half2 lo02 = as_type<half2>(ql_w & ql_mask); \
            const half2 lo13 = as_type<half2>((ql_w >> 8u) & ql_mask); \
            const half2 hi02 = as_type<half2>(qh_w & qh_mask); \
            const half2 hi13 = as_type<half2>((qh_w >> 8u) & qh_mask); \
            dq_lo = metal::fma(float(lo02.x), (XV).x, dq_lo); \
            dq_lo = metal::fma(float(lo13.x), (XV).y, dq_lo); \
            dq_lo = metal::fma(float(lo02.y), (XV).z, dq_lo); \
            dq_lo = metal::fma(float(lo13.y), (XV).w, dq_lo); \
            dq_hi = metal::fma(float(hi02.x), (XV).x, dq_hi); \
            dq_hi = metal::fma(float(hi13.x), (XV).y, dq_hi); \
            dq_hi = metal::fma(float(hi02.y), (XV).z, dq_hi); \
            dq_hi = metal::fma(float(hi13.y), (XV).w, dq_hi); \
        }
        Q6K_FD4( 0u, xv.x0);
        Q6K_FD4( 4u, xv.x1);
        Q6K_FD4( 8u, xv.x2);
        Q6K_FD4(12u, xv.x3);
        #undef Q6K_FD4
        const float dq = metal::fma(ql_scale, dq_lo, qh_scale * dq_hi);
        return ds * metal::fma(-32.0f, xv.sx01 + xv.sx23, dq);
    }
}

template <uint FMT, bool IS_LM_HEAD>
static inline void iq_gemv_t1_fd_impl(
    const device bfloat*   x,
    const device uchar*    w,
    device void*           out_ptr,
    constant IqGemvParams& p,
    uint tg_id, uint sg, uint lane)
{
    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint r0     = tg_id * 16u + (sg * 2u + sub_id) * 4u;
    if (r0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(r0 + 1u, p.M - 1u);
    const uint r2 = metal::min(r0 + 2u, p.M - 1u);
    const uint r3 = metal::min(r0 + 3u, p.M - 1u);
    const uint  n_sb  = p.N >> 8u;
    const uint  blk_u = iq_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const device uchar* w0 = w + ulong(r0) * row_b;
    const device uchar* w1 = w + ulong(r1) * row_b;
    const device uchar* w2 = w + ulong(r2) * row_b;
    const device uchar* w3 = w + ulong(r3) * row_b;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        const IqX16 xv = iq_load_x16<FMT>(x, sb, l16);
        const uint boff = sb * blk_u;
        a0 += iq_fast_dot16_fd<FMT>(w0 + boff, l16, xv);
        a1 += iq_fast_dot16_fd<FMT>(w1 + boff, l16, xv);
        a2 += iq_fast_dot16_fd<FMT>(w2 + boff, l16, xv);
        a3 += iq_fast_dot16_fd<FMT>(w3 + boff, l16, xv);
    }
    a0 = iq_hw_sum(a0);
    a1 = iq_hw_sum(a1);
    a2 = iq_hw_sum(a2);
    a3 = iq_hw_sum(a3);

    if (l16 == 0u) {
        if (IS_LM_HEAD) {
            device float* logits = reinterpret_cast<device float*>(out_ptr);
            logits[r0] = iq_apply_logit_post(a0, p.logit_scale, p.softcap);
            if (r0 + 1u < p.M) logits[r0 + 1u] = iq_apply_logit_post(a1, p.logit_scale, p.softcap);
            if (r0 + 2u < p.M) logits[r0 + 2u] = iq_apply_logit_post(a2, p.logit_scale, p.softcap);
            if (r0 + 3u < p.M) logits[r0 + 3u] = iq_apply_logit_post(a3, p.logit_scale, p.softcap);
        } else {
            device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr);
            y[r0] = bfloat(a0);
            if (r0 + 1u < p.M) y[r0 + 1u] = bfloat(a1);
            if (r0 + 2u < p.M) y[r0 + 2u] = bfloat(a2);
            if (r0 + 3u < p.M) y[r0 + 3u] = bfloat(a3);
        }
    }
}

#define DEFINE_IQ_FD_T1_KERNELS(NAME, FMT)                                            \
[[max_total_threads_per_threadgroup(64)]]                                             \
kernel void iq_##NAME##_gemv_t1_fd(                                                   \
    const device bfloat*    x   [[buffer(0)]],                                        \
    const device uchar*     w   [[buffer(1)]],                                        \
    device bfloat*          y   [[buffer(2)]],                                        \
    const device IqTables*  tbl [[buffer(3)]],                                        \
    constant IqGemvParams&  p   [[buffer(4)]],                                        \
    uint tg_id [[threadgroup_position_in_grid]],                                      \
    uint sg    [[simdgroup_index_in_threadgroup]],                                    \
    uint lane  [[thread_index_in_simdgroup]])                                         \
{                                                                                     \
    (void)tbl;                                                                        \
    iq_gemv_t1_fd_impl<FMT, false>(x, w, y, p, tg_id, sg, lane);                      \
}                                                                                     \
                                                                                      \
[[max_total_threads_per_threadgroup(64)]]                                             \
kernel void iq_##NAME##_lm_head_t1_fd(                                                \
    const device bfloat*    x      [[buffer(0)]],                                     \
    const device uchar*     w      [[buffer(1)]],                                     \
    device float*           logits [[buffer(2)]],                                     \
    const device IqTables*  tbl    [[buffer(3)]],                                     \
    constant IqGemvParams&  p      [[buffer(4)]],                                     \
    uint tg_id [[threadgroup_position_in_grid]],                                      \
    uint sg    [[simdgroup_index_in_threadgroup]],                                    \
    uint lane  [[thread_index_in_simdgroup]])                                         \
{                                                                                     \
    (void)tbl;                                                                        \
    iq_gemv_t1_fd_impl<FMT, true>(x, w, logits, p, tg_id, sg, lane);                  \
}

DEFINE_IQ_FD_T1_KERNELS(iq4xs, IQ_FMT_IQ4XS)
DEFINE_IQ_FD_T1_KERNELS(q5k,   IQ_FMT_Q5K)
DEFINE_IQ_FD_T1_KERNELS(q6k,   IQ_FMT_Q6K)
#undef DEFINE_IQ_FD_T1_KERNELS

#undef DEFINE_IQ_KERNELS
#undef DEFINE_IQ_T14_KERNELS
#undef DEFINE_IQ_MMA_KERNELS
#undef DEFINE_IQ_SMALLB_4SG
#undef DEFINE_IQ_SMALLB_1SG
#undef IQ_LUT_SETUP_NONE
#undef IQ_LUT_SETUP_IQ3S
#undef IQ_LUT_SETUP_IQ3XXS
#undef IQ_LUT_SETUP_IQ2XXS
#undef IQ_LUT_SETUP_IQ2XS
#undef IQ_LUT_SETUP_IQ2S_GEMV
#undef IQ_LUT_SETUP_IQ2S_MMA
#undef IQ_LUT_SETUP_IQ1M
