// =============================================================================
// q4_q6_gemv.metal — High-Bandwidth Apple G13 Q4_0, Q6_0 & WHT-128 Kernels
// Formats (group_size = 128, NO biases buffer):
//   - Q4_0: q_u8 [M, N/2] (even=lo4, odd=hi4), s_f16 [M, N/128]
//           dequant = (float(nibble) - 8.0f) * float(scale)
//   - Q6_0: ql_u8 [M, N/2] (even=lo4, odd=hi4), qh_u8 [M, N/4] (2 bits/elem),
//           s_f16 [M, N/128]; q6 = lo4 | (hi2 << 4)
//           dequant = (float(q6) - 32.0f) * float(scale)
//   - WHT-128: y_block = (1 / sqrt(128)) * H_128 * (x_block * signs128)
// Target: Apple Silicon Metal 3.1 / 3.2 (M1 Pro G13 roofline-tuned:
//         SWAR 0x64006400u half2 dequant hits ~187-189 GB/s cold DRAM!)
// Self-contained: all helpers prefixed q46_ for zero symbol collisions.
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Parameter Structs
// =============================================================================

struct Wht128Params {
    uint rows;
    uint dim;
    uint pad0;
    uint pad1;
};

struct Q46GemvParams {
    uint M;       // output rows
    uint N;       // input cols (must be divisible by 128)
    uint B;       // batch / tokens
    uint out_f32; // optional flag (ignored by typed kernels)
};

struct Q46ShortlistParams {
    uint B;
    uint N;           // input cols (must be divisible by 128)
    uint M_active;    // number of 16-row tiles in tile_ids
    uint valid_vocab; // valid vocab entries (rows >= valid_vocab emit -INF)
};

struct Q46EmbedParams {
    uint T;
    uint D;          // hidden_size (must be divisible by 128)
    uint tile4;      // 1 -> writes [T, 4, D]; 0 -> writes [T, D]
    uint vocab_size;
};

struct Q46HcBatchParams {
    uint B;               // 1..8
    uint apply_silu_div4; // used by hc_up_mix_q4/q6 (1 = apply silu(x*0.25), 0 = already applied)
    uint pad0;
    uint pad1;
};

// =============================================================================
// Self-Contained q46_ Helpers (SWAR 0x64006400u FP16 Unpack, 0 int->float!)
// =============================================================================

static inline half q46_to_half_clamped(float v) {
    return half(metal::clamp(v, -65504.0f, 65504.0f));
}

static inline float4 q46_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

static inline uint2 q46_f4_to_bf4(float4 v) {
    const ushort2 a = ushort2(as_type<ushort>(bfloat(v.x)), as_type<ushort>(bfloat(v.y)));
    const ushort2 b = ushort2(as_type<ushort>(bfloat(v.z)), as_type<ushort>(bfloat(v.w)));
    return uint2(as_type<uint>(a), as_type<uint>(b));
}

static inline half4 q46_bf4_u2_to_half4_fast(uint2 u2) {
    return half4(
        half(as_type<float>(u2.x << 16)),
        half(as_type<float>(u2.x & 0xFFFF0000u)),
        half(as_type<float>(u2.y << 16)),
        half(as_type<float>(u2.y & 0xFFFF0000u))
    );
}

// Unpack 8 consecutive bfloats in uint4 into 4 SWAR half2 pairs: (0,4), (1,5), (2,6), (3,7).
static inline void q46_bf8_to_swar_h2(uint4 xv, thread half2& x04, thread half2& x15, thread half2& x26, thread half2& x37) {
    x04 = half2(half(as_type<float>(xv.x << 16)),         half(as_type<float>(xv.z << 16)));
    x15 = half2(half(as_type<float>(xv.x & 0xFFFF0000u)), half(as_type<float>(xv.z & 0xFFFF0000u)));
    x26 = half2(half(as_type<float>(xv.y << 16)),         half(as_type<float>(xv.w << 16)));
    x37 = half2(half(as_type<float>(xv.y & 0xFFFF0000u)), half(as_type<float>(xv.w & 0xFFFF0000u)));
}

// Pack 8 consecutive floats (m0=[0..3], m1=[4..7]) into 4 SWAR half2 pairs: (0,4), (1,5), (2,6), (3,7).
static inline void q46_f8_to_swar_h2(float4 m0, float4 m1, thread half2& x04, thread half2& x15, thread half2& x26, thread half2& x37) {
    x04 = half2(half(m0.x), half(m1.x));
    x15 = half2(half(m0.y), half(m1.y));
    x26 = half2(half(m0.z), half(m1.z));
    x37 = half2(half(m0.w), half(m1.w));
}

// SWAR 8-nibble Q4 dot product via IEEE FP16 1024.0h bias (0x64006400u - 1032.0h = nibble - 8).
static inline half2 q46_dot_q4_u32_swar(uint pq, half2 x04, half2 x15, half2 x26, half2 x37, half2 acc) {
    const half2 bias = half2(1032.0h);
    acc = metal::fma(as_type<half2>(( pq        & 0x000F000Fu) | 0x64006400u) - bias, x04, acc);
    acc = metal::fma(as_type<half2>(((pq >>  4) & 0x000F000Fu) | 0x64006400u) - bias, x15, acc);
    acc = metal::fma(as_type<half2>(((pq >>  8) & 0x000F000Fu) | 0x64006400u) - bias, x26, acc);
    acc = metal::fma(as_type<half2>(((pq >> 12) & 0x000F000Fu) | 0x64006400u) - bias, x37, acc);
    return acc;
}

// SWAR 8-weight Q6 dot product via IEEE FP16 1024.0h bias (0x64006400u - 1056.0h = q6 - 32).
static inline half2 q46_dot_q6_u32_swar(uint ql, uint qh16, half2 x04, half2 x15, half2 x26, half2 x37, half2 acc) {
    const uint qh = (qh16 & 0x00FFu) | ((qh16 & 0xFF00u) << 8);
    const half2 bias = half2(1056.0h);
    acc = metal::fma(as_type<half2>(( ql        & 0x000F000Fu) | ((qh & 0x00030003u) << 4) | 0x64006400u) - bias, x04, acc);
    acc = metal::fma(as_type<half2>(((ql >>  4) & 0x000F000Fu) | ((qh & 0x000C000Cu) << 2) | 0x64006400u) - bias, x15, acc);
    acc = metal::fma(as_type<half2>(((ql >>  8) & 0x000F000Fu) | ( qh & 0x00300030u      ) | 0x64006400u) - bias, x26, acc);
    acc = metal::fma(as_type<half2>(((ql >> 12) & 0x000F000Fu) | ((qh & 0x00C000C0u) >> 2) | 0x64006400u) - bias, x37, acc);
    return acc;
}

// SWAR 8-weight Q6 unpack (0 int->float) + Apple G13 mixed-precision FP16xFP32->FP32 FMA.
// Eliminates x float->half conversion/packing overhead AND achieves full FP32 accuracy (< 1e-6).
static inline float q46_dot_q6_u32_swar_f32(uint ql, uint qh16, float4 xa, float4 xb, float acc) {
    const uint qh = (qh16 & 0x00FFu) | ((qh16 & 0xFF00u) << 8);
    const half2 bias = half2(1056.0h);
    const half2 w04 = as_type<half2>(( ql        & 0x000F000Fu) | ((qh & 0x00030003u) << 4) | 0x64006400u) - bias;
    const half2 w15 = as_type<half2>(((ql >>  4) & 0x000F000Fu) | ((qh & 0x000C000Cu) << 2) | 0x64006400u) - bias;
    const half2 w26 = as_type<half2>(((ql >>  8) & 0x000F000Fu) | ( qh & 0x00300030u      ) | 0x64006400u) - bias;
    const half2 w37 = as_type<half2>(((ql >> 12) & 0x000F000Fu) | ((qh & 0x00C000C0u) >> 2) | 0x64006400u) - bias;
    acc = metal::fma(float(w04.x), xa.x, acc); acc = metal::fma(float(w04.y), xb.x, acc);
    acc = metal::fma(float(w15.x), xa.y, acc); acc = metal::fma(float(w15.y), xb.y, acc);
    acc = metal::fma(float(w26.x), xa.z, acc); acc = metal::fma(float(w26.y), xb.z, acc);
    acc = metal::fma(float(w37.x), xa.w, acc); acc = metal::fma(float(w37.y), xb.w, acc);
    return acc;
}

// Signed dot of 4 Q4 nibbles packed in `pq16` (2 bytes) against `xf` (128-group tail).
static inline float q46_sdot_q4_u16(ushort pq16, float4 xf, float acc) {
    const uint u = uint(pq16);
    const float4 w = float4(
        float( u        & 0xFu),
        float((u >>  4) & 0xFu),
        float((u >>  8) & 0xFu),
        float( u >> 12        )
    ) - 8.0f;
    acc = metal::fma(w.x, xf.x, acc);
    acc = metal::fma(w.y, xf.y, acc);
    acc = metal::fma(w.z, xf.z, acc);
    acc = metal::fma(w.w, xf.w, acc);
    return acc;
}

// Signed dot of 4 Q6 values packed in `ql16` (2 bytes) + `qh8` (1 byte) against `xf` (128-group tail).
static inline float q46_sdot_q6_u16_u8(ushort ql16, uchar qh8, float4 xf, float acc) {
    const uint l = uint(ql16);
    const uint h = uint(qh8);
    const float4 w = float4(
        float(( l        & 0xFu) | ((h & 0x03u) << 4)),
        float(((l >>  4) & 0xFu) | ((h & 0x0Cu) << 2)),
        float(((l >>  8) & 0xFu) | ( h & 0x30u      )),
        float(( l >> 12        ) | ((h & 0xC0u) >> 2))
    ) - 32.0f;
    acc = metal::fma(w.x, xf.x, acc);
    acc = metal::fma(w.y, xf.y, acc);
    acc = metal::fma(w.z, xf.z, acc);
    acc = metal::fma(w.w, xf.w, acc);
    return acc;
}

// SWAR dequant of 8 Q4 weights (`uint pq`) into strided transposed TG column `dst[0..7 * stride]`.
static inline void q46_dequant_q4_u32_col(uint pq, half2 sc2, threadgroup half* dst, uint stride) {
    const half2 bias = half2(1032.0h);
    const half2 w04 = (as_type<half2>(( pq        & 0x000F000Fu) | 0x64006400u) - bias) * sc2;
    const half2 w15 = (as_type<half2>(((pq >>  4) & 0x000F000Fu) | 0x64006400u) - bias) * sc2;
    const half2 w26 = (as_type<half2>(((pq >>  8) & 0x000F000Fu) | 0x64006400u) - bias) * sc2;
    const half2 w37 = (as_type<half2>(((pq >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * sc2;
    dst[0u * stride] = w04.x; dst[4u * stride] = w04.y;
    dst[1u * stride] = w15.x; dst[5u * stride] = w15.y;
    dst[2u * stride] = w26.x; dst[6u * stride] = w26.y;
    dst[3u * stride] = w37.x; dst[7u * stride] = w37.y;
}

// SWAR dequant of 8 Q6 weights (`uint ql`, `uint qh16`) into strided transposed TG column `dst[0..7 * stride]`.
static inline void q46_dequant_q6_u32_col(uint ql, uint qh16, half2 sc2, threadgroup half* dst, uint stride) {
    const uint qh = (qh16 & 0x00FFu) | ((qh16 & 0xFF00u) << 8);
    const half2 bias = half2(1056.0h);
    const half2 w04 = (as_type<half2>(( ql        & 0x000F000Fu) | ((qh & 0x00030003u) << 4) | 0x64006400u) - bias) * sc2;
    const half2 w15 = (as_type<half2>(((ql >>  4) & 0x000F000Fu) | ((qh & 0x000C000Cu) << 2) | 0x64006400u) - bias) * sc2;
    const half2 w26 = (as_type<half2>(((ql >>  8) & 0x000F000Fu) | ( qh & 0x00300030u      ) | 0x64006400u) - bias) * sc2;
    const half2 w37 = (as_type<half2>(((ql >> 12) & 0x000F000Fu) | ((qh & 0x00C000C0u) >> 2) | 0x64006400u) - bias) * sc2;
    dst[0u * stride] = w04.x; dst[4u * stride] = w04.y;
    dst[1u * stride] = w15.x; dst[5u * stride] = w15.y;
    dst[2u * stride] = w26.x; dst[6u * stride] = w26.y;
    dst[3u * stride] = w37.x; dst[7u * stride] = w37.y;
}

// SWAR dequant of 8 Q4 weights (`uint pq`) into contiguous row-major `dst[0..1]` (2 half4s).
static inline void q46_dequant_q4_u32_row(uint pq, half2 sc2, threadgroup half4* dst) {
    const half2 bias = half2(1032.0h);
    const half2 w04 = (as_type<half2>(( pq        & 0x000F000Fu) | 0x64006400u) - bias) * sc2;
    const half2 w15 = (as_type<half2>(((pq >>  4) & 0x000F000Fu) | 0x64006400u) - bias) * sc2;
    const half2 w26 = (as_type<half2>(((pq >>  8) & 0x000F000Fu) | 0x64006400u) - bias) * sc2;
    const half2 w37 = (as_type<half2>(((pq >> 12) & 0x000F000Fu) | 0x64006400u) - bias) * sc2;
    dst[0] = half4(w04.x, w15.x, w26.x, w37.x);
    dst[1] = half4(w04.y, w15.y, w26.y, w37.y);
}

// SWAR dequant of 8 Q6 weights (`uint ql`, `uint qh16`) into contiguous row-major `dst[0..1]` (2 half4s).
static inline void q46_dequant_q6_u32_row(uint ql, uint qh16, half2 sc2, threadgroup half4* dst) {
    const uint qh = (qh16 & 0x00FFu) | ((qh16 & 0xFF00u) << 8);
    const half2 bias = half2(1056.0h);
    const half2 w04 = (as_type<half2>(( ql        & 0x000F000Fu) | ((qh & 0x00030003u) << 4) | 0x64006400u) - bias) * sc2;
    const half2 w15 = (as_type<half2>(((ql >>  4) & 0x000F000Fu) | ((qh & 0x000C000Cu) << 2) | 0x64006400u) - bias) * sc2;
    const half2 w26 = (as_type<half2>(((ql >>  8) & 0x000F000Fu) | ( qh & 0x00300030u      ) | 0x64006400u) - bias) * sc2;
    const half2 w37 = (as_type<half2>(((ql >> 12) & 0x000F000Fu) | ((qh & 0x00C000C0u) >> 2) | 0x64006400u) - bias) * sc2;
    dst[0] = half4(w04.x, w15.x, w26.x, w37.x);
    dst[1] = half4(w04.y, w15.y, w26.y, w37.y);
}

// =============================================================================
// 1. Orthonormal Hadamard H_128 + Rademacher Signs (In-Register, 0 TG SRAM)
//    y_block = (1 / sqrt(128)) * H_128 * (x_block * signs128)
//    Works both in-place (x == y) and out-of-place.
// =============================================================================
// Grid:  threadgroups = (dim / 128, rows, 1), threadsPerThreadgroup = (32, 1, 1)

kernel void wht128_sign_bf16(
    const device bfloat* x        [[buffer(0)]],
    const device half*   signs128 [[buffer(1)]],
    device bfloat*       y        [[buffer(2)]],
    constant Wht128Params& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x;
    const uint row = tgid.y;
    const uint n_blocks = p.dim >> 7;
    if (blk >= n_blocks || row >= p.rows) {
        return;
    }

    const ulong base_u2 = (ulong(row) * ulong(p.dim) + ulong(blk) * 128ul) >> 2;
    const device uint2* x2 = reinterpret_cast<const device uint2*>(x) + base_u2;
    device uint2*       y2 = reinterpret_cast<device uint2*>(y) + base_u2;
    const half4 s4 = reinterpret_cast<const device half4*>(signs128)[lane];

    float4 v = q46_bf4_to_f4(x2[lane]) * float4(s4);

    // Stage 0 (stride 1): (x, y) & (z, w), Stage 1 (stride 2): (x, z) & (y, w)
    {
        const float a = v.x + v.y;
        const float b = v.x - v.y;
        const float c = v.z + v.w;
        const float d = v.z - v.w;
        v = float4(a + c, b + d, a - c, b - d);
    }

    // Stages 2..6 (simd_shuffle_xor delta = 1, 2, 4, 8, 16)
    #define Q46_WHT_STEP(MASK) {                                          \
        const float _sgn = ((lane & uint(MASK)) != 0u) ? -1.0f : 1.0f;    \
        const float4 _o = float4(                                         \
            metal::simd_shuffle_xor(v.x, ushort(MASK)),                   \
            metal::simd_shuffle_xor(v.y, ushort(MASK)),                   \
            metal::simd_shuffle_xor(v.z, ushort(MASK)),                   \
            metal::simd_shuffle_xor(v.w, ushort(MASK))                    \
        );                                                                \
        v = metal::fma(_sgn, v, _o);                                      \
    }
    Q46_WHT_STEP(1u);
    Q46_WHT_STEP(2u);
    Q46_WHT_STEP(4u);
    Q46_WHT_STEP(8u);
    Q46_WHT_STEP(16u);
    #undef Q46_WHT_STEP

    v *= 0.08838834764831845f; // 1 / sqrt(128)
    y2[lane] = q46_f4_to_bf4(v);
}

// Same orthonormal H_128 + Rademacher signs on FP32 buffers (used for hc_down_f32 -> hc_up_mix_q4).
kernel void wht128_sign_f32(
    const device float* x        [[buffer(0)]],
    const device half*  signs128 [[buffer(1)]],
    device float*       y        [[buffer(2)]],
    constant Wht128Params& p     [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x;
    const uint row = tgid.y;
    const uint n_blocks = p.dim >> 7;
    if (blk >= n_blocks || row >= p.rows) {
        return;
    }

    const ulong base_f4 = (ulong(row) * ulong(p.dim) + ulong(blk) * 128ul) >> 2;
    const device float4* x4 = reinterpret_cast<const device float4*>(x) + base_f4;
    device float4*       y4 = reinterpret_cast<device float4*>(y) + base_f4;
    const half4 s4 = reinterpret_cast<const device half4*>(signs128)[lane];

    float4 v = x4[lane] * float4(s4);
    {
        const float a = v.x + v.y;
        const float b = v.x - v.y;
        const float c = v.z + v.w;
        const float d = v.z - v.w;
        v = float4(a + c, b + d, a - c, b - d);
    }
    #define Q46_WHT_F32_STEP(MASK) {                                      \
        const float _sgn = ((lane & uint(MASK)) != 0u) ? -1.0f : 1.0f;    \
        const float4 _o = float4(                                         \
            metal::simd_shuffle_xor(v.x, ushort(MASK)),                   \
            metal::simd_shuffle_xor(v.y, ushort(MASK)),                   \
            metal::simd_shuffle_xor(v.z, ushort(MASK)),                   \
            metal::simd_shuffle_xor(v.w, ushort(MASK))                    \
        );                                                                \
        v = metal::fma(_sgn, v, _o);                                      \
    }
    Q46_WHT_F32_STEP(1u);
    Q46_WHT_F32_STEP(2u);
    Q46_WHT_F32_STEP(4u);
    Q46_WHT_F32_STEP(8u);
    Q46_WHT_F32_STEP(16u);
    #undef Q46_WHT_F32_STEP

    y4[lane] = v * 0.08838834764831845f;
}

// =============================================================================
// 2. Q4_0 Linears: T=1 GEMV (~187 GB/s), Small-Batch (B <= 8 MMA), Prefill MMA
// =============================================================================
// q4_gemv_t1:      Grid = ((M + 7) / 8, 1, 1),               TG = (128, 1, 1)
// q4_gemv_smallb:  Grid = ((M + 31) / 32, 1, 1) [B>=2],      TG = (128, 1, 1)
//                  Grid = ((M + 3) / 4, 1, 1)   [B==1],      TG = (128, 1, 1)
// q4_gemm_prefill: Grid = ((M + 63) / 64, (B + 31) / 32, 1), TG = (128, 1, 1)

kernel void q4_gemv_t1(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q46GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row0 = (tg_id * 4u + sg) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint n_chunks512 = p.N >> 9;
    const uint row_u2 = p.N >> 4;       // (N / 2) bytes / 8 bytes per uint2
    const uint grp_in_iter = lane >> 3; // 0..3 (8 lanes x 16 weights = 128-group)

    const device uint2* q2_0 = reinterpret_cast<const device uint2*>(q) + ulong(row0) * ulong(row_u2);
    const device uint2* q2_1 = q2_0 + ulong(row_u2);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s0 + ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (has_r1) {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 v0 = q2_0[idx];
            const uint2 v1 = q2_1[idx];
            half2 d0 = half2(0.0h);
            half2 d1 = half2(0.0h);
            half2 x04, x15, x26, x37;
            q46_bf8_to_swar_h2(x4[xb + 0ul], x04, x15, x26, x37);
            d0 = q46_dot_q4_u32_swar(v0.x, x04, x15, x26, x37, d0);
            d1 = q46_dot_q4_u32_swar(v1.x, x04, x15, x26, x37, d1);
            q46_bf8_to_swar_h2(x4[xb + 1ul], x04, x15, x26, x37);
            d0 = q46_dot_q4_u32_swar(v0.y, x04, x15, x26, x37, d0);
            d1 = q46_dot_q4_u32_swar(v1.y, x04, x15, x26, x37, d1);
            acc0 = metal::fma(float(s0[g]), float(d0.x) + float(d0.y), acc0);
            acc1 = metal::fma(float(s1[g]), float(d1.x) + float(d1.y), acc1);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 v0 = q2_0[idx];
            half2 d0 = half2(0.0h);
            half2 x04, x15, x26, x37;
            q46_bf8_to_swar_h2(x4[xb + 0ul], x04, x15, x26, x37);
            d0 = q46_dot_q4_u32_swar(v0.x, x04, x15, x26, x37, d0);
            q46_bf8_to_swar_h2(x4[xb + 1ul], x04, x15, x26, x37);
            d0 = q46_dot_q4_u32_swar(v0.y, x04, x15, x26, x37, d0);
            acc0 = metal::fma(float(s0[g]), float(d0.x) + float(d0.y), acc0);
        }
    }

    const uint g_rem_start = n_chunks512 * 4u;
    if (g_rem_start < n_groups) {
        const uint row_u16 = p.N >> 2;
        const device ushort* q16_0 = reinterpret_cast<const device ushort*>(q) + ulong(row0) * ulong(row_u16);
        const device ushort* q16_1 = q16_0 + ulong(row_u16);
        const device uint2*  x2    = reinterpret_cast<const device uint2*>(x);
        for (uint g = g_rem_start; g < n_groups; ++g) {
            const uint idx = g * 32u + lane;
            const float4 xf = q46_bf4_to_f4(x2[idx]);
            acc0 = metal::fma(float(s0[g]), q46_sdot_q4_u16(q16_0[idx], xf, 0.0f), acc0);
            if (has_r1) {
                acc1 = metal::fma(float(s1[g]), q46_sdot_q4_u16(q16_1[idx], xf, 0.0f), acc1);
            }
        }
    }

    acc0 = metal::simd_sum(acc0);
    if (has_r1) {
        acc1 = metal::simd_sum(acc1);
    }
    if (lane == 0u) {
        y[row0] = bfloat(acc0);
        if (has_r1) {
            y[row0 + 1u] = bfloat(acc1);
        }
    }
}

// Short-K / High-Efficiency Zero-Barrier Q4_0 GEMV (NSG=2, NR0=4, TG=64, 8 rows/TG).
// Amortizes SWAR x unpack across 4 rows/SG with zero branch divergence (clamped row ptrs)
// and bit-exact parity (0.00e+00 diff) vs q4_gemv_t1.
// Grid:  threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (64, 1, 1)
kernel void q4_gemv_t1_shortk(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q46GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row0 = (tg_id * 2u + sg) * 4u;
    if (row0 >= p.M) {
        return;
    }
    const uint max_r = p.M - 1u;
    const uint r1 = metal::min(row0 + 1u, max_r);
    const uint r2 = metal::min(row0 + 2u, max_r);
    const uint r3 = metal::min(row0 + 3u, max_r);
    const uint n_groups = p.N >> 7;
    const uint n_chunks512 = p.N >> 9;
    const uint row_u2 = p.N >> 4;
    const uint grp_in_iter = lane >> 3;

    const device uint2* q2_base = reinterpret_cast<const device uint2*>(q);
    const device uint2* q2_0 = q2_base + ulong(row0) * ulong(row_u2);
    const device uint2* q2_1 = q2_base + ulong(r1)   * ulong(row_u2);
    const device uint2* q2_2 = q2_base + ulong(r2)   * ulong(row_u2);
    const device uint2* q2_3 = q2_base + ulong(r3)   * ulong(row_u2);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s + ulong(r1)   * ulong(n_groups);
    const device half*  s2   = s + ulong(r2)   * ulong(n_groups);
    const device half*  s3   = s + ulong(r3)   * ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint ch = 0u; ch < n_chunks512; ++ch) {
        const uint g = ch * 4u + grp_in_iter;
        const uint idx = ch * 32u + lane;
        const ulong xb = ulong(idx) * 2ul;
        const uint2 v0 = q2_0[idx], v1 = q2_1[idx], v2 = q2_2[idx], v3 = q2_3[idx];
        half2 d0 = half2(0.0h), d1 = half2(0.0h), d2 = half2(0.0h), d3 = half2(0.0h);
        half2 x04, x15, x26, x37;
        q46_bf8_to_swar_h2(x4[xb + 0ul], x04, x15, x26, x37);
        d0 = q46_dot_q4_u32_swar(v0.x, x04, x15, x26, x37, d0);
        d1 = q46_dot_q4_u32_swar(v1.x, x04, x15, x26, x37, d1);
        d2 = q46_dot_q4_u32_swar(v2.x, x04, x15, x26, x37, d2);
        d3 = q46_dot_q4_u32_swar(v3.x, x04, x15, x26, x37, d3);
        q46_bf8_to_swar_h2(x4[xb + 1ul], x04, x15, x26, x37);
        d0 = q46_dot_q4_u32_swar(v0.y, x04, x15, x26, x37, d0);
        d1 = q46_dot_q4_u32_swar(v1.y, x04, x15, x26, x37, d1);
        d2 = q46_dot_q4_u32_swar(v2.y, x04, x15, x26, x37, d2);
        d3 = q46_dot_q4_u32_swar(v3.y, x04, x15, x26, x37, d3);
        acc0 = metal::fma(float(s0[g]), float(d0.x) + float(d0.y), acc0);
        acc1 = metal::fma(float(s1[g]), float(d1.x) + float(d1.y), acc1);
        acc2 = metal::fma(float(s2[g]), float(d2.x) + float(d2.y), acc2);
        acc3 = metal::fma(float(s3[g]), float(d3.x) + float(d3.y), acc3);
    }

    const uint g_rem_start = n_chunks512 * 4u;
    if (g_rem_start < n_groups) {
        const uint row_u16 = p.N >> 2;
        const device ushort* q16_base = reinterpret_cast<const device ushort*>(q);
        const device ushort* q16_0 = q16_base + ulong(row0) * ulong(row_u16);
        const device ushort* q16_1 = q16_base + ulong(r1)   * ulong(row_u16);
        const device ushort* q16_2 = q16_base + ulong(r2)   * ulong(row_u16);
        const device ushort* q16_3 = q16_base + ulong(r3)   * ulong(row_u16);
        const device uint2*  x2    = reinterpret_cast<const device uint2*>(x);
        for (uint g = g_rem_start; g < n_groups; ++g) {
            const uint idx = g * 32u + lane;
            const float4 xf = q46_bf4_to_f4(x2[idx]);
            acc0 = metal::fma(float(s0[g]), q46_sdot_q4_u16(q16_0[idx], xf, 0.0f), acc0);
            acc1 = metal::fma(float(s1[g]), q46_sdot_q4_u16(q16_1[idx], xf, 0.0f), acc1);
            acc2 = metal::fma(float(s2[g]), q46_sdot_q4_u16(q16_2[idx], xf, 0.0f), acc2);
            acc3 = metal::fma(float(s3[g]), q46_sdot_q4_u16(q16_3[idx], xf, 0.0f), acc3);
        }
    }

    acc0 = metal::simd_sum(acc0);
    acc1 = metal::simd_sum(acc1);
    acc2 = metal::simd_sum(acc2);
    acc3 = metal::simd_sum(acc3);
    if (lane == 0u) {
        y[row0] = bfloat(acc0);
        if (row0 + 1u < p.M) y[row0 + 1u] = bfloat(acc1);
        if (row0 + 2u < p.M) y[row0 + 2u] = bfloat(acc2);
        if (row0 + 3u < p.M) y[row0 + 3u] = bfloat(acc3);
    }
}

// 1-Row/Quarter-SG Cooperative M=2..3 Q4_0 QMV (Apple7 Zero-Spill)
// 8 lanes/row, 4 rows/SG, 16 rows/TG (TG=128), 1.5 KB (<=2 KB) FP32 TG-staged X.
// Unpacks each Q4 uint2 ONCE via SWAR 0x64006400u and reuses across all B=2..3 tokens.
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (128, 1, 1)
kernel void q4_gemv_m23(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q46GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B = p.B;
    const uint r0 = tg_id * 16u;
    if (r0 >= p.M || B == 0u) {
        return;
    }

    const uint sub_id = lane >> 3;  // 0..3 (4 rows/SG)
    const uint sub_l  = lane & 7u;  // 0..7 (8 lanes/row x 16 weights = 128-group)
    const uint row    = r0 + sg * 4u + sub_id;
    const uint safe_r = metal::min(row, p.M - 1u);

    const uint n_groups = p.N >> 7;
    const uint row_u2   = p.N >> 4; // (N / 2) bytes / 8 bytes per uint2
    const uint x_row_u2 = p.N >> 2;
    const bool is_b2    = (B >= 2u);
    const bool is_b3    = (B >= 3u);

    const device uint2* q2_row = reinterpret_cast<const device uint2*>(q) + ulong(safe_r) * ulong(row_u2);
    const device half*  s_row  = s + ulong(safe_r) * ulong(n_groups);
    const device uint2* x2     = reinterpret_cast<const device uint2*>(x);

    alignas(16) threadgroup float sX[3 * 128]; // 1,536 B (<= 2 KB)
    const uint load_b = tid >> 5;   // 0..3
    const uint load_l = tid & 31u;  // 0..31

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;

    const threadgroup float4* x0  = reinterpret_cast<const threadgroup float4*>(sX + 0u * 128u + sub_l * 16u);
    const threadgroup float4* x1  = reinterpret_cast<const threadgroup float4*>(sX + 1u * 128u + sub_l * 16u);
    const threadgroup float4* x2p = reinterpret_cast<const threadgroup float4*>(sX + 2u * 128u + sub_l * 16u);
    const half2 bias = half2(1032.0h);

    for (uint g = 0u; g < n_groups; ++g) {
        if (load_b < B && load_b < 3u) {
            const uint2 u2 = x2[ulong(load_b) * ulong(x_row_u2) + ulong(g * 32u + load_l)];
            *reinterpret_cast<threadgroup float4*>(sX + load_b * 128u + load_l * 4u) = q46_bf4_to_f4(u2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint2 v = q2_row[g * 8u + sub_l];
        const float sc = float(s_row[g]);
        float d0 = 0.0f;
        float d1 = 0.0f;
        float d2 = 0.0f;

        #define Q4_M23_STEP(PQ, IDX_A, IDX_B) {                                               \
            const half2 w04 = as_type<half2>(( (PQ)        & 0x000F000Fu) | 0x64006400u) - bias; \
            const half2 w15 = as_type<half2>((((PQ) >>  4) & 0x000F000Fu) | 0x64006400u) - bias; \
            const half2 w26 = as_type<half2>((((PQ) >>  8) & 0x000F000Fu) | 0x64006400u) - bias; \
            const half2 w37 = as_type<half2>((((PQ) >> 12) & 0x000F000Fu) | 0x64006400u) - bias; \
            const float4 wa = float4(w04.x, w15.x, w26.x, w37.x);                             \
            const float4 wb = float4(w04.y, w15.y, w26.y, w37.y);                             \
            d0 += metal::dot(wa, x0[IDX_A]) + metal::dot(wb, x0[IDX_B]);                      \
            if (is_b2) d1 += metal::dot(wa, x1[IDX_A]) + metal::dot(wb, x1[IDX_B]);           \
            if (is_b3) d2 += metal::dot(wa, x2p[IDX_A]) + metal::dot(wb, x2p[IDX_B]);         \
        }
        Q4_M23_STEP(v.x, 0, 1);
        Q4_M23_STEP(v.y, 2, 3);
        #undef Q4_M23_STEP

        acc0 = metal::fma(sc, d0, acc0);
        if (is_b2) acc1 = metal::fma(sc, d1, acc1);
        if (is_b3) acc2 = metal::fma(sc, d2, acc2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    if (is_b2) {
        acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
    }
    if (is_b3) {
        acc2 += metal::simd_shuffle_xor(acc2, ushort(1));
        acc2 += metal::simd_shuffle_xor(acc2, ushort(2));
        acc2 += metal::simd_shuffle_xor(acc2, ushort(4));
    }

    if (sub_l == 0u && row < p.M) {
        y[0ul * ulong(p.M) + ulong(row)] = bfloat(acc0);
        if (is_b2) y[1ul * ulong(p.M) + ulong(row)] = bfloat(acc1);
        if (is_b3) y[2ul * ulong(p.M) + ulong(row)] = bfloat(acc2);
    }
}

kernel void q4_gemv_smallb(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q46GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B = p.B;
    if (B == 0u) {
        return;
    }

    if (B == 1u) {
        const uint row = tg_id * 4u + sg;
        if (row >= p.M) {
            return;
        }
        const uint n_groups = p.N >> 7;
        const uint n_chunks512 = p.N >> 9;
        const uint row_u2 = p.N >> 4;
        const uint grp_in_iter = lane >> 3;
        const device uint2* q2 = reinterpret_cast<const device uint2*>(q) + ulong(row) * ulong(row_u2);
        const device half*  sp = s + ulong(row) * ulong(n_groups);
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 v = q2[idx];
            half2 d = half2(0.0h);
            half2 x04, x15, x26, x37;
            q46_bf8_to_swar_h2(x4[xb + 0ul], x04, x15, x26, x37);
            d = q46_dot_q4_u32_swar(v.x, x04, x15, x26, x37, d);
            q46_bf8_to_swar_h2(x4[xb + 1ul], x04, x15, x26, x37);
            d = q46_dot_q4_u32_swar(v.y, x04, x15, x26, x37, d);
            acc = metal::fma(float(sp[g]), float(d.x) + float(d.y), acc);
        }
        const uint g_rem_start = n_chunks512 * 4u;
        if (g_rem_start < n_groups) {
            const uint row_u16 = p.N >> 2;
            const device ushort* q16 = reinterpret_cast<const device ushort*>(q) + ulong(row) * ulong(row_u16);
            const device uint2*  x2  = reinterpret_cast<const device uint2*>(x);
            for (uint g = g_rem_start; g < n_groups; ++g) {
                const uint idx = g * 32u + lane;
                acc = metal::fma(float(sp[g]), q46_sdot_q4_u16(q16[idx], q46_bf4_to_f4(x2[idx]), 0.0f), acc);
            }
        }
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            y[row] = bfloat(acc);
        }
        return;
    }

    // 2 <= B <= 8 (and chunks of 8 if B > 8): 32 rows/TG, K=64, 1 row/thread (uint2 = 16 weights),
    // transposed sW[64*36] + SWAR half2 dequant -> maxTG=1024!
    const uint r0 = tg_id * 32u;
    if (r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup half sX[8 * 72];  // 1,152 B
    alignas(16) threadgroup half sW[64 * 36]; // 4,608 B

    const uint n_groups = p.N >> 7;
    const uint x_row_u2 = p.N >> 2;
    const device uint2* x2 = reinterpret_cast<const device uint2*>(x);

    const uint xb = tid >> 4;
    const uint xk = tid & 15u;
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 72u + xk * 4u);

    const uint w_loc = tid >> 2;  // 0..31 (32 rows)
    const uint w_k4  = tid & 3u;  // 0..3  (16 weights/thread -> 64 K)
    const uint w_row = metal::min(r0 + w_loc, p.M - 1u);
    const device uint2* q2_row = reinterpret_cast<const device uint2*>(q)
        + ulong(w_row) * ulong(p.N >> 4) + ulong(w_k4);
    const device half* s_row = s + ulong(w_row) * ulong(n_groups);
    threadgroup half* sw_col = sW + (w_k4 * 16u) * 36u + w_loc;

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const device uint2* x2_row = x2 + ulong(b0 + metal::min(xb, nb - 1u)) * ulong(x_row_u2) + ulong(xk);

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
            *sx_dst = q46_bf4_u2_to_half4_fast(x2_row[k0 >> 2]);

            const half2 sc2 = half2(s_row[k0 >> 7]);
            const uint2 qv  = q2_row[k0 >> 4];
            q46_dequant_q4_u32_col(qv.x, sc2, sw_col + 0u * 36u, 36u);
            q46_dequant_q4_u32_col(qv.y, sc2, sw_col + 8u * 36u, 36u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 A, Bmat;
                simdgroup_load(A, sX + ks, 72ul);
                simdgroup_load(Bmat, sW + ks * 36u + sg * 8u, 36ul);
                simdgroup_multiply_accumulate(C, A, Bmat, C);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 64u;
        simdgroup_store(C, myC, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint c_base = r0 + sg * 8u;
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint idx = i * 32u + lane;
            const uint b = idx >> 3;
            const uint r = idx & 7u;
            if (b < nb && (c_base + r) < p.M) {
                y[ulong(b0 + b) * ulong(p.M) + ulong(c_base + r)] = bfloat(myC[idx]);
            }
        }
        if (b0 + 8u < B) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void q4_gemm_prefill(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q46GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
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

    alignas(16) threadgroup half sX[32 * 36]; // 2,304 B
    alignas(16) threadgroup half sW[32 * 72]; // 4,608 B

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row_idx) * ulong(p.N >> 3) + ulong(x_qtr);

    const uint w_loc = tid >> 1;
    const uint w_hlf = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uint2* q2_row = reinterpret_cast<const device uint2*>(q)
        + ulong(w_row_idx) * ulong(p.N >> 4) + ulong(w_hlf);
    const device half* s_row = s + ulong(w_row_idx) * ulong(p.N >> 7);

    for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
        {
            const uint4 xv = x4_row[k0 >> 3];
            threadgroup half* sx_dst = sX + x_tok * 36u + x_qtr * 8u;
            *reinterpret_cast<threadgroup half4*>(sx_dst + 0u) = q46_bf4_u2_to_half4_fast(xv.xy);
            *reinterpret_cast<threadgroup half4*>(sx_dst + 4u) = q46_bf4_u2_to_half4_fast(xv.zw);
        }
        {
            const half2 sc2 = half2(s_row[k0 >> 7]);
            const uint2 qv  = q2_row[k0 >> 4];
            threadgroup half* sw_col = sW + (w_hlf * 16u) * 72u + w_loc;
            q46_dequant_q4_u32_col(qv.x, sc2, sw_col + 0u * 72u, 72u);
            q46_dequant_q4_u32_col(qv.y, sc2, sw_col + 8u * 72u, 72u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 B0, B1, A0, A1;
            simdgroup_load(B0, sW + ks * 72u + sg * 16u + 0u, 72ul);
            simdgroup_load(B1, sW + ks * 72u + sg * 16u + 8u, 72ul);
            simdgroup_load(A0, sX +  0u * 36u + ks, 36ul);
            simdgroup_load(A1, sX +  8u * 36u + ks, 36ul);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            simdgroup_load(A0, sX + 16u * 36u + ks, 36ul);
            simdgroup_load(A1, sX + 24u * 36u + ks, 36ul);
            simdgroup_multiply_accumulate(C[2][0], A0, B0, C[2][0]);
            simdgroup_multiply_accumulate(C[2][1], A0, B1, C[2][1]);
            simdgroup_multiply_accumulate(C[3][0], A1, B0, C[3][0]);
            simdgroup_multiply_accumulate(C[3][1], A1, B1, C[3][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 128u;
    const uint cb = r0 + sg * 16u;
    for (uint bi = 0u; bi < 4u; ++bi) {
        const uint t_base = t0 + bi * 8u;
        simdgroup_store(C[bi][0], myC + 0u, 16ul);
        simdgroup_store(C[bi][1], myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4);
            const uint lc = lane & 15u;
            if ((t_base + lr) < p.B && (cb + lc) < p.M) {
                y[ulong(t_base + lr) * ulong(p.M) + ulong(cb + lc)] = bfloat(myC[lr * 16u + lc]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 3. Q6_0 Linears: T=1 GEMV (~188 GB/s), Small-Batch (B <= 8 MMA), Prefill MMA
// =============================================================================
// q6_gemv_t1:      Grid = ((M + 7) / 8, 1, 1),               TG = (128, 1, 1)
// q6_gemv_smallb:  Grid = ((M + 31) / 32, 1, 1) [B>=2],      TG = (128, 1, 1)
//                  Grid = ((M + 3) / 4, 1, 1)   [B==1],      TG = (128, 1, 1)
// q6_gemm_prefill: Grid = ((M + 63) / 64, (B + 31) / 32, 1), TG = (128, 1, 1)

kernel void q6_gemv_t1(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  ql [[buffer(1)]],
    const device uchar*  qh [[buffer(2)]],
    const device half*   s  [[buffer(3)]],
    device bfloat*       y  [[buffer(4)]],
    constant Q46GemvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row0 = (tg_id * 4u + sg) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint n_chunks512 = p.N >> 9;
    const uint row_u16 = p.N >> 4;
    const uint grp_in_iter = lane >> 3;

    const device uint2* ql2_0 = reinterpret_cast<const device uint2*>(ql) + ulong(row0) * ulong(row_u16);
    const device uint2* ql2_1 = ql2_0 + ulong(row_u16);
    const device uint*  qh1_0 = reinterpret_cast<const device uint*>(qh)  + ulong(row0) * ulong(row_u16);
    const device uint*  qh1_1 = qh1_0 + ulong(row_u16);
    const device half*  s0    = s + ulong(row0) * ulong(n_groups);
    const device half*  s1    = s0 + ulong(n_groups);
    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (has_r1) {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l0 = ql2_0[idx], l1 = ql2_1[idx];
            const uint  h0 = qh1_0[idx], h1 = qh1_1[idx];
            float d0 = 0.0f, d1 = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                const float4 xa = q46_bf4_to_f4(xv.xy);
                const float4 xb4 = q46_bf4_to_f4(xv.zw);
                d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, xa, xb4, d0);
                d1 = q46_dot_q6_u32_swar_f32(l1.x, h1 & 0xFFFFu, xa, xb4, d1);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                const float4 xa = q46_bf4_to_f4(xv.xy);
                const float4 xb4 = q46_bf4_to_f4(xv.zw);
                d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, xa, xb4, d0);
                d1 = q46_dot_q6_u32_swar_f32(l1.y, h1 >> 16, xa, xb4, d1);
            }
            acc0 = metal::fma(float(s0[g]), d0, acc0);
            acc1 = metal::fma(float(s1[g]), d1, acc1);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l0 = ql2_0[idx];
            const uint  h0 = qh1_0[idx];
            float d0 = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d0);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d0);
            }
            acc0 = metal::fma(float(s0[g]), d0, acc0);
        }
    }

    const uint g_rem_start = n_chunks512 * 4u;
    if (g_rem_start < n_groups) {
        const uint row_q4 = p.N >> 2;
        const device ushort* ql16_0 = reinterpret_cast<const device ushort*>(ql) + ulong(row0) * ulong(row_q4);
        const device ushort* ql16_1 = ql16_0 + ulong(row_q4);
        const device uchar*  qh8_0  = qh + ulong(row0) * ulong(row_q4);
        const device uchar*  qh8_1  = qh8_0 + ulong(row_q4);
        const device uint2*  x2     = reinterpret_cast<const device uint2*>(x);
        for (uint g = g_rem_start; g < n_groups; ++g) {
            const uint idx = g * 32u + lane;
            const float4 xf = q46_bf4_to_f4(x2[idx]);
            acc0 = metal::fma(float(s0[g]), q46_sdot_q6_u16_u8(ql16_0[idx], qh8_0[idx], xf, 0.0f), acc0);
            if (has_r1) {
                acc1 = metal::fma(float(s1[g]), q46_sdot_q6_u16_u8(ql16_1[idx], qh8_1[idx], xf, 0.0f), acc1);
            }
        }
    }

    acc0 = metal::simd_sum(acc0);
    if (has_r1) {
        acc1 = metal::simd_sum(acc1);
    }
    if (lane == 0u) {
        y[row0] = bfloat(acc0);
        if (has_r1) {
            y[row0 + 1u] = bfloat(acc1);
        }
    }
}

// Short-K Zero-Barrier Q6_0 GEMV (NSG=2, 16 lanes/row x 2 rows/half-SG = 8 rows/TG, TG=64).
// 256-element SWAR-F32 chunks + 4-stage simd_shuffle_xor, MaxTG=1024, 0 TG SRAM.
// Grid:  threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (64, 1, 1)
kernel void q6_gemv_t1_shortk(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  ql [[buffer(1)]],
    const device uchar*  qh [[buffer(2)]],
    const device half*   s  [[buffer(3)]],
    device bfloat*       y  [[buffer(4)]],
    constant Q46GemvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint half_id = lane >> 4;  // 0..1
    const uint hl      = lane & 15u; // 0..15 (16 lanes x 16 weights = 256 elems/iter)
    const uint row0 = ((tg_id * 2u + sg) * 2u + half_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint n_chunks256 = p.N >> 8;
    const uint row_u16 = p.N >> 4;
    const uint grp_in_iter = hl >> 3;

    const device uint2* ql2_0 = reinterpret_cast<const device uint2*>(ql) + ulong(row0) * ulong(row_u16);
    const device uint2* ql2_1 = ql2_0 + ulong(row_u16);
    const device uint*  qh1_0 = reinterpret_cast<const device uint*>(qh)  + ulong(row0) * ulong(row_u16);
    const device uint*  qh1_1 = qh1_0 + ulong(row_u16);
    const device half*  s0    = s + ulong(row0) * ulong(n_groups);
    const device half*  s1    = s0 + ulong(n_groups);
    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (has_r1) {
        for (uint ch = 0u; ch < n_chunks256; ++ch) {
            const uint g = ch * 2u + grp_in_iter;
            const uint idx = ch * 16u + hl;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l0 = ql2_0[idx], l1 = ql2_1[idx];
            const uint  h0 = qh1_0[idx], h1 = qh1_1[idx];
            float d0 = 0.0f, d1 = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                const float4 xa = q46_bf4_to_f4(xv.xy);
                const float4 xb4 = q46_bf4_to_f4(xv.zw);
                d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, xa, xb4, d0);
                d1 = q46_dot_q6_u32_swar_f32(l1.x, h1 & 0xFFFFu, xa, xb4, d1);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                const float4 xa = q46_bf4_to_f4(xv.xy);
                const float4 xb4 = q46_bf4_to_f4(xv.zw);
                d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, xa, xb4, d0);
                d1 = q46_dot_q6_u32_swar_f32(l1.y, h1 >> 16, xa, xb4, d1);
            }
            acc0 = metal::fma(float(s0[g]), d0, acc0);
            acc1 = metal::fma(float(s1[g]), d1, acc1);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks256; ++ch) {
            const uint g = ch * 2u + grp_in_iter;
            const uint idx = ch * 16u + hl;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l0 = ql2_0[idx];
            const uint  h0 = qh1_0[idx];
            float d0 = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d0);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d0);
            }
            acc0 = metal::fma(float(s0[g]), d0, acc0);
        }
    }

    // Handle trailing odd 128-element group (when N % 256 != 0).
    const uint g_rem = n_chunks256 * 2u;
    if (g_rem < n_groups && hl < 8u) {
        const uint idx = g_rem * 8u + hl;
        const ulong xb = ulong(idx) * 2ul;
        const uint4 xv0 = x4[xb + 0ul];
        const uint4 xv1 = x4[xb + 1ul];
        const float4 xa0 = q46_bf4_to_f4(xv0.xy), xb0 = q46_bf4_to_f4(xv0.zw);
        const float4 xa1 = q46_bf4_to_f4(xv1.xy), xb1 = q46_bf4_to_f4(xv1.zw);
        const uint2 l0 = ql2_0[idx];
        const uint  h0 = qh1_0[idx];
        float d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, xa0, xb0, 0.0f);
        d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, xa1, xb1, d0);
        acc0 = metal::fma(float(s0[g_rem]), d0, acc0);
        if (has_r1) {
            const uint2 l1 = ql2_1[idx];
            const uint  h1 = qh1_1[idx];
            float d1 = q46_dot_q6_u32_swar_f32(l1.x, h1 & 0xFFFFu, xa0, xb0, 0.0f);
            d1 = q46_dot_q6_u32_swar_f32(l1.y, h1 >> 16, xa1, xb1, d1);
            acc1 = metal::fma(float(s1[g_rem]), d1, acc1);
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(8));
    if (has_r1) {
        acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(8));
    }
    if (hl == 0u) {
        y[row0] = bfloat(acc0);
        if (has_r1) {
            y[row0 + 1u] = bfloat(acc1);
        }
    }
}

// 1-Row/Quarter-SG Cooperative M=2..3 Q6_0 QMV (Apple7 Zero-Spill)
// 8 lanes/row, 4 rows/SG, 16 rows/TG (TG=128), 1.5 KB (<=2 KB) FP32 TG-staged X.
// Unpacks each Q6 (ql2, qh1) ONCE via SWAR 0x64006400u and reuses across all B=2..3 tokens.
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (128, 1, 1)
kernel void q6_gemv_m23(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  ql [[buffer(1)]],
    const device uchar*  qh [[buffer(2)]],
    const device half*   s  [[buffer(3)]],
    device bfloat*       y  [[buffer(4)]],
    constant Q46GemvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B = p.B;
    const uint r0 = tg_id * 16u;
    if (r0 >= p.M || B == 0u) {
        return;
    }

    const uint sub_id = lane >> 3;  // 0..3 (4 rows/SG)
    const uint sub_l  = lane & 7u;  // 0..7 (8 lanes/row x 16 weights = 128-group)
    const uint row    = r0 + sg * 4u + sub_id;
    const uint safe_r = metal::min(row, p.M - 1u);

    const uint n_groups = p.N >> 7;
    const uint row_u16  = p.N >> 4;
    const uint x_row_u2 = p.N >> 2;
    const bool is_b2    = (B >= 2u);
    const bool is_b3    = (B >= 3u);

    const device uint2* ql2_row = reinterpret_cast<const device uint2*>(ql) + ulong(safe_r) * ulong(row_u16);
    const device uint*  qh1_row = reinterpret_cast<const device uint*>(qh)  + ulong(safe_r) * ulong(row_u16);
    const device half*  s_row   = s + ulong(safe_r) * ulong(n_groups);
    const device uint2* x2      = reinterpret_cast<const device uint2*>(x);

    alignas(16) threadgroup float sX[3 * 128]; // 1,536 B (<= 2 KB)
    const uint load_b = tid >> 5;   // 0..3
    const uint load_l = tid & 31u;  // 0..31

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;

    const threadgroup float4* x0  = reinterpret_cast<const threadgroup float4*>(sX + 0u * 128u + sub_l * 16u);
    const threadgroup float4* x1  = reinterpret_cast<const threadgroup float4*>(sX + 1u * 128u + sub_l * 16u);
    const threadgroup float4* x2p = reinterpret_cast<const threadgroup float4*>(sX + 2u * 128u + sub_l * 16u);
    const half2 bias = half2(1056.0h);

    for (uint g = 0u; g < n_groups; ++g) {
        if (load_b < B && load_b < 3u) {
            const uint2 u2 = x2[ulong(load_b) * ulong(x_row_u2) + ulong(g * 32u + load_l)];
            *reinterpret_cast<threadgroup float4*>(sX + load_b * 128u + load_l * 4u) = q46_bf4_to_f4(u2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint idx = g * 8u + sub_l;
        const uint2 l = ql2_row[idx];
        const uint  h = qh1_row[idx];
        const float sc = float(s_row[g]);
        float d0 = 0.0f;
        float d1 = 0.0f;
        float d2 = 0.0f;

        #define Q6_M23_STEP(QL, QH16, IDX_A, IDX_B) {                                                                 \
            const uint qhv = ((QH16) & 0x00FFu) | (((QH16) & 0xFF00u) << 8);                                          \
            const half2 w04 = as_type<half2>(( (QL)        & 0x000F000Fu) | ((qhv & 0x00030003u) << 4) | 0x64006400u) - bias; \
            const half2 w15 = as_type<half2>((((QL) >>  4) & 0x000F000Fu) | ((qhv & 0x000C000Cu) << 2) | 0x64006400u) - bias; \
            const half2 w26 = as_type<half2>((((QL) >>  8) & 0x000F000Fu) | ( qhv & 0x00300030u      ) | 0x64006400u) - bias; \
            const half2 w37 = as_type<half2>((((QL) >> 12) & 0x000F000Fu) | ((qhv & 0x00C000C0u) >> 2) | 0x64006400u) - bias; \
            const float4 wa = float4(w04.x, w15.x, w26.x, w37.x);                                                     \
            const float4 wb = float4(w04.y, w15.y, w26.y, w37.y);                                                     \
            d0 += metal::dot(wa, x0[IDX_A]) + metal::dot(wb, x0[IDX_B]);                                              \
            if (is_b2) d1 += metal::dot(wa, x1[IDX_A]) + metal::dot(wb, x1[IDX_B]);                                   \
            if (is_b3) d2 += metal::dot(wa, x2p[IDX_A]) + metal::dot(wb, x2p[IDX_B]);                                 \
        }
        Q6_M23_STEP(l.x, h & 0xFFFFu, 0, 1);
        Q6_M23_STEP(l.y, h >> 16,     2, 3);
        #undef Q6_M23_STEP

        acc0 = metal::fma(sc, d0, acc0);
        if (is_b2) acc1 = metal::fma(sc, d1, acc1);
        if (is_b3) acc2 = metal::fma(sc, d2, acc2);
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    if (is_b2) {
        acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
    }
    if (is_b3) {
        acc2 += metal::simd_shuffle_xor(acc2, ushort(1));
        acc2 += metal::simd_shuffle_xor(acc2, ushort(2));
        acc2 += metal::simd_shuffle_xor(acc2, ushort(4));
    }

    if (sub_l == 0u && row < p.M) {
        y[0ul * ulong(p.M) + ulong(row)] = bfloat(acc0);
        if (is_b2) y[1ul * ulong(p.M) + ulong(row)] = bfloat(acc1);
        if (is_b3) y[2ul * ulong(p.M) + ulong(row)] = bfloat(acc2);
    }
}

kernel void q6_gemv_smallb(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  ql [[buffer(1)]],
    const device uchar*  qh [[buffer(2)]],
    const device half*   s  [[buffer(3)]],
    device bfloat*       y  [[buffer(4)]],
    constant Q46GemvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B = p.B;
    if (B == 0u) {
        return;
    }

    if (B == 1u) {
        const uint row = tg_id * 4u + sg;
        if (row >= p.M) {
            return;
        }
        const uint n_groups = p.N >> 7;
        const uint n_chunks512 = p.N >> 9;
        const uint row_u16 = p.N >> 4;
        const uint grp_in_iter = lane >> 3;
        const device uint2* ql2 = reinterpret_cast<const device uint2*>(ql) + ulong(row) * ulong(row_u16);
        const device uint*  qh1 = reinterpret_cast<const device uint*>(qh)  + ulong(row) * ulong(row_u16);
        const device half*  sp  = s + ulong(row) * ulong(n_groups);
        const device uint4* x4  = reinterpret_cast<const device uint4*>(x);

        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l = ql2[idx];
            const uint  h = qh1[idx];
            float d = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                d = q46_dot_q6_u32_swar_f32(l.x, h & 0xFFFFu, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                d = q46_dot_q6_u32_swar_f32(l.y, h >> 16, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d);
            }
            acc = metal::fma(float(sp[g]), d, acc);
        }
        const uint g_rem_start = n_chunks512 * 4u;
        if (g_rem_start < n_groups) {
            const uint row_q4 = p.N >> 2;
            const device ushort* ql16 = reinterpret_cast<const device ushort*>(ql) + ulong(row) * ulong(row_q4);
            const device uchar*  qh8  = qh + ulong(row) * ulong(row_q4);
            const device uint2*  x2   = reinterpret_cast<const device uint2*>(x);
            for (uint g = g_rem_start; g < n_groups; ++g) {
                const uint idx = g * 32u + lane;
                acc = metal::fma(float(sp[g]), q46_sdot_q6_u16_u8(ql16[idx], qh8[idx], q46_bf4_to_f4(x2[idx]), 0.0f), acc);
            }
        }
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            y[row] = bfloat(acc);
        }
        return;
    }

    const uint r0 = tg_id * 32u;
    if (r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup half sX[8 * 72];
    alignas(16) threadgroup half sW[64 * 36];

    const uint n_groups = p.N >> 7;
    const uint x_row_u2 = p.N >> 2;
    const device uint2* x2 = reinterpret_cast<const device uint2*>(x);

    const uint xb = tid >> 4;
    const uint xk = tid & 15u;
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 72u + xk * 4u);

    const uint w_loc = tid >> 2;
    const uint w_k4  = tid & 3u;
    const uint w_row = metal::min(r0 + w_loc, p.M - 1u);
    const ulong row16 = ulong(p.N >> 4);
    const device uint2* ql2_row = reinterpret_cast<const device uint2*>(ql) + ulong(w_row) * row16 + ulong(w_k4);
    const device uint*  qh1_row = reinterpret_cast<const device uint*>(qh)  + ulong(w_row) * row16 + ulong(w_k4);
    const device half*  s_row   = s + ulong(w_row) * ulong(n_groups);
    threadgroup half*   sw_col  = sW + (w_k4 * 16u) * 36u + w_loc;

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const device uint2* x2_row = x2 + ulong(b0 + metal::min(xb, nb - 1u)) * ulong(x_row_u2) + ulong(xk);

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
            *sx_dst = q46_bf4_u2_to_half4_fast(x2_row[k0 >> 2]);

            const half2 sc2 = half2(s_row[k0 >> 7]);
            const uint k16  = k0 >> 4;
            const uint2 qlv = ql2_row[k16];
            const uint  qhv = qh1_row[k16];
            q46_dequant_q6_u32_col(qlv.x, qhv & 0xFFFFu, sc2, sw_col + 0u * 36u, 36u);
            q46_dequant_q6_u32_col(qlv.y, qhv >> 16,     sc2, sw_col + 8u * 36u, 36u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 A, Bmat;
                simdgroup_load(A, sX + ks, 72ul);
                simdgroup_load(Bmat, sW + ks * 36u + sg * 8u, 36ul);
                simdgroup_multiply_accumulate(C, A, Bmat, C);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 64u;
        simdgroup_store(C, myC, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint c_base = r0 + sg * 8u;
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint idx = i * 32u + lane;
            const uint b = idx >> 3;
            const uint r = idx & 7u;
            if (b < nb && (c_base + r) < p.M) {
                y[ulong(b0 + b) * ulong(p.M) + ulong(c_base + r)] = bfloat(myC[idx]);
            }
        }
        if (b0 + 8u < B) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void q6_gemm_prefill(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  ql [[buffer(1)]],
    const device uchar*  qh [[buffer(2)]],
    const device half*   s  [[buffer(3)]],
    device bfloat*       y  [[buffer(4)]],
    constant Q46GemvParams& p [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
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

    alignas(16) threadgroup half sX[32 * 36]; // 2,304 B
    alignas(16) threadgroup half sW[32 * 72]; // 4,608 B

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row_idx) * ulong(p.N >> 3) + ulong(x_qtr);

    const uint w_loc = tid >> 1;
    const uint w_hlf = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const ulong row_16 = ulong(p.N >> 4);
    const device uint2* ql2_row = reinterpret_cast<const device uint2*>(ql) + ulong(w_row_idx) * row_16 + ulong(w_hlf);
    const device uint*  qh1_row = reinterpret_cast<const device uint*>(qh)  + ulong(w_row_idx) * row_16 + ulong(w_hlf);
    const device half*  s_row   = s + ulong(w_row_idx) * ulong(p.N >> 7);

    for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
        {
            const uint4 xv = x4_row[k0 >> 3];
            threadgroup half* sx_dst = sX + x_tok * 36u + x_qtr * 8u;
            *reinterpret_cast<threadgroup half4*>(sx_dst + 0u) = q46_bf4_u2_to_half4_fast(xv.xy);
            *reinterpret_cast<threadgroup half4*>(sx_dst + 4u) = q46_bf4_u2_to_half4_fast(xv.zw);
        }
        {
            const half2 sc2 = half2(s_row[k0 >> 7]);
            const uint k16  = k0 >> 4;
            const uint2 qlv = ql2_row[k16];
            const uint  qhv = qh1_row[k16];
            threadgroup half* sw_col = sW + (w_hlf * 16u) * 72u + w_loc;
            q46_dequant_q6_u32_col(qlv.x, qhv & 0xFFFFu, sc2, sw_col + 0u * 72u, 72u);
            q46_dequant_q6_u32_col(qlv.y, qhv >> 16,     sc2, sw_col + 8u * 72u, 72u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 B0, B1, A0, A1;
            simdgroup_load(B0, sW + ks * 72u + sg * 16u + 0u, 72ul);
            simdgroup_load(B1, sW + ks * 72u + sg * 16u + 8u, 72ul);
            simdgroup_load(A0, sX +  0u * 36u + ks, 36ul);
            simdgroup_load(A1, sX +  8u * 36u + ks, 36ul);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            simdgroup_load(A0, sX + 16u * 36u + ks, 36ul);
            simdgroup_load(A1, sX + 24u * 36u + ks, 36ul);
            simdgroup_multiply_accumulate(C[2][0], A0, B0, C[2][0]);
            simdgroup_multiply_accumulate(C[2][1], A0, B1, C[2][1]);
            simdgroup_multiply_accumulate(C[3][0], A1, B0, C[3][0]);
            simdgroup_multiply_accumulate(C[3][1], A1, B1, C[3][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 128u;
    const uint cb = r0 + sg * 16u;
    for (uint bi = 0u; bi < 4u; ++bi) {
        const uint t_base = t0 + bi * 8u;
        simdgroup_store(C[bi][0], myC + 0u, 16ul);
        simdgroup_store(C[bi][1], myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4);
            const uint lc = lane & 15u;
            if ((t_base + lr) < p.B && (cb + lc) < p.M) {
                y[ulong(t_base + lr) * ulong(p.M) + ulong(cb + lc)] = bfloat(myC[lr * 16u + lc]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 4. Q6_0 LM Head (FP32 Logits): T=1, Batch (B <= 8 MMA), Shortlist Tiles, Embed
// =============================================================================
// q6_lm_head_t1:        Grid = ((M + 7) / 8, 1, 1),                      TG = (128, 1, 1)
// q6_lm_head_batch:     Grid = ((M + 31) / 32, 1, 1) [B>=2],             TG = (128, 1, 1)
//                       Grid = ((M + 3) / 4, 1, 1)   [B==1],             TG = (128, 1, 1)
// q6_lm_head_shortlist: Grid = ((M_active * 16 + 31) / 32, 1, 1) [B>=2], TG = (128, 1, 1)
//                       Grid = ((M_active * 16 + 3) / 4, 1, 1)   [B==1], TG = (128, 1, 1)
// embed_q6_tile4:       Grid = ((D + 255) / 256, T, 1),                  TG = (256, 1, 1)

kernel void q6_lm_head_t1(
    const device bfloat* x          [[buffer(0)]],
    const device uchar*  ql         [[buffer(1)]],
    const device uchar*  qh         [[buffer(2)]],
    const device half*   s          [[buffer(3)]],
    device float*        logits_f32 [[buffer(4)]],
    constant Q46GemvParams& p       [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row0 = (tg_id * 4u + sg) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint n_chunks512 = p.N >> 9;
    const uint row_u16 = p.N >> 4;
    const uint grp_in_iter = lane >> 3;

    const device uint2* ql2_0 = reinterpret_cast<const device uint2*>(ql) + ulong(row0) * ulong(row_u16);
    const device uint2* ql2_1 = ql2_0 + ulong(row_u16);
    const device uint*  qh1_0 = reinterpret_cast<const device uint*>(qh)  + ulong(row0) * ulong(row_u16);
    const device uint*  qh1_1 = qh1_0 + ulong(row_u16);
    const device half*  s0    = s + ulong(row0) * ulong(n_groups);
    const device half*  s1    = s0 + ulong(n_groups);
    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (has_r1) {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l0 = ql2_0[idx], l1 = ql2_1[idx];
            const uint  h0 = qh1_0[idx], h1 = qh1_1[idx];
            float d0 = 0.0f, d1 = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                const float4 xa = q46_bf4_to_f4(xv.xy);
                const float4 xb4 = q46_bf4_to_f4(xv.zw);
                d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, xa, xb4, d0);
                d1 = q46_dot_q6_u32_swar_f32(l1.x, h1 & 0xFFFFu, xa, xb4, d1);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                const float4 xa = q46_bf4_to_f4(xv.xy);
                const float4 xb4 = q46_bf4_to_f4(xv.zw);
                d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, xa, xb4, d0);
                d1 = q46_dot_q6_u32_swar_f32(l1.y, h1 >> 16, xa, xb4, d1);
            }
            acc0 = metal::fma(float(s0[g]), d0, acc0);
            acc1 = metal::fma(float(s1[g]), d1, acc1);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l0 = ql2_0[idx];
            const uint  h0 = qh1_0[idx];
            float d0 = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d0);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d0);
            }
            acc0 = metal::fma(float(s0[g]), d0, acc0);
        }
    }

    const uint g_rem_start = n_chunks512 * 4u;
    if (g_rem_start < n_groups) {
        const uint row_q4 = p.N >> 2;
        const device ushort* ql16_0 = reinterpret_cast<const device ushort*>(ql) + ulong(row0) * ulong(row_q4);
        const device ushort* ql16_1 = ql16_0 + ulong(row_q4);
        const device uchar*  qh8_0  = qh + ulong(row0) * ulong(row_q4);
        const device uchar*  qh8_1  = qh8_0 + ulong(row_q4);
        const device uint2*  x2     = reinterpret_cast<const device uint2*>(x);
        for (uint g = g_rem_start; g < n_groups; ++g) {
            const uint idx = g * 32u + lane;
            const float4 xf = q46_bf4_to_f4(x2[idx]);
            acc0 = metal::fma(float(s0[g]), q46_sdot_q6_u16_u8(ql16_0[idx], qh8_0[idx], xf, 0.0f), acc0);
            if (has_r1) {
                acc1 = metal::fma(float(s1[g]), q46_sdot_q6_u16_u8(ql16_1[idx], qh8_1[idx], xf, 0.0f), acc1);
            }
        }
    }

    acc0 = metal::simd_sum(acc0);
    if (has_r1) {
        acc1 = metal::simd_sum(acc1);
    }
    if (lane == 0u) {
        logits_f32[row0] = acc0;
        if (has_r1) {
            logits_f32[row0 + 1u] = acc1;
        }
    }
}

kernel void q6_lm_head_batch(
    const device bfloat* x          [[buffer(0)]],
    const device uchar*  ql         [[buffer(1)]],
    const device uchar*  qh         [[buffer(2)]],
    const device half*   s          [[buffer(3)]],
    device float*        logits_f32 [[buffer(4)]],
    constant Q46GemvParams& p       [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B = p.B;
    if (B == 0u) {
        return;
    }

    if (B == 1u) {
        const uint row = tg_id * 4u + sg;
        if (row >= p.M) {
            return;
        }
        const uint n_groups = p.N >> 7;
        const uint n_chunks512 = p.N >> 9;
        const uint row_u16 = p.N >> 4;
        const uint grp_in_iter = lane >> 3;
        const device uint2* ql2 = reinterpret_cast<const device uint2*>(ql) + ulong(row) * ulong(row_u16);
        const device uint*  qh1 = reinterpret_cast<const device uint*>(qh)  + ulong(row) * ulong(row_u16);
        const device half*  sp  = s + ulong(row) * ulong(n_groups);
        const device uint4* x4  = reinterpret_cast<const device uint4*>(x);

        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l = ql2[idx];
            const uint  h = qh1[idx];
            float d = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                d = q46_dot_q6_u32_swar_f32(l.x, h & 0xFFFFu, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                d = q46_dot_q6_u32_swar_f32(l.y, h >> 16, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d);
            }
            acc = metal::fma(float(sp[g]), d, acc);
        }
        const uint g_rem_start = n_chunks512 * 4u;
        if (g_rem_start < n_groups) {
            const uint row_q4 = p.N >> 2;
            const device ushort* ql16 = reinterpret_cast<const device ushort*>(ql) + ulong(row) * ulong(row_q4);
            const device uchar*  qh8  = qh + ulong(row) * ulong(row_q4);
            const device uint2*  x2   = reinterpret_cast<const device uint2*>(x);
            for (uint g = g_rem_start; g < n_groups; ++g) {
                const uint idx = g * 32u + lane;
                acc = metal::fma(float(sp[g]), q46_sdot_q6_u16_u8(ql16[idx], qh8[idx], q46_bf4_to_f4(x2[idx]), 0.0f), acc);
            }
        }
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            logits_f32[row] = acc;
        }
        return;
    }

    const uint r0 = tg_id * 32u;
    if (r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup half sX[8 * 72];
    alignas(16) threadgroup half sW[64 * 36];

    const uint n_groups = p.N >> 7;
    const uint x_row_u2 = p.N >> 2;
    const device uint2* x2 = reinterpret_cast<const device uint2*>(x);

    const uint xb = tid >> 4;
    const uint xk = tid & 15u;
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 72u + xk * 4u);

    const uint w_loc = tid >> 2;
    const uint w_k4  = tid & 3u;
    const uint w_row = metal::min(r0 + w_loc, p.M - 1u);
    const ulong row16 = ulong(p.N >> 4);
    const device uint2* ql2_row = reinterpret_cast<const device uint2*>(ql) + ulong(w_row) * row16 + ulong(w_k4);
    const device uint*  qh1_row = reinterpret_cast<const device uint*>(qh)  + ulong(w_row) * row16 + ulong(w_k4);
    const device half*  s_row   = s + ulong(w_row) * ulong(n_groups);
    threadgroup half*   sw_col  = sW + (w_k4 * 16u) * 36u + w_loc;

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const device uint2* x2_row = x2 + ulong(b0 + metal::min(xb, nb - 1u)) * ulong(x_row_u2) + ulong(xk);

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
            *sx_dst = q46_bf4_u2_to_half4_fast(x2_row[k0 >> 2]);

            const half2 sc2 = half2(s_row[k0 >> 7]);
            const uint k16  = k0 >> 4;
            const uint2 qlv = ql2_row[k16];
            const uint  qhv = qh1_row[k16];
            q46_dequant_q6_u32_col(qlv.x, qhv & 0xFFFFu, sc2, sw_col + 0u * 36u, 36u);
            q46_dequant_q6_u32_col(qlv.y, qhv >> 16,     sc2, sw_col + 8u * 36u, 36u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 A, Bmat;
                simdgroup_load(A, sX + ks, 72ul);
                simdgroup_load(Bmat, sW + ks * 36u + sg * 8u, 36ul);
                simdgroup_multiply_accumulate(C, A, Bmat, C);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 64u;
        simdgroup_store(C, myC, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint c_base = r0 + sg * 8u;
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint idx = i * 32u + lane;
            const uint b = idx >> 3;
            const uint r = idx & 7u;
            if (b < nb && (c_base + r) < p.M) {
                logits_f32[ulong(b0 + b) * ulong(p.M) + ulong(c_base + r)] = myC[idx];
            }
        }
        if (b0 + 8u < B) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void q6_lm_head_shortlist(
    const device bfloat* x         [[buffer(0)]],
    const device uchar*  ql        [[buffer(1)]],
    const device uchar*  qh        [[buffer(2)]],
    const device half*   s         [[buffer(3)]],
    const device uint*   tile_ids  [[buffer(4)]],
    device float*        out_f32   [[buffer(5)]],
    constant Q46ShortlistParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint out_rows = p.M_active * 16u;
    const uint B = p.B;
    if (B == 0u || out_rows == 0u) {
        return;
    }

    if (B == 1u) {
        const uint dst_row = tg_id * 4u + sg;
        if (dst_row >= out_rows) {
            return;
        }
        const uint src_row = tile_ids[dst_row >> 4] * 16u + (dst_row & 15u);
        if (src_row >= p.valid_vocab) {
            if (lane == 0u) {
                out_f32[dst_row] = -INFINITY;
            }
            return;
        }
        const uint n_groups = p.N >> 7;
        const uint n_chunks512 = p.N >> 9;
        const uint row_u16 = p.N >> 4;
        const uint grp_in_iter = lane >> 3;
        const device uint2* ql2 = reinterpret_cast<const device uint2*>(ql) + ulong(src_row) * ulong(row_u16);
        const device uint*  qh1 = reinterpret_cast<const device uint*>(qh)  + ulong(src_row) * ulong(row_u16);
        const device half*  sp  = s + ulong(src_row) * ulong(n_groups);
        const device uint4* x4  = reinterpret_cast<const device uint4*>(x);

        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l = ql2[idx];
            const uint  h = qh1[idx];
            float d = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                d = q46_dot_q6_u32_swar_f32(l.x, h & 0xFFFFu, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                d = q46_dot_q6_u32_swar_f32(l.y, h >> 16, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d);
            }
            acc = metal::fma(float(sp[g]), d, acc);
        }
        const uint g_rem_start = n_chunks512 * 4u;
        if (g_rem_start < n_groups) {
            const uint row_q4 = p.N >> 2;
            const device ushort* ql16 = reinterpret_cast<const device ushort*>(ql) + ulong(src_row) * ulong(row_q4);
            const device uchar*  qh8  = qh + ulong(src_row) * ulong(row_q4);
            const device uint2*  x2   = reinterpret_cast<const device uint2*>(x);
            for (uint g = g_rem_start; g < n_groups; ++g) {
                const uint idx = g * 32u + lane;
                acc = metal::fma(float(sp[g]), q46_sdot_q6_u16_u8(ql16[idx], qh8[idx], q46_bf4_to_f4(x2[idx]), 0.0f), acc);
            }
        }
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            out_f32[dst_row] = acc;
        }
        return;
    }

    // 32 rows/TG (= 2 exact 16-row shortlist tiles), K=64, 1 row/thread, SWAR dequant -> maxTG=1024!
    const uint r0 = tg_id * 32u;
    if (r0 >= out_rows) {
        return;
    }

    alignas(16) threadgroup half sX[8 * 72];
    alignas(16) threadgroup half sW[64 * 36];

    const uint n_groups = p.N >> 7;
    const uint x_row_u2 = p.N >> 2;
    const device uint2* x2 = reinterpret_cast<const device uint2*>(x);

    const uint xb = tid >> 4;
    const uint xk = tid & 15u;
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 72u + xk * 4u);

    const uint w_loc = tid >> 2;
    const uint w_k4  = tid & 3u;
    const uint dst_r = r0 + w_loc;
    const uint src_r = (dst_r < out_rows) ? (tile_ids[dst_r >> 4] * 16u + (dst_r & 15u)) : (p.valid_vocab - 1u);
    const uint w_row = metal::min(src_r, p.valid_vocab - 1u);
    const ulong row16 = ulong(p.N >> 4);
    const device uint2* ql2_row = reinterpret_cast<const device uint2*>(ql) + ulong(w_row) * row16 + ulong(w_k4);
    const device uint*  qh1_row = reinterpret_cast<const device uint*>(qh)  + ulong(w_row) * row16 + ulong(w_k4);
    const device half*  s_row   = s + ulong(w_row) * ulong(n_groups);
    threadgroup half*   sw_col  = sW + (w_k4 * 16u) * 36u + w_loc;

    const uint sg_tile = (r0 >> 4) + (sg >> 1);
    const uint sg_src_base = (sg_tile < p.M_active) ? (tile_ids[sg_tile] * 16u + (sg & 1u) * 8u) : p.valid_vocab;

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const device uint2* x2_row = x2 + ulong(b0 + metal::min(xb, nb - 1u)) * ulong(x_row_u2) + ulong(xk);

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
            *sx_dst = q46_bf4_u2_to_half4_fast(x2_row[k0 >> 2]);

            const half2 sc2 = half2(s_row[k0 >> 7]);
            const uint k16  = k0 >> 4;
            const uint2 qlv = ql2_row[k16];
            const uint  qhv = qh1_row[k16];
            q46_dequant_q6_u32_col(qlv.x, qhv & 0xFFFFu, sc2, sw_col + 0u * 36u, 36u);
            q46_dequant_q6_u32_col(qlv.y, qhv >> 16,     sc2, sw_col + 8u * 36u, 36u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 A, Bmat;
                simdgroup_load(A, sX + ks, 72ul);
                simdgroup_load(Bmat, sW + ks * 36u + sg * 8u, 36ul);
                simdgroup_multiply_accumulate(C, A, Bmat, C);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 64u;
        simdgroup_store(C, myC, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint c_base = r0 + sg * 8u;
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint idx = i * 32u + lane;
            const uint b = idx >> 3;
            const uint r = idx & 7u;
            if (b < nb && (c_base + r) < out_rows) {
                const float val = ((sg_src_base + r) < p.valid_vocab) ? myC[idx] : -INFINITY;
                out_f32[ulong(b0 + b) * ulong(out_rows) + ulong(c_base + r)] = val;
            }
        }
        if (b0 + 8u < B) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

kernel void embed_q6_tile4(
    const device uint*   tokens_u32 [[buffer(0)]],
    const device uchar*  ql         [[buffer(1)]],
    const device uchar*  qh         [[buffer(2)]],
    const device half*   s          [[buffer(3)]],
    device bfloat*       out_bf16   [[buffer(4)]],
    constant Q46EmbedParams& p      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.D || t >= p.T) {
        return;
    }
    const uint tok = tokens_u32[t];
    const uint safe_tok = (tok < p.vocab_size) ? tok : 0u;

    const uchar ql_b = ql[ulong(safe_tok) * ulong(p.D >> 1) + ulong(c >> 1)];
    const uint  lo4  = ((c & 1u) == 0u) ? (uint(ql_b) & 0x0Fu) : (uint(ql_b) >> 4);
    const uchar qh_b = qh[ulong(safe_tok) * ulong(p.D >> 2) + ulong(c >> 2)];
    const uint  hi2  = (uint(qh_b) >> ((c & 3u) * 2u)) & 3u;
    const int   q6s  = int(lo4 | (hi2 << 4)) - 32;
    const float sc   = float(s[ulong(safe_tok) * ulong(p.D >> 7) + ulong(c >> 7)]);
    const bfloat val = bfloat(float(q6s) * sc);

    if (p.tile4 != 0u) {
        const ulong base = ulong(t) * ulong(p.D) * 4ul + ulong(c);
        out_bf16[base + 0ul * ulong(p.D)] = val;
        out_bf16[base + 1ul * ulong(p.D)] = val;
        out_bf16[base + 2ul * ulong(p.D)] = val;
        out_bf16[base + 3ul * ulong(p.D)] = val;
    } else {
        out_bf16[ulong(t) * ulong(p.D) + ulong(c)] = val;
    }
}

// =============================================================================
// 5. Q4_0 HyperConnection Kernels (1 <= B <= 8)
//    hc_down_silu_q4:        Grid = (64, 1, 1),  TG = (128, 1, 1)  (B == 1)
//    hc_down_silu_q4_smallb: Grid = (32, 1, 1),  TG = (128, 1, 1)  (2 <= B <= 8)
//    hc_up_mix_q4:           Grid = (512, 1, 1), TG = (128, 1, 1)  (1 <= B <= 8)
// =============================================================================

kernel void hc_down_silu_q4(
    const device bfloat* normed_bf16 [[buffer(0)]], // [1, 8192]
    const device uchar*  q           [[buffer(1)]], // [256, 4096]
    const device half*   s           [[buffer(2)]], // [256, 64]
    device float*        out_f32     [[buffer(3)]], // [1, 256]
    constant Q46HcBatchParams& p     [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    (void)p;
    const uint row = tg_id * 4u + sg;
    if (row >= 256u) {
        return;
    }
    const uint grp_in_iter = lane >> 3;
    const device uint2* qp = reinterpret_cast<const device uint2*>(q) + ulong(row) * 512ul;
    const device half*  sp = s + ulong(row) * 64ul;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(normed_bf16);

    float acc = 0.0f;
    #pragma unroll 2
    for (uint ch = 0u; ch < 16u; ++ch) {
        const uint g = ch * 4u + grp_in_iter;
        const uint idx = ch * 32u + lane;
        const ulong xb = ulong(idx) * 2ul;
        const uint2 v = qp[idx];
        half2 d = half2(0.0h);
        half2 x04, x15, x26, x37;
        q46_bf8_to_swar_h2(x4[xb + 0ul], x04, x15, x26, x37);
        d = q46_dot_q4_u32_swar(v.x, x04, x15, x26, x37, d);
        q46_bf8_to_swar_h2(x4[xb + 1ul], x04, x15, x26, x37);
        d = q46_dot_q4_u32_swar(v.y, x04, x15, x26, x37, d);
        acc = metal::fma(float(sp[g]), float(d.x) + float(d.y), acc);
    }

    const float tot = metal::simd_sum(acc);
    if (lane == 0u) {
        const float z = tot * 0.25f;
        const float sz = z / (1.0f + metal::fast::exp(-z));
        out_f32[row] = float(bfloat(sz));
    }
}

kernel void hc_down_silu_q4_smallb(
    const device bfloat* normed_bf16 [[buffer(0)]], // [B, 8192]
    const device uchar*  q           [[buffer(1)]], // [256, 4096]
    const device half*   s           [[buffer(2)]], // [256, 64]
    device float*        out_f32     [[buffer(3)]], // [B, 256]
    constant Q46HcBatchParams& p     [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    const uint B = p.B;
    const uint r0 = tg_id * 8u;
    if (r0 >= 256u || B == 0u) {
        return;
    }

    alignas(16) threadgroup half sX[8 * 264]; // 4,224 B
    alignas(16) threadgroup half sW[8 * 264]; // 4,224 B

    const device uint4* x4 = reinterpret_cast<const device uint4*>(normed_bf16);
    const device uint2* q2 = reinterpret_cast<const device uint2*>(q);

    const uint row_l = tid >> 4;
    const uint col_l = tid & 15u;
    const bool x_valid = row_l < B;
    const device uint4* x4_row = x4 + ulong(row_l) * 1024ul;
    const device uint2* q2_row = q2 + ulong(r0 + row_l) * 512ul;
    const device half*  s_row  = s  + ulong(r0 + row_l) * 64ul;
    threadgroup half4* sx_dst  = reinterpret_cast<threadgroup half4*>(sX + row_l * 264u + col_l * 16u);
    threadgroup half4* sw_dst  = reinterpret_cast<threadgroup half4*>(sW + row_l * 264u + col_l * 16u);
    const uint g_off = col_l >> 3;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k_sg = sg * 64u;
    uint4 x0_cur = x_valid ? x4_row[col_l * 2u] : uint4(0u);
    uint4 x1_cur = x_valid ? x4_row[col_l * 2u + 1u] : uint4(0u);
    uint2 qv_cur = q2_row[col_l];
    half  sc_cur = s_row[g_off];

    for (uint k0 = 0u; k0 < 8192u; k0 += 256u) {
        sx_dst[0] = q46_bf4_u2_to_half4_fast(x0_cur.xy);
        sx_dst[1] = q46_bf4_u2_to_half4_fast(x0_cur.zw);
        sx_dst[2] = q46_bf4_u2_to_half4_fast(x1_cur.xy);
        sx_dst[3] = q46_bf4_u2_to_half4_fast(x1_cur.zw);

        const half2 sc2 = half2(sc_cur);
        q46_dequant_q4_u32_row(qv_cur.x, sc2, sw_dst + 0u);
        q46_dequant_q4_u32_row(qv_cur.y, sc2, sw_dst + 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 + 256u < 8192u) {
            const uint kn = k0 + 256u;
            x0_cur = x_valid ? x4_row[(kn >> 3) + col_l * 2u] : uint4(0u);
            x1_cur = x_valid ? x4_row[(kn >> 3) + col_l * 2u + 1u] : uint4(0u);
            qv_cur = q2_row[(kn >> 4) + col_l];
            sc_cur = s_row[(kn >> 7) + g_off];
        }

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 16u) {
            simdgroup_half8x8 A0, B0, A1, B1;
            simdgroup_load(A0, sX + k_sg + ks, 264ul);
            simdgroup_load(B0, sW + k_sg + ks, 264ul, ulong2(0, 0), true);
            simdgroup_load(A1, sX + k_sg + ks + 8u, 264ul);
            simdgroup_load(B1, sW + k_sg + ks + 8u, 264ul, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C0, A0, B0, C0);
            simdgroup_multiply_accumulate(C1, A1, B1, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sX);
    simdgroup_store(C0, sC + sg * 64u, 8ul);
    simdgroup_store(C1, sC + (sg + 4u) * 64u, 8ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint b = tid >> 3;
        const uint r = tid & 7u;
        if (b < B) {
            const float tot = (sC[tid] + sC[64u + tid]) + (sC[128u + tid] + sC[192u + tid])
                            + (sC[256u + tid] + sC[320u + tid]) + (sC[384u + tid] + sC[448u + tid]);
            const float z = tot * 0.25f;
            const float sz = z / (1.0f + metal::fast::exp(-z));
            out_f32[ulong(b) * 256ul + ulong(r0 + r)] = float(bfloat(sz));
        }
    }
}

kernel void hc_up_mix_q4(
    const device float*  mid_f32       [[buffer(0)]], // [B, 256] FP32
    const device bfloat* normed_bf16   [[buffer(1)]], // [B, 8192]
    const device uchar*  q             [[buffer(2)]], // [2048, 4, 128] permuted Q4
    const device half*   s             [[buffer(3)]], // [2048, 4, 2]
    device bfloat*       x_mixed_bf16  [[buffer(4)]], // [B, 2048]
    constant Q46HcBatchParams& p       [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B = p.B;
    if (B == 0u) {
        return;
    }

    alignas(16) threadgroup half smem[64 * 36 + 8 * 36]; // 5,184 B

    if (B == 1u) {
        threadgroup float* tg_mid = reinterpret_cast<threadgroup float*>(smem);
        if (p.apply_silu_div4 != 0u) {
            for (uint i = tid; i < 256u; i += 128u) {
                const float z = mid_f32[i] * 0.25f;
                tg_mid[i] = float(bfloat(z / (1.0f + metal::fast::exp(-z))));
            }
        } else {
            for (uint i = tid; i < 256u; i += 128u) {
                tg_mid[i] = mid_f32[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = tg_id * 4u + sg;
        if (col >= 2048u) {
            return;
        }

        const uint k   = lane >> 3;
        const uint sub = lane & 7u;

        const ulong row_u2 = (ulong(col) * 4ul + ulong(k)) * 16ul;
        const device uint2* qp = reinterpret_cast<const device uint2*>(q) + row_u2;
        const device half*  sp = s + (ulong(col) * 4ul + ulong(k)) * 2ul;

        const uint2 v0 = qp[sub];
        const uint2 v1 = qp[8u + sub];
        const float s0 = float(sp[0]);
        const float s1 = float(sp[1]);

        const threadgroup float4* tg_mid4 = reinterpret_cast<const threadgroup float4*>(tg_mid);
        const uint off4_0 = sub * 4u;
        const uint off4_1 = 32u + off4_0;

        half2 d0 = half2(0.0h), d1 = half2(0.0h);
        half2 x04, x15, x26, x37;
        q46_f8_to_swar_h2(tg_mid4[off4_0 + 0u], tg_mid4[off4_0 + 1u], x04, x15, x26, x37);
        d0 = q46_dot_q4_u32_swar(v0.x, x04, x15, x26, x37, d0);
        q46_f8_to_swar_h2(tg_mid4[off4_0 + 2u], tg_mid4[off4_0 + 3u], x04, x15, x26, x37);
        d0 = q46_dot_q4_u32_swar(v0.y, x04, x15, x26, x37, d0);

        q46_f8_to_swar_h2(tg_mid4[off4_1 + 0u], tg_mid4[off4_1 + 1u], x04, x15, x26, x37);
        d1 = q46_dot_q4_u32_swar(v1.x, x04, x15, x26, x37, d1);
        q46_f8_to_swar_h2(tg_mid4[off4_1 + 2u], tg_mid4[off4_1 + 3u], x04, x15, x26, x37);
        d1 = q46_dot_q4_u32_swar(v1.y, x04, x15, x26, x37, d1);

        float acc = metal::fma(s0, float(d0.x) + float(d0.y), s1 * (float(d1.x) + float(d1.y)));
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        acc += metal::simd_shuffle_xor(acc, ushort(2));
        acc += metal::simd_shuffle_xor(acc, ushort(4));

        float val = 0.0f;
        if (sub == 0u) {
            const float sig = 1.0f / (1.0f + metal::fast::exp(-acc));
            const float nv = float(normed_bf16[ulong(k) * 2048ul + ulong(col)]);
            val = float(bfloat(sig)) * nv;
        }
        val += metal::simd_shuffle_xor(val, ushort(8));
        val += metal::simd_shuffle_xor(val, ushort(16));
        if (lane == 0u) {
            x_mixed_bf16[col] = bfloat(val * 0.25f);
        }
        return;
    }

    const uint c0 = tg_id * 16u;
    if (c0 >= 2048u) {
        return;
    }

    threadgroup half* sW = smem;
    threadgroup half* sM = smem + 64u * 36u;

    const uint wl = tid >> 1;
    const uint wk = tid & 1u;
    const ulong global_r = ulong(c0) * 4ul + ulong(wl);
    const device uint2* q2_row = reinterpret_cast<const device uint2*>(q) + global_r * 16ul;
    const device half*  s_row  = s + global_r * 2ul;
    threadgroup half4*  sw_dst = reinterpret_cast<threadgroup half4*>(sW + wl * 36u + wk * 16u);

    const uint mb = tid >> 3;
    const uint mk = (tid & 7u) * 4u;
    const threadgroup half* sw0 = sW + (sg * 16u + 0u) * 36u;
    const threadgroup half* sw1 = sW + (sg * 16u + 8u) * 36u;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half sc_lo = s_row[0];
    const half sc_hi = s_row[1];
    uint2 qv_cur = q2_row[wk];

    for (uint k0 = 0u; k0 < 256u; k0 += 32u) {
        if (tid < 64u) {
            threadgroup half4* sm_dst = reinterpret_cast<threadgroup half4*>(sM + mb * 36u + mk);
            if (mb < B) {
                const float4 mv = *reinterpret_cast<const device float4*>(mid_f32 + ulong(mb) * 256ul + ulong(k0 + mk));
                if (p.apply_silu_div4 != 0u) {
                    const float4 z = mv * 0.25f;
                    *sm_dst = half4(
                        q46_to_half_clamped(float(bfloat(z.x / (1.0f + metal::fast::exp(-z.x))))),
                        q46_to_half_clamped(float(bfloat(z.y / (1.0f + metal::fast::exp(-z.y))))),
                        q46_to_half_clamped(float(bfloat(z.z / (1.0f + metal::fast::exp(-z.z))))),
                        q46_to_half_clamped(float(bfloat(z.w / (1.0f + metal::fast::exp(-z.w)))))
                    );
                } else {
                    *sm_dst = half4(
                        q46_to_half_clamped(mv.x),
                        q46_to_half_clamped(mv.y),
                        q46_to_half_clamped(mv.z),
                        q46_to_half_clamped(mv.w)
                    );
                }
            } else {
                *sm_dst = half4(0.0h);
            }
        }

        const half2 sc2 = half2((k0 < 128u) ? sc_lo : sc_hi);
        q46_dequant_q4_u32_row(qv_cur.x, sc2, sw_dst + 0u);
        q46_dequant_q4_u32_row(qv_cur.y, sc2, sw_dst + 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 + 32u < 256u) {
            qv_cur = q2_row[((k0 + 32u) >> 4) + wk];
        }

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 A, B0, B1;
            simdgroup_load(A,  sM + ks, 36ul);
            simdgroup_load(B0, sw0 + ks, 36ul, ulong2(0, 0), true);
            simdgroup_load(B1, sw1 + ks, 36ul, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C0, A, B0, C0);
            simdgroup_multiply_accumulate(C1, A, B1, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 128u;
    simdgroup_store(C0, myC + 0u, 16ul);
    simdgroup_store(C1, myC + 8u, 16ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint b  = lane >> 2;
    const uint lc = lane & 3u;
    if (b < B) {
        const uint col = c0 + sg * 4u + lc;
        const threadgroup float* u4 = myC + b * 16u + lc * 4u;
        const ulong nbase = ulong(b) * 8192ul + ulong(col);
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const float sig = 1.0f / (1.0f + metal::fast::exp(-u4[k]));
            acc = metal::fma(float(bfloat(sig)), float(normed_bf16[nbase + ulong(k) * 2048ul]), acc);
        }
        x_mixed_bf16[ulong(b) * 2048ul + ulong(col)] = bfloat(acc * 0.25f);
    }
}

// =============================================================================
// 6. Q6_0 HyperConnection Kernels (1 <= B <= 8)
//    hc_down_silu_q6:        Grid = (64, 1, 1),  TG = (128, 1, 1)  (B == 1)
//    hc_down_silu_q6_smallb: Grid = (32, 1, 1),  TG = (128, 1, 1)  (2 <= B <= 8)
//    hc_up_mix_q6:           Grid = (512, 1, 1), TG = (128, 1, 1)  (1 <= B <= 8)
// =============================================================================

kernel void hc_down_silu_q6(
    const device bfloat* normed_bf16 [[buffer(0)]], // [1, 8192]
    const device uchar*  ql          [[buffer(1)]], // [256, 4096]
    const device uchar*  qh          [[buffer(2)]], // [256, 2048]
    const device half*   s           [[buffer(3)]], // [256, 64]
    device float*        out_f32     [[buffer(4)]], // [1, 256]
    constant Q46HcBatchParams& p     [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    (void)p;
    const uint row = tg_id * 4u + sg;
    if (row >= 256u) {
        return;
    }
    const uint grp_in_iter = lane >> 2;
    const device uint4* qlp = reinterpret_cast<const device uint4*>(ql) + ulong(row) * 256ul;
    const device uint2* qhp = reinterpret_cast<const device uint2*>(qh) + ulong(row) * 256ul;
    const device half*  sp  = s + ulong(row) * 64ul;
    const device uint4* x4  = reinterpret_cast<const device uint4*>(normed_bf16);

    float acc = 0.0f;
    #pragma unroll 2
    for (uint ch = 0u; ch < 8u; ++ch) {
        const uint g = ch * 8u + grp_in_iter;
        const uint idx = ch * 32u + lane;
        const ulong xb = ulong(idx) * 4ul;
        const uint4 l = qlp[idx];
        const uint2 h = qhp[idx];
        half2 d = half2(0.0h);
        half2 x04, x15, x26, x37;
        q46_bf8_to_swar_h2(x4[xb + 0ul], x04, x15, x26, x37);
        d = q46_dot_q6_u32_swar(l.x, h.x & 0xFFFFu, x04, x15, x26, x37, d);
        q46_bf8_to_swar_h2(x4[xb + 1ul], x04, x15, x26, x37);
        d = q46_dot_q6_u32_swar(l.y, h.x >> 16,     x04, x15, x26, x37, d);
        q46_bf8_to_swar_h2(x4[xb + 2ul], x04, x15, x26, x37);
        d = q46_dot_q6_u32_swar(l.z, h.y & 0xFFFFu, x04, x15, x26, x37, d);
        q46_bf8_to_swar_h2(x4[xb + 3ul], x04, x15, x26, x37);
        d = q46_dot_q6_u32_swar(l.w, h.y >> 16,     x04, x15, x26, x37, d);
        acc = metal::fma(float(sp[g]), float(d.x) + float(d.y), acc);
    }

    const float tot = metal::simd_sum(acc);
    if (lane == 0u) {
        const float z = tot * 0.25f;
        const float sz = z / (1.0f + metal::fast::exp(-z));
        out_f32[row] = float(bfloat(sz));
    }
}

kernel void hc_down_silu_q6_smallb(
    const device bfloat* normed_bf16 [[buffer(0)]], // [B, 8192]
    const device uchar*  ql          [[buffer(1)]], // [256, 4096]
    const device uchar*  qh          [[buffer(2)]], // [256, 2048]
    const device half*   s           [[buffer(3)]], // [256, 64]
    device float*        out_f32     [[buffer(4)]], // [B, 256]
    constant Q46HcBatchParams& p     [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    const uint B = p.B;
    const uint r0 = tg_id * 8u;
    if (r0 >= 256u || B == 0u) {
        return;
    }

    alignas(16) threadgroup half sX[8 * 264]; // 4,224 B
    alignas(16) threadgroup half sW[8 * 264]; // 4,224 B

    const device uint4* x4  = reinterpret_cast<const device uint4*>(normed_bf16);
    const device uint2* ql2 = reinterpret_cast<const device uint2*>(ql);
    const device uint*  qh1 = reinterpret_cast<const device uint*>(qh);

    const uint row_l = tid >> 4;
    const uint col_l = tid & 15u;
    const bool x_valid = row_l < B;
    const device uint4* x4_row  = x4  + ulong(row_l) * 1024ul;
    const device uint2* ql2_row = ql2 + ulong(r0 + row_l) * 512ul;
    const device uint*  qh1_row = qh1 + ulong(r0 + row_l) * 512ul;
    const device half*  s_row   = s   + ulong(r0 + row_l) * 64ul;
    threadgroup half4* sx_dst   = reinterpret_cast<threadgroup half4*>(sX + row_l * 264u + col_l * 16u);
    threadgroup half4* sw_dst   = reinterpret_cast<threadgroup half4*>(sW + row_l * 264u + col_l * 16u);
    const uint g_off = col_l >> 3;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k_sg = sg * 64u;
    uint4 x0_cur  = x_valid ? x4_row[col_l * 2u] : uint4(0u);
    uint4 x1_cur  = x_valid ? x4_row[col_l * 2u + 1u] : uint4(0u);
    uint2 ql_cur  = ql2_row[col_l];
    uint  qh_cur  = qh1_row[col_l];
    half  sc_cur  = s_row[g_off];

    for (uint k0 = 0u; k0 < 8192u; k0 += 256u) {
        sx_dst[0] = q46_bf4_u2_to_half4_fast(x0_cur.xy);
        sx_dst[1] = q46_bf4_u2_to_half4_fast(x0_cur.zw);
        sx_dst[2] = q46_bf4_u2_to_half4_fast(x1_cur.xy);
        sx_dst[3] = q46_bf4_u2_to_half4_fast(x1_cur.zw);

        const half2 sc2 = half2(sc_cur);
        q46_dequant_q6_u32_row(ql_cur.x, qh_cur & 0xFFFFu, sc2, sw_dst + 0u);
        q46_dequant_q6_u32_row(ql_cur.y, qh_cur >> 16,     sc2, sw_dst + 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 + 256u < 8192u) {
            const uint kn = k0 + 256u;
            x0_cur = x_valid ? x4_row[(kn >> 3) + col_l * 2u] : uint4(0u);
            x1_cur = x_valid ? x4_row[(kn >> 3) + col_l * 2u + 1u] : uint4(0u);
            ql_cur = ql2_row[(kn >> 4) + col_l];
            qh_cur = qh1_row[(kn >> 4) + col_l];
            sc_cur = s_row[(kn >> 7) + g_off];
        }

        #pragma unroll
        for (uint ks = 0u; ks < 64u; ks += 16u) {
            simdgroup_half8x8 A0, B0, A1, B1;
            simdgroup_load(A0, sX + k_sg + ks, 264ul);
            simdgroup_load(B0, sW + k_sg + ks, 264ul, ulong2(0, 0), true);
            simdgroup_load(A1, sX + k_sg + ks + 8u, 264ul);
            simdgroup_load(B1, sW + k_sg + ks + 8u, 264ul, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C0, A0, B0, C0);
            simdgroup_multiply_accumulate(C1, A1, B1, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sC = reinterpret_cast<threadgroup float*>(sX);
    simdgroup_store(C0, sC + sg * 64u, 8ul);
    simdgroup_store(C1, sC + (sg + 4u) * 64u, 8ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < 64u) {
        const uint b = tid >> 3;
        const uint r = tid & 7u;
        if (b < B) {
            const float tot = (sC[tid] + sC[64u + tid]) + (sC[128u + tid] + sC[192u + tid])
                            + (sC[256u + tid] + sC[320u + tid]) + (sC[384u + tid] + sC[448u + tid]);
            const float z = tot * 0.25f;
            const float sz = z / (1.0f + metal::fast::exp(-z));
            out_f32[ulong(b) * 256ul + ulong(r0 + r)] = float(bfloat(sz));
        }
    }
}

kernel void hc_up_mix_q6(
    const device float*  mid_f32       [[buffer(0)]], // [B, 256] FP32
    const device bfloat* normed_bf16   [[buffer(1)]], // [B, 8192]
    const device uchar*  ql            [[buffer(2)]], // [2048, 4, 128] permuted Q6 ql
    const device uchar*  qh            [[buffer(3)]], // [2048, 4, 64]  permuted Q6 qh
    const device half*   s             [[buffer(4)]], // [2048, 4, 2]
    device bfloat*       x_mixed_bf16  [[buffer(5)]], // [B, 2048]
    constant Q46HcBatchParams& p       [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B = p.B;
    if (B == 0u) {
        return;
    }

    alignas(16) threadgroup half smem[64 * 36 + 8 * 36]; // 5,184 B

    if (B == 1u) {
        threadgroup float* tg_mid = reinterpret_cast<threadgroup float*>(smem);
        if (p.apply_silu_div4 != 0u) {
            for (uint i = tid; i < 256u; i += 128u) {
                const float z = mid_f32[i] * 0.25f;
                tg_mid[i] = float(bfloat(z / (1.0f + metal::fast::exp(-z))));
            }
        } else {
            for (uint i = tid; i < 256u; i += 128u) {
                tg_mid[i] = mid_f32[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = tg_id * 4u + sg;
        if (col >= 2048u) {
            return;
        }

        const uint k   = lane >> 3;
        const uint sub = lane & 7u;

        const ulong row_16 = (ulong(col) * 4ul + ulong(k)) * 16ul;
        const device uint2* qlp = reinterpret_cast<const device uint2*>(ql) + row_16;
        const device uint*  qhp = reinterpret_cast<const device uint*>(qh)  + row_16;
        const device half*  sp  = s + (ulong(col) * 4ul + ulong(k)) * 2ul;

        const uint2 l0 = qlp[sub];
        const uint  h0 = qhp[sub];
        const uint2 l1 = qlp[8u + sub];
        const uint  h1 = qhp[8u + sub];
        const float s0 = float(sp[0]);
        const float s1 = float(sp[1]);

        const threadgroup float4* tg_mid4 = reinterpret_cast<const threadgroup float4*>(tg_mid);
        const uint off4_0 = sub * 4u;
        const uint off4_1 = 32u + off4_0;

        half2 d0 = half2(0.0h), d1 = half2(0.0h);
        half2 x04, x15, x26, x37;
        q46_f8_to_swar_h2(tg_mid4[off4_0 + 0u], tg_mid4[off4_0 + 1u], x04, x15, x26, x37);
        d0 = q46_dot_q6_u32_swar(l0.x, h0 & 0xFFFFu, x04, x15, x26, x37, d0);
        q46_f8_to_swar_h2(tg_mid4[off4_0 + 2u], tg_mid4[off4_0 + 3u], x04, x15, x26, x37);
        d0 = q46_dot_q6_u32_swar(l0.y, h0 >> 16,     x04, x15, x26, x37, d0);

        q46_f8_to_swar_h2(tg_mid4[off4_1 + 0u], tg_mid4[off4_1 + 1u], x04, x15, x26, x37);
        d1 = q46_dot_q6_u32_swar(l1.x, h1 & 0xFFFFu, x04, x15, x26, x37, d1);
        q46_f8_to_swar_h2(tg_mid4[off4_1 + 2u], tg_mid4[off4_1 + 3u], x04, x15, x26, x37);
        d1 = q46_dot_q6_u32_swar(l1.y, h1 >> 16,     x04, x15, x26, x37, d1);

        float acc = metal::fma(s0, float(d0.x) + float(d0.y), s1 * (float(d1.x) + float(d1.y)));
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        acc += metal::simd_shuffle_xor(acc, ushort(2));
        acc += metal::simd_shuffle_xor(acc, ushort(4));

        float val = 0.0f;
        if (sub == 0u) {
            const float sig = 1.0f / (1.0f + metal::fast::exp(-acc));
            const float nv = float(normed_bf16[ulong(k) * 2048ul + ulong(col)]);
            val = float(bfloat(sig)) * nv;
        }
        val += metal::simd_shuffle_xor(val, ushort(8));
        val += metal::simd_shuffle_xor(val, ushort(16));
        if (lane == 0u) {
            x_mixed_bf16[col] = bfloat(val * 0.25f);
        }
        return;
    }

    const uint c0 = tg_id * 16u;
    if (c0 >= 2048u) {
        return;
    }

    threadgroup half* sW = smem;
    threadgroup half* sM = smem + 64u * 36u;

    const uint wl = tid >> 1;
    const uint wk = tid & 1u;
    const ulong global_r = ulong(c0) * 4ul + ulong(wl);
    const device uint2* ql2_row = reinterpret_cast<const device uint2*>(ql) + global_r * 16ul;
    const device uint*  qh1_row = reinterpret_cast<const device uint*>(qh)  + global_r * 16ul;
    const device half*  s_row   = s + global_r * 2ul;
    threadgroup half4*  sw_dst  = reinterpret_cast<threadgroup half4*>(sW + wl * 36u + wk * 16u);

    const uint mb = tid >> 3;
    const uint mk = (tid & 7u) * 4u;
    const threadgroup half* sw0 = sW + (sg * 16u + 0u) * 36u;
    const threadgroup half* sw1 = sW + (sg * 16u + 8u) * 36u;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half sc_lo = s_row[0];
    const half sc_hi = s_row[1];
    uint2 ql_cur = ql2_row[wk];
    uint  qh_cur = qh1_row[wk];

    for (uint k0 = 0u; k0 < 256u; k0 += 32u) {
        if (tid < 64u) {
            threadgroup half4* sm_dst = reinterpret_cast<threadgroup half4*>(sM + mb * 36u + mk);
            if (mb < B) {
                const float4 mv = *reinterpret_cast<const device float4*>(mid_f32 + ulong(mb) * 256ul + ulong(k0 + mk));
                if (p.apply_silu_div4 != 0u) {
                    const float4 z = mv * 0.25f;
                    *sm_dst = half4(
                        q46_to_half_clamped(float(bfloat(z.x / (1.0f + metal::fast::exp(-z.x))))),
                        q46_to_half_clamped(float(bfloat(z.y / (1.0f + metal::fast::exp(-z.y))))),
                        q46_to_half_clamped(float(bfloat(z.z / (1.0f + metal::fast::exp(-z.z))))),
                        q46_to_half_clamped(float(bfloat(z.w / (1.0f + metal::fast::exp(-z.w)))))
                    );
                } else {
                    *sm_dst = half4(
                        q46_to_half_clamped(mv.x),
                        q46_to_half_clamped(mv.y),
                        q46_to_half_clamped(mv.z),
                        q46_to_half_clamped(mv.w)
                    );
                }
            } else {
                *sm_dst = half4(0.0h);
            }
        }

        const half2 sc2 = half2((k0 < 128u) ? sc_lo : sc_hi);
        q46_dequant_q6_u32_row(ql_cur.x, qh_cur & 0xFFFFu, sc2, sw_dst + 0u);
        q46_dequant_q6_u32_row(ql_cur.y, qh_cur >> 16,     sc2, sw_dst + 2u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 + 32u < 256u) {
            const uint k16 = ((k0 + 32u) >> 4) + wk;
            ql_cur = ql2_row[k16];
            qh_cur = qh1_row[k16];
        }

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 A, B0, B1;
            simdgroup_load(A,  sM + ks, 36ul);
            simdgroup_load(B0, sw0 + ks, 36ul, ulong2(0, 0), true);
            simdgroup_load(B1, sw1 + ks, 36ul, ulong2(0, 0), true);
            simdgroup_multiply_accumulate(C0, A, B0, C0);
            simdgroup_multiply_accumulate(C1, A, B1, C1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 128u;
    simdgroup_store(C0, myC + 0u, 16ul);
    simdgroup_store(C1, myC + 8u, 16ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint b  = lane >> 2;
    const uint lc = lane & 3u;
    if (b < B) {
        const uint col = c0 + sg * 4u + lc;
        const threadgroup float* u4 = myC + b * 16u + lc * 4u;
        const ulong nbase = ulong(b) * 8192ul + ulong(col);
        float acc = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 4u; ++k) {
            const float sig = 1.0f / (1.0f + metal::fast::exp(-u4[k]));
            acc = metal::fma(float(bfloat(sig)), float(normed_bf16[nbase + ulong(k) * 2048ul]), acc);
        }
        x_mixed_bf16[ulong(b) * 2048ul + ulong(col)] = bfloat(acc * 0.25f);
    }
}

// =============================================================================
// 6. Opt-In Non-Temporal Streaming-Weight T=1 Q4_0 & Q6_0 GEMV Kernels
//    (`PEWTER_NONTEMPORAL_LOADS=1`, `trymirai/uzu` Apple GPU cache-control)
// =============================================================================

// Grid: threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (64, 1, 1)
kernel void q4_gemv_t1_shortk_nt(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q46GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row0 = (tg_id * 2u + sg) * 4u;
    if (row0 >= p.M) {
        return;
    }
    const uint max_r = p.M - 1u;
    const uint r1 = metal::min(row0 + 1u, max_r);
    const uint r2 = metal::min(row0 + 2u, max_r);
    const uint r3 = metal::min(row0 + 3u, max_r);
    const uint n_groups = p.N >> 7;
    const uint n_chunks512 = p.N >> 9;
    const uint row_u2 = p.N >> 4;
    const uint grp_in_iter = lane >> 3;

    const device uint2* q2_base = reinterpret_cast<const device uint2*>(q);
    const device uint2* q2_0 = q2_base + ulong(row0) * ulong(row_u2);
    const device uint2* q2_1 = q2_base + ulong(r1)   * ulong(row_u2);
    const device uint2* q2_2 = q2_base + ulong(r2)   * ulong(row_u2);
    const device uint2* q2_3 = q2_base + ulong(r3)   * ulong(row_u2);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s + ulong(r1)   * ulong(n_groups);
    const device half*  s2   = s + ulong(r2)   * ulong(n_groups);
    const device half*  s3   = s + ulong(r3)   * ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

    for (uint ch = 0u; ch < n_chunks512; ++ch) {
        const uint g = ch * 4u + grp_in_iter;
        const uint idx = ch * 32u + lane;
        const ulong xb = ulong(idx) * 2ul;
        const uint2 v0 = __builtin_nontemporal_load(q2_0 + idx);
        const uint2 v1 = __builtin_nontemporal_load(q2_1 + idx);
        const uint2 v2 = __builtin_nontemporal_load(q2_2 + idx);
        const uint2 v3 = __builtin_nontemporal_load(q2_3 + idx);
        half2 d0 = half2(0.0h), d1 = half2(0.0h), d2 = half2(0.0h), d3 = half2(0.0h);
        half2 x04, x15, x26, x37;
        q46_bf8_to_swar_h2(x4[xb + 0ul], x04, x15, x26, x37);
        d0 = q46_dot_q4_u32_swar(v0.x, x04, x15, x26, x37, d0);
        d1 = q46_dot_q4_u32_swar(v1.x, x04, x15, x26, x37, d1);
        d2 = q46_dot_q4_u32_swar(v2.x, x04, x15, x26, x37, d2);
        d3 = q46_dot_q4_u32_swar(v3.x, x04, x15, x26, x37, d3);
        q46_bf8_to_swar_h2(x4[xb + 1ul], x04, x15, x26, x37);
        d0 = q46_dot_q4_u32_swar(v0.y, x04, x15, x26, x37, d0);
        d1 = q46_dot_q4_u32_swar(v1.y, x04, x15, x26, x37, d1);
        d2 = q46_dot_q4_u32_swar(v2.y, x04, x15, x26, x37, d2);
        d3 = q46_dot_q4_u32_swar(v3.y, x04, x15, x26, x37, d3);
        acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), float(d0.x) + float(d0.y), acc0);
        acc1 = metal::fma(float(__builtin_nontemporal_load(s1 + g)), float(d1.x) + float(d1.y), acc1);
        acc2 = metal::fma(float(__builtin_nontemporal_load(s2 + g)), float(d2.x) + float(d2.y), acc2);
        acc3 = metal::fma(float(__builtin_nontemporal_load(s3 + g)), float(d3.x) + float(d3.y), acc3);
    }

    const uint g_rem_start = n_chunks512 * 4u;
    if (g_rem_start < n_groups) {
        const uint row_u16 = p.N >> 2;
        const device ushort* q16_base = reinterpret_cast<const device ushort*>(q);
        const device ushort* q16_0 = q16_base + ulong(row0) * ulong(row_u16);
        const device ushort* q16_1 = q16_base + ulong(r1)   * ulong(row_u16);
        const device ushort* q16_2 = q16_base + ulong(r2)   * ulong(row_u16);
        const device ushort* q16_3 = q16_base + ulong(r3)   * ulong(row_u16);
        const device uint2*  x2    = reinterpret_cast<const device uint2*>(x);
        for (uint g = g_rem_start; g < n_groups; ++g) {
            const uint idx = g * 32u + lane;
            const float4 xf = q46_bf4_to_f4(x2[idx]);
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), q46_sdot_q4_u16(__builtin_nontemporal_load(q16_0 + idx), xf, 0.0f), acc0);
            acc1 = metal::fma(float(__builtin_nontemporal_load(s1 + g)), q46_sdot_q4_u16(__builtin_nontemporal_load(q16_1 + idx), xf, 0.0f), acc1);
            acc2 = metal::fma(float(__builtin_nontemporal_load(s2 + g)), q46_sdot_q4_u16(__builtin_nontemporal_load(q16_2 + idx), xf, 0.0f), acc2);
            acc3 = metal::fma(float(__builtin_nontemporal_load(s3 + g)), q46_sdot_q4_u16(__builtin_nontemporal_load(q16_3 + idx), xf, 0.0f), acc3);
        }
    }

    acc0 = metal::simd_sum(acc0);
    acc1 = metal::simd_sum(acc1);
    acc2 = metal::simd_sum(acc2);
    acc3 = metal::simd_sum(acc3);
    if (lane == 0u) {
        y[row0] = bfloat(acc0);
        if (row0 + 1u < p.M) y[row0 + 1u] = bfloat(acc1);
        if (row0 + 2u < p.M) y[row0 + 2u] = bfloat(acc2);
        if (row0 + 3u < p.M) y[row0 + 3u] = bfloat(acc3);
    }
}

// Grid: threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (128, 1, 1)
kernel void q6_gemv_t1_nt(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  ql [[buffer(1)]],
    const device uchar*  qh [[buffer(2)]],
    const device half*   s  [[buffer(3)]],
    device bfloat*       y  [[buffer(4)]],
    constant Q46GemvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row0 = (tg_id * 4u + sg) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint n_chunks512 = p.N >> 9;
    const uint row_u16 = p.N >> 4;
    const uint grp_in_iter = lane >> 3;

    const device uint2* ql2_0 = reinterpret_cast<const device uint2*>(ql) + ulong(row0) * ulong(row_u16);
    const device uint2* ql2_1 = ql2_0 + ulong(row_u16);
    const device uint*  qh1_0 = reinterpret_cast<const device uint*>(qh)  + ulong(row0) * ulong(row_u16);
    const device uint*  qh1_1 = qh1_0 + ulong(row_u16);
    const device half*  s0    = s + ulong(row0) * ulong(n_groups);
    const device half*  s1    = s0 + ulong(n_groups);
    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (has_r1) {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l0 = __builtin_nontemporal_load(ql2_0 + idx);
            const uint2 l1 = __builtin_nontemporal_load(ql2_1 + idx);
            const uint  h0 = __builtin_nontemporal_load(qh1_0 + idx);
            const uint  h1 = __builtin_nontemporal_load(qh1_1 + idx);
            float d0 = 0.0f, d1 = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                const float4 xa = q46_bf4_to_f4(xv.xy);
                const float4 xb4 = q46_bf4_to_f4(xv.zw);
                d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, xa, xb4, d0);
                d1 = q46_dot_q6_u32_swar_f32(l1.x, h1 & 0xFFFFu, xa, xb4, d1);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                const float4 xa = q46_bf4_to_f4(xv.xy);
                const float4 xb4 = q46_bf4_to_f4(xv.zw);
                d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, xa, xb4, d0);
                d1 = q46_dot_q6_u32_swar_f32(l1.y, h1 >> 16, xa, xb4, d1);
            }
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), d0, acc0);
            acc1 = metal::fma(float(__builtin_nontemporal_load(s1 + g)), d1, acc1);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint idx = ch * 32u + lane;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l0 = __builtin_nontemporal_load(ql2_0 + idx);
            const uint  h0 = __builtin_nontemporal_load(qh1_0 + idx);
            float d0 = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d0);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d0);
            }
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), d0, acc0);
        }
    }

    const uint g_rem_start = n_chunks512 * 4u;
    if (g_rem_start < n_groups) {
        const uint row_q4 = p.N >> 2;
        const device ushort* ql16_0 = reinterpret_cast<const device ushort*>(ql) + ulong(row0) * ulong(row_q4);
        const device ushort* ql16_1 = ql16_0 + ulong(row_q4);
        const device uchar*  qh8_0  = qh + ulong(row0) * ulong(row_q4);
        const device uchar*  qh8_1  = qh8_0 + ulong(row_q4);
        const device uint2*  x2     = reinterpret_cast<const device uint2*>(x);
        for (uint g = g_rem_start; g < n_groups; ++g) {
            const uint idx = g * 32u + lane;
            const float4 xf = q46_bf4_to_f4(x2[idx]);
            acc0 = metal::fma(
                float(__builtin_nontemporal_load(s0 + g)),
                q46_sdot_q6_u16_u8(__builtin_nontemporal_load(ql16_0 + idx), __builtin_nontemporal_load(qh8_0 + idx), xf, 0.0f),
                acc0);
            if (has_r1) {
                acc1 = metal::fma(
                    float(__builtin_nontemporal_load(s1 + g)),
                    q46_sdot_q6_u16_u8(__builtin_nontemporal_load(ql16_1 + idx), __builtin_nontemporal_load(qh8_1 + idx), xf, 0.0f),
                    acc1);
            }
        }
    }

    acc0 = metal::simd_sum(acc0);
    if (has_r1) {
        acc1 = metal::simd_sum(acc1);
    }
    if (lane == 0u) {
        y[row0] = bfloat(acc0);
        if (has_r1) {
            y[row0 + 1u] = bfloat(acc1);
        }
    }
}

// Grid: threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (64, 1, 1)
kernel void q6_gemv_t1_shortk_nt(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  ql [[buffer(1)]],
    const device uchar*  qh [[buffer(2)]],
    const device half*   s  [[buffer(3)]],
    device bfloat*       y  [[buffer(4)]],
    constant Q46GemvParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint half_id = lane >> 4;
    const uint hl      = lane & 15u;
    const uint row0 = ((tg_id * 2u + sg) * 2u + half_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint n_chunks256 = p.N >> 8;
    const uint row_u16 = p.N >> 4;
    const uint grp_in_iter = hl >> 3;

    const device uint2* ql2_0 = reinterpret_cast<const device uint2*>(ql) + ulong(row0) * ulong(row_u16);
    const device uint2* ql2_1 = ql2_0 + ulong(row_u16);
    const device uint*  qh1_0 = reinterpret_cast<const device uint*>(qh)  + ulong(row0) * ulong(row_u16);
    const device uint*  qh1_1 = qh1_0 + ulong(row_u16);
    const device half*  s0    = s + ulong(row0) * ulong(n_groups);
    const device half*  s1    = s0 + ulong(n_groups);
    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (has_r1) {
        for (uint ch = 0u; ch < n_chunks256; ++ch) {
            const uint g = ch * 2u + grp_in_iter;
            const uint idx = ch * 16u + hl;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l0 = __builtin_nontemporal_load(ql2_0 + idx);
            const uint2 l1 = __builtin_nontemporal_load(ql2_1 + idx);
            const uint  h0 = __builtin_nontemporal_load(qh1_0 + idx);
            const uint  h1 = __builtin_nontemporal_load(qh1_1 + idx);
            float d0 = 0.0f, d1 = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                const float4 xa = q46_bf4_to_f4(xv.xy);
                const float4 xb4 = q46_bf4_to_f4(xv.zw);
                d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, xa, xb4, d0);
                d1 = q46_dot_q6_u32_swar_f32(l1.x, h1 & 0xFFFFu, xa, xb4, d1);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                const float4 xa = q46_bf4_to_f4(xv.xy);
                const float4 xb4 = q46_bf4_to_f4(xv.zw);
                d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, xa, xb4, d0);
                d1 = q46_dot_q6_u32_swar_f32(l1.y, h1 >> 16, xa, xb4, d1);
            }
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), d0, acc0);
            acc1 = metal::fma(float(__builtin_nontemporal_load(s1 + g)), d1, acc1);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks256; ++ch) {
            const uint g = ch * 2u + grp_in_iter;
            const uint idx = ch * 16u + hl;
            const ulong xb = ulong(idx) * 2ul;
            const uint2 l0 = __builtin_nontemporal_load(ql2_0 + idx);
            const uint  h0 = __builtin_nontemporal_load(qh1_0 + idx);
            float d0 = 0.0f;
            {
                const uint4 xv = x4[xb + 0ul];
                d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d0);
            }
            {
                const uint4 xv = x4[xb + 1ul];
                d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, q46_bf4_to_f4(xv.xy), q46_bf4_to_f4(xv.zw), d0);
            }
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), d0, acc0);
        }
    }

    const uint g_rem = n_chunks256 * 2u;
    if (g_rem < n_groups && hl < 8u) {
        const uint idx = g_rem * 8u + hl;
        const ulong xb = ulong(idx) * 2ul;
        const uint4 xv0 = x4[xb + 0ul];
        const uint4 xv1 = x4[xb + 1ul];
        const float4 xa0 = q46_bf4_to_f4(xv0.xy), xb0 = q46_bf4_to_f4(xv0.zw);
        const float4 xa1 = q46_bf4_to_f4(xv1.xy), xb1 = q46_bf4_to_f4(xv1.zw);
        const uint2 l0 = __builtin_nontemporal_load(ql2_0 + idx);
        const uint  h0 = __builtin_nontemporal_load(qh1_0 + idx);
        float d0 = q46_dot_q6_u32_swar_f32(l0.x, h0 & 0xFFFFu, xa0, xb0, 0.0f);
        d0 = q46_dot_q6_u32_swar_f32(l0.y, h0 >> 16, xa1, xb1, d0);
        acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g_rem)), d0, acc0);
        if (has_r1) {
            const uint2 l1 = __builtin_nontemporal_load(ql2_1 + idx);
            const uint  h1 = __builtin_nontemporal_load(qh1_1 + idx);
            float d1 = q46_dot_q6_u32_swar_f32(l1.x, h1 & 0xFFFFu, xa0, xb0, 0.0f);
            d1 = q46_dot_q6_u32_swar_f32(l1.y, h1 >> 16, xa1, xb1, d1);
            acc1 = metal::fma(float(__builtin_nontemporal_load(s1 + g_rem)), d1, acc1);
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(8));
    if (has_r1) {
        acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(8));
    }
    if (hl == 0u) {
        y[row0] = bfloat(acc0);
        if (has_r1) {
            y[row0 + 1u] = bfloat(acc1);
        }
    }
}
