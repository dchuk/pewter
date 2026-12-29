// =============================================================================
// s3_gemv.metal — Coalesced Split-Plane SoA S3_G128 (3.25 bpw, FWHT-128 +
// 3-Step OLS L2-Optimal 3-bit) & 1-Bit hi_plane Moving-Markov Cascade Kernels
//
// Format S3_G128 (G = 128 weights, 52 bytes/group = 3.25 bpw):
//   - lo_plane [M, (K/128) * 8] of uint  (32 B/group: 16 x 2-bit lo codes/u32, LSB-first)
//   - hi_plane [M, (K/128) * 4] of uint  (16 B/group: 32 x 1-bit MSB codes/u32, LSB-first)
//   - sz_plane [M,  K/128     ] of uint  ( 4 B/group: half2(scale, zero))
//   - w_rot[j] = scale * float(lo[j] | (hi[j] << 2)) + zero
//   - w        = H_128 * w_rot   (normalized 128-point Walsh-Hadamard transform)
//
// Target: Apple Silicon Metal 4.0 & Metal 3.1 (0 warnings under -Wall -Werror)
// Self-contained: all helpers prefixed s3_ for zero symbol collisions.
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Parameter Structs (16-byte aligned, verbatim match to src/s3_pack.rs)
// =============================================================================

struct S3FwhtParams {
    uint B;      // batch / token rows
    uint K;      // columns (must be a multiple of 128)
    uint pad0;
    uint pad1;
};

struct S3GemvParams {
    uint M;        // output rows
    uint K;        // input cols (must be a multiple of 128)
    uint B;        // batch / tokens
    uint add_mode; // 0 = overwrite y, 1 = y += out
};

struct S3QuantX1BitParams {
    uint K;        // input cols (must be a multiple of 128)
    uint pad0;
    uint pad1;
    uint pad2;
};

struct S3Hi1ScreenParams {
    uint  M;          // intermediate MLP neurons I (e.g. 19968)
    uint  K;          // input cols H (multiple of 128, e.g. 6656)
    uint  k1;         // top-K1 candidates (informational)
    uint  reset_ema;  // 1 = initialize EMA from instantaneous score, 0 = blend
    float ema_decay;  // Moving Markov EMA decay weight on previous state
    float ema_blend;  // Blend weight on EMA vs instantaneous score in ranking
    uint  has_up;     // 1 = score |SiLU(g)*u|, 0 = score |SiLU(g)|
    uint  has_dnorm;  // 1 = weight score by down_col_norm[row], 0 = unweighted
};

struct S3TopKParams {
    uint total_n;     // total candidate count (I for Stage-1, K1 for Stage-2b)
    uint k_out;       // exact number of top elements to emit
    uint mode;        // 0 = Stage-1 dense scores -> cand_ids; 1 = Stage-2b indirect h_cand -> act_ids + act_vals
    uint has_dnorm;   // for mode==1: 1 = rank by |h_cand[i]| * down_col_norm[cand_ids[i]]
};

struct S3SparseGuParams {
    uint M;           // total intermediate neurons I (bounds check)
    uint K;           // input cols H (multiple of 128)
    uint k1;          // number of active Stage-1 candidates
    uint pad0;
};

struct S3SparseDownParams {
    uint H;           // output hidden dim H (multiple of 128)
    uint I;           // total intermediate neurons I (bounds check)
    uint k2;          // number of active Stage-2b pruned neurons
    uint add_mode;    // 0 = overwrite y, 1 = y += out
};

// =============================================================================
// Self-Contained s3_ Helpers
// =============================================================================

static inline float s3_silu_f32(float x) {
    const float s = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return x * ((x < 0.0f) ? s : (1.0f - s));
}

static inline float4 s3_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

static inline half4 s3_bf4_u2_to_half4_fast(uint2 u2) {
    return half4(
        half(as_type<float>(u2.x << 16)),
        half(as_type<float>(u2.x & 0xFFFF0000u)),
        half(as_type<float>(u2.y << 16)),
        half(as_type<float>(u2.y & 0xFFFF0000u))
    );
}

// Pack 4 floats to 4 bfloats inside uint2 (RNE via bfloat cast).
static inline uint2 s3_f4_to_bf4(float4 v) {
    const bfloat b0 = bfloat(v.x);
    const bfloat b1 = bfloat(v.y);
    const bfloat b2 = bfloat(v.z);
    const bfloat b3 = bfloat(v.w);
    const uint u0 = uint(as_type<ushort>(b0)) | (uint(as_type<ushort>(b1)) << 16);
    const uint u1 = uint(as_type<ushort>(b2)) | (uint(as_type<ushort>(b3)) << 16);
    return uint2(u0, u1);
}

// Zero-TG-memory normalized FWHT-128 across 32 simdgroup lanes (4 contiguous elements/lane).
// Lane l holds elements [4*l + 0, 4*l + 1, 4*l + 2, 4*l + 3].
static inline float4 s3_fwht128_simd(float4 v, uint lane) {
    // Stage 0 (stride 1): pairs (0,1) and (2,3)
    const float a0 = v.x + v.y;
    const float a1 = v.x - v.y;
    const float a2 = v.z + v.w;
    const float a3 = v.z - v.w;
    // Stage 1 (stride 2): pairs (0,2) and (1,3)
    float4 r = float4(a0 + a2, a1 + a3, a0 - a2, a1 - a3);

    // Stages 2..6 (strides 4, 8, 16, 32, 64 -> lane xor masks 1, 2, 4, 8, 16)
    #pragma unroll
    for (ushort m = 1u; m <= 16u; m <<= 1) {
        const float4 p = float4(
            metal::simd_shuffle_xor(r.x, m),
            metal::simd_shuffle_xor(r.y, m),
            metal::simd_shuffle_xor(r.z, m),
            metal::simd_shuffle_xor(r.w, m)
        );
        r = ((lane & uint(m)) != 0u) ? (p - r) : (r + p);
    }

    // 1.0 / sqrt(128.0) = 0.08838834764831844
    return r * 0.0883883476f;
}

// Pre-scale factor vector for bit-exact subnormal FP16 3-bit unpack:
//   pos 0 (bits  2:0): q * 2^-24  * 2^24 = q
//   pos 1 (bits  4:2): q * 2^-22  * 2^22 = q
//   pos 2 (bits  6:4): q * 2^-20  * 2^20 = q
//   pos 3 (bits  8:6): q * 2^-18  * 2^18 = q
constant float4 S3_SUBNORM_SCALE = float4(16777216.0f, 4194304.0f, 1048576.0f, 262144.0f);

// Zero-LUT, zero int->float dot of 16 S3_G128 weights against pre-scaled xl0..xl3.
// `lv`  : 16 x 2-bit lo codes (0..7 in lo16, 8..15 in hi16)
// `h16` : 16 x 1-bit hi codes aligned as bits 0..7 -> lo16[7:0], bits 8..15 -> hi16[23:16]
static inline float s3_dot16_subnorm_f32(
    uint lv, uint h16,
    float4 xl0, float4 xl1, float4 xl2, float4 xl3,
    float acc)
{
    const half2 q0 = as_type<half2>((lv  & 0x00030003u) | ((h16 << 2) & 0x00040004u));
    const half2 q1 = as_type<half2>((lv  & 0x000C000Cu) | ((h16 << 3) & 0x00100010u));
    const half2 q2 = as_type<half2>((lv  & 0x00300030u) | ((h16 << 4) & 0x00400040u));
    const half2 q3 = as_type<half2>((lv  & 0x00C000C0u) | ((h16 << 5) & 0x01000100u));
    acc = metal::fma(float(q0.x), xl0.x, acc);
    acc = metal::fma(float(q1.x), xl0.y, acc);
    acc = metal::fma(float(q2.x), xl0.z, acc);
    acc = metal::fma(float(q3.x), xl0.w, acc);
    acc = metal::fma(float(q0.y), xl2.x, acc);
    acc = metal::fma(float(q1.y), xl2.y, acc);
    acc = metal::fma(float(q2.y), xl2.z, acc);
    acc = metal::fma(float(q3.y), xl2.w, acc);

    const uint lv8 = lv  >> 8;
    const uint h4  = h16 >> 4;
    const half2 q4 = as_type<half2>((lv8 & 0x00030003u) | ((h4 << 2) & 0x00040004u));
    const half2 q5 = as_type<half2>((lv8 & 0x000C000Cu) | ((h4 << 3) & 0x00100010u));
    const half2 q6 = as_type<half2>((lv8 & 0x00300030u) | ((h4 << 4) & 0x00400040u));
    const half2 q7 = as_type<half2>((lv8 & 0x00C000C0u) | ((h4 << 5) & 0x01000100u));
    acc = metal::fma(float(q4.x), xl1.x, acc);
    acc = metal::fma(float(q5.x), xl1.y, acc);
    acc = metal::fma(float(q6.x), xl1.z, acc);
    acc = metal::fma(float(q7.x), xl1.w, acc);
    acc = metal::fma(float(q4.y), xl3.x, acc);
    acc = metal::fma(float(q5.y), xl3.y, acc);
    acc = metal::fma(float(q6.y), xl3.z, acc);
    acc = metal::fma(float(q7.y), xl3.w, acc);
    return acc;
}

// Unpack 16 S3_G128 weights into 8 subnormal half2 registers for multi-token reuse.
static inline void s3_unpack16_subnorm_h2(
    uint lv, uint h16,
    thread half2& q0, thread half2& q1, thread half2& q2, thread half2& q3,
    thread half2& q4, thread half2& q5, thread half2& q6, thread half2& q7)
{
    q0 = as_type<half2>((lv  & 0x00030003u) | ((h16 << 2) & 0x00040004u));
    q1 = as_type<half2>((lv  & 0x000C000Cu) | ((h16 << 3) & 0x00100010u));
    q2 = as_type<half2>((lv  & 0x00300030u) | ((h16 << 4) & 0x00400040u));
    q3 = as_type<half2>((lv  & 0x00C000C0u) | ((h16 << 5) & 0x01000100u));
    const uint lv8 = lv  >> 8;
    const uint h4  = h16 >> 4;
    q4 = as_type<half2>((lv8 & 0x00030003u) | ((h4 << 2) & 0x00040004u));
    q5 = as_type<half2>((lv8 & 0x000C000Cu) | ((h4 << 3) & 0x00100010u));
    q6 = as_type<half2>((lv8 & 0x00300030u) | ((h4 << 4) & 0x00400040u));
    q7 = as_type<half2>((lv8 & 0x00C000C0u) | ((h4 << 5) & 0x01000100u));
}

static inline float s3_dot16_preunpacked_f32(
    half2 q0, half2 q1, half2 q2, half2 q3,
    half2 q4, half2 q5, half2 q6, half2 q7,
    float4 xl0, float4 xl1, float4 xl2, float4 xl3,
    float acc)
{
    acc = metal::fma(float(q0.x), xl0.x, acc);
    acc = metal::fma(float(q1.x), xl0.y, acc);
    acc = metal::fma(float(q2.x), xl0.z, acc);
    acc = metal::fma(float(q3.x), xl0.w, acc);
    acc = metal::fma(float(q0.y), xl2.x, acc);
    acc = metal::fma(float(q1.y), xl2.y, acc);
    acc = metal::fma(float(q2.y), xl2.z, acc);
    acc = metal::fma(float(q3.y), xl2.w, acc);
    acc = metal::fma(float(q4.x), xl1.x, acc);
    acc = metal::fma(float(q5.x), xl1.y, acc);
    acc = metal::fma(float(q6.x), xl1.z, acc);
    acc = metal::fma(float(q7.x), xl1.w, acc);
    acc = metal::fma(float(q4.y), xl3.x, acc);
    acc = metal::fma(float(q5.y), xl3.y, acc);
    acc = metal::fma(float(q6.y), xl3.z, acc);
    acc = metal::fma(float(q7.y), xl3.w, acc);
    return acc;
}

// Dequantize 16 S3_G128 weights into strided transposed TG column dst[0..15 * stride].
static inline void s3_dequant16_col(
    uint lv, uint h16_raw, float sc, float zp,
    threadgroup half* dst, uint stride)
{
    const uint h16 = (h16_raw & 0x00FFu) | ((h16_raw & 0xFF00u) << 8);
    half2 q0, q1, q2, q3, q4, q5, q6, q7;
    s3_unpack16_subnorm_h2(lv, h16, q0, q1, q2, q3, q4, q5, q6, q7);
    const float sc24 = sc * 16777216.0f;
    const float sc22 = sc *  4194304.0f;
    const float sc20 = sc *  1048576.0f;
    const float sc18 = sc *   262144.0f;
    dst[ 0u * stride] = half(metal::fma(float(q0.x), sc24, zp));
    dst[ 1u * stride] = half(metal::fma(float(q1.x), sc22, zp));
    dst[ 2u * stride] = half(metal::fma(float(q2.x), sc20, zp));
    dst[ 3u * stride] = half(metal::fma(float(q3.x), sc18, zp));
    dst[ 4u * stride] = half(metal::fma(float(q4.x), sc24, zp));
    dst[ 5u * stride] = half(metal::fma(float(q5.x), sc22, zp));
    dst[ 6u * stride] = half(metal::fma(float(q6.x), sc20, zp));
    dst[ 7u * stride] = half(metal::fma(float(q7.x), sc18, zp));
    dst[ 8u * stride] = half(metal::fma(float(q0.y), sc24, zp));
    dst[ 9u * stride] = half(metal::fma(float(q1.y), sc22, zp));
    dst[10u * stride] = half(metal::fma(float(q2.y), sc20, zp));
    dst[11u * stride] = half(metal::fma(float(q3.y), sc18, zp));
    dst[12u * stride] = half(metal::fma(float(q4.y), sc24, zp));
    dst[13u * stride] = half(metal::fma(float(q5.y), sc22, zp));
    dst[14u * stride] = half(metal::fma(float(q6.y), sc20, zp));
    dst[15u * stride] = half(metal::fma(float(q7.y), sc18, zp));
}

// Monotonic 8-bit log-magnitude bin mapping for non-negative FP32 scores (8 sub-bins/octave
// across 32 octaves [3.05e-5 .. 131072.0]). NaN/<=0 -> 0, >=131072 -> 255.
static inline uint s3_score_to_bin(float score) {
    if (!(score > 0.0f)) {
        return 0u;
    }
    const uint bits = as_type<uint>(score);
    if (bits <= 0x38000000u) {
        return 0u;
    }
    const uint idx = (bits - 0x38000000u) >> 20;
    return metal::min(idx, 255u);
}

// =============================================================================
// 1. s3_fwht128_vec — Zero-TG-Memory SIMD Butterfly Normalized FWHT-128
//    Safe for both in-place (x_in == x_out) and out-of-place transforms.
//    Grid: (ceil((K / 128) / 4), B, 1), TG: (128, 1, 1) (4 blocks of 128 per TG)
// =============================================================================

kernel void s3_fwht128_vec(
    const device bfloat*   x_in  [[buffer(0)]],
    device bfloat*         x_out [[buffer(1)]],
    constant S3FwhtParams& p     [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint n_blocks = p.K >> 7;
    const uint blk      = tgid.x * 4u + sg;
    const uint tok      = tgid.y;
    if (blk >= n_blocks || tok >= p.B) {
        return;
    }

    const ulong base_u2 = (ulong(tok) * ulong(p.K) + ulong(blk) * 128ul) >> 2;
    const device uint2* in2 = reinterpret_cast<const device uint2*>(x_in);
    device uint2*      out2 = reinterpret_cast<device uint2*>(x_out);

    const float4 v = s3_bf4_to_f4(in2[base_u2 + ulong(lane)]);
    const float4 y = s3_fwht128_simd(v, lane);
    out2[base_u2 + ulong(lane)] = s3_f4_to_bf4(y);
}

// =============================================================================
// 2. s3_g128_gemv_t1 — Roofline-Tuned T=1 S3_G128 GEMV -> BF16
//    Zero-barrier, 0 TG SRAM, 16 lanes / 256-weight double-group (64B coalesced lo
//    + 32B coalesced hi bursts), 2 sub-warps/SG x NR0=4 rows = 8 rows/SG,
//    NSG=2 (TG=64, 16 rows/TG). Only 4 x float4 X registers -> zero register spill!
//    Grid: (ceil(M / 16), 1, 1), TG: (64, 1, 1)
// =============================================================================

kernel void s3_g128_gemv_t1(
    const device bfloat*   x    [[buffer(0)]],
    const device uint*     w_lo [[buffer(1)]],
    const device uint*     w_hi [[buffer(2)]],
    const device uint*     w_sz [[buffer(3)]],
    device bfloat*         y    [[buffer(4)]],
    constant S3GemvParams& p    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 4;  // 0..1
    const uint sub_l  = lane & 15u; // 0..15 (16 lanes x 16 weights = 256 weights = 2 groups!)
    const uint row0   = ((tg_id * 2u + sg) * 2u + sub_id) * 4u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);
    const uint r2 = metal::min(row0 + 2u, p.M - 1u);
    const uint r3 = metal::min(row0 + 3u, p.M - 1u);

    const uint  n_groups   = p.K >> 7;
    const uint  n_even_g   = n_groups & ~1u;
    const ulong lo_row     = ulong(n_groups) * 8ul;
    const ulong sz_row     = ulong(n_groups);
    const uint  g_sub      = sub_l >> 3;

    const device ushort* hi_all = reinterpret_cast<const device ushort*>(w_hi);
    const ulong r0_lo = ulong(row0) * lo_row + ulong(sub_l);
    const ulong r1_lo = ulong(r1)   * lo_row + ulong(sub_l);
    const ulong r2_lo = ulong(r2)   * lo_row + ulong(sub_l);
    const ulong r3_lo = ulong(r3)   * lo_row + ulong(sub_l);
    const ulong r0_sz = ulong(row0) * sz_row + ulong(g_sub);
    const ulong r1_sz = ulong(r1)   * sz_row + ulong(g_sub);
    const ulong r2_sz = ulong(r2)   * sz_row + ulong(g_sub);
    const ulong r3_sz = ulong(r3)   * sz_row + ulong(g_sub);

    const device uint4*  x4 = reinterpret_cast<const device uint4*>(x) + ulong(sub_l) * 2ul;

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint g = 0u; g < n_even_g; g += 2u) {
        const ulong xg = ulong(g) * 16ul;
        const uint4 xa = x4[xg + 0ul];
        const uint4 xb = x4[xg + 1ul];

        const float4 f0 = s3_bf4_to_f4(xa.xy), f1 = s3_bf4_to_f4(xa.zw);
        const float4 f2 = s3_bf4_to_f4(xb.xy), f3 = s3_bf4_to_f4(xb.zw);
        const float4 sx = (f0 + f1) + (f2 + f3);
        const float  sum_x = (sx.x + sx.y) + (sx.z + sx.w);

        const float4 xl0 = f0 * S3_SUBNORM_SCALE, xl1 = f1 * S3_SUBNORM_SCALE;
        const float4 xl2 = f2 * S3_SUBNORM_SCALE, xl3 = f3 * S3_SUBNORM_SCALE;

        const ulong woff = ulong(g) * 8ul;
        {
            const uint  hr  = uint(hi_all[r0_lo + woff]);
            const half2 sz  = as_type<half2>(w_sz[r0_sz + ulong(g)]);
            const float d   = s3_dot16_subnorm_f32(w_lo[r0_lo + woff], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f);
            acc0 = metal::fma(float(sz.x), d, metal::fma(float(sz.y), sum_x, acc0));
        }
        {
            const uint  hr  = uint(hi_all[r1_lo + woff]);
            const half2 sz  = as_type<half2>(w_sz[r1_sz + ulong(g)]);
            const float d   = s3_dot16_subnorm_f32(w_lo[r1_lo + woff], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f);
            acc1 = metal::fma(float(sz.x), d, metal::fma(float(sz.y), sum_x, acc1));
        }
        {
            const uint  hr  = uint(hi_all[r2_lo + woff]);
            const half2 sz  = as_type<half2>(w_sz[r2_sz + ulong(g)]);
            const float d   = s3_dot16_subnorm_f32(w_lo[r2_lo + woff], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f);
            acc2 = metal::fma(float(sz.x), d, metal::fma(float(sz.y), sum_x, acc2));
        }
        {
            const uint  hr  = uint(hi_all[r3_lo + woff]);
            const half2 sz  = as_type<half2>(w_sz[r3_sz + ulong(g)]);
            const float d   = s3_dot16_subnorm_f32(w_lo[r3_lo + woff], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f);
            acc3 = metal::fma(float(sz.x), d, metal::fma(float(sz.y), sum_x, acc3));
        }
    }

    if ((n_groups & 1u) != 0u && sub_l < 8u) {
        const uint  g    = n_even_g;
        const ulong xg   = ulong(g) * 16ul;
        const uint4 xa   = x4[xg + 0ul];
        const uint4 xb   = x4[xg + 1ul];
        const float4 f0  = s3_bf4_to_f4(xa.xy), f1 = s3_bf4_to_f4(xa.zw);
        const float4 f2  = s3_bf4_to_f4(xb.xy), f3 = s3_bf4_to_f4(xb.zw);
        const float4 sx  = (f0 + f1) + (f2 + f3);
        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        const float4 xl0 = f0 * S3_SUBNORM_SCALE, xl1 = f1 * S3_SUBNORM_SCALE;
        const float4 xl2 = f2 * S3_SUBNORM_SCALE, xl3 = f3 * S3_SUBNORM_SCALE;
        const ulong woff = ulong(g) * 8ul;
        {
            const uint hr = uint(hi_all[r0_lo + woff]);
            const half2 sz = as_type<half2>(w_sz[r0_sz + ulong(g)]);
            acc0 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(w_lo[r0_lo + woff], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, acc0));
        }
        {
            const uint hr = uint(hi_all[r1_lo + woff]);
            const half2 sz = as_type<half2>(w_sz[r1_sz + ulong(g)]);
            acc1 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(w_lo[r1_lo + woff], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, acc1));
        }
        {
            const uint hr = uint(hi_all[r2_lo + woff]);
            const half2 sz = as_type<half2>(w_sz[r2_sz + ulong(g)]);
            acc2 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(w_lo[r2_lo + woff], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, acc2));
        }
        {
            const uint hr = uint(hi_all[r3_lo + woff]);
            const half2 sz = as_type<half2>(w_sz[r3_sz + ulong(g)]);
            acc3 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(w_lo[r3_lo + woff], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, acc3));
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(8));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(8));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(1));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(2));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(4));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(8));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(1));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(2));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(4));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(8));

    if (sub_l == 0u) {
        if (p.add_mode != 0u) {
            y[row0] = bfloat(float(y[row0]) + acc0);
            if (row0 + 1u < p.M) y[row0 + 1u] = bfloat(float(y[row0 + 1u]) + acc1);
            if (row0 + 2u < p.M) y[row0 + 2u] = bfloat(float(y[row0 + 2u]) + acc2);
            if (row0 + 3u < p.M) y[row0 + 3u] = bfloat(float(y[row0 + 3u]) + acc3);
        } else {
            y[row0] = bfloat(acc0);
            if (row0 + 1u < p.M) y[row0 + 1u] = bfloat(acc1);
            if (row0 + 2u < p.M) y[row0 + 2u] = bfloat(acc2);
            if (row0 + 3u < p.M) y[row0 + 3u] = bfloat(acc3);
        }
    }
}

// =============================================================================
// 3. s3_g128_gemv_t24 — Zero-Barrier Multi-Token S3_G128 GEMV (2 <= B <= 8)
//    Reads AND unpacks each S3_G128 weight group ONCE across all B tokens.
//    4 lanes/128-group, 8 rows/SG, NSG=2 -> 16 rows/TG.
//    Grid: (ceil(M / 16), 1, 1), TG: (64, 1, 1)
// =============================================================================

kernel void s3_g128_gemv_t24(
    const device bfloat*   x    [[buffer(0)]],
    const device uint*     w_lo [[buffer(1)]],
    const device uint*     w_hi [[buffer(2)]],
    const device uint*     w_sz [[buffer(3)]],
    device bfloat*         y    [[buffer(4)]],
    constant S3GemvParams& p    [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B      = p.B;
    const uint sub_id = lane >> 2;
    const uint sub_l  = lane & 3u;
    const uint row    = (tg_id * 2u + sg) * 8u + sub_id;
    if (B == 0u || row >= p.M) {
        return;
    }

    const uint  n_groups = p.K >> 7;
    const ulong x_stride = ulong(p.K >> 3); // uint4s per token row
    const device uint2* lo_r = reinterpret_cast<const device uint2*>(w_lo)
        + ulong(row) * ulong(n_groups) * 4ul + ulong(sub_l);
    const device uint*  hi_r = w_hi + ulong(row) * ulong(n_groups) * 4ul + ulong(sub_l);
    const device uint*  sz_r = w_sz + ulong(row) * ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x) + ulong(sub_l) * 4ul;

    if (B <= 4u) {
        float acc[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint g = 0u; g < n_groups; ++g) {
            const ulong goff = ulong(g) * 4ul;
            const uint2 lo2  = lo_r[goff];
            const uint  hv   = hi_r[goff];
            const half2 sz   = as_type<half2>(sz_r[g]);
            const float sc   = float(sz.x);
            const float zp   = float(sz.y);

            const uint h0_16 = (hv & 0x000000FFu) | ((hv & 0x0000FF00u) << 8);
            const uint h1_16 = ((hv >> 16) & 0x000000FFu) | ((hv & 0xFF000000u) >> 8);
            half2 a0, a1, a2, a3, a4, a5, a6, a7;
            half2 b0, b1, b2, b3, b4, b5, b6, b7;
            s3_unpack16_subnorm_h2(lo2.x, h0_16, a0, a1, a2, a3, a4, a5, a6, a7);
            s3_unpack16_subnorm_h2(lo2.y, h1_16, b0, b1, b2, b3, b4, b5, b6, b7);

            const ulong xg = ulong(g) * 16ul;
            for (uint t = 0u; t < B; ++t) {
                const device uint4* xt = x4 + ulong(t) * x_stride + xg;
                const uint4 xa = xt[0], xb = xt[1], xc = xt[2], xd = xt[3];
                const float4 f0 = s3_bf4_to_f4(xa.xy), f1 = s3_bf4_to_f4(xa.zw);
                const float4 f2 = s3_bf4_to_f4(xb.xy), f3 = s3_bf4_to_f4(xb.zw);
                const float4 f4 = s3_bf4_to_f4(xc.xy), f5 = s3_bf4_to_f4(xc.zw);
                const float4 f6 = s3_bf4_to_f4(xd.xy), f7 = s3_bf4_to_f4(xd.zw);
                const float4 sx = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
                const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

                float dt = s3_dot16_preunpacked_f32(
                    a0, a1, a2, a3, a4, a5, a6, a7,
                    f0 * S3_SUBNORM_SCALE, f1 * S3_SUBNORM_SCALE,
                    f2 * S3_SUBNORM_SCALE, f3 * S3_SUBNORM_SCALE, 0.0f);
                dt = s3_dot16_preunpacked_f32(
                    b0, b1, b2, b3, b4, b5, b6, b7,
                    f4 * S3_SUBNORM_SCALE, f5 * S3_SUBNORM_SCALE,
                    f6 * S3_SUBNORM_SCALE, f7 * S3_SUBNORM_SCALE, dt);
                acc[t] = metal::fma(sc, dt, metal::fma(zp, sum_x, acc[t]));
            }
        }
        for (uint t = 0u; t < B; ++t) {
            acc[t] += metal::simd_shuffle_xor(acc[t], ushort(1));
            acc[t] += metal::simd_shuffle_xor(acc[t], ushort(2));
            if (sub_l == 0u) {
                const ulong idx = ulong(t) * ulong(p.M) + ulong(row);
                y[idx] = (p.add_mode != 0u) ? bfloat(float(y[idx]) + acc[t]) : bfloat(acc[t]);
            }
        }
        return;
    }

    // 5 <= B <= 8 (or chunked in strips of 8 if B > 8)
    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        float acc[8] = { 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        for (uint g = 0u; g < n_groups; ++g) {
            const ulong goff = ulong(g) * 4ul;
            const uint2 lo2  = lo_r[goff];
            const uint  hv   = hi_r[goff];
            const half2 sz   = as_type<half2>(sz_r[g]);
            const float sc   = float(sz.x);
            const float zp   = float(sz.y);

            const uint h0_16 = (hv & 0x000000FFu) | ((hv & 0x0000FF00u) << 8);
            const uint h1_16 = ((hv >> 16) & 0x000000FFu) | ((hv & 0xFF000000u) >> 8);
            half2 a0, a1, a2, a3, a4, a5, a6, a7;
            half2 b0h, b1h, b2h, b3h, b4h, b5h, b6h, b7h;
            s3_unpack16_subnorm_h2(lo2.x, h0_16, a0, a1, a2, a3, a4, a5, a6, a7);
            s3_unpack16_subnorm_h2(lo2.y, h1_16, b0h, b1h, b2h, b3h, b4h, b5h, b6h, b7h);

            const ulong xg = ulong(g) * 16ul;
            for (uint t = 0u; t < nb; ++t) {
                const device uint4* xt = x4 + ulong(b0 + t) * x_stride + xg;
                const uint4 xa = xt[0], xb = xt[1], xc = xt[2], xd = xt[3];
                const float4 f0 = s3_bf4_to_f4(xa.xy), f1 = s3_bf4_to_f4(xa.zw);
                const float4 f2 = s3_bf4_to_f4(xb.xy), f3 = s3_bf4_to_f4(xb.zw);
                const float4 f4 = s3_bf4_to_f4(xc.xy), f5 = s3_bf4_to_f4(xc.zw);
                const float4 f6 = s3_bf4_to_f4(xd.xy), f7 = s3_bf4_to_f4(xd.zw);
                const float4 sx = ((f0 + f1) + (f2 + f3)) + ((f4 + f5) + (f6 + f7));
                const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);

                float dt = s3_dot16_preunpacked_f32(
                    a0, a1, a2, a3, a4, a5, a6, a7,
                    f0 * S3_SUBNORM_SCALE, f1 * S3_SUBNORM_SCALE,
                    f2 * S3_SUBNORM_SCALE, f3 * S3_SUBNORM_SCALE, 0.0f);
                dt = s3_dot16_preunpacked_f32(
                    b0h, b1h, b2h, b3h, b4h, b5h, b6h, b7h,
                    f4 * S3_SUBNORM_SCALE, f5 * S3_SUBNORM_SCALE,
                    f6 * S3_SUBNORM_SCALE, f7 * S3_SUBNORM_SCALE, dt);
                acc[t] = metal::fma(sc, dt, metal::fma(zp, sum_x, acc[t]));
            }
        }
        for (uint t = 0u; t < nb; ++t) {
            acc[t] += metal::simd_shuffle_xor(acc[t], ushort(1));
            acc[t] += metal::simd_shuffle_xor(acc[t], ushort(2));
            if (sub_l == 0u) {
                const ulong idx = ulong(b0 + t) * ulong(p.M) + ulong(row);
                y[idx] = (p.add_mode != 0u) ? bfloat(float(y[idx]) + acc[t]) : bfloat(acc[t]);
            }
        }
    }
}

// =============================================================================
// 4. s3_g128_swiglu_pair_t1 — Roofline-Tuned Fused T=1 Gate + Up + SiLU(gate)*up
//    16 lanes / 256-weight double-group (64B coalesced lo + 32B coalesced hi),
//    2 sub-warps/SG x NR0=2 output rows (4 weight rows: g0, u0, g1, u1),
//    NSG=2 (TG=64, 8 output rows/TG). Zero register spill, 4x X reuse!
//    Grid: (ceil(M / 8), 1, 1), TG: (64, 1, 1)
// =============================================================================

kernel void s3_g128_swiglu_pair_t1(
    const device bfloat*   x    [[buffer(0)]],
    const device uint*     g_lo [[buffer(1)]],
    const device uint*     g_hi [[buffer(2)]],
    const device uint*     g_sz [[buffer(3)]],
    const device uint*     u_lo [[buffer(4)]],
    const device uint*     u_hi [[buffer(5)]],
    const device uint*     u_sz [[buffer(6)]],
    device bfloat*         y    [[buffer(7)]],
    constant S3GemvParams& p    [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 4;
    const uint sub_l  = lane & 15u;
    const uint row0   = ((tg_id * 2u + sg) * 2u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint  n_groups = p.K >> 7;
    const uint  n_even_g = n_groups & ~1u;
    const ulong lo_row   = ulong(n_groups) * 8ul;
    const ulong sz_row   = ulong(n_groups);
    const uint  g_sub    = sub_l >> 3;

    const device ushort* ghi_all = reinterpret_cast<const device ushort*>(g_hi);
    const device ushort* uhi_all = reinterpret_cast<const device ushort*>(u_hi);

    const ulong r0_lo = ulong(row0) * lo_row + ulong(sub_l);
    const ulong r1_lo = ulong(r1)   * lo_row + ulong(sub_l);
    const ulong r0_sz = ulong(row0) * sz_row + ulong(g_sub);
    const ulong r1_sz = ulong(r1)   * sz_row + ulong(g_sub);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x) + ulong(sub_l) * 2ul;

    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;

    for (uint g = 0u; g < n_even_g; g += 2u) {
        const ulong xg = ulong(g) * 16ul;
        const uint4 xa = x4[xg + 0ul];
        const uint4 xb = x4[xg + 1ul];

        const float4 f0 = s3_bf4_to_f4(xa.xy), f1 = s3_bf4_to_f4(xa.zw);
        const float4 f2 = s3_bf4_to_f4(xb.xy), f3 = s3_bf4_to_f4(xb.zw);
        const float4 sx = (f0 + f1) + (f2 + f3);
        const float  sum_x = (sx.x + sx.y) + (sx.z + sx.w);

        const float4 xl0 = f0 * S3_SUBNORM_SCALE, xl1 = f1 * S3_SUBNORM_SCALE;
        const float4 xl2 = f2 * S3_SUBNORM_SCALE, xl3 = f3 * S3_SUBNORM_SCALE;

        const ulong woff = ulong(g) * 8ul;
        const ulong o0   = r0_lo + woff;
        const ulong o1   = r1_lo + woff;
        const ulong s0   = r0_sz + ulong(g);
        const ulong s1   = r1_sz + ulong(g);
        {
            const uint hr = uint(ghi_all[o0]);
            const half2 sz = as_type<half2>(g_sz[s0]);
            ag0 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(g_lo[o0], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, ag0));
        }
        {
            const uint hr = uint(uhi_all[o0]);
            const half2 sz = as_type<half2>(u_sz[s0]);
            au0 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(u_lo[o0], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, au0));
        }
        {
            const uint hr = uint(ghi_all[o1]);
            const half2 sz = as_type<half2>(g_sz[s1]);
            ag1 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(g_lo[o1], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, ag1));
        }
        {
            const uint hr = uint(uhi_all[o1]);
            const half2 sz = as_type<half2>(u_sz[s1]);
            au1 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(u_lo[o1], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, au1));
        }
    }

    if ((n_groups & 1u) != 0u && sub_l < 8u) {
        const uint  g  = n_even_g;
        const ulong xg = ulong(g) * 16ul;
        const uint4 xa = x4[xg + 0ul];
        const uint4 xb = x4[xg + 1ul];
        const float4 f0 = s3_bf4_to_f4(xa.xy), f1 = s3_bf4_to_f4(xa.zw);
        const float4 f2 = s3_bf4_to_f4(xb.xy), f3 = s3_bf4_to_f4(xb.zw);
        const float4 sx = (f0 + f1) + (f2 + f3);
        const float  sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        const float4 xl0 = f0 * S3_SUBNORM_SCALE, xl1 = f1 * S3_SUBNORM_SCALE;
        const float4 xl2 = f2 * S3_SUBNORM_SCALE, xl3 = f3 * S3_SUBNORM_SCALE;
        const ulong woff = ulong(g) * 8ul;
        const ulong o0   = r0_lo + woff;
        const ulong o1   = r1_lo + woff;
        const ulong s0   = r0_sz + ulong(g);
        const ulong s1   = r1_sz + ulong(g);
        {
            const uint hr = uint(ghi_all[o0]);
            const half2 sz = as_type<half2>(g_sz[s0]);
            ag0 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(g_lo[o0], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, ag0));
        }
        {
            const uint hr = uint(uhi_all[o0]);
            const half2 sz = as_type<half2>(u_sz[s0]);
            au0 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(u_lo[o0], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, au0));
        }
        {
            const uint hr = uint(ghi_all[o1]);
            const half2 sz = as_type<half2>(g_sz[s1]);
            ag1 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(g_lo[o1], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, ag1));
        }
        {
            const uint hr = uint(uhi_all[o1]);
            const half2 sz = as_type<half2>(u_sz[s1]);
            au1 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(u_lo[o1], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, au1));
        }
    }

    ag0 += metal::simd_shuffle_xor(ag0, ushort(1)); ag0 += metal::simd_shuffle_xor(ag0, ushort(2));
    ag0 += metal::simd_shuffle_xor(ag0, ushort(4)); ag0 += metal::simd_shuffle_xor(ag0, ushort(8));
    au0 += metal::simd_shuffle_xor(au0, ushort(1)); au0 += metal::simd_shuffle_xor(au0, ushort(2));
    au0 += metal::simd_shuffle_xor(au0, ushort(4)); au0 += metal::simd_shuffle_xor(au0, ushort(8));
    ag1 += metal::simd_shuffle_xor(ag1, ushort(1)); ag1 += metal::simd_shuffle_xor(ag1, ushort(2));
    ag1 += metal::simd_shuffle_xor(ag1, ushort(4)); ag1 += metal::simd_shuffle_xor(ag1, ushort(8));
    au1 += metal::simd_shuffle_xor(au1, ushort(1)); au1 += metal::simd_shuffle_xor(au1, ushort(2));
    au1 += metal::simd_shuffle_xor(au1, ushort(4)); au1 += metal::simd_shuffle_xor(au1, ushort(8));

    if (sub_l == 0u) {
        const float v0 = s3_silu_f32(ag0) * au0;
        const float v1 = s3_silu_f32(ag1) * au1;
        if (p.add_mode != 0u) {
            y[row0] = bfloat(float(y[row0]) + v0);
            if (row0 + 1u < p.M) y[row0 + 1u] = bfloat(float(y[row0 + 1u]) + v1);
        } else {
            y[row0] = bfloat(v0);
            if (row0 + 1u < p.M) y[row0 + 1u] = bfloat(v1);
        }
    }
}

// =============================================================================
// 5. s3_g128_gemm_prefill — Tiled simdgroup_half8x8 MMA Prefill GEMM
//    BM=32, BN=64, BK=32, 2D L2 panel swizzle (GROUP_N=4), 6.9 KB TG SRAM,
//    all 128 threads dequantize 16 weights/sub-step in parallel!
//    Grid: (ceil(M / 64), ceil(B / 32), 1), TG: (128, 1, 1)
// =============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void s3_g128_gemm_prefill(
    const device bfloat*   x    [[buffer(0)]],
    const device uint*     w_lo [[buffer(1)]],
    const device uint*     w_hi [[buffer(2)]],
    const device uint*     w_sz [[buffer(3)]],
    device bfloat*         y    [[buffer(4)]],
    constant S3GemvParams& p    [[buffer(5)]],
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

    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[32 * 36]; // 2,304 B
            alignas(16) half sW[32 * 72]; // 4,608 B
        } tiles;
        alignas(16) float c_out[4 * 128]; // 2,048 B
    } smem;
    threadgroup half* sX = smem.tiles.sX;
    threadgroup half* sW = smem.tiles.sW;

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint  n_groups  = p.K >> 7;
    const uint  n_sub32   = p.K >> 5;
    const ulong lo_stride = ulong(n_groups) * 8ul;
    const ulong hi_stride = ulong(n_groups) * 4ul;
    const ulong sz_stride = ulong(n_groups);

    const uint x_tok     = tid >> 2;
    const uint x_qtr     = tid & 3u;
    const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row_idx) * ulong(p.K >> 3) + ulong(x_qtr);
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    const uint w_loc     = tid >> 1; // 0..63
    const uint w_hlf     = tid & 1u; // 0..1 (16 weights per thread)
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uint* lo_row = w_lo + ulong(w_row_idx) * lo_stride;
    const device uint* hi_row = w_hi + ulong(w_row_idx) * hi_stride;
    const device uint* sz_row = w_sz + ulong(w_row_idx) * sz_stride;
    threadgroup half* sw_col  = sW + (w_hlf * 16u) * 72u + w_loc;

    for (uint sub = 0u; sub < n_sub32; ++sub) {
        {
            const uint4 xv = x4_row[ulong(sub) * 4ul];
            sx_dst4[0] = s3_bf4_u2_to_half4_fast(xv.xy);
            sx_dst4[1] = s3_bf4_u2_to_half4_fast(xv.zw);
        }
        {
            const uint g   = sub >> 2;
            const uint qtr = sub & 3u;
            const uint lv  = lo_row[ulong(g) * 8ul + ulong(qtr * 2u + w_hlf)];
            const uint hv  = hi_row[ulong(g) * 4ul + ulong(qtr)];
            const uint h16 = (w_hlf != 0u) ? (hv >> 16) : (hv & 0xFFFFu);
            const half2 sz = as_type<half2>(sz_row[g]);
            s3_dequant16_col(lv, h16, float(sz.x), float(sz.y), sw_col, 72u);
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

    threadgroup float* myC = smem.c_out + sg * 128u;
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
                const ulong idx = ulong(t_base + lr) * ulong(p.M) + ulong(cb + lc);
                const float val = myC[lr * 16u + lc];
                y[idx] = (p.add_mode != 0u) ? bfloat(float(y[idx]) + val) : bfloat(val);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 6. s3_quant_x_1bit — Pack Rotated Activation Signs into 1-Bit u32 Plane +
//    Per-128-Group Mean |x| Scales for 1-Bit hi_plane Popcount Screening
//    Grid: (ceil((K / 128) / 4), 1, 1), TG: (128, 1, 1)
// =============================================================================

kernel void s3_quant_x_1bit(
    const device bfloat*         x        [[buffer(0)]],
    device uint*                 x_bits   [[buffer(1)]],
    device float*                x_gscale [[buffer(2)]],
    constant S3QuantX1BitParams& p        [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint n_groups = p.K >> 7;
    const uint g        = tg_id * 4u + sg;
    if (g >= n_groups) {
        return;
    }

    const uint base = g * 128u;
    float abs_sum = 0.0f;

    #pragma unroll
    for (uint q = 0u; q < 4u; ++q) {
        const float v = float(x[base + q * 32u + lane]);
        abs_sum += metal::fabs(v);
        const uint bits = uint(static_cast<simd_vote::vote_t>(metal::simd_ballot(v >= 0.0f)));
        if (lane == 0u) {
            x_bits[g * 4u + q] = bits;
        }
    }

    const float total_abs = metal::simd_sum(abs_sum);
    if (lane == 0u) {
        x_gscale[g] = total_abs * (1.0f / 128.0f);
    }
}

// =============================================================================
// 7. s3_hi1_popcnt_screen — 1-Bit XNOR-Popcount Screen on hi_plane Only
//    (1.0 bit/weight = 3.25x less bandwidth than S3_G128!) + Moving Markov EMA
//    8 lanes/row reading coalesced uint4 bursts (128B full cache-line burst!),
//    4 sub-warps/SG x NR0=2 rows = 8 rows/SG, NSG=2 -> 16 rows/TG.
//    Grid: (ceil(M / 16), 1, 1), TG: (64, 1, 1)
// =============================================================================

kernel void s3_hi1_popcnt_screen(
    const device uint*          x_bits        [[buffer(0)]],
    const device float*         x_gscale      [[buffer(1)]],
    const device uint*          g_hi          [[buffer(2)]],
    const device float*         g_hi_scale    [[buffer(3)]],
    const device uint*          u_hi          [[buffer(4)]],
    const device float*         u_hi_scale    [[buffer(5)]],
    const device float*         down_col_norm [[buffer(6)]],
    device float*               buf_ema       [[buffer(7)]],
    device float*               out_scores    [[buffer(8)]],
    constant S3Hi1ScreenParams& p             [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;  // 0..3
    const uint sub_l  = lane & 7u;  // 0..7 (8 lanes x 16B uint4 = 128B exact burst!)
    const uint row0   = ((tg_id * 2u + sg) * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint n_groups = p.K >> 7;
    const device uint4* xb4  = reinterpret_cast<const device uint4*>(x_bits);
    const device uint4* gh_a = reinterpret_cast<const device uint4*>(g_hi);
    const device uint4* uh_a = reinterpret_cast<const device uint4*>(u_hi);
    const device uint4* gh0  = gh_a + ulong(row0) * ulong(n_groups);
    const device uint4* gh1  = gh_a + ulong(r1)   * ulong(n_groups);
    const device uint4* uh0  = uh_a + ulong(row0) * ulong(n_groups);
    const device uint4* uh1  = uh_a + ulong(r1)   * ulong(n_groups);

    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;

    if (p.has_up != 0u) {
        for (uint g = sub_l; g < n_groups; g += 8u) {
            const uint4 xb = xb4[g];
            const float xs = x_gscale[g];
            const uint4 dg0 = gh0[g] ^ xb;
            const uint4 du0 = uh0[g] ^ xb;
            const uint4 dg1 = gh1[g] ^ xb;
            const uint4 du1 = uh1[g] ^ xb;
            const int pg0 = int(metal::popcount(dg0.x) + metal::popcount(dg0.y) + metal::popcount(dg0.z) + metal::popcount(dg0.w));
            const int pu0 = int(metal::popcount(du0.x) + metal::popcount(du0.y) + metal::popcount(du0.z) + metal::popcount(du0.w));
            const int pg1 = int(metal::popcount(dg1.x) + metal::popcount(dg1.y) + metal::popcount(dg1.z) + metal::popcount(dg1.w));
            const int pu1 = int(metal::popcount(du1.x) + metal::popcount(du1.y) + metal::popcount(du1.z) + metal::popcount(du1.w));
            ag0 = metal::fma(float(128 - 2 * pg0), xs, ag0);
            au0 = metal::fma(float(128 - 2 * pu0), xs, au0);
            ag1 = metal::fma(float(128 - 2 * pg1), xs, ag1);
            au1 = metal::fma(float(128 - 2 * pu1), xs, au1);
        }
    } else {
        for (uint g = sub_l; g < n_groups; g += 8u) {
            const uint4 xb = xb4[g];
            const float xs = x_gscale[g];
            const uint4 dg0 = gh0[g] ^ xb;
            const uint4 dg1 = gh1[g] ^ xb;
            const int pg0 = int(metal::popcount(dg0.x) + metal::popcount(dg0.y) + metal::popcount(dg0.z) + metal::popcount(dg0.w));
            const int pg1 = int(metal::popcount(dg1.x) + metal::popcount(dg1.y) + metal::popcount(dg1.z) + metal::popcount(dg1.w));
            ag0 = metal::fma(float(128 - 2 * pg0), xs, ag0);
            ag1 = metal::fma(float(128 - 2 * pg1), xs, ag1);
        }
    }

    ag0 += metal::simd_shuffle_xor(ag0, ushort(1));
    ag0 += metal::simd_shuffle_xor(ag0, ushort(2));
    ag0 += metal::simd_shuffle_xor(ag0, ushort(4));
    ag1 += metal::simd_shuffle_xor(ag1, ushort(1));
    ag1 += metal::simd_shuffle_xor(ag1, ushort(2));
    ag1 += metal::simd_shuffle_xor(ag1, ushort(4));
    if (p.has_up != 0u) {
        au0 += metal::simd_shuffle_xor(au0, ushort(1));
        au0 += metal::simd_shuffle_xor(au0, ushort(2));
        au0 += metal::simd_shuffle_xor(au0, ushort(4));
        au1 += metal::simd_shuffle_xor(au1, ushort(1));
        au1 += metal::simd_shuffle_xor(au1, ushort(2));
        au1 += metal::simd_shuffle_xor(au1, ushort(4));
    }

    if (sub_l == 0u) {
        {
            const float g_est = ag0 * g_hi_scale[row0];
            float inst = (p.has_up != 0u)
                ? metal::fabs(s3_silu_f32(g_est) * (au0 * u_hi_scale[row0]))
                : metal::fabs(s3_silu_f32(g_est));
            if (p.has_dnorm != 0u) inst *= down_col_norm[row0];
            const float ema_new = (p.reset_ema != 0u)
                ? inst
                : metal::fma(p.ema_decay, buf_ema[row0], (1.0f - p.ema_decay) * inst);
            buf_ema[row0]    = ema_new;
            out_scores[row0] = metal::fma(p.ema_blend, ema_new, (1.0f - p.ema_blend) * inst);
        }
        if (row0 + 1u < p.M) {
            const float g_est = ag1 * g_hi_scale[r1];
            float inst = (p.has_up != 0u)
                ? metal::fabs(s3_silu_f32(g_est) * (au1 * u_hi_scale[r1]))
                : metal::fabs(s3_silu_f32(g_est));
            if (p.has_dnorm != 0u) inst *= down_col_norm[r1];
            const float ema_new = (p.reset_ema != 0u)
                ? inst
                : metal::fma(p.ema_decay, buf_ema[r1], (1.0f - p.ema_decay) * inst);
            buf_ema[r1]    = ema_new;
            out_scores[r1] = metal::fma(p.ema_blend, ema_new, (1.0f - p.ema_blend) * inst);
        }
    }
}

// =============================================================================
// 8. s3_cascade_select_topk — Fast Single-TG Zero-CPU-Sync Exact-Count Top-K
//    256-bin log-magnitude histogram + zero-atomic order-preserving compaction
//    (strictly ascending out_ids for hardware prefetcher & TLB locality!).
//    - mode == 0: Stage-1 (scores[0..I] -> out_ids[0..K1])
//    - mode == 1: Stage-2b (h_cand[0..K1] + in_ids[0..K1] + optional down_col_norm
//                           -> out_ids[0..K2] + out_vals[0..K2])
//    Grid: (1, 1, 1), TG: (512, 1, 1)
// =============================================================================

[[max_total_threads_per_threadgroup(512)]]
kernel void s3_cascade_select_topk(
    const device float*    in_scores     [[buffer(0)]],
    const device uint*     in_ids        [[buffer(1)]],
    const device float*    down_col_norm [[buffer(2)]],
    device uint*           out_ids       [[buffer(3)]],
    device float*          out_vals      [[buffer(4)]],
    constant S3TopKParams& p             [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    const uint n = p.total_n;
    const uint k = metal::min(p.k_out, n);
    if (k == 0u) {
        return;
    }

    if (k >= n) {
        for (uint i = tid; i < n; i += 512u) {
            if (p.mode == 0u) {
                out_ids[i] = i;
            } else {
                out_ids[i]  = in_ids[i];
                out_vals[i] = in_scores[i];
            }
        }
        return;
    }

    threadgroup atomic_uint tg_hist[256];
    threadgroup uint        tg_meta[2];     // [0] = cut_bin, [1] = tie_budget
    threadgroup uint        tg_above[512];
    threadgroup uint        tg_eq[512];
    threadgroup uint        tg_out_off[512];
    threadgroup uint        tg_eq_keep[512];

    const uint chunk = (n + 511u) / 512u;
    const uint start = metal::min(tid * chunk, n);
    const uint end   = metal::min(start + chunk, n);

    if (tid < 256u) {
        atomic_store_explicit(&tg_hist[tid], 0u, memory_order_relaxed);
    }
    if (tid == 0u) {
        tg_meta[0] = 0u;
        tg_meta[1] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 1: build 256-bin log-magnitude histogram over contiguous thread chunks
    for (uint i = start; i < end; ++i) {
        float sc = (p.mode == 0u) ? in_scores[i] : metal::fabs(in_scores[i]);
        if (p.mode != 0u && p.has_dnorm != 0u) {
            sc *= down_col_norm[in_ids[i]];
        }
        const uint bin = s3_score_to_bin(sc);
        atomic_fetch_add_explicit(&tg_hist[bin], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Find exact cutoff bin & tie budget
    if (tid == 0u) {
        uint acc = 0u;
        uint cut = 0u;
        uint tie = 0u;
        for (int b = 255; b >= 0; --b) {
            const uint c = atomic_load_explicit(&tg_hist[b], memory_order_relaxed);
            if (acc + c >= k) {
                cut = uint(b);
                tie = k - acc;
                break;
            }
            acc += c;
        }
        tg_meta[0] = cut;
        tg_meta[1] = tie;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint cut_bin    = tg_meta[0];
    const uint tie_budget = tg_meta[1];

    // Pass 1b: per-chunk counts for deterministic, zero-atomic, order-preserving compaction
    uint my_above = 0u;
    uint my_eq    = 0u;
    for (uint i = start; i < end; ++i) {
        float sc = (p.mode == 0u) ? in_scores[i] : metal::fabs(in_scores[i]);
        if (p.mode != 0u && p.has_dnorm != 0u) {
            sc *= down_col_norm[in_ids[i]];
        }
        const uint bin = s3_score_to_bin(sc);
        if (bin > cut_bin) {
            my_above += 1u;
        } else if (bin == cut_bin) {
            my_eq += 1u;
        }
    }
    tg_above[tid] = my_above;
    tg_eq[tid]    = my_eq;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint out_pfx = 0u;
        uint eq_rem  = tie_budget;
        for (uint t = 0u; t < 512u; ++t) {
            const uint ab = tg_above[t];
            const uint eq = tg_eq[t];
            const uint keep_eq = metal::min(eq, eq_rem);
            tg_out_off[t] = out_pfx;
            tg_eq_keep[t] = keep_eq;
            out_pfx += ab + keep_eq;
            eq_rem  -= keep_eq;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Pass 2: zero-atomic order-preserving compaction -> strictly ascending out_ids!
    uint pos    = tg_out_off[tid];
    uint eq_rem = tg_eq_keep[tid];
    for (uint i = start; i < end; ++i) {
        const float raw = in_scores[i];
        float sc = (p.mode == 0u) ? raw : metal::fabs(raw);
        const uint orig_id = (p.mode == 0u) ? i : in_ids[i];
        if (p.mode != 0u && p.has_dnorm != 0u) {
            sc *= down_col_norm[orig_id];
        }
        const uint bin = s3_score_to_bin(sc);
        bool keep = (bin > cut_bin);
        if (bin == cut_bin && eq_rem > 0u) {
            keep = true;
            eq_rem -= 1u;
        }
        if (keep) {
            out_ids[pos] = orig_id;
            if (p.mode != 0u) {
                out_vals[pos] = raw;
            }
            pos += 1u;
        }
    }
}

// =============================================================================
// 9. s3_sparse_gu_exact — Roofline-Tuned Exact S3_G128 Gate+Up on K1 Candidates
//    16 lanes / 256-weight double-group (64B coalesced lo + 32B coalesced hi),
//    2 sub-warps/SG x NR0=2 candidate slots (4 weight rows), NSG=2 -> 8 slots/TG.
//    Grid: (ceil(K1 / 8), 1, 1), TG: (64, 1, 1)
// =============================================================================

kernel void s3_sparse_gu_exact(
    const device bfloat*       x        [[buffer(0)]],
    const device uint*         cand_ids [[buffer(1)]],
    const device uint*         g_lo     [[buffer(2)]],
    const device uint*         g_hi     [[buffer(3)]],
    const device uint*         g_sz     [[buffer(4)]],
    const device uint*         u_lo     [[buffer(5)]],
    const device uint*         u_hi     [[buffer(6)]],
    const device uint*         u_sz     [[buffer(7)]],
    device float*              h_cand   [[buffer(8)]],
    constant S3SparseGuParams& p        [[buffer(9)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 4;
    const uint sub_l  = lane & 15u;
    const uint slot0  = ((tg_id * 2u + sg) * 2u + sub_id) * 2u;
    if (slot0 >= p.k1) {
        return;
    }
    const uint slot1  = metal::min(slot0 + 1u, p.k1 - 1u);
    const uint row0   = cand_ids[slot0];
    const uint row1   = cand_ids[slot1];
    const uint r0_cl  = metal::min(row0, p.M - 1u);
    const uint r1_cl  = metal::min(row1, p.M - 1u);

    const uint  n_groups = p.K >> 7;
    const uint  n_even_g = n_groups & ~1u;
    const ulong lo_row   = ulong(n_groups) * 8ul;
    const ulong sz_row   = ulong(n_groups);
    const uint  g_sub    = sub_l >> 3;

    const device ushort* ghi_all = reinterpret_cast<const device ushort*>(g_hi);
    const device ushort* uhi_all = reinterpret_cast<const device ushort*>(u_hi);

    const ulong r0_lo = ulong(r0_cl) * lo_row + ulong(sub_l);
    const ulong r1_lo = ulong(r1_cl) * lo_row + ulong(sub_l);
    const ulong r0_sz = ulong(r0_cl) * sz_row + ulong(g_sub);
    const ulong r1_sz = ulong(r1_cl) * sz_row + ulong(g_sub);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x) + ulong(sub_l) * 2ul;

    float ag0 = 0.0f, au0 = 0.0f;
    float ag1 = 0.0f, au1 = 0.0f;

    for (uint g = 0u; g < n_even_g; g += 2u) {
        const ulong xg = ulong(g) * 16ul;
        const uint4 xa = x4[xg + 0ul];
        const uint4 xb = x4[xg + 1ul];

        const float4 f0 = s3_bf4_to_f4(xa.xy), f1 = s3_bf4_to_f4(xa.zw);
        const float4 f2 = s3_bf4_to_f4(xb.xy), f3 = s3_bf4_to_f4(xb.zw);
        const float4 sx = (f0 + f1) + (f2 + f3);
        const float  sum_x = (sx.x + sx.y) + (sx.z + sx.w);

        const float4 xl0 = f0 * S3_SUBNORM_SCALE, xl1 = f1 * S3_SUBNORM_SCALE;
        const float4 xl2 = f2 * S3_SUBNORM_SCALE, xl3 = f3 * S3_SUBNORM_SCALE;

        const ulong woff = ulong(g) * 8ul;
        const ulong o0   = r0_lo + woff;
        const ulong o1   = r1_lo + woff;
        const ulong s0   = r0_sz + ulong(g);
        const ulong s1   = r1_sz + ulong(g);
        {
            const uint hr = uint(ghi_all[o0]);
            const half2 sz = as_type<half2>(g_sz[s0]);
            ag0 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(g_lo[o0], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, ag0));
        }
        {
            const uint hr = uint(uhi_all[o0]);
            const half2 sz = as_type<half2>(u_sz[s0]);
            au0 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(u_lo[o0], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, au0));
        }
        {
            const uint hr = uint(ghi_all[o1]);
            const half2 sz = as_type<half2>(g_sz[s1]);
            ag1 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(g_lo[o1], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, ag1));
        }
        {
            const uint hr = uint(uhi_all[o1]);
            const half2 sz = as_type<half2>(u_sz[s1]);
            au1 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(u_lo[o1], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, au1));
        }
    }

    if ((n_groups & 1u) != 0u && sub_l < 8u) {
        const uint  g  = n_even_g;
        const ulong xg = ulong(g) * 16ul;
        const uint4 xa = x4[xg + 0ul];
        const uint4 xb = x4[xg + 1ul];
        const float4 f0 = s3_bf4_to_f4(xa.xy), f1 = s3_bf4_to_f4(xa.zw);
        const float4 f2 = s3_bf4_to_f4(xb.xy), f3 = s3_bf4_to_f4(xb.zw);
        const float4 sx = (f0 + f1) + (f2 + f3);
        const float  sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        const float4 xl0 = f0 * S3_SUBNORM_SCALE, xl1 = f1 * S3_SUBNORM_SCALE;
        const float4 xl2 = f2 * S3_SUBNORM_SCALE, xl3 = f3 * S3_SUBNORM_SCALE;
        const ulong woff = ulong(g) * 8ul;
        const ulong o0   = r0_lo + woff;
        const ulong o1   = r1_lo + woff;
        const ulong s0   = r0_sz + ulong(g);
        const ulong s1   = r1_sz + ulong(g);
        {
            const uint hr = uint(ghi_all[o0]);
            const half2 sz = as_type<half2>(g_sz[s0]);
            ag0 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(g_lo[o0], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, ag0));
        }
        {
            const uint hr = uint(uhi_all[o0]);
            const half2 sz = as_type<half2>(u_sz[s0]);
            au0 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(u_lo[o0], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, au0));
        }
        {
            const uint hr = uint(ghi_all[o1]);
            const half2 sz = as_type<half2>(g_sz[s1]);
            ag1 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(g_lo[o1], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, ag1));
        }
        {
            const uint hr = uint(uhi_all[o1]);
            const half2 sz = as_type<half2>(u_sz[s1]);
            au1 = metal::fma(float(sz.x), s3_dot16_subnorm_f32(u_lo[o1], (hr & 0x00FFu) | ((hr & 0xFF00u) << 8), xl0, xl1, xl2, xl3, 0.0f), metal::fma(float(sz.y), sum_x, au1));
        }
    }

    ag0 += metal::simd_shuffle_xor(ag0, ushort(1)); ag0 += metal::simd_shuffle_xor(ag0, ushort(2));
    ag0 += metal::simd_shuffle_xor(ag0, ushort(4)); ag0 += metal::simd_shuffle_xor(ag0, ushort(8));
    au0 += metal::simd_shuffle_xor(au0, ushort(1)); au0 += metal::simd_shuffle_xor(au0, ushort(2));
    au0 += metal::simd_shuffle_xor(au0, ushort(4)); au0 += metal::simd_shuffle_xor(au0, ushort(8));
    ag1 += metal::simd_shuffle_xor(ag1, ushort(1)); ag1 += metal::simd_shuffle_xor(ag1, ushort(2));
    ag1 += metal::simd_shuffle_xor(ag1, ushort(4)); ag1 += metal::simd_shuffle_xor(ag1, ushort(8));
    au1 += metal::simd_shuffle_xor(au1, ushort(1)); au1 += metal::simd_shuffle_xor(au1, ushort(2));
    au1 += metal::simd_shuffle_xor(au1, ushort(4)); au1 += metal::simd_shuffle_xor(au1, ushort(8));

    if (sub_l == 0u) {
        h_cand[slot0] = (row0 < p.M) ? (s3_silu_f32(ag0) * au0) : 0.0f;
        if (slot0 + 1u < p.k1) {
            h_cand[slot0 + 1u] = (row1 < p.M) ? (s3_silu_f32(ag1) * au1) : 0.0f;
        }
    }
}

// =============================================================================
// 10. s3_sparse_down_t1 + s3_sparse_down_reduce — Split-K 128B-Coalesced Sparse
//     Down Projection over Transposed W_down_T [I, H] + Fused Inverse FWHT-128
//     4 SGs/TG (TG=128) cover 4 consecutive 128-blocks (512 output elems = 128B
//     exact coalesced lo cache line + 64B hi + 16B sz per active neuron!) across
//     S=4 K2-splits (Grid=(ceil(H/512), 4, 1) -> 52 TGs on M1 Pro, 0 TG SRAM!).
//     When grid.y == 1 (splits == 1), writes directly to y with fused FWHT-128;
//     when grid.y > 1, writes partial strips to y_part[split, H] for reduce.
// =============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void s3_sparse_down_t1(
    const device uint*           act_ids  [[buffer(0)]],
    const device float*          act_vals [[buffer(1)]],
    const device uint*           d_lo     [[buffer(2)]],
    const device uint*           d_hi     [[buffer(3)]],
    const device uint*           d_sz     [[buffer(4)]],
    device float*                y_part   [[buffer(5)]],
    constant S3SparseDownParams& p        [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint n_groups = p.H >> 7;
    const uint blk      = tgid.x * 4u + sg; // 4 consecutive 128-blocks = 128B coalesced lo!
    if (blk >= n_groups) {
        return;
    }

    const uint splits   = ntg.y;
    const uint sp       = tgid.y;
    const uint j_chunk  = (p.k2 + splits - 1u) / splits;
    const uint j_start  = metal::min(sp * j_chunk, p.k2);
    const uint j_end    = metal::min(j_start + j_chunk, p.k2);

    const ulong lo_stride  = ulong(n_groups) * 8ul;
    const ulong hi_stride  = ulong(n_groups) * 4ul;
    const ulong sz_stride  = ulong(n_groups);
    const ulong lo_blk_off = ulong(blk) * 8ul + ulong(lane >> 2);
    const ulong hi_blk_off = ulong(blk) * 4ul + ulong(lane >> 3);
    const uint  lo_sh      = (lane & 3u) * 8u;
    const uint  hi_sh      = (lane & 7u) * 4u;

    float acc0  = 0.0f;
    float acc1  = 0.0f;
    float acc2  = 0.0f;
    float acc3  = 0.0f;
    float acc_z = 0.0f;

    for (uint j = j_start; j < j_end; ++j) {
        const uint row = act_ids[j];
        if (row >= p.I) {
            continue;
        }
        const float a     = act_vals[j];
        const half2 sz    = as_type<half2>(d_sz[ulong(row) * sz_stride + ulong(blk)]);
        const float as_24 = (a * float(sz.x)) * 16777216.0f;
        acc_z = metal::fma(a, float(sz.y), acc_z);

        const uint lo_w = d_lo[ulong(row) * lo_stride + lo_blk_off];
        const uint hi_w = d_hi[ulong(row) * hi_stride + hi_blk_off];

        const uint l8 = (lo_w >> lo_sh) & 0xFFu;
        const uint h4 = (hi_w >> hi_sh) & 0x0Fu;

        const uint q0 = (l8 & 3u)        | ((h4 & 1u) << 2);
        const uint q1 = ((l8 >> 2) & 3u) | ((h4 & 2u) << 1);
        const uint q2 = ((l8 >> 4) & 3u) | (h4 & 4u);
        const uint q3 = ((l8 >> 6) & 3u) | ((h4 & 8u) >> 1);

        const half2 q01 = as_type<half2>(q0 | (q1 << 16));
        const half2 q23 = as_type<half2>(q2 | (q3 << 16));
        acc0 = metal::fma(as_24, float(q01.x), acc0);
        acc1 = metal::fma(as_24, float(q01.y), acc1);
        acc2 = metal::fma(as_24, float(q23.x), acc2);
        acc3 = metal::fma(as_24, float(q23.y), acc3);
    }

    device float4* dst4 = reinterpret_cast<device float4*>(y_part)
        + ((ulong(sp) * ulong(p.H) + ulong(blk) * 128ul) >> 2);
    dst4[lane] = float4(acc0 + acc_z, acc1 + acc_z, acc2 + acc_z, acc3 + acc_z);
}

// Reduce Split-K partial strips y_part[splits, H] -> fused inverse FWHT-128 -> bfloat y[H].
// Grid: (ceil((H / 128) / 4), 1, 1), TG: (128, 1, 1) (p.k2 carries `splits` count)
kernel void s3_sparse_down_reduce(
    const device float*          y_part [[buffer(0)]],
    device bfloat*               y      [[buffer(1)]],
    constant S3SparseDownParams& p      [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint n_groups = p.H >> 7;
    const uint blk      = tg_id * 4u + sg;
    if (blk >= n_groups) {
        return;
    }

    const uint splits = metal::max(p.k2, 1u);
    const ulong h_f4  = ulong(p.H) >> 2;
    const ulong b_f4  = (ulong(blk) * 128ul) >> 2;
    const device float4* src4 = reinterpret_cast<const device float4*>(y_part) + b_f4 + ulong(lane);

    float4 v = float4(0.0f);
    for (uint sp = 0u; sp < splits; ++sp) {
        v += src4[ulong(sp) * h_f4];
    }

    const float4 out4 = s3_fwht128_simd(v, lane);
    device uint2* y2 = reinterpret_cast<device uint2*>(y);
    const ulong y_idx = b_f4 + ulong(lane);
    if (p.add_mode != 0u) {
        const float4 prev = s3_bf4_to_f4(y2[y_idx]);
        y2[y_idx] = s3_f4_to_bf4(prev + out4);
    } else {
        y2[y_idx] = s3_f4_to_bf4(out4);
    }
}
