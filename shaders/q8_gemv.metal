// =============================================================================
// q8_gemv.metal — High-Bandwidth Apple G13 Q8 & BF16 Matrix Ops
// Format: Q8 (int(q) - 127) * float(s), group_size = 128, NO biases buffer!
// Target: Apple Silicon Metal 3.1 / 3.2 (M1 Pro G13 roofline-tuned)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// Convert 4 packed bfloats in `u2` (uint2) to float4 once (exact IEEE-754 bit-shift).
static inline float4 bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

// Accumulate 4 Q8 weights packed in `pw` against pre-converted float4 `xf`.
static inline float q8_dot_u32_f4(uint pw, float4 xf, float acc) {
    const float4 w = float4(as_type<uchar4>(pw)) - 127.0f;
    acc = metal::fma(w.x, xf.x, acc);
    acc = metal::fma(w.y, xf.y, acc);
    acc = metal::fma(w.z, xf.z, acc);
    acc = metal::fma(w.w, xf.w, acc);
    return acc;
}

// Accumulate 4 pre-unpacked float weights against 4 bfloats packed in `u2` (uint2).
static inline float q8_dot_w4_u2(float4 w, uint2 u2, float acc) {
    acc = metal::fma(w.x, as_type<float>(u2.x << 16), acc);
    acc = metal::fma(w.y, as_type<float>(u2.x & 0xFFFF0000u), acc);
    acc = metal::fma(w.z, as_type<float>(u2.y << 16), acc);
    acc = metal::fma(w.w, as_type<float>(u2.y & 0xFFFF0000u), acc);
    return acc;
}

// Convert 4 packed bfloats in `u2` (uint2) directly to half4 (fast path for finite activations).
static inline half4 bf4_u2_to_half4_fast(uint2 u2) {
    return half4(
        half(as_type<float>(u2.x << 16)),
        half(as_type<float>(u2.x & 0xFFFF0000u)),
        half(as_type<float>(u2.y << 16)),
        half(as_type<float>(u2.y & 0xFFFF0000u))
    );
}

// Convert 8 packed bfloats in `xv` (uint4) into 2 half4 vectors in TG memory.
static inline void bf8_u4_to_tg_half4x2(uint4 xv, threadgroup half* dst) {
    *reinterpret_cast<threadgroup half4*>(dst + 0u) = bf4_u2_to_half4_fast(xv.xy);
    *reinterpret_cast<threadgroup half4*>(dst + 4u) = bf4_u2_to_half4_fast(xv.zw);
}

// =============================================================================
// Parameter Structs
// =============================================================================

struct Q8GemvParams {
    uint M; // output rows
    uint N; // input cols (must be divisible by 128)
    uint B; // batch / tokens (1..8 for smallb, arbitrary T for prefill)
    uint out_f32; // optional flag (ignored by typed kernels; in q8_gemm_prefill, optional y_stride if != 0)
};

struct Q8ShortlistParams {
    uint B;
    uint N;           // 2048 (must be divisible by 128)
    uint M_active;    // number of 16-row tiles in tile_ids
    uint valid_vocab; // 248077 (or full vocab_size 248320)
};

struct Bf16MatmulParams {
    uint M; // output rows
    uint N; // input cols
    uint B; // batch / tokens
    uint pad;
};

// =============================================================================
// 1. Ultra-Fast B = 1 Q8 GEMV (2 rows/SG, 4 SGs/TG, 100% Coalesced uint4 Bursts)
//    Pre-converts x to float4 once across row0 & row1 (~157 GB/s on M1 Pro)
// =============================================================================
// Grid:  threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (128, 1, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemv_t1(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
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
    const uint row_u4 = p.N >> 4;
    const uint row_u32 = p.N >> 2;
    const uint grp_in_iter = lane >> 3; // 0..3

    const device uint4* q4_0 = reinterpret_cast<const device uint4*>(q) + ulong(row0) * ulong(row_u4);
    const device uint4* q4_1 = q4_0 + ulong(row_u4);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s0 + ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (has_r1) {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint u4_idx = ch * 32u + lane;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = q4_0[u4_idx];
            const uint4 v1 = q4_1[u4_idx];
            const float sc0 = float(s0[g]);
            const float sc1 = float(s1[g]);

            float d0 = 0.0f;
            float d1 = 0.0f;
            {
                const float4 xf = bf4_to_f4(xa.xy);
                d0 = q8_dot_u32_f4(v0.x, xf, d0);
                d1 = q8_dot_u32_f4(v1.x, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xa.zw);
                d0 = q8_dot_u32_f4(v0.y, xf, d0);
                d1 = q8_dot_u32_f4(v1.y, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.xy);
                d0 = q8_dot_u32_f4(v0.z, xf, d0);
                d1 = q8_dot_u32_f4(v1.z, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.zw);
                d0 = q8_dot_u32_f4(v0.w, xf, d0);
                d1 = q8_dot_u32_f4(v1.w, xf, d1);
            }
            acc0 = metal::fma(sc0, d0, acc0);
            acc1 = metal::fma(sc1, d1, acc1);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint u4_idx = ch * 32u + lane;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = q4_0[u4_idx];
            float d0 = 0.0f;
            d0 = q8_dot_u32_f4(v0.x, bf4_to_f4(xa.xy), d0);
            d0 = q8_dot_u32_f4(v0.y, bf4_to_f4(xa.zw), d0);
            d0 = q8_dot_u32_f4(v0.z, bf4_to_f4(xc.xy), d0);
            d0 = q8_dot_u32_f4(v0.w, bf4_to_f4(xc.zw), d0);
            acc0 = metal::fma(float(s0[g]), d0, acc0);
        }
    }

    // Handle remaining 128-element groups when N % 512 != 0 (e.g., N = 256 or 640).
    const uint g_rem_start = n_chunks512 * 4u;
    if (g_rem_start < n_groups) {
        const device uint* q1_0 = reinterpret_cast<const device uint*>(q) + ulong(row0) * ulong(row_u32);
        const device uint* q1_1 = q1_0 + ulong(row_u32);
        const device uint2* x2  = reinterpret_cast<const device uint2*>(x);
        for (uint g = g_rem_start; g < n_groups; ++g) {
            const uint idx = g * 32u + lane;
            const float4 xf = bf4_to_f4(x2[idx]);
            const float d0 = q8_dot_u32_f4(q1_0[idx], xf, 0.0f);
            acc0 = metal::fma(float(s0[g]), d0, acc0);
            if (has_r1) {
                const float d1 = q8_dot_u32_f4(q1_1[idx], xf, 0.0f);
                acc1 = metal::fma(float(s1[g]), d1, acc1);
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

// =============================================================================
// 1b. Short-K Zero-Barrier Single-SG Q8 GEMV (B = 1 -> BF16)
//     NSG=1 (TG=32), 8 lanes/row x 2 rows/sub-group (8 rows/SG), 128-bit uint4
//     loads (1 exact 128B cache line per 128-element group), 3-step shuffle_xor.
//     Handles every N % 128 == 0 natively with zero tail branch & 0 TG SRAM.
//     Optimal for K <= 2048 (shared_dn [2048,512], shared_gu [1024,2048], qkvz).
// =============================================================================
// Grid:  threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (32, 1, 1)

[[max_total_threads_per_threadgroup(32)]]
kernel void q8_gemv_t1_shortk(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3; // 0..3
    const uint sub_l  = lane & 7u; // 0..7 (8 lanes x 16B uint4 = 128B = 1 group)
    const uint row0 = (tg_id * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint row_u4 = p.N >> 4;

    const device uint4* q4_0 = reinterpret_cast<const device uint4*>(q) + ulong(row0) * ulong(row_u4);
    const device uint4* q4_1 = q4_0 + ulong(row_u4);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s0 + ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (has_r1) {
        for (uint g = 0u; g < n_groups; ++g) {
            const uint u4_idx = g * 8u + sub_l;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = q4_0[u4_idx];
            const uint4 v1 = q4_1[u4_idx];
            float d0 = 0.0f;
            float d1 = 0.0f;
            {
                const float4 xf = bf4_to_f4(xa.xy);
                d0 = q8_dot_u32_f4(v0.x, xf, d0);
                d1 = q8_dot_u32_f4(v1.x, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xa.zw);
                d0 = q8_dot_u32_f4(v0.y, xf, d0);
                d1 = q8_dot_u32_f4(v1.y, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.xy);
                d0 = q8_dot_u32_f4(v0.z, xf, d0);
                d1 = q8_dot_u32_f4(v1.z, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.zw);
                d0 = q8_dot_u32_f4(v0.w, xf, d0);
                d1 = q8_dot_u32_f4(v1.w, xf, d1);
            }
            acc0 = metal::fma(float(s0[g]), d0, acc0);
            acc1 = metal::fma(float(s1[g]), d1, acc1);
        }
    } else {
        for (uint g = 0u; g < n_groups; ++g) {
            const uint u4_idx = g * 8u + sub_l;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = q4_0[u4_idx];
            float d0 = 0.0f;
            d0 = q8_dot_u32_f4(v0.x, bf4_to_f4(xa.xy), d0);
            d0 = q8_dot_u32_f4(v0.y, bf4_to_f4(xa.zw), d0);
            d0 = q8_dot_u32_f4(v0.z, bf4_to_f4(xc.xy), d0);
            d0 = q8_dot_u32_f4(v0.w, bf4_to_f4(xc.zw), d0);
            acc0 = metal::fma(float(s0[g]), d0, acc0);
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    if (has_r1) {
        acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
    }
    if (sub_l == 0u) {
        y[row0] = bfloat(acc0);
        if (has_r1) {
            y[row0 + 1u] = bfloat(acc1);
        }
    }
}

// =============================================================================
// 1c. 1-Row/Quarter-SG Cooperative M=2..3 Q8 QMV (Apple7 Zero-Spill)
//     8 lanes/row, 4 rows/SG, 16 rows/TG (TG=128), 1.5 KB (<=2 KB) FP32 TG-staged X.
//     Weight-stationary across B=2..3 tokens (single coalesced 128B uint4 load/group).
// =============================================================================
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (128, 1, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemv_m23(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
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
    const uint row_u4   = p.N >> 4;
    const uint x_row_u2 = p.N >> 2;
    const bool is_b2    = (B >= 2u);
    const bool is_b3    = (B >= 3u);

    const device uint4* q4_row = reinterpret_cast<const device uint4*>(q) + ulong(safe_r) * ulong(row_u4);
    const device half*  s_row  = s + ulong(safe_r) * ulong(n_groups);
    const device uint2* x2     = reinterpret_cast<const device uint2*>(x);

    alignas(16) threadgroup float sX[3 * 128]; // 1,536 B (<= 2 KB)
    const uint load_b = tid >> 5;   // 0..3
    const uint load_l = tid & 31u;  // 0..31 (4 elems/thread -> 128 elems/token)

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;

    const threadgroup float4* x0 = reinterpret_cast<const threadgroup float4*>(sX + 0u * 128u + sub_l * 16u);
    const threadgroup float4* x1 = reinterpret_cast<const threadgroup float4*>(sX + 1u * 128u + sub_l * 16u);
    const threadgroup float4* x2p = reinterpret_cast<const threadgroup float4*>(sX + 2u * 128u + sub_l * 16u);

    for (uint g = 0u; g < n_groups; ++g) {
        if (load_b < B && load_b < 3u) {
            const uint2 u2 = x2[ulong(load_b) * ulong(x_row_u2) + ulong(g * 32u + load_l)];
            *reinterpret_cast<threadgroup float4*>(sX + load_b * 128u + load_l * 4u) = bf4_to_f4(u2);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint4 v = q4_row[g * 8u + sub_l];
        const float sc = float(s_row[g]);
        float d0 = 0.0f;
        float d1 = 0.0f;
        float d2 = 0.0f;

        #define Q8_M23_STEP(PW, IDX) {                              \
            const float4 w = float4(as_type<uchar4>(PW)) - 127.0f;  \
            d0 += metal::dot(w, x0[IDX]);                           \
            if (is_b2) d1 += metal::dot(w, x1[IDX]);                \
            if (is_b3) d2 += metal::dot(w, x2p[IDX]);               \
        }
        Q8_M23_STEP(v.x, 0);
        Q8_M23_STEP(v.y, 1);
        Q8_M23_STEP(v.z, 2);
        Q8_M23_STEP(v.w, 3);
        #undef Q8_M23_STEP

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

// =============================================================================
// 2b. Small-Batch (2 <= B <= 8) 16-Row/TG Q8 MMA GEMV (NSG=2, TG=64, 3.7 KB TG SRAM)
//     2x higher TG concurrency on small-M shapes (shared_gu [1024,2048], gdn_out)
//     + 128-bit uint4 sX loads (~1.13x faster on shared_gu, faster across all shapes).
// =============================================================================
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (64, 1, 1)

[[max_total_threads_per_threadgroup(64)]]
kernel void q8_gemv_smallb_16(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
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

    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[8 * 72];  // 1,152 B
            alignas(16) half sW[64 * 20]; // 2,560 B (stride 20 -> 0 bank conflicts)
        } tiles;
        alignas(16) float c_out[2 * 64];  // 512 B (disjoint epilogue staging)
    } smem;
    threadgroup half* sX = smem.tiles.sX;
    threadgroup half* sW = smem.tiles.sW;

    const uint n_groups = p.N >> 7;
    const uint row_u1   = p.N >> 2;
    const uint x_row_u4 = p.N >> 3;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const device uint*  q1 = reinterpret_cast<const device uint*>(q);

    const uint xb = tid >> 3;  // 0..7
    const uint xk = tid & 7u;  // 0..7 (8 elems each = 64 K)
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 72u + xk * 8u);

    const uint w_quad = tid >> 4;  // 0..3 (16 rows = 4 quads)
    const uint w_k16  = tid & 15u; // 0..15 (4 elems each = 64 K)
    const uint wr     = r0 + w_quad * 4u;
    const uint max_r  = p.M - 1u;
    const uint r_0 = metal::min(wr + 0u, max_r);
    const uint r_1 = metal::min(wr + 1u, max_r);
    const uint r_2 = metal::min(wr + 2u, max_r);
    const uint r_3 = metal::min(wr + 3u, max_r);
    const device uint* q1_r0 = q1 + ulong(r_0) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r1 = q1 + ulong(r_1) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r2 = q1 + ulong(r_2) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r3 = q1 + ulong(r_3) * ulong(row_u1) + ulong(w_k16);
    const device half* s_r0  = s  + ulong(r_0) * ulong(n_groups);
    const uint sd1 = (r_1 - r_0) * n_groups;
    const uint sd2 = (r_2 - r_0) * n_groups;
    const uint sd3 = (r_3 - r_0) * n_groups;
    threadgroup half4* sw_dst4 = reinterpret_cast<threadgroup half4*>(sW + (w_k16 * 4u) * 20u + w_quad * 4u);

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const device uint4* x4_row = x4 + ulong(b0 + metal::min(xb, nb - 1u)) * ulong(x_row_u4) + ulong(xk);

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
            const uint4 xv = x4_row[k0 >> 3];
            sx_dst[0] = bf4_u2_to_half4_fast(xv.xy);
            sx_dst[1] = bf4_u2_to_half4_fast(xv.zw);

            const uint g = k0 >> 7;
            const half4 sc4 = half4(s_r0[g], s_r0[g + sd1], s_r0[g + sd2], s_r0[g + sd3]);
            const uint idx = k0 >> 2;
            const char4 c0 = as_type<char4>(q1_r0[idx] ^ 0x80808080u);
            const char4 c1 = as_type<char4>(q1_r1[idx] ^ 0x80808080u);
            const char4 c2 = as_type<char4>(q1_r2[idx] ^ 0x80808080u);
            const char4 c3 = as_type<char4>(q1_r3[idx] ^ 0x80808080u);
            sw_dst4[0u * 5u] = metal::fma(half4(c0.x, c1.x, c2.x, c3.x), sc4, sc4);
            sw_dst4[1u * 5u] = metal::fma(half4(c0.y, c1.y, c2.y, c3.y), sc4, sc4);
            sw_dst4[2u * 5u] = metal::fma(half4(c0.z, c1.z, c2.z, c3.z), sc4, sc4);
            sw_dst4[3u * 5u] = metal::fma(half4(c0.w, c1.w, c2.w, c3.w), sc4, sc4);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 A, Bmat;
                simdgroup_load(A, sX + ks, 72ul);
                simdgroup_load(Bmat, sW + ks * 20u + sg * 8u, 20ul);
                simdgroup_multiply_accumulate(C, A, Bmat, C);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = smem.c_out + sg * 64u;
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

// =============================================================================
// 2. Small-Batch (1 <= B <= 8) Q8 GEMV -> BF16
//    Hardware simdgroup_half8x8 MMA (32 rows/TG, K=64, 5.76 KB TG SRAM)
//    Eliminates acc[8]/w[16] stack spill & 8x L1 X-read amplification!
// =============================================================================
// Grid:  threadgroups = ((M + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemv_smallb(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B = p.B;
    if (B == 0u) {
        return;
    }

    // B == 1 fallback (normal decode uses q8_gemv_t1, but keep B == 1 exact & fast).
    if (B == 1u) {
        const uint row = tg_id * 4u + sg;
        if (row >= p.M) {
            return;
        }
        const uint n_groups = p.N >> 7;
        const uint n_chunks512 = p.N >> 9;
        const uint row_u4 = p.N >> 4;
        const uint grp_in_iter = lane >> 3;
        const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(row) * ulong(row_u4);
        const device half*  sp = s + ulong(row) * ulong(n_groups);
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint u4_idx = ch * 32u + lane;
            const uint4 v = q4[u4_idx];
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            float d = 0.0f;
            d = q8_dot_u32_f4(v.x, bf4_to_f4(xa.xy), d);
            d = q8_dot_u32_f4(v.y, bf4_to_f4(xa.zw), d);
            d = q8_dot_u32_f4(v.z, bf4_to_f4(xc.xy), d);
            d = q8_dot_u32_f4(v.w, bf4_to_f4(xc.zw), d);
            acc = metal::fma(float(sp[g]), d, acc);
        }
        const uint g_rem_start = n_chunks512 * 4u;
        if (g_rem_start < n_groups) {
            const uint row_u32 = p.N >> 2;
            const device uint*  q1 = reinterpret_cast<const device uint*>(q) + ulong(row) * ulong(row_u32);
            const device uint2* x2 = reinterpret_cast<const device uint2*>(x);
            for (uint g = g_rem_start; g < n_groups; ++g) {
                const uint idx = g * 32u + lane;
                acc = metal::fma(float(sp[g]), q8_dot_u32_f4(q1[idx], bf4_to_f4(x2[idx]), 0.0f), acc);
            }
        }
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            y[row] = bfloat(acc);
        }
        return;
    }

    // 2 <= B <= 8 (and chunks of 8 if B > 8): 32 rows/TG, K=64, transposed sW[64*36] + 4-row half4 TG stores!
    // Each SG owns 8 output rows = 1 full 8x8 MMA tile; maxTG=1024, 5,760 B TG SRAM (5 TGs/core on G13).
    const uint r0 = tg_id * 32u;
    if (r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[8 * 72];  // 1,152 B
            alignas(16) half sW[64 * 36]; // 4,608 B (transposed [K=64][N=32], padded stride 36)
        } tiles;
        alignas(16) float c_out[4 * 64];  // 1,024 B (disjoint epilogue staging)
    } smem;
    threadgroup half* sX = smem.tiles.sX;
    threadgroup half* sW = smem.tiles.sW;

    const uint n_groups = p.N >> 7;
    const uint row_u1   = p.N >> 2;
    const uint x_row_u2 = p.N >> 2;
    const device uint2* x2 = reinterpret_cast<const device uint2*>(x);
    const device uint*  q1 = reinterpret_cast<const device uint*>(q);

    const uint xb = tid >> 4;   // 0..7
    const uint xk = tid & 15u;  // 0..15 (x4 = 0..60)
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 72u + xk * 4u);

    const uint w_quad = tid >> 4;   // 0..7 (rows 4*w_quad .. +3)
    const uint w_k16  = tid & 15u;  // 0..15 (k = 4*w_k16 .. +3)
    const uint wr     = r0 + w_quad * 4u;
    const uint max_r  = p.M - 1u;
    const uint r_0 = metal::min(wr + 0u, max_r);
    const uint r_1 = metal::min(wr + 1u, max_r);
    const uint r_2 = metal::min(wr + 2u, max_r);
    const uint r_3 = metal::min(wr + 3u, max_r);
    const device uint* q1_r0 = q1 + ulong(r_0) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r1 = q1 + ulong(r_1) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r2 = q1 + ulong(r_2) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r3 = q1 + ulong(r_3) * ulong(row_u1) + ulong(w_k16);
    const device half* s_r0  = s  + ulong(r_0) * ulong(n_groups);
    const uint sd1 = (r_1 - r_0) * n_groups;
    const uint sd2 = (r_2 - r_0) * n_groups;
    const uint sd3 = (r_3 - r_0) * n_groups;
    threadgroup half4* sw_dst4 = reinterpret_cast<threadgroup half4*>(sW + (w_k16 * 4u) * 36u + w_quad * 4u);

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const device uint2* x2_row = x2 + ulong(b0 + metal::min(xb, nb - 1u)) * ulong(x_row_u2) + ulong(xk);

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
            *sx_dst = bf4_u2_to_half4_fast(x2_row[k0 >> 2]);

            const uint g = k0 >> 7;
            const half4 sc4 = half4(s_r0[g], s_r0[g + sd1], s_r0[g + sd2], s_r0[g + sd3]);
            const uint idx = k0 >> 2;
            const char4 c0 = as_type<char4>(q1_r0[idx] ^ 0x80808080u);
            const char4 c1 = as_type<char4>(q1_r1[idx] ^ 0x80808080u);
            const char4 c2 = as_type<char4>(q1_r2[idx] ^ 0x80808080u);
            const char4 c3 = as_type<char4>(q1_r3[idx] ^ 0x80808080u);
            sw_dst4[0u * 9u] = metal::fma(half4(c0.x, c1.x, c2.x, c3.x), sc4, sc4);
            sw_dst4[1u * 9u] = metal::fma(half4(c0.y, c1.y, c2.y, c3.y), sc4, sc4);
            sw_dst4[2u * 9u] = metal::fma(half4(c0.z, c1.z, c2.z, c3.z), sc4, sc4);
            sw_dst4[3u * 9u] = metal::fma(half4(c0.w, c1.w, c2.w, c3.w), sc4, sc4);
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

        // Store C[8, 8] per SG via sW staging (4 SGs x 64 floats = 1,024 B <= 4,608 B).
        threadgroup float* myC = smem.c_out + sg * 64u;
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

// =============================================================================
// 3. High-Throughput Prefill Q8 MMA GEMM (BM=32, BN=64, BK=32, 6.9 KB TG SRAM)
//    Transposed sW[32 * 72] (0 bank conflicts, transpose=false) + C[4][2] broadcast A
//    + 2D panel swizzle (L2 weight locality) + IEEE FP16 0x64006400u SWAR dequant
//    (0 int->float conversions, bit-exact parity) -> maxTG=1024, ~3.51 TF on M1 Pro!
// =============================================================================
// Grid:  threadgroups = ((M + 63) / 64, (T + 31) / 32, 1), threadsPerThreadgroup = (128, 1, 1)

// SWAR dequant of 4 Q8 weights (`uint qw`) via FP16 1024.0h bias (0x64006400u - 1151.0h = q - 127).
// Eliminates all char->half int-to-float conversions with bit-exact FP16 parity.
static inline void q8_dequant_u32_col_swar(uint qw, half2 sc2, threadgroup half* dst, uint stride) {
    const half2 bias = half2(1151.0h);
    const half2 w02 = (as_type<half2>(( qw       & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
    const half2 w13 = (as_type<half2>(((qw >> 8) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
    dst[0u * stride] = w02.x; dst[2u * stride] = w02.y;
    dst[1u * stride] = w13.x; dst[3u * stride] = w13.y;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemm_prefill(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    // 2D tile swizzle (GROUP_N = 4): all token blocks share the same 256 weight rows in L2!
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
            alignas(16) half sX[32 * 36]; // 2,304 B (32 tokens x 32 K, stride 36)
            alignas(16) half sW[32 * 72]; // 4,608 B (32 K x 64 N-rows, transposed, stride 72 -> 0 bank conflicts)
        } tiles;
        alignas(16) float c_out[4 * 128]; // 2,048 B (disjoint epilogue staging)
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

    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row_idx) * ulong(p.N >> 3) + ulong(x_qtr);

    const uint w_loc = tid >> 1;
    const uint w_hlf = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uint4* q4_row = reinterpret_cast<const device uint4*>(q)
        + ulong(w_row_idx) * ulong(p.N >> 4) + ulong(w_hlf);
    const device half* s_row = s + ulong(w_row_idx) * ulong(p.N >> 7);

    // Out-of-bounds rows/tokens safely clamp to valid memory indices and are simply discarded in the epilogue!
    // (In matrix multiply C[i,j] = sum_k X[i,k] * W[j,k], out-of-bounds rows of X or W NEVER affect in-bounds C[i,j]!)
    for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
        {
            const uint4 xv = x4_row[k0 >> 3];
            threadgroup half* sx_dst = sX + x_tok * 36u + x_qtr * 8u;
            *reinterpret_cast<threadgroup half4*>(sx_dst + 0u) = bf4_u2_to_half4_fast(xv.xy);
            *reinterpret_cast<threadgroup half4*>(sx_dst + 4u) = bf4_u2_to_half4_fast(xv.zw);
        }
        {
            const half2 sc2 = half2(s_row[k0 >> 7]);
            const uint4 qv  = q4_row[k0 >> 4];
            threadgroup half* sw_col = sW + (w_hlf * 16u) * 72u + w_loc;
            q8_dequant_u32_col_swar(qv.x, sc2, sw_col +  0u * 72u, 72u);
            q8_dequant_u32_col_swar(qv.y, sc2, sw_col +  4u * 72u, 72u);
            q8_dequant_u32_col_swar(qv.z, sc2, sw_col +  8u * 72u, 72u);
            q8_dequant_u32_col_swar(qv.w, sc2, sw_col + 12u * 72u, 72u);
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

    const uint y_stride = (p.out_f32 != 0u) ? p.out_f32 : p.M;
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
                y[ulong(t_base + lr) * ulong(y_stride) + ulong(cb + lc)] = bfloat(myC[lr * 16u + lc]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// 3b. Apple7 Register-Prefetched Prefill Q8 MMA GEMM (`youssofal/MTPLX` `d537b0cc`,
//     gated by `PUPS_Q8_PREFILL_OPT`, default ON; 0-ULP bit-exact parity with `q8_gemm_prefill`):
//     Hoists `min(t0 + x_tok, p.B - 1)` / `min(r0 + w_loc, p.M - 1)` clamps & TG destination
//     pointers outside the `k0`-loop, steps device pointers incrementally, and overlaps next-tile
//     DRAM/L2 register prefetch with the 32 hardware `simdgroup_multiply_accumulate` ops!
// Grid:  threadgroups = ((M + 63) / 64, (T + 31) / 32, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemm_prefill_opt(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    // 2D tile swizzle (GROUP_N = 4): all token blocks share the same 256 weight rows in L2!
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
    if (t0 >= p.B || r0 >= p.M || p.N == 0u) {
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

    // Hoist clamped row indices, device pointers, and TG destination pointers outside k0-loop!
    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row_idx) * ulong(p.N >> 3) + ulong(x_qtr);
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    const uint w_loc = tid >> 1;
    const uint w_hlf = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uint4* q4_row = reinterpret_cast<const device uint4*>(q)
        + ulong(w_row_idx) * ulong(p.N >> 4) + ulong(w_hlf);
    const device half* s_row = s + ulong(w_row_idx) * ulong(p.N >> 7);
    threadgroup half* sw_col = sW + (w_hlf * 16u) * 72u + w_loc;

    // Register-prefetch k0 = 0 before entering the K-loop
    uint4 pf_xv = x4_row[0];
    uint4 pf_qv = q4_row[0];
    half  pf_sc = s_row[0];

    for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
        sx_dst4[0] = bf4_u2_to_half4_fast(pf_xv.xy);
        sx_dst4[1] = bf4_u2_to_half4_fast(pf_xv.zw);

        const half2 sc2 = half2(pf_sc);
        q8_dequant_u32_col_swar(pf_qv.x, sc2, sw_col +  0u * 72u, 72u);
        q8_dequant_u32_col_swar(pf_qv.y, sc2, sw_col +  4u * 72u, 72u);
        q8_dequant_u32_col_swar(pf_qv.z, sc2, sw_col +  8u * 72u, 72u);
        q8_dequant_u32_col_swar(pf_qv.w, sc2, sw_col + 12u * 72u, 72u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Issue next K-tile loads into registers BEFORE 32 hardware MMA ops to hide latency!
        const uint k_next = k0 + 32u;
        x4_row += 4u;
        q4_row += 2u;
        if (k_next < p.N) {
            pf_xv = x4_row[0];
            pf_qv = q4_row[0];
            pf_sc = s_row[k_next >> 7];
        }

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
        if (k_next < p.N) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint y_stride = (p.out_f32 != 0u) ? p.out_f32 : p.M;
    threadgroup float* myC = smem.c_out + sg * 128u;
    const uint cb = r0 + sg * 16u;
    const uint lr_off = lane >> 4;
    const uint lc     = lane & 15u;
    const bool col_ok = (cb + lc) < p.M;
    for (uint bi = 0u; bi < 4u; ++bi) {
        const uint t_base = t0 + bi * 8u;
        simdgroup_store(C[bi][0], myC + 0u, 16ul);
        simdgroup_store(C[bi][1], myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (col_ok) {
            #pragma unroll
            for (uint r = 0u; r < 8u; r += 2u) {
                const uint lr = r + lr_off;
                if ((t_base + lr) < p.B) {
                    y[ulong(t_base + lr) * ulong(y_stride) + ulong(cb + lc)] = bfloat(myC[lr * 16u + lc]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 4. Q8 LM Head (FP32 Logits): T=1, Small-Batch (B <= 8 MMA), and Shortlist Tiles (MMA)
// =============================================================================
// q8_lm_head_t1:        Grid threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (128, 1, 1)
// q8_lm_head_batch:     Grid threadgroups = ((M + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1)
// q8_lm_head_shortlist: Grid threadgroups = ((M_active * 16 + 3) / 4, 1, 1), threads = (128, 1, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void q8_lm_head_t1(
    const device bfloat* x      [[buffer(0)]],
    const device uchar*  q      [[buffer(1)]],
    const device half*   s      [[buffer(2)]],
    device float*        logits [[buffer(3)]],
    constant Q8GemvParams& p    [[buffer(4)]],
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
    const uint row_u4 = p.N >> 4;
    const uint grp_in_iter = lane >> 3;

    const device uint4* q4_0 = reinterpret_cast<const device uint4*>(q) + ulong(row0) * ulong(row_u4);
    const device uint4* q4_1 = q4_0 + ulong(row_u4);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s0 + ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (has_r1) {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint u4_idx = ch * 32u + lane;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = q4_0[u4_idx];
            const uint4 v1 = q4_1[u4_idx];
            const float sc0 = float(s0[g]);
            const float sc1 = float(s1[g]);

            float d0 = 0.0f;
            float d1 = 0.0f;
            {
                const float4 xf = bf4_to_f4(xa.xy);
                d0 = q8_dot_u32_f4(v0.x, xf, d0);
                d1 = q8_dot_u32_f4(v1.x, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xa.zw);
                d0 = q8_dot_u32_f4(v0.y, xf, d0);
                d1 = q8_dot_u32_f4(v1.y, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.xy);
                d0 = q8_dot_u32_f4(v0.z, xf, d0);
                d1 = q8_dot_u32_f4(v1.z, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.zw);
                d0 = q8_dot_u32_f4(v0.w, xf, d0);
                d1 = q8_dot_u32_f4(v1.w, xf, d1);
            }
            acc0 = metal::fma(sc0, d0, acc0);
            acc1 = metal::fma(sc1, d1, acc1);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint u4_idx = ch * 32u + lane;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = q4_0[u4_idx];
            float d0 = 0.0f;
            d0 = q8_dot_u32_f4(v0.x, bf4_to_f4(xa.xy), d0);
            d0 = q8_dot_u32_f4(v0.y, bf4_to_f4(xa.zw), d0);
            d0 = q8_dot_u32_f4(v0.z, bf4_to_f4(xc.xy), d0);
            d0 = q8_dot_u32_f4(v0.w, bf4_to_f4(xc.zw), d0);
            acc0 = metal::fma(float(s0[g]), d0, acc0);
        }
    }

    acc0 = metal::simd_sum(acc0);
    if (has_r1) {
        acc1 = metal::simd_sum(acc1);
    }
    if (lane == 0u) {
        logits[row0] = acc0;
        if (has_r1) {
            logits[row0 + 1u] = acc1;
        }
    }
}

// Short-K zero-barrier single-SG Q8 LM head (B = 1 -> FP32 logits, K=2048).
// Grid:  threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void q8_lm_head_t1_shortk(
    const device bfloat* x      [[buffer(0)]],
    const device uchar*  q      [[buffer(1)]],
    const device half*   s      [[buffer(2)]],
    device float*        logits [[buffer(3)]],
    constant Q8GemvParams& p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row0 = (tg_id * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint row_u4 = p.N >> 4;

    const device uint4* q4_0 = reinterpret_cast<const device uint4*>(q) + ulong(row0) * ulong(row_u4);
    const device uint4* q4_1 = q4_0 + ulong(row_u4);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s0 + ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (has_r1) {
        for (uint g = 0u; g < n_groups; ++g) {
            const uint u4_idx = g * 8u + sub_l;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = q4_0[u4_idx];
            const uint4 v1 = q4_1[u4_idx];
            float d0 = 0.0f;
            float d1 = 0.0f;
            {
                const float4 xf = bf4_to_f4(xa.xy);
                d0 = q8_dot_u32_f4(v0.x, xf, d0);
                d1 = q8_dot_u32_f4(v1.x, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xa.zw);
                d0 = q8_dot_u32_f4(v0.y, xf, d0);
                d1 = q8_dot_u32_f4(v1.y, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.xy);
                d0 = q8_dot_u32_f4(v0.z, xf, d0);
                d1 = q8_dot_u32_f4(v1.z, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.zw);
                d0 = q8_dot_u32_f4(v0.w, xf, d0);
                d1 = q8_dot_u32_f4(v1.w, xf, d1);
            }
            acc0 = metal::fma(float(s0[g]), d0, acc0);
            acc1 = metal::fma(float(s1[g]), d1, acc1);
        }
    } else {
        for (uint g = 0u; g < n_groups; ++g) {
            const uint u4_idx = g * 8u + sub_l;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = q4_0[u4_idx];
            float d0 = 0.0f;
            d0 = q8_dot_u32_f4(v0.x, bf4_to_f4(xa.xy), d0);
            d0 = q8_dot_u32_f4(v0.y, bf4_to_f4(xa.zw), d0);
            d0 = q8_dot_u32_f4(v0.z, bf4_to_f4(xc.xy), d0);
            d0 = q8_dot_u32_f4(v0.w, bf4_to_f4(xc.zw), d0);
            acc0 = metal::fma(float(s0[g]), d0, acc0);
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    if (has_r1) {
        acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
    }
    if (sub_l == 0u) {
        logits[row0] = acc0;
        if (has_r1) {
            logits[row0 + 1u] = acc1;
        }
    }
}

// High-bandwidth LM head for B >= 2: 64 rows/TG, K=32, 5,184 B TG SRAM, hardware MMA (~110 GB/s at B=8!).
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_lm_head_batch(
    const device bfloat* x      [[buffer(0)]],
    const device uchar*  q      [[buffer(1)]],
    const device half*   s      [[buffer(2)]],
    device float*        logits [[buffer(3)]],
    constant Q8GemvParams& p    [[buffer(4)]],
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
        const uint row_u4 = p.N >> 4;
        const uint grp_in_iter = lane >> 3;
        const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(row) * ulong(row_u4);
        const device half*  sp = s + ulong(row) * ulong(n_groups);
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint u4_idx = ch * 32u + lane;
            const uint4 v = q4[u4_idx];
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            float d = 0.0f;
            d = q8_dot_u32_f4(v.x, bf4_to_f4(xa.xy), d);
            d = q8_dot_u32_f4(v.y, bf4_to_f4(xa.zw), d);
            d = q8_dot_u32_f4(v.z, bf4_to_f4(xc.xy), d);
            d = q8_dot_u32_f4(v.w, bf4_to_f4(xc.zw), d);
            acc = metal::fma(float(sp[g]), d, acc);
        }
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            logits[row] = acc;
        }
        return;
    }

    // 32 rows/TG (each SG owns 8 rows = 1 full 8x8 MMA tile), K=64, transposed sW[64*36] + 4-row half4 TG stores!
    // 5,760 B TG SRAM (5 TGs/core), maxTG=1024 -> ~137 GB/s at B=8!
    const uint r0 = tg_id * 32u;
    if (r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[8 * 72];  // 1,152 B
            alignas(16) half sW[64 * 36]; // 4,608 B (transposed [K=64][N=32], padded stride 36)
        } tiles;
        alignas(16) float c_out[4 * 64];  // 1,024 B (disjoint epilogue staging)
    } smem;
    threadgroup half* sX = smem.tiles.sX;
    threadgroup half* sW = smem.tiles.sW;

    const uint n_groups = p.N >> 7;
    const uint row_u1   = p.N >> 2;
    const uint x_row_u2 = p.N >> 2;
    const device uint2* x2 = reinterpret_cast<const device uint2*>(x);
    const device uint*  q1 = reinterpret_cast<const device uint*>(q);

    const uint xb = tid >> 4;
    const uint xk = tid & 15u;
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 72u + xk * 4u);

    const uint w_quad = tid >> 4;
    const uint w_k16  = tid & 15u;
    const uint wr     = r0 + w_quad * 4u;
    const uint max_r  = p.M - 1u;
    const uint r_0 = metal::min(wr + 0u, max_r);
    const uint r_1 = metal::min(wr + 1u, max_r);
    const uint r_2 = metal::min(wr + 2u, max_r);
    const uint r_3 = metal::min(wr + 3u, max_r);
    const device uint* q1_r0 = q1 + ulong(r_0) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r1 = q1 + ulong(r_1) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r2 = q1 + ulong(r_2) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r3 = q1 + ulong(r_3) * ulong(row_u1) + ulong(w_k16);
    const device half* s_r0  = s  + ulong(r_0) * ulong(n_groups);
    const uint sd1 = (r_1 - r_0) * n_groups;
    const uint sd2 = (r_2 - r_0) * n_groups;
    const uint sd3 = (r_3 - r_0) * n_groups;
    threadgroup half4* sw_dst4 = reinterpret_cast<threadgroup half4*>(sW + (w_k16 * 4u) * 36u + w_quad * 4u);

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const device uint2* x2_row = x2 + ulong(b0 + metal::min(xb, nb - 1u)) * ulong(x_row_u2) + ulong(xk);

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
            *sx_dst = bf4_u2_to_half4_fast(x2_row[k0 >> 2]);

            const uint g = k0 >> 7;
            const half4 sc4 = half4(s_r0[g], s_r0[g + sd1], s_r0[g + sd2], s_r0[g + sd3]);
            const uint idx = k0 >> 2;
            const char4 c0 = as_type<char4>(q1_r0[idx] ^ 0x80808080u);
            const char4 c1 = as_type<char4>(q1_r1[idx] ^ 0x80808080u);
            const char4 c2 = as_type<char4>(q1_r2[idx] ^ 0x80808080u);
            const char4 c3 = as_type<char4>(q1_r3[idx] ^ 0x80808080u);
            sw_dst4[0u * 9u] = metal::fma(half4(c0.x, c1.x, c2.x, c3.x), sc4, sc4);
            sw_dst4[1u * 9u] = metal::fma(half4(c0.y, c1.y, c2.y, c3.y), sc4, sc4);
            sw_dst4[2u * 9u] = metal::fma(half4(c0.z, c1.z, c2.z, c3.z), sc4, sc4);
            sw_dst4[3u * 9u] = metal::fma(half4(c0.w, c1.w, c2.w, c3.w), sc4, sc4);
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

        threadgroup float* myC = smem.c_out + sg * 64u;
        simdgroup_store(C, myC, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        const uint c_base = r0 + sg * 8u;
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint idx = i * 32u + lane;
            const uint b = idx >> 3;
            const uint r = idx & 7u;
            if (b < nb && (c_base + r) < p.M) {
                logits[ulong(b0 + b) * ulong(p.M) + ulong(c_base + r)] = myC[idx];
            }
        }
        if (b0 + 8u < B) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Zero-copy 16-row tile shortlist LM head for DFlash2 drafting (64 rows = 4 exact 16-row tiles/TG, MMA).
// Grid:  threadgroups = ((M_active * 16 + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void q8_lm_head_shortlist(
    const device bfloat* x         [[buffer(0)]],
    const device uchar*  q         [[buffer(1)]],
    const device half*   s         [[buffer(2)]],
    const device uint*   tile_ids  [[buffer(3)]],
    device float*        out       [[buffer(4)]],
    constant Q8ShortlistParams& p  [[buffer(5)]],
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
                out[dst_row] = -INFINITY;
            }
            return;
        }
        const uint n_groups = p.N >> 7;
        const uint n_chunks512 = p.N >> 9;
        const uint row_u4 = p.N >> 4;
        const uint grp_in_iter = lane >> 3;
        const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(src_row) * ulong(row_u4);
        const device half*  sp = s + ulong(src_row) * ulong(n_groups);
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

        float acc = 0.0f;
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint u4_idx = ch * 32u + lane;
            const uint4 v = q4[u4_idx];
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            float d = 0.0f;
            d = q8_dot_u32_f4(v.x, bf4_to_f4(xa.xy), d);
            d = q8_dot_u32_f4(v.y, bf4_to_f4(xa.zw), d);
            d = q8_dot_u32_f4(v.z, bf4_to_f4(xc.xy), d);
            d = q8_dot_u32_f4(v.w, bf4_to_f4(xc.zw), d);
            acc = metal::fma(float(sp[g]), d, acc);
        }
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            out[dst_row] = acc;
        }
        return;
    }

    // 32 rows/TG (= 2 exact 16-row shortlist tiles), K=64, transposed sW[64*36] + 4-row half4 TG stores!
    // Every 4-row quad stays strictly inside ONE 16-row tile so q1_r0..r3 are 4 contiguous rows!
    const uint r0 = tg_id * 32u;
    if (r0 >= out_rows) {
        return;
    }

    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[8 * 72];  // 1,152 B
            alignas(16) half sW[64 * 36]; // 4,608 B
        } tiles;
        alignas(16) float c_out[4 * 64];  // 1,024 B (disjoint epilogue staging)
    } smem;
    threadgroup half* sX = smem.tiles.sX;
    threadgroup half* sW = smem.tiles.sW;

    const uint n_groups = p.N >> 7;
    const uint row_u1   = p.N >> 2;
    const uint x_row_u2 = p.N >> 2;
    const device uint2* x2 = reinterpret_cast<const device uint2*>(x);
    const device uint*  q1 = reinterpret_cast<const device uint*>(q);

    const uint xb = tid >> 4;
    const uint xk = tid & 15u;
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 72u + xk * 4u);

    const uint w_quad = tid >> 4;   // 0..7 (quads 0..3 = tile 0, quads 4..7 = tile 1)
    const uint w_k16  = tid & 15u;  // 0..15
    const uint dst_q  = r0 + w_quad * 4u;
    const uint src_q  = (dst_q < out_rows) ? (tile_ids[dst_q >> 4] * 16u + (dst_q & 15u)) : (p.valid_vocab - 1u);
    const uint max_r  = p.valid_vocab - 1u;
    const uint r_0 = metal::min(src_q + 0u, max_r);
    const uint r_1 = metal::min(src_q + 1u, max_r);
    const uint r_2 = metal::min(src_q + 2u, max_r);
    const uint r_3 = metal::min(src_q + 3u, max_r);
    const device uint* q1_r0 = q1 + ulong(r_0) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r1 = q1 + ulong(r_1) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r2 = q1 + ulong(r_2) * ulong(row_u1) + ulong(w_k16);
    const device uint* q1_r3 = q1 + ulong(r_3) * ulong(row_u1) + ulong(w_k16);
    const device half* s_r0  = s  + ulong(r_0) * ulong(n_groups);
    const uint sd1 = (r_1 - r_0) * n_groups;
    const uint sd2 = (r_2 - r_0) * n_groups;
    const uint sd3 = (r_3 - r_0) * n_groups;
    threadgroup half4* sw_dst4 = reinterpret_cast<threadgroup half4*>(sW + (w_k16 * 4u) * 36u + w_quad * 4u);

    // Each SG owns 8 contiguous rows inside one 16-row tile (`sg_tile = (r0 >> 4) + (sg >> 1)`).
    const uint sg_tile = (r0 >> 4) + (sg >> 1);
    const uint sg_src_base = (sg_tile < p.M_active) ? (tile_ids[sg_tile] * 16u + (sg & 1u) * 8u) : p.valid_vocab;

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const device uint2* x2_row = x2 + ulong(b0 + metal::min(xb, nb - 1u)) * ulong(x_row_u2) + ulong(xk);

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
            *sx_dst = bf4_u2_to_half4_fast(x2_row[k0 >> 2]);

            const uint g = k0 >> 7;
            const half4 sc4 = half4(s_r0[g], s_r0[g + sd1], s_r0[g + sd2], s_r0[g + sd3]);
            const uint idx = k0 >> 2;
            const char4 c0 = as_type<char4>(q1_r0[idx] ^ 0x80808080u);
            const char4 c1 = as_type<char4>(q1_r1[idx] ^ 0x80808080u);
            const char4 c2 = as_type<char4>(q1_r2[idx] ^ 0x80808080u);
            const char4 c3 = as_type<char4>(q1_r3[idx] ^ 0x80808080u);
            sw_dst4[0u * 9u] = metal::fma(half4(c0.x, c1.x, c2.x, c3.x), sc4, sc4);
            sw_dst4[1u * 9u] = metal::fma(half4(c0.y, c1.y, c2.y, c3.y), sc4, sc4);
            sw_dst4[2u * 9u] = metal::fma(half4(c0.z, c1.z, c2.z, c3.z), sc4, sc4);
            sw_dst4[3u * 9u] = metal::fma(half4(c0.w, c1.w, c2.w, c3.w), sc4, sc4);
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

        threadgroup float* myC = smem.c_out + sg * 64u;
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
                out[ulong(b0 + b) * ulong(out_rows) + ulong(c_base + r)] = val;
            }
        }
        if (b0 + 8u < B) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 5. BF16 GEMV (Small-B, Zero-Spill, maxTG=1024) & BF16 MMA GEMM (Prefill, Row-Major sW)
//    (in_proj_ab [64, 2048], router [256, 2048], shared_gate [1, 2048],
//     index_qk [640, 2048], dflash kernel_proj / hidden_proj)
// =============================================================================
// bf16_gemv_small:  Grid threadgroups = ((M + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1)
// bf16_gemm_prefill: Grid threadgroups = ((M + 63) / 64, (B + 31) / 32, 1), threads = (128, 1, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void bf16_gemv_small(
    const device bfloat* x  [[buffer(0)]],
    const device bfloat* w  [[buffer(1)]],
    device bfloat*       y  [[buffer(2)]],
    constant Bf16MatmulParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tg_id * 4u + sg;
    const uint B = p.B;
    if (row >= p.M || B == 0u) {
        return;
    }

    const device bfloat* w_row = w + ulong(row) * ulong(p.N);
    const uint n4 = p.N & ~127u;
    const ulong ns = ulong(p.N);
    const ulong ys = ulong(p.M);

    if (B == 1u) {
        float acc0 = 0.0f;
        for (uint c0 = 0u; c0 < n4; c0 += 128u) {
            const uint c = c0 + lane * 4u;
            const float4 wf = bf4_to_f4(*reinterpret_cast<const device uint2*>(w_row + c));
            const uint2 xv = *reinterpret_cast<const device uint2*>(x + c);
            acc0 = q8_dot_w4_u2(wf, xv, acc0);
        }
        for (uint c = n4 + lane; c < p.N; c += 32u) {
            acc0 = metal::fma(float(w_row[c]), float(x[c]), acc0);
        }
        acc0 = metal::simd_sum(acc0);
        if (lane == 0u) {
            y[row] = bfloat(acc0);
        }
        return;
    }

    if (B == 8u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        for (uint c0 = 0u; c0 < n4; c0 += 128u) {
            const uint c = c0 + lane * 4u;
            const float4 wf = bf4_to_f4(*reinterpret_cast<const device uint2*>(w_row + c));
            const device bfloat* xc = x + ulong(c);
            acc0 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 0ul * ns), acc0);
            acc1 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 1ul * ns), acc1);
            acc2 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 2ul * ns), acc2);
            acc3 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 3ul * ns), acc3);
            acc4 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 4ul * ns), acc4);
            acc5 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 5ul * ns), acc5);
            acc6 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 6ul * ns), acc6);
            acc7 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 7ul * ns), acc7);
        }
        for (uint c = n4 + lane; c < p.N; c += 32u) {
            const float wv = float(w_row[c]);
            const device bfloat* xc = x + ulong(c);
            acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
            acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
            acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
            acc3 = metal::fma(wv, float(xc[3ul * ns]), acc3);
            acc4 = metal::fma(wv, float(xc[4ul * ns]), acc4);
            acc5 = metal::fma(wv, float(xc[5ul * ns]), acc5);
            acc6 = metal::fma(wv, float(xc[6ul * ns]), acc6);
            acc7 = metal::fma(wv, float(xc[7ul * ns]), acc7);
        }

        acc0 = metal::simd_sum(acc0); acc1 = metal::simd_sum(acc1);
        acc2 = metal::simd_sum(acc2); acc3 = metal::simd_sum(acc3);
        acc4 = metal::simd_sum(acc4); acc5 = metal::simd_sum(acc5);
        acc6 = metal::simd_sum(acc6); acc7 = metal::simd_sum(acc7);
        if (lane == 0u) {
            device bfloat* yd = y + ulong(row);
            yd[0ul * ys] = bfloat(acc0); yd[1ul * ys] = bfloat(acc1);
            yd[2ul * ys] = bfloat(acc2); yd[3ul * ys] = bfloat(acc3);
            yd[4ul * ys] = bfloat(acc4); yd[5ul * ys] = bfloat(acc5);
            yd[6ul * ys] = bfloat(acc6); yd[7ul * ys] = bfloat(acc7);
        }
        return;
    }

    if (B == 7u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f;

        for (uint c0 = 0u; c0 < n4; c0 += 128u) {
            const uint c = c0 + lane * 4u;
            const float4 wf = bf4_to_f4(*reinterpret_cast<const device uint2*>(w_row + c));
            const device bfloat* xc = x + ulong(c);
            acc0 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 0ul * ns), acc0);
            acc1 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 1ul * ns), acc1);
            acc2 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 2ul * ns), acc2);
            acc3 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 3ul * ns), acc3);
            acc4 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 4ul * ns), acc4);
            acc5 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 5ul * ns), acc5);
            acc6 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 6ul * ns), acc6);
        }
        for (uint c = n4 + lane; c < p.N; c += 32u) {
            const float wv = float(w_row[c]);
            const device bfloat* xc = x + ulong(c);
            acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
            acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
            acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
            acc3 = metal::fma(wv, float(xc[3ul * ns]), acc3);
            acc4 = metal::fma(wv, float(xc[4ul * ns]), acc4);
            acc5 = metal::fma(wv, float(xc[5ul * ns]), acc5);
            acc6 = metal::fma(wv, float(xc[6ul * ns]), acc6);
        }

        acc0 = metal::simd_sum(acc0); acc1 = metal::simd_sum(acc1);
        acc2 = metal::simd_sum(acc2); acc3 = metal::simd_sum(acc3);
        acc4 = metal::simd_sum(acc4); acc5 = metal::simd_sum(acc5);
        acc6 = metal::simd_sum(acc6);
        if (lane == 0u) {
            device bfloat* yd = y + ulong(row);
            yd[0ul * ys] = bfloat(acc0); yd[1ul * ys] = bfloat(acc1);
            yd[2ul * ys] = bfloat(acc2); yd[3ul * ys] = bfloat(acc3);
            yd[4ul * ys] = bfloat(acc4); yd[5ul * ys] = bfloat(acc5);
            yd[6ul * ys] = bfloat(acc6);
        }
        return;
    }

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const device bfloat* xb = x + ulong(b0) * ns;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        for (uint c0 = 0u; c0 < n4; c0 += 128u) {
            const uint c = c0 + lane * 4u;
            const float4 wf = bf4_to_f4(*reinterpret_cast<const device uint2*>(w_row + c));
            const device bfloat* xc = xb + ulong(c);
            acc0 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 0ul * ns), acc0);
            if (nb > 1u) acc1 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 1ul * ns), acc1);
            if (nb > 2u) acc2 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 2ul * ns), acc2);
            if (nb > 3u) acc3 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 3ul * ns), acc3);
            if (nb > 4u) acc4 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 4ul * ns), acc4);
            if (nb > 5u) acc5 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 5ul * ns), acc5);
            if (nb > 6u) acc6 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 6ul * ns), acc6);
            if (nb > 7u) acc7 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 7ul * ns), acc7);
        }
        for (uint c = n4 + lane; c < p.N; c += 32u) {
            const float wv = float(w_row[c]);
            const device bfloat* xc = xb + ulong(c);
            acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
            if (nb > 1u) acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
            if (nb > 2u) acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
            if (nb > 3u) acc3 = metal::fma(wv, float(xc[3ul * ns]), acc3);
            if (nb > 4u) acc4 = metal::fma(wv, float(xc[4ul * ns]), acc4);
            if (nb > 5u) acc5 = metal::fma(wv, float(xc[5ul * ns]), acc5);
            if (nb > 6u) acc6 = metal::fma(wv, float(xc[6ul * ns]), acc6);
            if (nb > 7u) acc7 = metal::fma(wv, float(xc[7ul * ns]), acc7);
        }

        device bfloat* yd = y + ulong(b0) * ys + ulong(row);
        acc0 = metal::simd_sum(acc0);
        if (lane == 0u) yd[0ul * ys] = bfloat(acc0);
        if (nb > 1u) { acc1 = metal::simd_sum(acc1); if (lane == 0u) yd[1ul * ys] = bfloat(acc1); }
        if (nb > 2u) { acc2 = metal::simd_sum(acc2); if (lane == 0u) yd[2ul * ys] = bfloat(acc2); }
        if (nb > 3u) { acc3 = metal::simd_sum(acc3); if (lane == 0u) yd[3ul * ys] = bfloat(acc3); }
        if (nb > 4u) { acc4 = metal::simd_sum(acc4); if (lane == 0u) yd[4ul * ys] = bfloat(acc4); }
        if (nb > 5u) { acc5 = metal::simd_sum(acc5); if (lane == 0u) yd[5ul * ys] = bfloat(acc5); }
        if (nb > 6u) { acc6 = metal::simd_sum(acc6); if (lane == 0u) yd[6ul * ys] = bfloat(acc6); }
        if (nb > 7u) { acc7 = metal::simd_sum(acc7); if (lane == 0u) yd[7ul * ys] = bfloat(acc7); }
    }
}

// Same as bf16_gemv_small but emits FP32 output (e.g., router_logits [B, 256] or s_gate [B, 1]).
[[max_total_threads_per_threadgroup(128)]]
kernel void bf16_gemv_small_f32(
    const device bfloat* x  [[buffer(0)]],
    const device bfloat* w  [[buffer(1)]],
    device float*        y  [[buffer(2)]],
    constant Bf16MatmulParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tg_id * 4u + sg;
    const uint B = p.B;
    if (row >= p.M || B == 0u) {
        return;
    }

    const device bfloat* w_row = w + ulong(row) * ulong(p.N);
    const uint n4 = p.N & ~127u;
    const ulong ns = ulong(p.N);
    const ulong ys = ulong(p.M);

    if (B == 1u) {
        float acc0 = 0.0f;
        for (uint c0 = 0u; c0 < n4; c0 += 128u) {
            const uint c = c0 + lane * 4u;
            const float4 wf = bf4_to_f4(*reinterpret_cast<const device uint2*>(w_row + c));
            const uint2 xv = *reinterpret_cast<const device uint2*>(x + c);
            acc0 = q8_dot_w4_u2(wf, xv, acc0);
        }
        for (uint c = n4 + lane; c < p.N; c += 32u) {
            acc0 = metal::fma(float(w_row[c]), float(x[c]), acc0);
        }
        acc0 = metal::simd_sum(acc0);
        if (lane == 0u) {
            y[row] = acc0;
        }
        return;
    }

    if (B == 8u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        for (uint c0 = 0u; c0 < n4; c0 += 128u) {
            const uint c = c0 + lane * 4u;
            const float4 wf = bf4_to_f4(*reinterpret_cast<const device uint2*>(w_row + c));
            const device bfloat* xc = x + ulong(c);
            acc0 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 0ul * ns), acc0);
            acc1 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 1ul * ns), acc1);
            acc2 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 2ul * ns), acc2);
            acc3 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 3ul * ns), acc3);
            acc4 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 4ul * ns), acc4);
            acc5 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 5ul * ns), acc5);
            acc6 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 6ul * ns), acc6);
            acc7 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 7ul * ns), acc7);
        }
        for (uint c = n4 + lane; c < p.N; c += 32u) {
            const float wv = float(w_row[c]);
            const device bfloat* xc = x + ulong(c);
            acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
            acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
            acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
            acc3 = metal::fma(wv, float(xc[3ul * ns]), acc3);
            acc4 = metal::fma(wv, float(xc[4ul * ns]), acc4);
            acc5 = metal::fma(wv, float(xc[5ul * ns]), acc5);
            acc6 = metal::fma(wv, float(xc[6ul * ns]), acc6);
            acc7 = metal::fma(wv, float(xc[7ul * ns]), acc7);
        }

        acc0 = metal::simd_sum(acc0); acc1 = metal::simd_sum(acc1);
        acc2 = metal::simd_sum(acc2); acc3 = metal::simd_sum(acc3);
        acc4 = metal::simd_sum(acc4); acc5 = metal::simd_sum(acc5);
        acc6 = metal::simd_sum(acc6); acc7 = metal::simd_sum(acc7);
        if (lane == 0u) {
            device float* yd = y + ulong(row);
            yd[0ul * ys] = acc0; yd[1ul * ys] = acc1;
            yd[2ul * ys] = acc2; yd[3ul * ys] = acc3;
            yd[4ul * ys] = acc4; yd[5ul * ys] = acc5;
            yd[6ul * ys] = acc6; yd[7ul * ys] = acc7;
        }
        return;
    }

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const device bfloat* xb = x + ulong(b0) * ns;
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        float acc4 = 0.0f, acc5 = 0.0f, acc6 = 0.0f, acc7 = 0.0f;

        for (uint c0 = 0u; c0 < n4; c0 += 128u) {
            const uint c = c0 + lane * 4u;
            const float4 wf = bf4_to_f4(*reinterpret_cast<const device uint2*>(w_row + c));
            const device bfloat* xc = xb + ulong(c);
            acc0 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 0ul * ns), acc0);
            if (nb > 1u) acc1 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 1ul * ns), acc1);
            if (nb > 2u) acc2 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 2ul * ns), acc2);
            if (nb > 3u) acc3 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 3ul * ns), acc3);
            if (nb > 4u) acc4 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 4ul * ns), acc4);
            if (nb > 5u) acc5 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 5ul * ns), acc5);
            if (nb > 6u) acc6 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 6ul * ns), acc6);
            if (nb > 7u) acc7 = q8_dot_w4_u2(wf, *reinterpret_cast<const device uint2*>(xc + 7ul * ns), acc7);
        }
        for (uint c = n4 + lane; c < p.N; c += 32u) {
            const float wv = float(w_row[c]);
            const device bfloat* xc = xb + ulong(c);
            acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
            if (nb > 1u) acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
            if (nb > 2u) acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
            if (nb > 3u) acc3 = metal::fma(wv, float(xc[3ul * ns]), acc3);
            if (nb > 4u) acc4 = metal::fma(wv, float(xc[4ul * ns]), acc4);
            if (nb > 5u) acc5 = metal::fma(wv, float(xc[5ul * ns]), acc5);
            if (nb > 6u) acc6 = metal::fma(wv, float(xc[6ul * ns]), acc6);
            if (nb > 7u) acc7 = metal::fma(wv, float(xc[7ul * ns]), acc7);
        }

        device float* yd = y + ulong(b0) * ys + ulong(row);
        acc0 = metal::simd_sum(acc0);
        if (lane == 0u) yd[0ul * ys] = acc0;
        if (nb > 1u) { acc1 = metal::simd_sum(acc1); if (lane == 0u) yd[1ul * ys] = acc1; }
        if (nb > 2u) { acc2 = metal::simd_sum(acc2); if (lane == 0u) yd[2ul * ys] = acc2; }
        if (nb > 3u) { acc3 = metal::simd_sum(acc3); if (lane == 0u) yd[3ul * ys] = acc3; }
        if (nb > 4u) { acc4 = metal::simd_sum(acc4); if (lane == 0u) yd[4ul * ys] = acc4; }
        if (nb > 5u) { acc5 = metal::simd_sum(acc5); if (lane == 0u) yd[5ul * ys] = acc5; }
        if (nb > 6u) { acc6 = metal::simd_sum(acc6); if (lane == 0u) yd[6ul * ys] = acc6; }
        if (nb > 7u) { acc7 = metal::simd_sum(acc7); if (lane == 0u) yd[7ul * ys] = acc7; }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void bf16_gemm_prefill(
    const device bfloat* x  [[buffer(0)]],
    const device bfloat* w  [[buffer(1)]],
    device bfloat*       y  [[buffer(2)]],
    constant Bf16MatmulParams& p [[buffer(3)]],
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
            alignas(16) half sW[32 * 72]; // 4,608 B (transposed [K][N], padded stride 72)
        } tiles;
        alignas(16) float c_out[4 * 128]; // 2,048 B (disjoint epilogue staging)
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

    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const uint w_loc = tid >> 1;
    const uint w_hlf = tid & 1u;

    threadgroup half* sx_dst = sX + x_tok * 36u + x_qtr * 8u;
    const uint k_base = w_hlf * 16u;
    threadgroup half* sw_col = sW + k_base * 72u + w_loc;

    if ((p.N & 31u) == 0u) {
        const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
        const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
            + ulong(x_row_idx) * ulong(p.N >> 3) + ulong(x_qtr);
        const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
        const device uint4* w4_row = reinterpret_cast<const device uint4*>(w)
            + ulong(w_row_idx) * ulong(p.N >> 3) + ulong(w_hlf * 2u);

        for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
            const uint k8 = k0 >> 3;
            bf8_u4_to_tg_half4x2(x4_row[k8], sx_dst);
            {
                const uint4 w0 = w4_row[k8 + 0u];
                const uint4 w1 = w4_row[k8 + 1u];
                const half4 d0 = bf4_u2_to_half4_fast(w0.xy);
                const half4 d1 = bf4_u2_to_half4_fast(w0.zw);
                const half4 d2 = bf4_u2_to_half4_fast(w1.xy);
                const half4 d3 = bf4_u2_to_half4_fast(w1.zw);
                sw_col[ 0u * 72u] = d0.x; sw_col[ 1u * 72u] = d0.y; sw_col[ 2u * 72u] = d0.z; sw_col[ 3u * 72u] = d0.w;
                sw_col[ 4u * 72u] = d1.x; sw_col[ 5u * 72u] = d1.y; sw_col[ 6u * 72u] = d1.z; sw_col[ 7u * 72u] = d1.w;
                sw_col[ 8u * 72u] = d2.x; sw_col[ 9u * 72u] = d2.y; sw_col[10u * 72u] = d2.z; sw_col[11u * 72u] = d2.w;
                sw_col[12u * 72u] = d3.x; sw_col[13u * 72u] = d3.y; sw_col[14u * 72u] = d3.z; sw_col[15u * 72u] = d3.w;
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
    } else {
        const bool x_valid = (t0 + x_tok) < p.B;
        const uint w_row = r0 + w_loc;
        const bool w_valid = w_row < p.M;

        for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
            const uint xk = k0 + x_qtr * 8u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                sx_dst[i] = (x_valid && (xk + i < p.N))
                    ? half(x[ulong(t0 + x_tok) * ulong(p.N) + ulong(xk + i)])
                    : half(0.0h);
            }

            const uint wk = k0 + k_base;
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                sw_col[i * 72u] = (w_valid && (wk + i < p.N))
                    ? half(w[ulong(w_row) * ulong(p.N) + ulong(wk + i)])
                    : half(0.0h);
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
                y[ulong(t_base + lr) * ulong(p.M) + ulong(cb + lc)] = bfloat(myC[lr * 16u + lc]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 11. Exact 0-ULP Two-Phase Segmented Cauchy-Schwarz Pruned Q8 LM Head (T = 1)
//     (Inspired by `andginja/spark.cu`, adapted to 16-segment progressive early-exit)
// =============================================================================
// - `q8_lm_head_build_norms_s16`: one-time GPU startup builder computing FP16
//   rounded-up segment L2 norms `||W_{v,g}||_2` (128 elems/seg = Q8 group, 7.58 MB).
// - `q8_lm_head_cauchy_prep_s16`: computes `||h_g||_2`, sorts `seg_order[16]`
//   descending by `||h_g||_2`, pre-permutes `x -> x_sorted_f32[2048]`, resets atomics.
// - `q8_lm_head_cauchy_seed_s16`: exact canonical dot product on frequent rows
//   `0..seed_rows` + `prev_top1` to seed the monotonic `atomic_uint` threshold `tau`.
// - `q8_lm_head_cauchy_t1_s16`: Two-Phase 2-Row/SubWarp progressive early-exit sweep:
//   Phase 1 (`k = 0..7`) runs unpruned with zero shuffles and 2-row ILP (~190 GB/s);
//   Phase 2 (`k = 8..15`) loads only the 8 suffix norms (1 half/lane) and skips Q8
//   weight loads independently per row once `partial + rem_ub + eps < tau`.
// - `q8_lm_head_cauchy_finalize_s16`: re-evaluates surviving candidates in exact
//   canonical `q8_lm_head_t1_shortk` order -> guaranteed 0-ULP lowest-index-wins argmax.

struct Q8CauchyParams {
    uint valid_vocab;
    uint N;          // 2048 (must be 16 * 128)
    uint seed_rows;  // e.g. 1024
    uint prev_top1;  // previous step top-1 token (or 0xFFFFFFFFu)
    uint max_surv;   // survivor list capacity (e.g. 8192)
    uint count_segs; // 0 in production, 1 for diagnostic segment counter
    uint pad0;
    uint pad1;
};

static inline uint cauchy_f32_to_ordered(float f) {
    const uint u = as_type<uint>(f);
    return (u & 0x80000000u) ? ~u : (u | 0x80000000u);
}

static inline float cauchy_ordered_to_f32(uint o) {
    const uint u = (o & 0x80000000u) ? (o & 0x7FFFFFFFu) : ~o;
    return as_type<float>(u);
}

static inline half cauchy_f32_to_f16_round_up(float x) {
    if (x <= 0.0f) {
        return half(0.0h);
    }
    const float safe_x = x * 1.0005f + 1e-6f;
    half h = half(safe_x);
    if (float(h) < safe_x) {
        const ushort bits = as_type<ushort>(h);
        if (bits < 0x7BFFu) {
            h = as_type<half>(ushort(bits + 1u));
        }
    }
    return h;
}

static inline float cauchy_sq_u32(uint pw, float acc) {
    const float4 w = float4(as_type<uchar4>(pw)) - 127.0f;
    acc = metal::fma(w.x, w.x, acc);
    acc = metal::fma(w.y, w.y, acc);
    acc = metal::fma(w.z, w.z, acc);
    acc = metal::fma(w.w, w.w, acc);
    return acc;
}

static inline bool cauchy_argmax_better(float cur_v, uint cur_i, float best_v, uint best_i) {
    const bool cur_nan = metal::isnan(cur_v);
    const bool best_nan = metal::isnan(best_v);
    if (cur_nan) {
        return false;
    }
    if (best_nan) {
        return true;
    }
    return (cur_v > best_v) || ((cur_v == best_v) && (cur_i < best_i));
}

// Build [valid_vocab, 16] FP16 rounded-up segment L2 norms (128 elems/segment = Q8 group).
// Grid = ((valid_vocab + 3) / 4, 1, 1), TG = (32, 1, 1)
kernel void q8_lm_head_build_norms_s16(
    const device uchar* q         [[buffer(0)]],
    const device half*  s         [[buffer(1)]],
    device half*        norms_out [[buffer(2)]],
    constant Q8CauchyParams& p    [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row = tg_id * 4u + sub_id;
    if (row >= p.valid_vocab) {
        return;
    }
    const uint n_groups = p.N >> 7;
    const uint row_u4 = p.N >> 4;
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(row) * ulong(row_u4);
    const device half*  sr = s + ulong(row) * ulong(n_groups);
    device half*        nr = norms_out + ulong(row) * ulong(n_groups);

    for (uint g = 0u; g < n_groups; ++g) {
        const uint4 v = q4[g * 8u + sub_l];
        float ss = 0.0f;
        ss = cauchy_sq_u32(v.x, ss);
        ss = cauchy_sq_u32(v.y, ss);
        ss = cauchy_sq_u32(v.z, ss);
        ss = cauchy_sq_u32(v.w, ss);
        ss += metal::simd_shuffle_xor(ss, ushort(1));
        ss += metal::simd_shuffle_xor(ss, ushort(2));
        ss += metal::simd_shuffle_xor(ss, ushort(4));
        if (sub_l == 0u) {
            const float nrm = metal::sqrt(ss) * metal::fabs(float(sr[g]));
            nr[g] = cauchy_f32_to_f16_round_up(nrm);
        }
    }
}

// Prep: compute ||h_g||_2, sort segments descending, pre-permute x -> FP32, reset atomics.
// If x contains NaN/Inf, sets meta[1] = max_surv + 1 so host triggers exact full fallback.
// Grid = (1, 1, 1), TG = (256, 1, 1)
kernel void q8_lm_head_cauchy_prep_s16(
    const device bfloat* x              [[buffer(0)]],
    device float*        x_sorted_f32   [[buffer(1)]], // [2048]
    device float*        h_norms_sorted [[buffer(2)]], // [16]
    device uint*         seg_order      [[buffer(3)]], // [16]
    device atomic_uint*  meta           [[buffer(4)]], // [0]=tau_u32, [1]=surv_count, [2]=segs_read
    constant Q8CauchyParams& p          [[buffer(5)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup float tg_hnorms[16];
    threadgroup uint  tg_order[16];
    threadgroup uint  tg_nonfinite;

    if (tid == 0u) {
        tg_nonfinite = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid < 16u) {
        const uint c0 = tid * 128u;
        float ss = 0.0f;
        bool bad = false;
        for (uint i = 0u; i < 128u; ++i) {
            const float v = float(x[c0 + i]);
            if (!metal::isfinite(v)) {
                bad = true;
            }
            ss = metal::fma(v, v, ss);
        }
        const float nrm = metal::sqrt(ss) * 1.0005f + 1e-6f;
        if (bad || !metal::isfinite(nrm)) {
            tg_nonfinite = 1u;
            tg_hnorms[tid] = 0.0f;
        } else {
            tg_hnorms[tid] = nrm;
        }
        tg_order[tid] = tid;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        for (uint i = 1u; i < 16u; ++i) {
            const uint key_o = tg_order[i];
            const float key_v = tg_hnorms[key_o];
            int j = int(i) - 1;
            while (j >= 0 && tg_hnorms[tg_order[j]] < key_v) {
                tg_order[j + 1] = tg_order[j];
                --j;
            }
            tg_order[j + 1] = key_o;
        }
        for (uint i = 0u; i < 16u; ++i) {
            const uint g = tg_order[i];
            seg_order[i] = g;
            h_norms_sorted[i] = tg_hnorms[g];
        }
        atomic_store_explicit(&meta[0], cauchy_f32_to_ordered(-INFINITY), memory_order_relaxed);
        atomic_store_explicit(&meta[1], tg_nonfinite ? (p.max_surv + 1u) : 0u, memory_order_relaxed);
        atomic_store_explicit(&meta[2], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint idx = tid; idx < p.N; idx += 256u) {
        const uint k = idx >> 7;
        const uint off = idx & 127u;
        const uint g = tg_order[k];
        x_sorted_f32[idx] = float(x[g * 128u + off]);
    }
}

// Seed monotonic tau from frequent rows [0..seed_rows) + optional prev_top1.
// Grid = ((seed_rows + 1 + 3) / 4, 1, 1), TG = (32, 1, 1)
kernel void q8_lm_head_cauchy_seed_s16(
    const device bfloat* x         [[buffer(0)]],
    const device uchar*  q         [[buffer(1)]],
    const device half*   s         [[buffer(2)]],
    device atomic_uint*  meta      [[buffer(3)]],
    device uint*         surv_id   [[buffer(4)]],
    constant Q8CauchyParams& p     [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint slot_idx = tg_id * 4u + sub_id;
    const uint has_prev = (p.prev_top1 >= p.seed_rows && p.prev_top1 < p.valid_vocab) ? 1u : 0u;
    if (slot_idx >= p.seed_rows + has_prev) {
        return;
    }
    const uint row = (slot_idx < p.seed_rows) ? slot_idx : p.prev_top1;
    if (row >= p.valid_vocab) {
        return;
    }

    const uint n_groups = p.N >> 7;
    const uint row_u4 = p.N >> 4;
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(row) * ulong(row_u4);
    const device half*  sr = s + ulong(row) * ulong(n_groups);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    float acc = 0.0f;
    for (uint g = 0u; g < n_groups; ++g) {
        const uint u4_idx = g * 8u + sub_l;
        const uint4 xa = x4[ulong(u4_idx) * 2ul];
        const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
        const uint4 v0 = q4[u4_idx];
        float d0 = 0.0f;
        d0 = q8_dot_u32_f4(v0.x, bf4_to_f4(xa.xy), d0);
        d0 = q8_dot_u32_f4(v0.y, bf4_to_f4(xa.zw), d0);
        d0 = q8_dot_u32_f4(v0.z, bf4_to_f4(xc.xy), d0);
        d0 = q8_dot_u32_f4(v0.w, bf4_to_f4(xc.zw), d0);
        acc = metal::fma(float(sr[g]), d0, acc);
    }
    acc += metal::simd_shuffle_xor(acc, ushort(1));
    acc += metal::simd_shuffle_xor(acc, ushort(2));
    acc += metal::simd_shuffle_xor(acc, ushort(4));

    if (sub_l == 0u && !metal::isnan(acc)) {
        const float eps = 1e-3f + metal::fabs(acc) * 1e-4f;
        const uint u_lo = cauchy_f32_to_ordered(acc - eps);
        const uint u_hi = cauchy_f32_to_ordered(acc + eps);
        const uint prev = atomic_fetch_max_explicit(&meta[0], u_lo, memory_order_relaxed);
        if (u_hi >= prev) {
            const uint dst = atomic_fetch_add_explicit(&meta[1], 1u, memory_order_relaxed);
            if (dst < p.max_surv) {
                surv_id[dst] = row;
            }
        }
    }
}

// Two-Phase 2-Row/SubWarp S=16 Sorted Progressive Cauchy-Schwarz Q8 LM Head (T = 1).
// Grid = ((valid_vocab - seed_rows + 7) / 8, 1, 1), TG = (32, 1, 1)
kernel void q8_lm_head_cauchy_t1_s16(
    const device float*  x_sorted_f32   [[buffer(0)]],
    const device uchar*  q              [[buffer(1)]],
    const device half*   s              [[buffer(2)]],
    const device half*   norms_s16      [[buffer(3)]],
    const device float*  h_norms_sorted [[buffer(4)]],
    const device uint*   seg_order      [[buffer(5)]],
    device atomic_uint*  meta           [[buffer(6)]],
    device uint*         surv_id        [[buffer(7)]],
    constant Q8CauchyParams& p          [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row0 = p.seed_rows + (tg_id * 4u + sub_id) * 2u;
    const bool valid0 = row0 < p.valid_vocab;
    const bool valid1 = (row0 + 1u) < p.valid_vocab;

    threadgroup uint  tg_order[16];
    threadgroup float tg_hnorm[16];
    if (lane < 16u) {
        tg_order[lane] = seg_order[lane];
        tg_hnorm[lane] = h_norms_sorted[lane];
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);

    if (!metal::simd_any(valid0)) {
        return;
    }

    const uint row_u4 = p.N >> 4;
    const device uint4* q4_0 = reinterpret_cast<const device uint4*>(q) + ulong(row0) * ulong(row_u4);
    const device uint4* q4_1 = q4_0 + ulong(row_u4);
    const device half*  s0   = s + ulong(row0) * 16ul;
    const device half*  s1   = s0 + 16ul;
    const device float4* x4  = reinterpret_cast<const device float4*>(x_sorted_f32);

    // Phase 1: k = 0..7 (8 highest-energy segments, ZERO intra-loop shuffles, 2-row ILP!)
    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (valid1) {
        for (uint k = 0u; k < 8u; ++k) {
            const uint g = tg_order[k];
            const uint x_base = k * 32u + sub_l * 4u;
            const float4 xf0 = x4[x_base + 0u];
            const float4 xf1 = x4[x_base + 1u];
            const float4 xf2 = x4[x_base + 2u];
            const float4 xf3 = x4[x_base + 3u];
            const uint4 v0 = q4_0[g * 8u + sub_l];
            const uint4 v1 = q4_1[g * 8u + sub_l];
            float d0 = 0.0f;
            float d1 = 0.0f;
            d0 = q8_dot_u32_f4(v0.x, xf0, d0);
            d1 = q8_dot_u32_f4(v1.x, xf0, d1);
            d0 = q8_dot_u32_f4(v0.y, xf1, d0);
            d1 = q8_dot_u32_f4(v1.y, xf1, d1);
            d0 = q8_dot_u32_f4(v0.z, xf2, d0);
            d1 = q8_dot_u32_f4(v1.z, xf2, d1);
            d0 = q8_dot_u32_f4(v0.w, xf3, d0);
            d1 = q8_dot_u32_f4(v1.w, xf3, d1);
            acc0 = metal::fma(float(s0[g]), d0, acc0);
            acc1 = metal::fma(float(s1[g]), d1, acc1);
        }
    } else if (valid0) {
        for (uint k = 0u; k < 8u; ++k) {
            const uint g = tg_order[k];
            const uint x_base = k * 32u + sub_l * 4u;
            const uint4 v0 = q4_0[g * 8u + sub_l];
            float d0 = 0.0f;
            d0 = q8_dot_u32_f4(v0.x, x4[x_base + 0u], d0);
            d0 = q8_dot_u32_f4(v0.y, x4[x_base + 1u], d0);
            d0 = q8_dot_u32_f4(v0.z, x4[x_base + 2u], d0);
            d0 = q8_dot_u32_f4(v0.w, x4[x_base + 3u], d0);
            acc0 = metal::fma(float(s0[g]), d0, acc0);
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(4));

    // Load ONLY the 8 suffix norms (k = 8..15): 1 half/lane!
    const uint g_suf = tg_order[8u + sub_l];
    const float h_suf = tg_hnorm[8u + sub_l];
    const float ub0 = valid0 ? (float(norms_s16[ulong(row0) * 16ul + g_suf]) * h_suf) : 0.0f;
    const float ub1 = valid1 ? (float(norms_s16[ulong(row0 + 1u) * 16ul + g_suf]) * h_suf) : 0.0f;
    float rem0 = ub0;
    rem0 += metal::simd_shuffle_xor(rem0, ushort(1));
    rem0 += metal::simd_shuffle_xor(rem0, ushort(2));
    rem0 += metal::simd_shuffle_xor(rem0, ushort(4));
    float rem1 = ub1;
    rem1 += metal::simd_shuffle_xor(rem1, ushort(1));
    rem1 += metal::simd_shuffle_xor(rem1, ushort(2));
    rem1 += metal::simd_shuffle_xor(rem1, ushort(4));

    const float tau = cauchy_ordered_to_f32(atomic_load_explicit(&meta[0], memory_order_relaxed));
    const float eps0 = 1e-3f + rem0 * 2e-4f;
    const float eps1 = 1e-3f + rem1 * 2e-4f;
    bool alive0 = valid0 && ((acc0 + rem0 + eps0) >= tau);
    bool alive1 = valid1 && ((acc1 + rem1 + eps1) >= tau);

    const uint base_lane = sub_id * 8u;
    uint segs_r0 = 8u;
    uint segs_r1 = 8u;

    // Phase 2: k = 8..15 (independent per-row Q8 weight load skip once pruned!)
    for (uint k = 8u; k < 16u; ++k) {
        if (!metal::simd_any(alive0 || alive1)) {
            break;
        }
        const uint g = tg_order[k];
        const uint src_lane = base_lane + (k - 8u);
        const float uk0 = metal::simd_shuffle(ub0, ushort(src_lane));
        const float uk1 = metal::simd_shuffle(ub1, ushort(src_lane));
        const uint x_base = k * 32u + sub_l * 4u;
        const float4 xf0 = x4[x_base + 0u];
        const float4 xf1 = x4[x_base + 1u];
        const float4 xf2 = x4[x_base + 2u];
        const float4 xf3 = x4[x_base + 3u];

        float d0 = 0.0f;
        float d1 = 0.0f;
        if (alive0) {
            const uint4 v0 = q4_0[g * 8u + sub_l];
            d0 = q8_dot_u32_f4(v0.x, xf0, d0);
            d0 = q8_dot_u32_f4(v0.y, xf1, d0);
            d0 = q8_dot_u32_f4(v0.z, xf2, d0);
            d0 = q8_dot_u32_f4(v0.w, xf3, d0);
            segs_r0 += 1u;
        }
        if (alive1) {
            const uint4 v1 = q4_1[g * 8u + sub_l];
            d1 = q8_dot_u32_f4(v1.x, xf0, d1);
            d1 = q8_dot_u32_f4(v1.y, xf1, d1);
            d1 = q8_dot_u32_f4(v1.z, xf2, d1);
            d1 = q8_dot_u32_f4(v1.w, xf3, d1);
            segs_r1 += 1u;
        }
        d0 += metal::simd_shuffle_xor(d0, ushort(1));
        d0 += metal::simd_shuffle_xor(d0, ushort(2));
        d0 += metal::simd_shuffle_xor(d0, ushort(4));
        d1 += metal::simd_shuffle_xor(d1, ushort(1));
        d1 += metal::simd_shuffle_xor(d1, ushort(2));
        d1 += metal::simd_shuffle_xor(d1, ushort(4));

        if (alive0) {
            acc0 = metal::fma(float(s0[g]), d0, acc0);
            rem0 -= uk0;
            if (acc0 + rem0 + eps0 < tau) {
                alive0 = false;
            }
        }
        if (alive1) {
            acc1 = metal::fma(float(s1[g]), d1, acc1);
            rem1 -= uk1;
            if (acc1 + rem1 + eps1 < tau) {
                alive1 = false;
            }
        }
    }

    if (p.count_segs != 0u && sub_l == 0u) {
        const uint total_s = (valid0 ? segs_r0 : 0u) + (valid1 ? segs_r1 : 0u);
        atomic_fetch_add_explicit(&meta[2], total_s, memory_order_relaxed);
    }

    if (sub_l == 0u) {
        if (alive0 && !metal::isnan(acc0) && (acc0 + eps0 >= tau)) {
            const float e0 = metal::fmax(eps0, 1e-3f + metal::fabs(acc0) * 1e-4f);
            const uint u_lo = cauchy_f32_to_ordered(acc0 - e0);
            const uint u_hi = cauchy_f32_to_ordered(acc0 + e0);
            const uint prev = atomic_fetch_max_explicit(&meta[0], u_lo, memory_order_relaxed);
            if (u_hi >= prev) {
                const uint dst = atomic_fetch_add_explicit(&meta[1], 1u, memory_order_relaxed);
                if (dst < p.max_surv) {
                    surv_id[dst] = row0;
                }
            }
        }
        if (alive1 && !metal::isnan(acc1) && (acc1 + eps1 >= tau)) {
            const float e1 = metal::fmax(eps1, 1e-3f + metal::fabs(acc1) * 1e-4f);
            const uint u_lo = cauchy_f32_to_ordered(acc1 - e1);
            const uint u_hi = cauchy_f32_to_ordered(acc1 + e1);
            const uint prev = atomic_fetch_max_explicit(&meta[0], u_lo, memory_order_relaxed);
            if (u_hi >= prev) {
                const uint dst = atomic_fetch_add_explicit(&meta[1], 1u, memory_order_relaxed);
                if (dst < p.max_surv) {
                    surv_id[dst] = row0 + 1u;
                }
            }
        }
    }
}

// Finalize: re-evaluate every surviving candidate in exact canonical q8_lm_head_t1_shortk order
// and select exact lowest-index-wins argmax -> out_id[0].
// Grid = (1, 1, 1), TG = (256, 1, 1)
kernel void q8_lm_head_cauchy_finalize_s16(
    const device bfloat* x         [[buffer(0)]],
    const device uchar*  q         [[buffer(1)]],
    const device half*   s         [[buffer(2)]],
    const device uint*   meta      [[buffer(3)]],
    const device uint*   surv_id   [[buffer(4)]],
    device uint*         out_id    [[buffer(5)]],
    constant Q8CauchyParams& p     [[buffer(6)]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n_surv = metal::min(meta[1], p.max_surv);
    const uint sub_id = (sg * 4u) + (lane >> 3);
    const uint sub_l  = lane & 7u;
    const uint n_groups = p.N >> 7;
    const uint row_u4 = p.N >> 4;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    float best_v = -INFINITY;
    uint  best_i = 0u;

    for (uint idx = sub_id; idx < n_surv; idx += 32u) {
        const uint row = surv_id[idx];
        const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(row) * ulong(row_u4);
        const device half*  sr = s + ulong(row) * ulong(n_groups);
        float acc = 0.0f;
        for (uint g = 0u; g < n_groups; ++g) {
            const uint u4_idx = g * 8u + sub_l;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = q4[u4_idx];
            float d0 = 0.0f;
            d0 = q8_dot_u32_f4(v0.x, bf4_to_f4(xa.xy), d0);
            d0 = q8_dot_u32_f4(v0.y, bf4_to_f4(xa.zw), d0);
            d0 = q8_dot_u32_f4(v0.z, bf4_to_f4(xc.xy), d0);
            d0 = q8_dot_u32_f4(v0.w, bf4_to_f4(xc.zw), d0);
            acc = metal::fma(float(sr[g]), d0, acc);
        }
        acc += metal::simd_shuffle_xor(acc, ushort(1));
        acc += metal::simd_shuffle_xor(acc, ushort(2));
        acc += metal::simd_shuffle_xor(acc, ushort(4));
        if (sub_l == 0u && cauchy_argmax_better(acc, row, best_v, best_i)) {
            best_v = acc;
            best_i = row;
        }
    }

    threadgroup float sm_v[32];
    threadgroup uint  sm_i[32];
    if (sub_l == 0u) {
        sm_v[sub_id] = best_v;
        sm_i[sub_id] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float sv = sm_v[lane];
        uint  si = sm_i[lane];
        for (ushort off = 16; off > 0; off >>= 1) {
            const float ov = metal::simd_shuffle_down(sv, off);
            const uint  oi = metal::simd_shuffle_down(si, off);
            if (cauchy_argmax_better(ov, oi, sv, si)) {
                sv = ov;
                si = oi;
            }
        }
        if (lane == 0u) {
            out_id[0] = (n_surv > 0u) ? si : 0u;
        }
    }
}

// =============================================================================
// 12. Dedicated Q8 M=1..16 High-Bandwidth Kernels (oxil v0.3.8 architecture,
//     adapted to Pack-of-Pups symmetric Q8 `(q - 127) * s`, group_size = 128)
// =============================================================================

// 2x-rate FP16-pipe SWAR unpack of 8 Q8 weights `(u0, u1)` -> centered `half4(q - 127)` (0-ULP).
static inline void q8_unpack8_half4_swar(uint u0, uint u1, thread half4& wl, thread half4& wh) {
    const half2 bias = half2(1151.0h);
    const half2 a02 = as_type<half2>(( u0        & 0x00FF00FFu) | 0x64006400u) - bias;
    const half2 a13 = as_type<half2>(((u0 >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias;
    const half2 b02 = as_type<half2>(( u1        & 0x00FF00FFu) | 0x64006400u) - bias;
    const half2 b13 = as_type<half2>(((u1 >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias;
    wl = half4(a02.x, a13.x, a02.y, a13.y);
    wh = half4(b02.x, b13.x, b02.y, b13.y);
}

// Row-major 128-bit uint4 -> 4 x half4 FP16-pipe SWAR dequant (`0x64006400u - 1151.0h`, 0 int->float).
static inline void q8_dequant16_row_swar(uint4 qv, half2 sc2, threadgroup half4* dst) {
    const half2 bias = half2(1151.0h);
    {
        const half2 w02 = (as_type<half2>(( qv.x        & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        const half2 w13 = (as_type<half2>(((qv.x >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        dst[0] = half4(w02.x, w13.x, w02.y, w13.y);
    }
    {
        const half2 w02 = (as_type<half2>(( qv.y        & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        const half2 w13 = (as_type<half2>(((qv.y >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        dst[1] = half4(w02.x, w13.x, w02.y, w13.y);
    }
    {
        const half2 w02 = (as_type<half2>(( qv.z        & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        const half2 w13 = (as_type<half2>(((qv.z >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        dst[2] = half4(w02.x, w13.x, w02.y, w13.y);
    }
    {
        const half2 w02 = (as_type<half2>(( qv.w        & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        const half2 w13 = (as_type<half2>(((qv.w >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        dst[3] = half4(w02.x, w13.x, w02.y, w13.y);
    }
}

// 12a. T=1 Narrow-M / Wide-K Q8 GEMV: 32 lanes/row (1024B burst!), 2x uint4 loads, 4 rows/TG, 0 barriers!
// Grid: threadgroups = ((M + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemv_t1_32l1r(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tg_id * 4u + sg;
    if (row >= p.M) {
        return;
    }
    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(row) * ulong(row_u4);
    const device half*  sp = s + ulong(row) * ulong(n_groups);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    float acc = 0.0f;
    for (uint k_base = 0u; k_base < p.N; k_base += 1024u) {
        const uint k_cur = k_base + lane * 32u;
        if (k_cur < p.N) {
            const uint g = k_cur >> 7;
            const uint q_idx = k_cur >> 4;
            const uint x_idx = k_cur >> 3;
            float qsum = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                const uint4 wv = q4[q_idx + h];
                const uint4 xa = x4[x_idx + h * 2u];
                const uint4 xc = x4[x_idx + h * 2u + 1u];
                const float4 v0 = bf4_to_f4(xa.xy);
                const float4 v1 = bf4_to_f4(xa.zw);
                const float4 v2 = bf4_to_f4(xc.xy);
                const float4 v3 = bf4_to_f4(xc.zw);
                const float4 sv = (v0 + v1) + (v2 + v3);
                xsum += (sv.x + sv.y) + (sv.z + sv.w);
                qsum += (metal::dot(float4(as_type<uchar4>(wv.x)), v0) + metal::dot(float4(as_type<uchar4>(wv.y)), v1))
                      + (metal::dot(float4(as_type<uchar4>(wv.z)), v2) + metal::dot(float4(as_type<uchar4>(wv.w)), v3));
            }
            acc = metal::fma(float(sp[g]), metal::fma(-127.0f, xsum, qsum), acc);
        }
    }

    acc = metal::simd_sum(acc);
    if (lane == 0u) {
        y[row] = bfloat(acc);
    }
}

// 12b. T=2 Single-Weight-Read TG-Staged Q8 GEMV: 16 rows/TG, 2x uint4 (256B/row), 2 KB xs[128].
// Requires N % 256 == 0 and B == 2.
// Grid: threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemv_m2_1rq(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint q_id   = lane >> 3;
    const uint q_lane = lane & 7u;
    const uint row    = tg_id * 16u + sg * 4u + q_id;
    const bool ok     = (row < p.M);
    const uint safe_r = ok ? row : 0u;
    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u2 = p.N >> 2;
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(safe_r) * ulong(row_u4) + ulong(q_lane * 2u);
    const device half*  sp = s + ulong(safe_r) * ulong(n_groups);
    const device uint2* x2 = reinterpret_cast<const device uint2*>(x);

    alignas(16) threadgroup float4 xs[128]; // 2,048 B
    threadgroup float xsum_s[16];           // 64 B
    const uint lm  = tid >> 6;  // 0..1
    const uint l4  = tid & 63u;
    const uint lql = l4 >> 3;   // 0..7
    const uint lj2 = l4 & 7u;   // 0..7

    float a0 = 0.0f;
    float a1 = 0.0f;

    for (uint k_base = 0u; k_base < p.N; k_base += 256u) {
        const float4 fv = bf4_to_f4(x2[ulong(lm) * ulong(x_row_u2) + ulong((k_base >> 2) + l4)]);
        xs[lm * 64u + lj2 * 8u + lql] = fv;
        float s4 = (fv.x + fv.y) + (fv.z + fv.w);
        s4 += metal::simd_shuffle_down(s4, ushort(4));
        s4 += metal::simd_shuffle_down(s4, ushort(2));
        s4 += metal::simd_shuffle_down(s4, ushort(1));
        if (lj2 == 0u) {
            xsum_s[lm * 8u + lql] = s4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ok) {
            const uint g = (k_base + q_lane * 32u) >> 7;
            const float sc = float(sp[g]);
            float q0 = 0.0f;
            float q1 = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                const uint4 wv = q4[h];
                const float4 w0 = float4(as_type<uchar4>(wv.x));
                const float4 w1 = float4(as_type<uchar4>(wv.y));
                const float4 w2 = float4(as_type<uchar4>(wv.z));
                const float4 w3 = float4(as_type<uchar4>(wv.w));
                const uint off0 = (h * 4u) * 8u + q_lane;
                q0 += (metal::dot(w0, xs[off0])       + metal::dot(w1, xs[off0 + 8u]))
                    + (metal::dot(w2, xs[off0 + 16u]) + metal::dot(w3, xs[off0 + 24u]));
                q1 += (metal::dot(w0, xs[64u + off0])       + metal::dot(w1, xs[64u + off0 + 8u]))
                    + (metal::dot(w2, xs[64u + off0 + 16u]) + metal::dot(w3, xs[64u + off0 + 24u]));
            }
            a0 = metal::fma(sc, metal::fma(-127.0f, xsum_s[q_lane], q0), a0);
            a1 = metal::fma(sc, metal::fma(-127.0f, xsum_s[8u + q_lane], q1), a1);
        }
        if (k_base + 256u < p.N) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        q4 += 16u;
    }

    if (!ok) {
        return;
    }
    a0 += metal::simd_shuffle_down(a0, ushort(4));
    a0 += metal::simd_shuffle_down(a0, ushort(2));
    a0 += metal::simd_shuffle_down(a0, ushort(1));
    a1 += metal::simd_shuffle_down(a1, ushort(4));
    a1 += metal::simd_shuffle_down(a1, ushort(2));
    a1 += metal::simd_shuffle_down(a1, ushort(1));
    if (q_lane == 0u) {
        y[ulong(row)] = bfloat(a0);
        y[ulong(p.M) + ulong(row)] = bfloat(a1);
    }
}

// 12d. T=2..4 Register-Unrolled Skinny-M Q8 GEMV (1 row/quarter -> 16 rows/TG, 2 KB FP16 x_s,
//      2x-rate FP16-pipe SWAR Q8 unpack, per-32-slice normalized FP16 activations, 0 spill!).
// Requires N % 256 == 0 and 1 <= B <= 4.
// Grid: threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemv_skinny_m4_r1(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B      = p.B;
    const uint q_id   = lane >> 3;
    const uint q_lane = lane & 7u;
    const uint row    = tg_id * 16u + sg * 4u + q_id;
    const bool ok     = (row < p.M);
    const uint safe_r = ok ? row : 0u;
    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u4 = p.N >> 3;
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(safe_r) * ulong(row_u4) + ulong(q_lane * 2u);
    const device half*  sp = s + ulong(safe_r) * ulong(n_groups);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    alignas(16) threadgroup half4 x_s[4 * 64]; // 2,048 B (stride 8B along q_lane -> 0 bank conflicts)
    threadgroup float x_sc_s[4 * 8];           // 128 B
    const uint lm  = tid >> 5;       // 0..3
    const uint lql = (tid >> 2) & 7u; // 0..7
    const uint lj  = tid & 3u;        // 0..3 (8 elems each = 32 elems/slice)

    float4 acc = float4(0.0f);

    for (uint k_base = 0u; k_base < p.N; k_base += 256u) {
        float mx = 0.0f;
        float4 f0 = float4(0.0f), f1 = float4(0.0f);
        if (lm < B) {
            const uint4 xv = x4[ulong(lm) * ulong(x_row_u4) + ulong((k_base >> 3) + lql * 4u + lj)];
            f0 = bf4_to_f4(xv.xy);
            f1 = bf4_to_f4(xv.zw);
            const float4 fm = metal::max(metal::abs(f0), metal::abs(f1));
            mx = metal::max(metal::max(fm.x, fm.y), metal::max(fm.z, fm.w));
        }
        mx = metal::max(mx, metal::simd_shuffle_xor(mx, ushort(1)));
        mx = metal::max(mx, metal::simd_shuffle_xor(mx, ushort(2)));
        const float inv_mx = (mx > 1e-30f) ? (1.0f / mx) : 0.0f;
        x_s[((lj * 4u + lm) * 2u + 0u) * 8u + lql] = half4(f0 * inv_mx);
        x_s[((lj * 4u + lm) * 2u + 1u) * 8u + lql] = half4(f1 * inv_mx);
        if (lj == 0u) {
            x_sc_s[lm * 8u + lql] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ok) {
            const uint g = (k_base + q_lane * 32u) >> 7;
            const float sc0 = float(sp[g]);
            const float4 xsc = float4(
                x_sc_s[0u * 8u + q_lane], x_sc_s[1u * 8u + q_lane],
                x_sc_s[2u * 8u + q_lane], x_sc_s[3u * 8u + q_lane]);
            const uint4 a0 = q4[0];
            const uint4 b0 = q4[1];
            float4 qsum = float4(0.0f);

            #define Q8_SK4_MAC(J, U0, U1) {                                                        \
                half4 _wl, _wh;                                                                    \
                q8_unpack8_half4_swar((U0), (U1), _wl, _wh);                                       \
                const threadgroup half4* _xp = x_s + (J) * 64u + q_lane;                           \
                qsum.x += float(metal::dot(_wl, _xp[0u * 16u]) + metal::dot(_wh, _xp[0u * 16u + 8u])); \
                qsum.y += float(metal::dot(_wl, _xp[1u * 16u]) + metal::dot(_wh, _xp[1u * 16u + 8u])); \
                qsum.z += float(metal::dot(_wl, _xp[2u * 16u]) + metal::dot(_wh, _xp[2u * 16u + 8u])); \
                qsum.w += float(metal::dot(_wl, _xp[3u * 16u]) + metal::dot(_wh, _xp[3u * 16u + 8u])); \
            }
            Q8_SK4_MAC(0u, a0.x, a0.y);
            Q8_SK4_MAC(1u, a0.z, a0.w);
            Q8_SK4_MAC(2u, b0.x, b0.y);
            Q8_SK4_MAC(3u, b0.z, b0.w);
            #undef Q8_SK4_MAC

            acc = metal::fma(sc0 * xsc, qsum, acc);
        }
        if (k_base + 256u < p.N) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        q4 += 16u;
    }

    if (!ok) {
        return;
    }
    acc += metal::simd_shuffle_down(acc, ushort(4));
    acc += metal::simd_shuffle_down(acc, ushort(2));
    acc += metal::simd_shuffle_down(acc, ushort(1));
    if (q_lane == 0u) {
        const ulong ys = ulong(p.M);
        if (B > 0u) y[0ul * ys + ulong(row)] = bfloat(acc.x);
        if (B > 1u) y[1ul * ys + ulong(row)] = bfloat(acc.y);
        if (B > 2u) y[2ul * ys + ulong(row)] = bfloat(acc.z);
        if (B > 3u) y[3ul * ys + ulong(row)] = bfloat(acc.w);
    }
}

// 12d. T=9..16 Hardware MMA `Y^T = W * X^T` (`BM=16, BN=64, BK=64`, single weight read + 2x uint4 + FP16 SWAR).
// Grid: threadgroups = ((M + 63) / 64, (B + 15) / 16, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemm_yt_m16_n64(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint W_STRIDE = 68u;
    constexpr uint X_STRIDE = 16u;
    const uint m_base = tgid.y * 16u;
    const uint r0     = tgid.x * 64u;
    if (m_base >= p.B || r0 >= p.M) {
        return;
    }
    const uint m_lo  = metal::min(16u, p.B - m_base);
    const uint n_sg0 = r0 + sg * 16u;

    alignas(16) threadgroup half sX[64 * X_STRIDE];       // 2,048 B
    alignas(16) threadgroup half sg_w[4 * 16 * W_STRIDE]; // 8,704 B (10,752 B total)
    threadgroup half* my_ws = sg_w + sg * (16u * W_STRIDE);

    const uint xr0   = tid >> 4;         // 0..7
    const uint xc4   = (tid & 15u) * 4u; // 0..60
    const uint r_loc = lane >> 1;        // 0..15
    const uint c32   = lane & 1u;        // 0..1
    const uint out_r = n_sg0 + r_loc;
    const bool ok    = (out_r < p.M);
    const uint safe_r = ok ? out_r : 0u;

    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u2 = p.N >> 2;
    const device uint2* x2_row0 = reinterpret_cast<const device uint2*>(x)
        + ulong(m_base + metal::min(xr0, m_lo - 1u)) * ulong(x_row_u2) + ulong(xc4 >> 2);
    const device uint2* x2_row1 = reinterpret_cast<const device uint2*>(x)
        + ulong(m_base + metal::min(8u + xr0, m_lo - 1u)) * ulong(x_row_u2) + ulong(xc4 >> 2);
    const device uint4* q4_row = reinterpret_cast<const device uint4*>(q)
        + ulong(safe_r) * ulong(row_u4) + ulong(c32 * 2u);
    const device half* s_row = s + ulong(safe_r) * ulong(n_groups);
    threadgroup half4* wd = reinterpret_cast<threadgroup half4*>(my_ws + r_loc * W_STRIDE + c32 * 32u);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
        const half4 h0 = (xr0 < m_lo) ? bf4_u2_to_half4_fast(x2_row0[k0 >> 2]) : half4(0.0h);
        sX[(xc4 + 0u) * X_STRIDE + xr0] = h0.x;
        sX[(xc4 + 1u) * X_STRIDE + xr0] = h0.y;
        sX[(xc4 + 2u) * X_STRIDE + xr0] = h0.z;
        sX[(xc4 + 3u) * X_STRIDE + xr0] = h0.w;

        const half4 h1 = ((8u + xr0) < m_lo) ? bf4_u2_to_half4_fast(x2_row1[k0 >> 2]) : half4(0.0h);
        sX[(xc4 + 0u) * X_STRIDE + 8u + xr0] = h1.x;
        sX[(xc4 + 1u) * X_STRIDE + 8u + xr0] = h1.y;
        sX[(xc4 + 2u) * X_STRIDE + 8u + xr0] = h1.z;
        sX[(xc4 + 3u) * X_STRIDE + 8u + xr0] = h1.w;

        if (ok) {
            const half2 sc2 = half2(s_row[k0 >> 7]);
            const uint qi = k0 >> 4;
            q8_dequant16_row_swar(q4_row[qi + 0u], sc2, wd + 0u);
            q8_dequant16_row_swar(q4_row[qi + 1u], sc2, wd + 4u);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) wd[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            simdgroup_half8x8 xm0, xm1, wm0, wm1;
            simdgroup_load(xm0, sX + c * 8u * X_STRIDE + 0u, ulong(X_STRIDE));
            simdgroup_load(xm1, sX + c * 8u * X_STRIDE + 8u, ulong(X_STRIDE));
            simdgroup_load(wm0, my_ws + c * 8u, ulong(W_STRIDE));
            simdgroup_load(wm1, my_ws + 8u * W_STRIDE + c * 8u, ulong(W_STRIDE));
            simdgroup_multiply_accumulate(acc00, wm0, xm0, acc00);
            simdgroup_multiply_accumulate(acc01, wm0, xm1, acc01);
            simdgroup_multiply_accumulate(acc10, wm1, xm0, acc10);
            simdgroup_multiply_accumulate(acc11, wm1, xm1, acc11);
        }
        if (k0 + 64u < p.N) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
    simdgroup_store(acc00, out_s +   0u, 8ul);
    simdgroup_store(acc01, out_s +  64u, 8ul);
    simdgroup_store(acc10, out_s + 128u, 8ul);
    simdgroup_store(acc11, out_s + 192u, 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64u; e += 32u) {
        const uint ni = e >> 3;
        const uint mj = e & 7u;
        if (mj < m_lo) {
            const ulong row_off = ulong(m_base + mj) * ulong(p.M);
            if (n_sg0 + ni < p.M) {
                y[row_off + ulong(n_sg0 + ni)] = bfloat(out_s[0u + e]);
            }
            if (n_sg0 + 8u + ni < p.M) {
                y[row_off + ulong(n_sg0 + 8u + ni)] = bfloat(out_s[128u + e]);
            }
        }
        if (8u + mj < m_lo) {
            const ulong row_off = ulong(m_base + 8u + mj) * ulong(p.M);
            if (n_sg0 + ni < p.M) {
                y[row_off + ulong(n_sg0 + ni)] = bfloat(out_s[64u + e]);
            }
            if (n_sg0 + 8u + ni < p.M) {
                y[row_off + ulong(n_sg0 + 8u + ni)] = bfloat(out_s[192u + e]);
            }
        }
    }
}

// 12k. T=2..4 Narrow-M Wide-K Q8 GEMV: 32 lanes/row (1024B burst!), 4 rows/TG, 0 barriers, 0 TG SRAM!
// Optimal for narrow M <= 512, wide K >= 2048 (e.g. hc.down [256, 8192] x 81/step -> 64 TGs!).
// Grid: threadgroups = ((M + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemv_m4_32l1r(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tg_id * 4u + sg;
    const uint B   = p.B;
    if (row >= p.M || B == 0u) {
        return;
    }
    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u4 = p.N >> 3;
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(row) * ulong(row_u4);
    const device half*  sp = s + ulong(row) * ulong(n_groups);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const bool has_b2 = (B >= 2u);
    const bool has_b3 = (B >= 3u);
    const bool has_b4 = (B >= 4u);

    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
    for (uint k_base = 0u; k_base < p.N; k_base += 1024u) {
        const uint k_cur = k_base + lane * 32u;
        if (k_cur < p.N) {
            const uint g = k_cur >> 7;
            const uint q_idx = k_cur >> 4;
            const uint x_idx = k_cur >> 3;
            const float sc = float(sp[g]);
            float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                const uint4 wv = q4[q_idx + h];
                const float4 w0 = float4(as_type<uchar4>(wv.x)) - 127.0f;
                const float4 w1 = float4(as_type<uchar4>(wv.y)) - 127.0f;
                const float4 w2 = float4(as_type<uchar4>(wv.z)) - 127.0f;
                const float4 w3 = float4(as_type<uchar4>(wv.w)) - 127.0f;
                const uint xi = x_idx + h * 2u;
                {
                    const uint4 xa = x4[xi];
                    const uint4 xc = x4[xi + 1u];
                    d0 += (metal::dot(w0, bf4_to_f4(xa.xy)) + metal::dot(w1, bf4_to_f4(xa.zw)))
                        + (metal::dot(w2, bf4_to_f4(xc.xy)) + metal::dot(w3, bf4_to_f4(xc.zw)));
                }
                if (has_b2) {
                    const uint4 xa = x4[ulong(x_row_u4) + ulong(xi)];
                    const uint4 xc = x4[ulong(x_row_u4) + ulong(xi + 1u)];
                    d1 += (metal::dot(w0, bf4_to_f4(xa.xy)) + metal::dot(w1, bf4_to_f4(xa.zw)))
                        + (metal::dot(w2, bf4_to_f4(xc.xy)) + metal::dot(w3, bf4_to_f4(xc.zw)));
                }
                if (has_b3) {
                    const uint4 xa = x4[2ul * ulong(x_row_u4) + ulong(xi)];
                    const uint4 xc = x4[2ul * ulong(x_row_u4) + ulong(xi + 1u)];
                    d2 += (metal::dot(w0, bf4_to_f4(xa.xy)) + metal::dot(w1, bf4_to_f4(xa.zw)))
                        + (metal::dot(w2, bf4_to_f4(xc.xy)) + metal::dot(w3, bf4_to_f4(xc.zw)));
                }
                if (has_b4) {
                    const uint4 xa = x4[3ul * ulong(x_row_u4) + ulong(xi)];
                    const uint4 xc = x4[3ul * ulong(x_row_u4) + ulong(xi + 1u)];
                    d3 += (metal::dot(w0, bf4_to_f4(xa.xy)) + metal::dot(w1, bf4_to_f4(xa.zw)))
                        + (metal::dot(w2, bf4_to_f4(xc.xy)) + metal::dot(w3, bf4_to_f4(xc.zw)));
                }
            }
            acc0 = metal::fma(sc, d0, acc0);
            if (has_b2) acc1 = metal::fma(sc, d1, acc1);
            if (has_b3) acc2 = metal::fma(sc, d2, acc2);
            if (has_b4) acc3 = metal::fma(sc, d3, acc3);
        }
    }

    acc0 = metal::simd_sum(acc0);
    if (has_b2) acc1 = metal::simd_sum(acc1);
    if (has_b3) acc2 = metal::simd_sum(acc2);
    if (has_b4) acc3 = metal::simd_sum(acc3);
    if (lane == 0u) {
        const ulong ys = ulong(p.M);
        y[0ul * ys + ulong(row)] = bfloat(acc0);
        if (has_b2) y[1ul * ys + ulong(row)] = bfloat(acc1);
        if (has_b3) y[2ul * ys + ulong(row)] = bfloat(acc2);
        if (has_b4) y[3ul * ys + ulong(row)] = bfloat(acc3);
    }
}

// 12f. T=5..8 Narrow-M Split-K Hardware MMA `Y^T = W * X^T` (`BM=8, BN=8, WK=4, BK_TG=256`, TG=128).
// ZERO threadgroup_barriers inside the entire K-loop! 4x more TGs for narrow M <= 512 (hc.down [256, 8192])!
// Grid: threadgroups = ((M + 7) / 8, (B + 7) / 8, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemm_yt_m8_n8_wk4(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint W_STRIDE = 68u;
    constexpr uint X_STRIDE = 8u;
    const uint m_base = tgid.y * 8u;
    const uint r0     = tgid.x * 8u;
    if (m_base >= p.B || r0 >= p.M) {
        return;
    }
    const uint m_lo = metal::min(8u, p.B - m_base);

    alignas(16) threadgroup half sg_x[4 * 64 * X_STRIDE]; // 4,096 B (SG-private)
    alignas(16) threadgroup half sg_w[4 * 8 * W_STRIDE];  // 4,352 B (SG-private)
    threadgroup half* my_xs = sg_x + sg * (64u * X_STRIDE);
    threadgroup half* my_ws = sg_w + sg * (8u * W_STRIDE);

    const uint xr    = lane >> 2; // 0..7 (token)
    const uint xk16  = (lane & 3u) * 16u; // 0, 16, 32, 48
    const uint r_loc = lane >> 2; // 0..7 (row)
    const uint c16   = lane & 3u; // 0..3 (16 weights = 1 uint4)
    const uint out_r = r0 + r_loc;
    const bool ok    = (out_r < p.M);
    const uint safe_r = ok ? out_r : 0u;

    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u4 = p.N >> 3;
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(m_base + metal::min(xr, m_lo - 1u)) * ulong(x_row_u4) + ulong((lane & 3u) * 2u);
    const device uint4* q4_row = reinterpret_cast<const device uint4*>(q)
        + ulong(safe_r) * ulong(row_u4) + ulong(c16);
    const device half* s_row = s + ulong(safe_r) * ulong(n_groups);
    threadgroup half4* wd = reinterpret_cast<threadgroup half4*>(my_ws + r_loc * W_STRIDE + c16 * 16u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k_tg = 0u; k_tg < p.N; k_tg += 256u) {
        const uint k0 = k_tg + sg * 64u;
        if (k0 < p.N) {
            if (xr < m_lo) {
                const uint xi = k0 >> 3;
                const uint4 xv0 = x4_row[xi + 0u];
                const uint4 xv1 = x4_row[xi + 1u];
                const half4 h0 = bf4_u2_to_half4_fast(xv0.xy);
                const half4 h1 = bf4_u2_to_half4_fast(xv0.zw);
                const half4 h2 = bf4_u2_to_half4_fast(xv1.xy);
                const half4 h3 = bf4_u2_to_half4_fast(xv1.zw);
                my_xs[(xk16 +  0u) * X_STRIDE + xr] = h0.x;
                my_xs[(xk16 +  1u) * X_STRIDE + xr] = h0.y;
                my_xs[(xk16 +  2u) * X_STRIDE + xr] = h0.z;
                my_xs[(xk16 +  3u) * X_STRIDE + xr] = h0.w;
                my_xs[(xk16 +  4u) * X_STRIDE + xr] = h1.x;
                my_xs[(xk16 +  5u) * X_STRIDE + xr] = h1.y;
                my_xs[(xk16 +  6u) * X_STRIDE + xr] = h1.z;
                my_xs[(xk16 +  7u) * X_STRIDE + xr] = h1.w;
                my_xs[(xk16 +  8u) * X_STRIDE + xr] = h2.x;
                my_xs[(xk16 +  9u) * X_STRIDE + xr] = h2.y;
                my_xs[(xk16 + 10u) * X_STRIDE + xr] = h2.z;
                my_xs[(xk16 + 11u) * X_STRIDE + xr] = h2.w;
                my_xs[(xk16 + 12u) * X_STRIDE + xr] = h3.x;
                my_xs[(xk16 + 13u) * X_STRIDE + xr] = h3.y;
                my_xs[(xk16 + 14u) * X_STRIDE + xr] = h3.z;
                my_xs[(xk16 + 15u) * X_STRIDE + xr] = h3.w;
            } else {
                #pragma unroll
                for (uint i = 0u; i < 16u; ++i) {
                    my_xs[(xk16 + i) * X_STRIDE + xr] = half(0.0h);
                }
            }

            if (ok) {
                const half2 sc2 = half2(s_row[k0 >> 7]);
                q8_dequant16_row_swar(q4_row[k0 >> 4], sc2, wd);
            } else {
                wd[0] = half4(0.0h); wd[1] = half4(0.0h);
                wd[2] = half4(0.0h); wd[3] = half4(0.0h);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                simdgroup_half8x8 xm, wm;
                simdgroup_load(xm, my_xs + c * 8u * X_STRIDE, ulong(X_STRIDE));
                simdgroup_load(wm, my_ws + c * 8u, ulong(W_STRIDE));
                simdgroup_multiply_accumulate(acc0, wm, xm, acc0);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* red = reinterpret_cast<threadgroup float*>(sg_w);
    simdgroup_store(acc0, red + sg * 64u, 8ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        for (uint e = lane; e < 64u; e += 32u) {
            const uint ni = e >> 3;
            const uint mj = e & 7u;
            if (mj < m_lo && (r0 + ni) < p.M) {
                const float sum = red[e] + red[64u + e] + red[128u + e] + red[192u + e];
                y[ulong(m_base + mj) * ulong(p.M) + ulong(r0 + ni)] = bfloat(sum);
            }
        }
    }
}

// 12n. T=2..4 FP32-Output LM Head Skinny-M Q8 GEMV (16 rows/TG, 2 KB FP16 x_s, FP16 SWAR unpack).
// Grid: threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_lm_head_skinny_m4_r1(
    const device bfloat* x      [[buffer(0)]],
    const device uchar*  q      [[buffer(1)]],
    const device half*   s      [[buffer(2)]],
    device float*        logits [[buffer(3)]],
    constant Q8GemvParams& p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B      = p.B;
    const uint q_id   = lane >> 3;
    const uint q_lane = lane & 7u;
    const uint row    = tg_id * 16u + sg * 4u + q_id;
    const bool ok     = (row < p.M);
    const uint safe_r = ok ? row : 0u;
    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u4 = p.N >> 3;
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(safe_r) * ulong(row_u4) + ulong(q_lane * 2u);
    const device half*  sp = s + ulong(safe_r) * ulong(n_groups);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    alignas(16) threadgroup half4 x_s[4 * 64];
    threadgroup float x_sc_s[4 * 8];
    const uint lm  = tid >> 5;
    const uint lql = (tid >> 2) & 7u;
    const uint lj  = tid & 3u;

    float4 acc = float4(0.0f);

    for (uint k_base = 0u; k_base < p.N; k_base += 256u) {
        float mx = 0.0f;
        float4 f0 = float4(0.0f), f1 = float4(0.0f);
        if (lm < B) {
            const uint4 xv = x4[ulong(lm) * ulong(x_row_u4) + ulong((k_base >> 3) + lql * 4u + lj)];
            f0 = bf4_to_f4(xv.xy);
            f1 = bf4_to_f4(xv.zw);
            const float4 fm = metal::max(metal::abs(f0), metal::abs(f1));
            mx = metal::max(metal::max(fm.x, fm.y), metal::max(fm.z, fm.w));
        }
        mx = metal::max(mx, metal::simd_shuffle_xor(mx, ushort(1)));
        mx = metal::max(mx, metal::simd_shuffle_xor(mx, ushort(2)));
        const float inv_mx = (mx > 1e-30f) ? (1.0f / mx) : 0.0f;
        x_s[((lj * 4u + lm) * 2u + 0u) * 8u + lql] = half4(f0 * inv_mx);
        x_s[((lj * 4u + lm) * 2u + 1u) * 8u + lql] = half4(f1 * inv_mx);
        if (lj == 0u) {
            x_sc_s[lm * 8u + lql] = mx;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (ok) {
            const uint g = (k_base + q_lane * 32u) >> 7;
            const float sc0 = float(sp[g]);
            const float4 xsc = float4(
                x_sc_s[0u * 8u + q_lane], x_sc_s[1u * 8u + q_lane],
                x_sc_s[2u * 8u + q_lane], x_sc_s[3u * 8u + q_lane]);
            const uint4 a0 = q4[0];
            const uint4 b0 = q4[1];
            float4 qsum = float4(0.0f);

            #define Q8_LMSK4_MAC(J, U0, U1) {                                                      \
                half4 _wl, _wh;                                                                    \
                q8_unpack8_half4_swar((U0), (U1), _wl, _wh);                                       \
                const threadgroup half4* _xp = x_s + (J) * 64u + q_lane;                           \
                qsum.x += float(metal::dot(_wl, _xp[0u * 16u]) + metal::dot(_wh, _xp[0u * 16u + 8u])); \
                qsum.y += float(metal::dot(_wl, _xp[1u * 16u]) + metal::dot(_wh, _xp[1u * 16u + 8u])); \
                qsum.z += float(metal::dot(_wl, _xp[2u * 16u]) + metal::dot(_wh, _xp[2u * 16u + 8u])); \
                qsum.w += float(metal::dot(_wl, _xp[3u * 16u]) + metal::dot(_wh, _xp[3u * 16u + 8u])); \
            }
            Q8_LMSK4_MAC(0u, a0.x, a0.y);
            Q8_LMSK4_MAC(1u, a0.z, a0.w);
            Q8_LMSK4_MAC(2u, b0.x, b0.y);
            Q8_LMSK4_MAC(3u, b0.z, b0.w);
            #undef Q8_LMSK4_MAC

            acc = metal::fma(sc0 * xsc, qsum, acc);
        }
        if (k_base + 256u < p.N) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
        q4 += 16u;
    }

    if (!ok) {
        return;
    }
    acc += metal::simd_shuffle_down(acc, ushort(4));
    acc += metal::simd_shuffle_down(acc, ushort(2));
    acc += metal::simd_shuffle_down(acc, ushort(1));
    if (q_lane == 0u) {
        const ulong ys = ulong(p.M);
        if (B > 0u) logits[0ul * ys + ulong(row)] = acc.x;
        if (B > 1u) logits[1ul * ys + ulong(row)] = acc.y;
        if (B > 2u) logits[2ul * ys + ulong(row)] = acc.z;
        if (B > 3u) logits[3ul * ys + ulong(row)] = acc.w;
    }
}

// 12o. Single-Simdgroup Register-Prefetched Zero-Barrier Q8 AMX GEMV (B=2..8, annul PR #286).
//      1 SG/TG (TG=32), 8 output rows/TG, BK=64, 2,304 B (2.25 KB) TG SRAM,
//      ZERO cross-SG threadgroup_barrier (simdgroup_barrier only!), FP16-pipe SWAR
//      Q8 dequant + register-prefetched K-loop overlapping device loads with AMX.
// Grid: threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void q8_gemv_1sg_smallb(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B  = p.B;
    const uint r0 = tg_id * 8u;
    if (r0 >= p.M || B == 0u || p.N == 0u) {
        return;
    }

    // 2,304 B total TG SRAM (1,152 B sX + 1,152 B sW; disjoint 256 B c_out epilogue).
    // Stride 72 halfs = 144 B (odd multiple of 16 B -> 0 bank conflicts on Apple G13+).
    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[8 * 72]; // 1,152 B ([8 tokens][64 K])
            alignas(16) half sW[8 * 72]; // 1,152 B ([8 rows][64 K])
        } tiles;
        alignas(16) float c_out[64];     //   256 B (disjoint epilogue staging)
    } smem;
    threadgroup half* sX = smem.tiles.sX;
    threadgroup half* sW = smem.tiles.sW;

    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u4 = p.N >> 3;

    // 32 lanes = 8 rows x 4 chunks of 16 elements = 64 K per step.
    const uint loc_r = lane >> 2;  // 0..7 (token for sX, output row for sW)
    const uint loc_c = lane & 3u;  // 0..3 (16 elems each -> 64 K)
    const uint out_r = r0 + loc_r;
    const bool w_ok  = (out_r < p.M);

    const device uint4* q4_row = reinterpret_cast<const device uint4*>(q)
        + ulong(w_ok ? out_r : 0u) * ulong(row_u4) + ulong(loc_c);
    const device half* s_row = s + ulong(w_ok ? out_r : 0u) * ulong(n_groups);
    const device uint4* x4_base = reinterpret_cast<const device uint4*>(x);

    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + loc_r * 72u + loc_c * 16u);
    threadgroup half4* sw_dst = reinterpret_cast<threadgroup half4*>(sW + loc_r * 72u + loc_c * 16u);

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb   = metal::min(8u, B - b0);
        const bool x_ok = (loc_r < nb);
        const device uint4* x4_row = x4_base
            + ulong(b0 + (x_ok ? loc_r : 0u)) * ulong(x_row_u4) + ulong(loc_c * 2u);

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        // Zero OOB rows once per b0 chunk (never overwritten inside the K-loop).
        if (!x_ok) {
            sx_dst[0] = half4(0.0h);
            sx_dst[1] = half4(0.0h);
            sx_dst[2] = half4(0.0h);
            sx_dst[3] = half4(0.0h);
        }
        if (!w_ok) {
            sw_dst[0] = half4(0.0h);
            sw_dst[1] = half4(0.0h);
            sw_dst[2] = half4(0.0h);
            sw_dst[3] = half4(0.0h);
        }

        // Register prefetch k0 = 0 before entering the K-loop.
        uint4 pf_x0 = x_ok ? x4_row[0] : uint4(0u);
        uint4 pf_x1 = x_ok ? x4_row[1] : uint4(0u);
        uint4 pf_q  = w_ok ? q4_row[0] : uint4(0u);
        half  pf_s  = w_ok ? s_row[0]  : half(0.0h);

        for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
            // Stage current tile from prefetch registers -> TG SRAM (all 64-bit half4 stores).
            if (x_ok) {
                sx_dst[0] = bf4_u2_to_half4_fast(pf_x0.xy);
                sx_dst[1] = bf4_u2_to_half4_fast(pf_x0.zw);
                sx_dst[2] = bf4_u2_to_half4_fast(pf_x1.xy);
                sx_dst[3] = bf4_u2_to_half4_fast(pf_x1.zw);
            }
            if (w_ok) {
                q8_dequant16_row_swar(pf_q, half2(pf_s), sw_dst);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // Issue next K-tile device loads into registers BEFORE AMX MMA so DRAM/L2
            // latency overlaps with the 8 simdgroup_multiply_accumulate instructions.
            const uint k_next = k0 + 64u;
            if (k_next < p.N) {
                if (x_ok) {
                    const uint xi = k_next >> 3;
                    pf_x0 = x4_row[xi + 0u];
                    pf_x1 = x4_row[xi + 1u];
                }
                if (w_ok) {
                    pf_q = q4_row[k_next >> 4];
                    pf_s = s_row[k_next >> 7];
                }
            }

            #pragma unroll
            for (uint c = 0u; c < 8u; ++c) {
                simdgroup_half8x8 A, Bmat;
                simdgroup_load(A, sX + c * 8u, 72ul);
                simdgroup_load(Bmat, sW + c * 8u, 72ul, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C, A, Bmat, C);
            }
            if (k_next < p.N) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C, smem.c_out, 8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        #pragma unroll
        for (uint i = 0u; i < 2u; ++i) {
            const uint idx = i * 32u + lane;
            const uint b = idx >> 3;
            const uint r = idx & 7u;
            if (b < nb && (r0 + r) < p.M) {
                y[ulong(b0 + b) * ulong(p.M) + ulong(r0 + r)] = bfloat(smem.c_out[idx]);
            }
        }
        if (b0 + 8u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#if __METAL_VERSION__ >= 320
// =============================================================================
// 13. Apple9+ / M4+ (arch_gen >= 16) 0-ULP FP16-Pipe Q8 Unpack + BF16 HW MMA
//     Zero bf16->half activation clamping; 2x-rate FP16-pipe Q8 decode (`0x64006400u - 1151.0h`).
//     Runtime-gated strictly to `arch_gen >= 16` (M4+) in `src/model.rs`.
// =============================================================================

static inline void q8_dequant16_row_bf16_fp16pipe(uint4 qv, half2 sc2, threadgroup bfloat4* dst) {
    const half2 bias = half2(1151.0h);
    {
        const half2 w02 = (as_type<half2>(( qv.x        & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        const half2 w13 = (as_type<half2>(((qv.x >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        dst[0] = bfloat4(bfloat(w02.x), bfloat(w13.x), bfloat(w02.y), bfloat(w13.y));
    }
    {
        const half2 w02 = (as_type<half2>(( qv.y        & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        const half2 w13 = (as_type<half2>(((qv.y >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        dst[1] = bfloat4(bfloat(w02.x), bfloat(w13.x), bfloat(w02.y), bfloat(w13.y));
    }
    {
        const half2 w02 = (as_type<half2>(( qv.z        & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        const half2 w13 = (as_type<half2>(((qv.z >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        dst[2] = bfloat4(bfloat(w02.x), bfloat(w13.x), bfloat(w02.y), bfloat(w13.y));
    }
    {
        const half2 w02 = (as_type<half2>(( qv.w        & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        const half2 w13 = (as_type<half2>(((qv.w >> 8u) & 0x00FF00FFu) | 0x64006400u) - bias) * sc2;
        dst[3] = bfloat4(bfloat(w02.x), bfloat(w13.x), bfloat(w02.y), bfloat(w13.y));
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemm_yt_m8_n64_bf16(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint W_STRIDE = 68u;
    constexpr uint X_STRIDE = 8u;
    const uint m_base = tgid.y * 8u;
    const uint r0     = tgid.x * 64u;
    if (m_base >= p.B || r0 >= p.M) {
        return;
    }
    const uint m_lo  = metal::min(8u, p.B - m_base);
    const uint n_sg0 = r0 + sg * 16u;

    alignas(16) threadgroup bfloat sX[64 * X_STRIDE];
    alignas(16) threadgroup bfloat sg_w[4 * 16 * W_STRIDE];
    threadgroup bfloat* my_ws = sg_w + sg * (16u * W_STRIDE);

    const uint xr    = tid >> 4;
    const uint xc4   = (tid & 15u) * 4u;
    const uint r_loc = lane >> 1;
    const uint c32   = lane & 1u;
    const uint out_r = n_sg0 + r_loc;
    const bool ok    = (out_r < p.M);
    const uint safe_r = ok ? out_r : 0u;

    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u2 = p.N >> 2;
    const device bfloat4* x4_row = reinterpret_cast<const device bfloat4*>(x)
        + ulong(m_base + metal::min(xr, m_lo - 1u)) * ulong(x_row_u2) + ulong(xc4 >> 2);
    const device uint4* q4_row = reinterpret_cast<const device uint4*>(q)
        + ulong(safe_r) * ulong(row_u4) + ulong(c32 * 2u);
    const device half* s_row = s + ulong(safe_r) * ulong(n_groups);
    threadgroup bfloat4* wd = reinterpret_cast<threadgroup bfloat4*>(my_ws + r_loc * W_STRIDE + c32 * 32u);

    simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
        const bfloat4 h = (xr < m_lo) ? x4_row[k0 >> 2] : bfloat4(0.0bf);
        sX[(xc4 + 0u) * X_STRIDE + xr] = h.x;
        sX[(xc4 + 1u) * X_STRIDE + xr] = h.y;
        sX[(xc4 + 2u) * X_STRIDE + xr] = h.z;
        sX[(xc4 + 3u) * X_STRIDE + xr] = h.w;

        if (ok) {
            const half2 sc2 = half2(s_row[k0 >> 7]);
            const uint qi = k0 >> 4;
            q8_dequant16_row_bf16_fp16pipe(q4_row[qi + 0u], sc2, wd + 0u);
            q8_dequant16_row_bf16_fp16pipe(q4_row[qi + 1u], sc2, wd + 4u);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) wd[i] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            simdgroup_bfloat8x8 xm, wm0, wm1;
            simdgroup_load(xm, sX + c * 8u * X_STRIDE, ulong(X_STRIDE));
            simdgroup_load(wm0, my_ws + c * 8u, ulong(W_STRIDE));
            simdgroup_load(wm1, my_ws + 8u * W_STRIDE + c * 8u, ulong(W_STRIDE));
            simdgroup_multiply_accumulate(acc0, wm0, xm, acc0);
            simdgroup_multiply_accumulate(acc1, wm1, xm, acc1);
        }
        if (k0 + 64u < p.N) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
    simdgroup_store(acc0, out_s + 0u, 8ul);
    simdgroup_store(acc1, out_s + 64u, 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64u; e += 32u) {
        const uint ni = e >> 3;
        const uint mj = e & 7u;
        if (mj < m_lo) {
            const ulong row_off = ulong(m_base + mj) * ulong(p.M);
            if (n_sg0 + ni < p.M) {
                y[row_off + ulong(n_sg0 + ni)] = bfloat(out_s[e]);
            }
            if (n_sg0 + 8u + ni < p.M) {
                y[row_off + ulong(n_sg0 + 8u + ni)] = bfloat(out_s[64u + e]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemm_yt_m16_n64_bf16(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint W_STRIDE = 68u;
    constexpr uint X_STRIDE = 16u;
    const uint m_base = tgid.y * 16u;
    const uint r0     = tgid.x * 64u;
    if (m_base >= p.B || r0 >= p.M) {
        return;
    }
    const uint m_lo  = metal::min(16u, p.B - m_base);
    const uint n_sg0 = r0 + sg * 16u;

    alignas(16) threadgroup bfloat sX[64 * X_STRIDE];
    alignas(16) threadgroup bfloat sg_w[4 * 16 * W_STRIDE];
    threadgroup bfloat* my_ws = sg_w + sg * (16u * W_STRIDE);

    const uint xr0   = tid >> 4;
    const uint xc4   = (tid & 15u) * 4u;
    const uint r_loc = lane >> 1;
    const uint c32   = lane & 1u;
    const uint out_r = n_sg0 + r_loc;
    const bool ok    = (out_r < p.M);
    const uint safe_r = ok ? out_r : 0u;

    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u2 = p.N >> 2;
    const device bfloat4* x4_row0 = reinterpret_cast<const device bfloat4*>(x)
        + ulong(m_base + metal::min(xr0, m_lo - 1u)) * ulong(x_row_u2) + ulong(xc4 >> 2);
    const device bfloat4* x4_row1 = reinterpret_cast<const device bfloat4*>(x)
        + ulong(m_base + metal::min(8u + xr0, m_lo - 1u)) * ulong(x_row_u2) + ulong(xc4 >> 2);
    const device uint4* q4_row = reinterpret_cast<const device uint4*>(q)
        + ulong(safe_r) * ulong(row_u4) + ulong(c32 * 2u);
    const device half* s_row = s + ulong(safe_r) * ulong(n_groups);
    threadgroup bfloat4* wd = reinterpret_cast<threadgroup bfloat4*>(my_ws + r_loc * W_STRIDE + c32 * 32u);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
        const bfloat4 h0 = (xr0 < m_lo) ? x4_row0[k0 >> 2] : bfloat4(0.0bf);
        sX[(xc4 + 0u) * X_STRIDE + xr0] = h0.x;
        sX[(xc4 + 1u) * X_STRIDE + xr0] = h0.y;
        sX[(xc4 + 2u) * X_STRIDE + xr0] = h0.z;
        sX[(xc4 + 3u) * X_STRIDE + xr0] = h0.w;

        const bfloat4 h1 = ((8u + xr0) < m_lo) ? x4_row1[k0 >> 2] : bfloat4(0.0bf);
        sX[(xc4 + 0u) * X_STRIDE + 8u + xr0] = h1.x;
        sX[(xc4 + 1u) * X_STRIDE + 8u + xr0] = h1.y;
        sX[(xc4 + 2u) * X_STRIDE + 8u + xr0] = h1.z;
        sX[(xc4 + 3u) * X_STRIDE + 8u + xr0] = h1.w;

        if (ok) {
            const half2 sc2 = half2(s_row[k0 >> 7]);
            const uint qi = k0 >> 4;
            q8_dequant16_row_bf16_fp16pipe(q4_row[qi + 0u], sc2, wd + 0u);
            q8_dequant16_row_bf16_fp16pipe(q4_row[qi + 1u], sc2, wd + 4u);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) wd[i] = bfloat4(0.0bf);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint c = 0u; c < 8u; ++c) {
            simdgroup_bfloat8x8 xm0, xm1, wm0, wm1;
            simdgroup_load(xm0, sX + c * 8u * X_STRIDE + 0u, ulong(X_STRIDE));
            simdgroup_load(xm1, sX + c * 8u * X_STRIDE + 8u, ulong(X_STRIDE));
            simdgroup_load(wm0, my_ws + c * 8u, ulong(W_STRIDE));
            simdgroup_load(wm1, my_ws + 8u * W_STRIDE + c * 8u, ulong(W_STRIDE));
            simdgroup_multiply_accumulate(acc00, wm0, xm0, acc00);
            simdgroup_multiply_accumulate(acc01, wm0, xm1, acc01);
            simdgroup_multiply_accumulate(acc10, wm1, xm0, acc10);
            simdgroup_multiply_accumulate(acc11, wm1, xm1, acc11);
        }
        if (k0 + 64u < p.N) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    simdgroup_barrier(mem_flags::mem_threadgroup);
    threadgroup float* out_s = reinterpret_cast<threadgroup float*>(my_ws);
    simdgroup_store(acc00, out_s +   0u, 8ul);
    simdgroup_store(acc01, out_s +  64u, 8ul);
    simdgroup_store(acc10, out_s + 128u, 8ul);
    simdgroup_store(acc11, out_s + 192u, 8ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    for (uint e = lane; e < 64u; e += 32u) {
        const uint ni = e >> 3;
        const uint mj = e & 7u;
        if (mj < m_lo) {
            const ulong row_off = ulong(m_base + mj) * ulong(p.M);
            if (n_sg0 + ni < p.M) {
                y[row_off + ulong(n_sg0 + ni)] = bfloat(out_s[0u + e]);
            }
            if (n_sg0 + 8u + ni < p.M) {
                y[row_off + ulong(n_sg0 + 8u + ni)] = bfloat(out_s[128u + e]);
            }
        }
        if (8u + mj < m_lo) {
            const ulong row_off = ulong(m_base + 8u + mj) * ulong(p.M);
            if (n_sg0 + ni < p.M) {
                y[row_off + ulong(n_sg0 + ni)] = bfloat(out_s[64u + e]);
            }
            if (n_sg0 + 8u + ni < p.M) {
                y[row_off + ulong(n_sg0 + 8u + ni)] = bfloat(out_s[192u + e]);
            }
        }
    }
}
#endif // __METAL_VERSION__ >= 320

// =============================================================================
// 13. Opt-In Non-Temporal Streaming-Weight T=1 Q8 GEMV & LM-Head Kernels
//     (`PEWTER_NONTEMPORAL_LOADS=1`, `trymirai/uzu` Apple GPU cache-control)
//     Streams single-use Q8 weights & scales via `__builtin_nontemporal_load`
//     while keeping activations `x` cached in L1/L2 (0-ULP bit-exact!).
// =============================================================================

// Grid: threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemv_t1_nt(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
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
    const uint row_u4 = p.N >> 4;
    const uint row_u32 = p.N >> 2;
    const uint grp_in_iter = lane >> 3;

    const device uint4* q4_0 = reinterpret_cast<const device uint4*>(q) + ulong(row0) * ulong(row_u4);
    const device uint4* q4_1 = q4_0 + ulong(row_u4);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s0 + ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (has_r1) {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint u4_idx = ch * 32u + lane;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = __builtin_nontemporal_load(q4_0 + u4_idx);
            const uint4 v1 = __builtin_nontemporal_load(q4_1 + u4_idx);
            const float sc0 = float(__builtin_nontemporal_load(s0 + g));
            const float sc1 = float(__builtin_nontemporal_load(s1 + g));

            float d0 = 0.0f;
            float d1 = 0.0f;
            {
                const float4 xf = bf4_to_f4(xa.xy);
                d0 = q8_dot_u32_f4(v0.x, xf, d0);
                d1 = q8_dot_u32_f4(v1.x, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xa.zw);
                d0 = q8_dot_u32_f4(v0.y, xf, d0);
                d1 = q8_dot_u32_f4(v1.y, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.xy);
                d0 = q8_dot_u32_f4(v0.z, xf, d0);
                d1 = q8_dot_u32_f4(v1.z, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.zw);
                d0 = q8_dot_u32_f4(v0.w, xf, d0);
                d1 = q8_dot_u32_f4(v1.w, xf, d1);
            }
            acc0 = metal::fma(sc0, d0, acc0);
            acc1 = metal::fma(sc1, d1, acc1);
        }
    } else {
        for (uint ch = 0u; ch < n_chunks512; ++ch) {
            const uint g = ch * 4u + grp_in_iter;
            const uint u4_idx = ch * 32u + lane;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = __builtin_nontemporal_load(q4_0 + u4_idx);
            float d0 = 0.0f;
            d0 = q8_dot_u32_f4(v0.x, bf4_to_f4(xa.xy), d0);
            d0 = q8_dot_u32_f4(v0.y, bf4_to_f4(xa.zw), d0);
            d0 = q8_dot_u32_f4(v0.z, bf4_to_f4(xc.xy), d0);
            d0 = q8_dot_u32_f4(v0.w, bf4_to_f4(xc.zw), d0);
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), d0, acc0);
        }
    }

    const uint g_rem_start = n_chunks512 * 4u;
    if (g_rem_start < n_groups) {
        const device uint* q1_0 = reinterpret_cast<const device uint*>(q) + ulong(row0) * ulong(row_u32);
        const device uint* q1_1 = q1_0 + ulong(row_u32);
        const device uint2* x2  = reinterpret_cast<const device uint2*>(x);
        for (uint g = g_rem_start; g < n_groups; ++g) {
            const uint idx = g * 32u + lane;
            const float4 xf = bf4_to_f4(x2[idx]);
            const float d0 = q8_dot_u32_f4(__builtin_nontemporal_load(q1_0 + idx), xf, 0.0f);
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), d0, acc0);
            if (has_r1) {
                const float d1 = q8_dot_u32_f4(__builtin_nontemporal_load(q1_1 + idx), xf, 0.0f);
                acc1 = metal::fma(float(__builtin_nontemporal_load(s1 + g)), d1, acc1);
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

// Grid: threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void q8_gemv_t1_shortk_nt(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row0 = (tg_id * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint row_u4 = p.N >> 4;

    const device uint4* q4_0 = reinterpret_cast<const device uint4*>(q) + ulong(row0) * ulong(row_u4);
    const device uint4* q4_1 = q4_0 + ulong(row_u4);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s0 + ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    if (has_r1) {
        for (uint g = 0u; g < n_groups; ++g) {
            const uint u4_idx = g * 8u + sub_l;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = __builtin_nontemporal_load(q4_0 + u4_idx);
            const uint4 v1 = __builtin_nontemporal_load(q4_1 + u4_idx);
            float d0 = 0.0f;
            float d1 = 0.0f;
            {
                const float4 xf = bf4_to_f4(xa.xy);
                d0 = q8_dot_u32_f4(v0.x, xf, d0);
                d1 = q8_dot_u32_f4(v1.x, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xa.zw);
                d0 = q8_dot_u32_f4(v0.y, xf, d0);
                d1 = q8_dot_u32_f4(v1.y, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.xy);
                d0 = q8_dot_u32_f4(v0.z, xf, d0);
                d1 = q8_dot_u32_f4(v1.z, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.zw);
                d0 = q8_dot_u32_f4(v0.w, xf, d0);
                d1 = q8_dot_u32_f4(v1.w, xf, d1);
            }
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), d0, acc0);
            acc1 = metal::fma(float(__builtin_nontemporal_load(s1 + g)), d1, acc1);
        }
    } else {
        for (uint g = 0u; g < n_groups; ++g) {
            const uint u4_idx = g * 8u + sub_l;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = __builtin_nontemporal_load(q4_0 + u4_idx);
            float d0 = 0.0f;
            d0 = q8_dot_u32_f4(v0.x, bf4_to_f4(xa.xy), d0);
            d0 = q8_dot_u32_f4(v0.y, bf4_to_f4(xa.zw), d0);
            d0 = q8_dot_u32_f4(v0.z, bf4_to_f4(xc.xy), d0);
            d0 = q8_dot_u32_f4(v0.w, bf4_to_f4(xc.zw), d0);
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), d0, acc0);
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    if (has_r1) {
        acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
    }
    if (sub_l == 0u) {
        y[row0] = bfloat(acc0);
        if (has_r1) {
            y[row0 + 1u] = bfloat(acc1);
        }
    }
}

// Grid: threadgroups = ((M + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemv_t1_32l1r_nt(
    const device bfloat* x  [[buffer(0)]],
    const device uchar*  q  [[buffer(1)]],
    const device half*   s  [[buffer(2)]],
    device bfloat*       y  [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row = tg_id * 4u + sg;
    if (row >= p.M) {
        return;
    }
    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q) + ulong(row) * ulong(row_u4);
    const device half*  sp = s + ulong(row) * ulong(n_groups);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    float acc = 0.0f;
    for (uint k_base = 0u; k_base < p.N; k_base += 1024u) {
        const uint k_cur = k_base + lane * 32u;
        if (k_cur < p.N) {
            const uint g = k_cur >> 7;
            const uint q_idx = k_cur >> 4;
            const uint x_idx = k_cur >> 3;
            float qsum = 0.0f;
            float xsum = 0.0f;
            #pragma unroll
            for (uint h = 0u; h < 2u; ++h) {
                const uint4 wv = __builtin_nontemporal_load(q4 + q_idx + h);
                const uint4 xa = x4[x_idx + h * 2u];
                const uint4 xc = x4[x_idx + h * 2u + 1u];
                const float4 v0 = bf4_to_f4(xa.xy);
                const float4 v1 = bf4_to_f4(xa.zw);
                const float4 v2 = bf4_to_f4(xc.xy);
                const float4 v3 = bf4_to_f4(xc.zw);
                const float4 sv = (v0 + v1) + (v2 + v3);
                xsum += (sv.x + sv.y) + (sv.z + sv.w);
                qsum += (metal::dot(float4(as_type<uchar4>(wv.x)), v0) + metal::dot(float4(as_type<uchar4>(wv.y)), v1))
                      + (metal::dot(float4(as_type<uchar4>(wv.z)), v2) + metal::dot(float4(as_type<uchar4>(wv.w)), v3));
            }
            acc = metal::fma(float(__builtin_nontemporal_load(sp + g)), metal::fma(-127.0f, xsum, qsum), acc);
        }
    }

    acc = metal::simd_sum(acc);
    if (lane == 0u) {
        y[row] = bfloat(acc);
    }
}

// Grid: threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void q8_lm_head_t1_shortk_nt(
    const device bfloat* x      [[buffer(0)]],
    const device uchar*  q      [[buffer(1)]],
    const device half*   s      [[buffer(2)]],
    device float*        logits [[buffer(3)]],
    constant Q8GemvParams& p    [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row0 = (tg_id * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint row_u4 = p.N >> 4;

    const device uint4* q4_0 = reinterpret_cast<const device uint4*>(q) + ulong(row0) * ulong(row_u4);
    const device uint4* q4_1 = q4_0 + ulong(row_u4);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s0 + ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    if (has_r1) {
        for (uint g = 0u; g < n_groups; ++g) {
            const uint u4_idx = g * 8u + sub_l;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = __builtin_nontemporal_load(q4_0 + u4_idx);
            const uint4 v1 = __builtin_nontemporal_load(q4_1 + u4_idx);
            float d0 = 0.0f;
            float d1 = 0.0f;
            {
                const float4 xf = bf4_to_f4(xa.xy);
                d0 = q8_dot_u32_f4(v0.x, xf, d0);
                d1 = q8_dot_u32_f4(v1.x, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xa.zw);
                d0 = q8_dot_u32_f4(v0.y, xf, d0);
                d1 = q8_dot_u32_f4(v1.y, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.xy);
                d0 = q8_dot_u32_f4(v0.z, xf, d0);
                d1 = q8_dot_u32_f4(v1.z, xf, d1);
            }
            {
                const float4 xf = bf4_to_f4(xc.zw);
                d0 = q8_dot_u32_f4(v0.w, xf, d0);
                d1 = q8_dot_u32_f4(v1.w, xf, d1);
            }
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), d0, acc0);
            acc1 = metal::fma(float(__builtin_nontemporal_load(s1 + g)), d1, acc1);
        }
    } else {
        for (uint g = 0u; g < n_groups; ++g) {
            const uint u4_idx = g * 8u + sub_l;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = __builtin_nontemporal_load(q4_0 + u4_idx);
            float d0 = 0.0f;
            d0 = q8_dot_u32_f4(v0.x, bf4_to_f4(xa.xy), d0);
            d0 = q8_dot_u32_f4(v0.y, bf4_to_f4(xa.zw), d0);
            d0 = q8_dot_u32_f4(v0.z, bf4_to_f4(xc.xy), d0);
            d0 = q8_dot_u32_f4(v0.w, bf4_to_f4(xc.zw), d0);
            acc0 = metal::fma(float(__builtin_nontemporal_load(s0 + g)), d0, acc0);
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    if (has_r1) {
        acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
        acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
    }
    if (sub_l == 0u) {
        logits[row0] = acc0;
        if (has_r1) {
            logits[row0 + 1u] = acc1;
        }
    }
}

// =============================================================================
// Apple9+ (M3/M4/M5, arch_gen >= 15) 2-Row Shared-X Q8 GEMV (`oxinfer` `9f93f5f1`)
// 2 output rows per TG sharing `x` across 4 SGs (128 threads), preserving exact
// `M=1` `q8_gemv_t1` chunk-sequential FMA + simd_sum reduction order (0-ULP!).
// =============================================================================
// Grid: threadgroups = ((M + 1) / 2, 1, 1), threadsPerThreadgroup = (128, 1, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void q8_gemv_2row_m3(
    const device bfloat* x   [[buffer(0)]],
    const device uchar*  q   [[buffer(1)]],
    const device half*   s   [[buffer(2)]],
    device bfloat*       y   [[buffer(3)]],
    constant Q8GemvParams& p [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint row0 = tg_id * 2u;
    if (row0 >= p.M) {
        return;
    }
    const bool has_r1 = (row0 + 1u) < p.M;
    const uint n_groups = p.N >> 7;
    const uint n_chunks512 = p.N >> 9;
    const uint row_u4 = p.N >> 4;
    const uint row_u32 = p.N >> 2;
    const uint grp_in_iter = lane >> 3;

    const device uint4* q4_0 = reinterpret_cast<const device uint4*>(q) + ulong(row0) * ulong(row_u4);
    const device uint4* q4_1 = q4_0 + ulong(row_u4);
    const device half*  s0   = s + ulong(row0) * ulong(n_groups);
    const device half*  s1   = s0 + ulong(n_groups);
    const device uint4* x4   = reinterpret_cast<const device uint4*>(x);

    threadgroup float tg_d0[4][32];
    threadgroup float tg_s0[4][32];
    threadgroup float tg_d1[4][32];
    threadgroup float tg_s1[4][32];

    float acc = 0.0f;

    for (uint ch_base = 0u; ch_base < n_chunks512; ch_base += 4u) {
        const uint ch = ch_base + sg;
        float d0 = 0.0f;
        float d1 = 0.0f;
        float sc0 = 0.0f;
        float sc1 = 0.0f;
        if (ch < n_chunks512) {
            const uint g = ch * 4u + grp_in_iter;
            const uint u4_idx = ch * 32u + lane;
            const uint4 xa = x4[ulong(u4_idx) * 2ul];
            const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
            const uint4 v0 = q4_0[u4_idx];
            sc0 = float(s0[g]);
            if (has_r1) {
                const uint4 v1 = q4_1[u4_idx];
                sc1 = float(s1[g]);
                {
                    const float4 xf = bf4_to_f4(xa.xy);
                    d0 = q8_dot_u32_f4(v0.x, xf, d0);
                    d1 = q8_dot_u32_f4(v1.x, xf, d1);
                }
                {
                    const float4 xf = bf4_to_f4(xa.zw);
                    d0 = q8_dot_u32_f4(v0.y, xf, d0);
                    d1 = q8_dot_u32_f4(v1.y, xf, d1);
                }
                {
                    const float4 xf = bf4_to_f4(xc.xy);
                    d0 = q8_dot_u32_f4(v0.z, xf, d0);
                    d1 = q8_dot_u32_f4(v1.z, xf, d1);
                }
                {
                    const float4 xf = bf4_to_f4(xc.zw);
                    d0 = q8_dot_u32_f4(v0.w, xf, d0);
                    d1 = q8_dot_u32_f4(v1.w, xf, d1);
                }
            } else {
                d0 = q8_dot_u32_f4(v0.x, bf4_to_f4(xa.xy), d0);
                d0 = q8_dot_u32_f4(v0.y, bf4_to_f4(xa.zw), d0);
                d0 = q8_dot_u32_f4(v0.z, bf4_to_f4(xc.xy), d0);
                d0 = q8_dot_u32_f4(v0.w, bf4_to_f4(xc.zw), d0);
            }
        }
        tg_d0[sg][lane] = d0;
        tg_s0[sg][lane] = sc0;
        if (has_r1) {
            tg_d1[sg][lane] = d1;
            tg_s1[sg][lane] = sc1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint valid_sgs = metal::min(4u, n_chunks512 - ch_base);
        if (sg == 0u) {
            for (uint k = 0u; k < valid_sgs; ++k) {
                acc = metal::fma(tg_s0[k][lane], tg_d0[k][lane], acc);
            }
        } else if (sg == 1u && has_r1) {
            for (uint k = 0u; k < valid_sgs; ++k) {
                acc = metal::fma(tg_s1[k][lane], tg_d1[k][lane], acc);
            }
        }
        if (ch_base + 4u < n_chunks512) {
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint g_rem_start = n_chunks512 * 4u;
    if (g_rem_start < n_groups) {
        const device uint2* x2 = reinterpret_cast<const device uint2*>(x);
        if (sg == 0u) {
            const device uint* q1_0 = reinterpret_cast<const device uint*>(q) + ulong(row0) * ulong(row_u32);
            for (uint g = g_rem_start; g < n_groups; ++g) {
                const uint idx = g * 32u + lane;
                const float4 xf = bf4_to_f4(x2[idx]);
                const float d0 = q8_dot_u32_f4(q1_0[idx], xf, 0.0f);
                acc = metal::fma(float(s0[g]), d0, acc);
            }
        } else if (sg == 1u && has_r1) {
            const device uint* q1_1 = reinterpret_cast<const device uint*>(q) + ulong(row0 + 1u) * ulong(row_u32);
            for (uint g = g_rem_start; g < n_groups; ++g) {
                const uint idx = g * 32u + lane;
                const float4 xf = bf4_to_f4(x2[idx]);
                const float d1 = q8_dot_u32_f4(q1_1[idx], xf, 0.0f);
                acc = metal::fma(float(s1[g]), d1, acc);
            }
        }
    }

    if (sg == 0u) {
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            y[row0] = bfloat(acc);
        }
    } else if (sg == 1u && has_r1) {
        acc = metal::simd_sum(acc);
        if (lane == 0u) {
            y[row0 + 1u] = bfloat(acc);
        }
    }
}
