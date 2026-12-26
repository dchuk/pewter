// =============================================================================
// q8_gemv.metal — High-Bandwidth Apple G13 Q8 & BF16 Matrix Ops
// Format: Q8 (int(q) - 127) * float(s), group_size = 128, NO biases buffer!
// Target: Apple Silicon Metal 3.1 / 3.2 (M1 Pro G13 roofline-tuned)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline half q8_to_half_clamped(float v) {
    return half(metal::clamp(v, -65504.0f, 65504.0f));
}

// Convert 4 packed bfloats in `u2` (uint2) to float4 once.
static inline float4 bf4_to_f4(uint2 u2) {
    const ushort2 a = as_type<ushort2>(u2.x);
    const ushort2 b = as_type<ushort2>(u2.y);
    return float4(
        float(as_type<bfloat>(a.x)),
        float(as_type<bfloat>(a.y)),
        float(as_type<bfloat>(b.x)),
        float(as_type<bfloat>(b.y))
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
    const ushort2 a = as_type<ushort2>(u2.x);
    const ushort2 b = as_type<ushort2>(u2.y);
    acc = metal::fma(w.x, float(as_type<bfloat>(a.x)), acc);
    acc = metal::fma(w.y, float(as_type<bfloat>(a.y)), acc);
    acc = metal::fma(w.z, float(as_type<bfloat>(b.x)), acc);
    acc = metal::fma(w.w, float(as_type<bfloat>(b.y)), acc);
    return acc;
}

// Convert 4 packed bfloats in `u2` (uint2) into a clamped half4.
static inline half4 bf4_u2_to_half4(uint2 u2) {
    const ushort2 a = as_type<ushort2>(u2.x);
    const ushort2 b = as_type<ushort2>(u2.y);
    return half4(
        q8_to_half_clamped(float(as_type<bfloat>(a.x))),
        q8_to_half_clamped(float(as_type<bfloat>(a.y))),
        q8_to_half_clamped(float(as_type<bfloat>(b.x))),
        q8_to_half_clamped(float(as_type<bfloat>(b.y)))
    );
}

// Convert 8 packed bfloats in `xv` (uint4) into 2 clamped half4 vectors in TG memory.
static inline void bf8_u4_to_tg_half4x2(uint4 xv, threadgroup half* dst) {
    *reinterpret_cast<threadgroup half4*>(dst + 0u) = bf4_u2_to_half4(xv.xy);
    *reinterpret_cast<threadgroup half4*>(dst + 4u) = bf4_u2_to_half4(xv.zw);
}

// =============================================================================
// Parameter Structs
// =============================================================================

struct Q8GemvParams {
    uint M; // output rows
    uint N; // input cols (must be divisible by 128)
    uint B; // batch / tokens (1..8 for smallb, arbitrary T for prefill)
    uint out_f32; // optional flag (ignored by typed kernels)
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
// 2. Small-Batch (1 <= B <= 8) Q8 GEMV -> BF16
//    Hardware simdgroup_half8x8 MMA (32 rows/TG, K=64, 5.76 KB TG SRAM)
//    Eliminates acc[8]/w[16] stack spill & 8x L1 X-read amplification!
// =============================================================================
// Grid:  threadgroups = ((M + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1)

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

    // 2 <= B <= 8 (and chunks of 8 if B > 8): 32 rows/TG, K=64, hardware MMA!
    // Each SG owns 8 output rows = 1 full 8x8 MMA tile; all 4 SGs share sX[8, 64].
    const uint r0 = tg_id * 32u;
    if (r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup half sX[8 * 72];  // 1,152 B
    alignas(16) threadgroup half sW[32 * 72]; // 4,608 B (total 5,760 B -> max occupancy)

    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u2 = p.N >> 2;
    const device uint2* x2 = reinterpret_cast<const device uint2*>(x);
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q);

    // X load: 128 threads = 8 batches x 16 threads/batch -> 1 uint2 (4 bfloats)/thread = 64 elems/batch
    const uint xb = tid >> 4;   // 0..7
    const uint xk = tid & 15u;  // 0..15 (x4 = 0..60)
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 72u + xk * 4u);

    // W load: 128 threads = 32 rows x 4 threads/row -> 1 uint4 (16 weights)/thread = 64 weights/row
    const uint wl = tid >> 2;   // 0..31
    const uint wk = tid & 3u;   // 0..3 (x16 = 0..48)
    const uint wr = r0 + wl;
    const bool w_valid = wr < p.M;
    const device uint4* q4_row = q4 + ulong(wr) * ulong(row_u4);
    const device half*  s_row  = s  + ulong(wr) * ulong(n_groups);
    threadgroup half*   sw_dst = sW + wl * 72u + wk * 16u;
    const threadgroup half* sw_sg = sW + (sg * 8u) * 72u;

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const bool x_valid = xb < nb;
        const device uint2* x2_row = x2 + ulong(b0 + xb) * ulong(x_row_u2);

        simdgroup_float8x8 C = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 64u) {
            if (x_valid) {
                *sx_dst = bf4_u2_to_half4(x2_row[(k0 >> 2) + xk]);
            } else {
                *sx_dst = half4(0.0h);
            }

            if (w_valid) {
                const half sc = s_row[k0 >> 7];
                const uint4 qv = q4_row[(k0 >> 4) + wk];
                *reinterpret_cast<threadgroup half4*>(sw_dst +  0u) = (half4(as_type<uchar4>(qv.x)) - half4(127.0h)) * sc;
                *reinterpret_cast<threadgroup half4*>(sw_dst +  4u) = (half4(as_type<uchar4>(qv.y)) - half4(127.0h)) * sc;
                *reinterpret_cast<threadgroup half4*>(sw_dst +  8u) = (half4(as_type<uchar4>(qv.z)) - half4(127.0h)) * sc;
                *reinterpret_cast<threadgroup half4*>(sw_dst + 12u) = (half4(as_type<uchar4>(qv.w)) - half4(127.0h)) * sc;
            } else {
                *reinterpret_cast<threadgroup half4*>(sw_dst +  0u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sw_dst +  4u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sw_dst +  8u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sw_dst + 12u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 64u; ks += 8u) {
                simdgroup_half8x8 A, Bmat;
                simdgroup_load(A, sX + ks, 72ul);
                simdgroup_load(Bmat, sw_sg + ks, 72ul, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C, A, Bmat, C);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Store C[8, 8] per SG via sW staging (4 SGs x 64 floats = 1,024 B <= 4,608 B).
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

// =============================================================================
// 3. High-Throughput Prefill Q8 MMA GEMM (BM=32, BN=64, BK=32, 6.9 KB TG SRAM)
//    Row-major sW[64 * 36] + vectorized uint4 X loads + contiguous half4 TG stores
//    + hardware-transposed simdgroup_load(Bmat, ..., true) -> 4 TGs/core on M1 Pro!
// =============================================================================
// Grid:  threadgroups = ((M + 63) / 64, (T + 31) / 32, 1), threadsPerThreadgroup = (128, 1, 1)

kernel void q8_gemm_prefill(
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
    const uint n_blk = tgid.x; // 64 output cols (M dimension)
    const uint m_blk = tgid.y; // 32 input tokens (B/T dimension)
    const uint t0 = m_blk * 32u;
    const uint r0 = n_blk * 64u;
    if (t0 >= p.B || r0 >= p.M) {
        return;
    }

    const uint sg_m = sg >> 1; // 0..1 (16 tokens)
    const uint sg_n = sg & 1u; // 0..1 (32 output cols)

    alignas(16) threadgroup half sX[32 * 36]; // 2,304 B (32 tokens x 32 K, padded stride 36)
    alignas(16) threadgroup half sW[64 * 36]; // 4,608 B (64 N-rows x 32 K, row-major, padded stride 36)

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u4 = p.N >> 3;

    // X cooperative load mapping: 32 tokens x 4 chunks of 8 elems = 128 threads
    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const bool x_valid = (t0 + x_tok) < p.B;
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(t0 + x_tok) * ulong(x_row_u4);

    // W cooperative load + dequant mapping: 64 rows x 2 chunks of 16 weights = 128 threads
    const uint w_loc = tid >> 1;
    const uint w_hlf = tid & 1u;
    const uint w_row = r0 + w_loc;
    const bool w_valid = w_row < p.M;
    const device uint4* q4_row = reinterpret_cast<const device uint4*>(q) + ulong(w_row) * ulong(row_u4);
    const device half*  s_row  = s + ulong(w_row) * ulong(n_groups);

    threadgroup half* sx_dst = sX + x_tok * 36u + x_qtr * 8u;
    const uint k_base = w_hlf * 16u;
    threadgroup half* sw_dst = sW + w_loc * 36u + k_base;

    for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
        if (x_valid) {
            bf8_u4_to_tg_half4x2(x4_row[(k0 >> 3) + x_qtr], sx_dst);
        } else {
            *reinterpret_cast<threadgroup half4*>(sx_dst + 0u) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sx_dst + 4u) = half4(0.0h);
        }

        if (w_valid) {
            const uint g = k0 >> 7;
            const half sc = s_row[g];
            const uint4 qv = q4_row[(k0 + k_base) >> 4];
            *reinterpret_cast<threadgroup half4*>(sw_dst +  0u) = (half4(as_type<uchar4>(qv.x)) - half4(127.0h)) * sc;
            *reinterpret_cast<threadgroup half4*>(sw_dst +  4u) = (half4(as_type<uchar4>(qv.y)) - half4(127.0h)) * sc;
            *reinterpret_cast<threadgroup half4*>(sw_dst +  8u) = (half4(as_type<uchar4>(qv.z)) - half4(127.0h)) * sc;
            *reinterpret_cast<threadgroup half4*>(sw_dst + 12u) = (half4(as_type<uchar4>(qv.w)) - half4(127.0h)) * sc;
        } else {
            *reinterpret_cast<threadgroup half4*>(sw_dst +  0u) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sw_dst +  4u) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sw_dst +  8u) = half4(0.0h);
            *reinterpret_cast<threadgroup half4*>(sw_dst + 12u) = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 A0, A1, Bmat[4];
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 36u + ks, 36ul);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 36u + ks, 36ul);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_multiply_accumulate(C[0][j], A0, Bmat[j], C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], A1, Bmat[j], C[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Store accumulators via sW staging (4 SGs x 128 floats = 2,048 B <= 4,608 B).
    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 128u;
    const uint c_base = r0 + sg_n * 32u;
    for (uint bi = 0u; bi < 2u; ++bi) {
        const uint t_base = t0 + sg_m * 16u + bi * 8u;
        for (uint bj = 0u; bj < 2u; ++bj) {
            simdgroup_store(C[bi][bj * 2u + 0u], myC + 0u, 16ul);
            simdgroup_store(C[bi][bj * 2u + 1u], myC + 8u, 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint cb = c_base + bj * 16u;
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
}

// =============================================================================
// 4. Q8 LM Head (FP32 Logits): T=1, Small-Batch (B <= 8 MMA), and Shortlist Tiles (MMA)
// =============================================================================
// q8_lm_head_t1:        Grid threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (128, 1, 1)
// q8_lm_head_batch:     Grid threadgroups = ((M + 3) / 4, 1, 1), threadsPerThreadgroup = (128, 1, 1)
// q8_lm_head_shortlist: Grid threadgroups = ((M_active * 16 + 3) / 4, 1, 1), threads = (128, 1, 1)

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

// High-bandwidth LM head for B >= 2: 64 rows/TG, K=32, 5,184 B TG SRAM, hardware MMA (~110 GB/s at B=8!).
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

    // 64 rows/TG (each SG owns 16 rows = 2 full 8x8 MMA tiles), K=32, 5,184 B TG SRAM.
    const uint r0 = tg_id * 64u;
    if (r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup half sX[8 * 36];  //   576 B
    alignas(16) threadgroup half sW[64 * 36]; // 4,608 B (total 5,184 B -> 6 TGs/core!)

    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u4 = p.N >> 3;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q);

    const uint wl = tid >> 1;   // 0..63
    const uint wk = tid & 1u;   // 0..1 (x16 = 0..16 weights)
    const uint wr = r0 + wl;
    const bool w_valid = wr < p.M;
    const device uint4* q4_row = q4 + ulong(wr) * ulong(row_u4);
    const device half*  s_row  = s  + ulong(wr) * ulong(n_groups);
    threadgroup half*   sw_dst = sW + wl * 36u + wk * 16u;

    const uint xb = tid >> 2;   // 0..7 for tid < 32
    const uint xk = tid & 3u;   // 0..3 (x8 = 0..24)
    const threadgroup half* sw0 = sW + (sg * 16u + 0u) * 36u;
    const threadgroup half* sw1 = sW + (sg * 16u + 8u) * 36u;

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const bool x_valid = xb < nb;

        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
            if (tid < 32u) {
                threadgroup half* sx_dst = sX + xb * 36u + xk * 8u;
                if (x_valid) {
                    bf8_u4_to_tg_half4x2(x4[ulong(b0 + xb) * ulong(x_row_u4) + ulong((k0 >> 3) + xk)], sx_dst);
                } else {
                    *reinterpret_cast<threadgroup half4*>(sx_dst + 0u) = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(sx_dst + 4u) = half4(0.0h);
                }
            }
            if (w_valid) {
                const half sc = s_row[k0 >> 7];
                const uint4 qv = q4_row[(k0 >> 4) + wk];
                *reinterpret_cast<threadgroup half4*>(sw_dst +  0u) = (half4(as_type<uchar4>(qv.x)) - half4(127.0h)) * sc;
                *reinterpret_cast<threadgroup half4*>(sw_dst +  4u) = (half4(as_type<uchar4>(qv.y)) - half4(127.0h)) * sc;
                *reinterpret_cast<threadgroup half4*>(sw_dst +  8u) = (half4(as_type<uchar4>(qv.z)) - half4(127.0h)) * sc;
                *reinterpret_cast<threadgroup half4*>(sw_dst + 12u) = (half4(as_type<uchar4>(qv.w)) - half4(127.0h)) * sc;
            } else {
                *reinterpret_cast<threadgroup half4*>(sw_dst +  0u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sw_dst +  4u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sw_dst +  8u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sw_dst + 12u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A, B0, B1;
                simdgroup_load(A,  sX + ks, 36ul);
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
        const uint c_base = r0 + sg * 16u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint idx = i * 32u + lane;
            const uint b = idx >> 4;
            const uint r = idx & 15u;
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

    // 64 rows/TG (= 4 exact 16-row shortlist tiles), K=32, 5,184 B TG SRAM, hardware MMA!
    const uint r0 = tg_id * 64u;
    if (r0 >= out_rows) {
        return;
    }

    alignas(16) threadgroup half sX[8 * 36];  //   576 B
    alignas(16) threadgroup half sW[64 * 36]; // 4,608 B

    const uint n_groups = p.N >> 7;
    const uint row_u4   = p.N >> 4;
    const uint x_row_u4 = p.N >> 3;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q);

    const uint wl = tid >> 1;   // 0..63
    const uint wk = tid & 1u;   // 0..1 (x16 = 0..16 weights)
    const uint dst_r = r0 + wl;
    const bool dst_in = dst_r < out_rows;
    const uint src_r = dst_in ? (tile_ids[dst_r >> 4] * 16u + (dst_r & 15u)) : p.valid_vocab;
    const bool w_valid = dst_in && (src_r < p.valid_vocab);
    const device uint4* q4_row = q4 + ulong(w_valid ? src_r : 0u) * ulong(row_u4);
    const device half*  s_row  = s  + ulong(w_valid ? src_r : 0u) * ulong(n_groups);
    threadgroup half*   sw_dst = sW + wl * 36u + wk * 16u;

    const uint xb = tid >> 2;   // 0..7 for tid < 32
    const uint xk = tid & 3u;   // 0..3
    const threadgroup half* sw0 = sW + (sg * 16u + 0u) * 36u;
    const threadgroup half* sw1 = sW + (sg * 16u + 8u) * 36u;

    // Each SG corresponds to ONE exact 16-row shortlist tile (`sg_tile = (r0 >> 4) + sg`).
    const uint sg_tile = (r0 >> 4) + sg;
    const uint sg_src_base = (sg_tile < p.M_active) ? (tile_ids[sg_tile] * 16u) : p.valid_vocab;

    for (uint b0 = 0u; b0 < B; b0 += 8u) {
        const uint nb = metal::min(8u, B - b0);
        const bool x_valid = xb < nb;

        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
            if (tid < 32u) {
                threadgroup half* sx_dst = sX + xb * 36u + xk * 8u;
                if (x_valid) {
                    bf8_u4_to_tg_half4x2(x4[ulong(b0 + xb) * ulong(x_row_u4) + ulong((k0 >> 3) + xk)], sx_dst);
                } else {
                    *reinterpret_cast<threadgroup half4*>(sx_dst + 0u) = half4(0.0h);
                    *reinterpret_cast<threadgroup half4*>(sx_dst + 4u) = half4(0.0h);
                }
            }
            if (w_valid) {
                const half sc = s_row[k0 >> 7];
                const uint4 qv = q4_row[(k0 >> 4) + wk];
                *reinterpret_cast<threadgroup half4*>(sw_dst +  0u) = (half4(as_type<uchar4>(qv.x)) - half4(127.0h)) * sc;
                *reinterpret_cast<threadgroup half4*>(sw_dst +  4u) = (half4(as_type<uchar4>(qv.y)) - half4(127.0h)) * sc;
                *reinterpret_cast<threadgroup half4*>(sw_dst +  8u) = (half4(as_type<uchar4>(qv.z)) - half4(127.0h)) * sc;
                *reinterpret_cast<threadgroup half4*>(sw_dst + 12u) = (half4(as_type<uchar4>(qv.w)) - half4(127.0h)) * sc;
            } else {
                *reinterpret_cast<threadgroup half4*>(sw_dst +  0u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sw_dst +  4u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sw_dst +  8u) = half4(0.0h);
                *reinterpret_cast<threadgroup half4*>(sw_dst + 12u) = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A, B0, B1;
                simdgroup_load(A,  sX + ks, 36ul);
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
        const uint c_base = r0 + sg * 16u;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint idx = i * 32u + lane;
            const uint b = idx >> 4;
            const uint r = idx & 15u;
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

kernel void bf16_gemm_prefill(
    const device bfloat* x  [[buffer(0)]],
    const device bfloat* w  [[buffer(1)]],
    device bfloat*       y  [[buffer(2)]],
    constant Bf16MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint n_blk = tgid.x;
    const uint m_blk = tgid.y;
    const uint t0 = m_blk * 32u;
    const uint r0 = n_blk * 64u;
    if (t0 >= p.B || r0 >= p.M) {
        return;
    }

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    alignas(16) threadgroup half sX[32 * 36]; // 2,304 B
    alignas(16) threadgroup half sW[64 * 36]; // 4,608 B (row-major, padded stride 36)

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const bool x_valid = (t0 + x_tok) < p.B;

    const uint w_loc = tid >> 1;
    const uint w_hlf = tid & 1u;
    const uint w_row = r0 + w_loc;
    const bool w_valid = w_row < p.M;

    const bool n_aligned8 = (p.N & 7u) == 0u;
    threadgroup half* sx_dst = sX + x_tok * 36u + x_qtr * 8u;
    const uint k_base = w_hlf * 16u;
    threadgroup half* sw_dst = sW + w_loc * 36u + k_base;

    for (uint k0 = 0u; k0 < p.N; k0 += 32u) {
        const uint xk = k0 + x_qtr * 8u;
        if (x_valid && n_aligned8 && (xk + 8u <= p.N)) {
            const uint4 xv = *reinterpret_cast<const device uint4*>(
                x + ulong(t0 + x_tok) * ulong(p.N) + ulong(xk));
            bf8_u4_to_tg_half4x2(xv, sx_dst);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                sx_dst[i] = (x_valid && (xk + i < p.N))
                    ? q8_to_half_clamped(float(x[ulong(t0 + x_tok) * ulong(p.N) + ulong(xk + i)]))
                    : half(0.0h);
            }
        }

        const uint wk = k0 + k_base;
        if (w_valid && n_aligned8 && (wk + 16u <= p.N)) {
            const device uint4* wp4 = reinterpret_cast<const device uint4*>(
                w + ulong(w_row) * ulong(p.N) + ulong(wk));
            bf8_u4_to_tg_half4x2(wp4[0], sw_dst + 0u);
            bf8_u4_to_tg_half4x2(wp4[1], sw_dst + 8u);
        } else {
            #pragma unroll
            for (uint i = 0u; i < 16u; ++i) {
                sw_dst[i] = (w_valid && (wk + i < p.N))
                    ? q8_to_half_clamped(float(w[ulong(w_row) * ulong(p.N) + ulong(wk + i)]))
                    : half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 A0, A1, Bmat[4];
            simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 36u + ks, 36ul);
            simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 36u + ks, 36ul);
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
            }
            #pragma unroll
            for (uint j = 0u; j < 4u; ++j) {
                simdgroup_multiply_accumulate(C[0][j], A0, Bmat[j], C[0][j]);
                simdgroup_multiply_accumulate(C[1][j], A1, Bmat[j], C[1][j]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 128u;
    const uint c_base = r0 + sg_n * 32u;
    for (uint bi = 0u; bi < 2u; ++bi) {
        const uint t_base = t0 + sg_m * 16u + bi * 8u;
        for (uint bj = 0u; bj < 2u; ++bj) {
            simdgroup_store(C[bi][bj * 2u + 0u], myC + 0u, 16ul);
            simdgroup_store(C[bi][bj * 2u + 1u], myC + 8u, 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint cb = c_base + bj * 16u;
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
}
