// =============================================================================
// int8_prefill.metal — Apple10 / M5 Opt-In INT8 Prefill Activation Pack & Matmul
//
// Kernels:
//   1. int8_pack_g64               — Block-64 asymmetric INT8 activation packer (1 SG/block)
//   2. int8_pack_g256              — Block-256 asymmetric INT8 packer with 0,2,4,6,1,3,5,7 lane order
//   3. int8_matmul_q8_g64_portable — Portable M1–M5 exact-integer-dot INT8xQ8_0 (g32/g64) reference
//   4. int8_matmul_q8_g64_m5       — Metal 4.0+ double-buffered TG-staged INT8xQ8_0 (g32/g64) matmul
//   5. int8_matmul_q4_g64_m5       — Metal 4.0+ double-buffered TG-staged INT8xQ4 affine (g64) matmul
//
// Compiles cleanly under both Metal 3.1/3.2 (M1–M4) and Metal 4.0+ (macOS 26+/27+).
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

struct Int8PackParams {
    uint M;     // logical activation rows
    uint K;     // hidden dimension (multiple of 64 for g64, multiple of 256 for g256)
    uint M_pad; // padded output row count (>= M, zero-padded for tiled matmul)
    uint pad;
};

struct Int8MatmulParams {
    uint M;            // logical activation rows
    uint N;            // output features (rows of W)
    uint K;            // inner dimension (multiple of 64)
    uint w_group_size; // 32 or 64 for Q8_0 kernels; 64 for Q4 affine kernel
};

// =============================================================================
// 1. int8_pack_g64 — Block-64 Asymmetric INT8 Activation Quantization
//    x [M, K] (bfloat) -> x_q [M_pad, K] (int8_t), x_meta [M_pad, K/64] (float4)
//    x_meta = float4(step, base, sum_x, 0.0f) where x_hat = base + float(q) * step
//    Grid: (K / 64, M_pad, 1), TG: (32, 1, 1) — 1 simdgroup per 64-element block.
// =============================================================================

kernel void int8_pack_g64(
    const device bfloat*     x      [[buffer(0)]],
    device char*             x_q    [[buffer(1)]],
    device float4*           x_meta [[buffer(2)]],
    constant Int8PackParams& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x;
    const uint m   = tgid.y;
    const uint n_blocks = p.K >> 6;
    if (blk >= n_blocks || m >= p.M_pad) {
        return;
    }

    const ulong base_idx = ulong(m) * ulong(p.K) + ulong(blk) * 64ul;
    const ulong meta_idx = ulong(m) * ulong(n_blocks) + ulong(blk);

    if (m >= p.M) {
        x_q[base_idx + ulong(lane)]        = char(0);
        x_q[base_idx + ulong(lane) + 32ul] = char(0);
        if (lane == 0u) {
            x_meta[meta_idx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    const float x0 = float(x[base_idx + ulong(lane)]);
    const float x1 = float(x[base_idx + ulong(lane) + 32ul]);

    const float bmin = metal::simd_min(metal::min(x0, x1));
    const float bmax = metal::simd_max(metal::max(x0, x1));
    const float bsum = metal::simd_sum(x0 + x1);

    const float span = bmax - bmin;
    const bool nonzero = (span > 1e-12f);
    const float step = nonzero ? (span * (1.0f / 255.0f)) : 0.0f;
    const float inv_step = nonzero ? (255.0f / span) : 0.0f;
    const float base = nonzero ? metal::fma(128.0f, step, bmin) : bmin;

    const int q0 = nonzero ? metal::clamp(int(metal::rint((x0 - base) * inv_step)), -128, 127) : 0;
    const int q1 = nonzero ? metal::clamp(int(metal::rint((x1 - base) * inv_step)), -128, 127) : 0;

    x_q[base_idx + ulong(lane)]        = char(q0);
    x_q[base_idx + ulong(lane) + 32ul] = char(q1);

    if (lane == 0u) {
        x_meta[meta_idx] = float4(step, base, bsum, 0.0f);
    }
}

// =============================================================================
// 2. int8_pack_g256 — Block-256 Asymmetric INT8 Activation Quantization
//    Stores each 8-element micro-chunk in nibble-friendly order: 0 2 4 6 1 3 5 7.
//    x [M, K] (bfloat) -> x_q [M_pad, K] (int8_t), x_meta [M_pad, K/256] (float4)
//    Grid: (K / 256, M_pad, 1), TG: (32, 1, 1) — 1 simdgroup per 256-element block.
// =============================================================================

kernel void int8_pack_g256(
    const device bfloat*     x      [[buffer(0)]],
    device char*             x_q    [[buffer(1)]],
    device float4*           x_meta [[buffer(2)]],
    constant Int8PackParams& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x;
    const uint m   = tgid.y;
    const uint n_blocks = p.K >> 8;
    if (blk >= n_blocks || m >= p.M_pad) {
        return;
    }

    const ulong chunk_off = ulong(m) * ulong(p.K) + ulong(blk) * 256ul + ulong(lane) * 8ul;
    const ulong meta_idx  = ulong(m) * ulong(n_blocks) + ulong(blk);

    if (m >= p.M) {
        *reinterpret_cast<device char4*>(x_q + chunk_off + 0ul) = char4(0);
        *reinterpret_cast<device char4*>(x_q + chunk_off + 4ul) = char4(0);
        if (lane == 0u) {
            x_meta[meta_idx] = float4(0.0f, 0.0f, 0.0f, 0.0f);
        }
        return;
    }

    const bfloat4 lo = *reinterpret_cast<const device bfloat4*>(x + chunk_off + 0ul);
    const bfloat4 hi = *reinterpret_cast<const device bfloat4*>(x + chunk_off + 4ul);

    const float v0 = float(lo.x);
    const float v1 = float(lo.y);
    const float v2 = float(lo.z);
    const float v3 = float(lo.w);
    const float v4 = float(hi.x);
    const float v5 = float(hi.y);
    const float v6 = float(hi.z);
    const float v7 = float(hi.w);

    const float lmin = metal::min(
        metal::min(metal::min(v0, v1), metal::min(v2, v3)),
        metal::min(metal::min(v4, v5), metal::min(v6, v7)));
    const float lmax = metal::max(
        metal::max(metal::max(v0, v1), metal::max(v2, v3)),
        metal::max(metal::max(v4, v5), metal::max(v6, v7)));
    const float lsum = (v0 + v1) + (v2 + v3) + (v4 + v5) + (v6 + v7);

    const float bmin = metal::simd_min(lmin);
    const float bmax = metal::simd_max(lmax);
    const float bsum = metal::simd_sum(lsum);

    const float span = bmax - bmin;
    const bool nonzero = (span > 1e-12f);
    const float step = nonzero ? (span * (1.0f / 255.0f)) : 0.0f;
    const float inv_step = nonzero ? (255.0f / span) : 0.0f;
    const float base = nonzero ? metal::fma(128.0f, step, bmin) : bmin;

    const char q0 = char(nonzero ? metal::clamp(int(metal::rint((v0 - base) * inv_step)), -128, 127) : 0);
    const char q1 = char(nonzero ? metal::clamp(int(metal::rint((v1 - base) * inv_step)), -128, 127) : 0);
    const char q2 = char(nonzero ? metal::clamp(int(metal::rint((v2 - base) * inv_step)), -128, 127) : 0);
    const char q3 = char(nonzero ? metal::clamp(int(metal::rint((v3 - base) * inv_step)), -128, 127) : 0);
    const char q4 = char(nonzero ? metal::clamp(int(metal::rint((v4 - base) * inv_step)), -128, 127) : 0);
    const char q5 = char(nonzero ? metal::clamp(int(metal::rint((v5 - base) * inv_step)), -128, 127) : 0);
    const char q6 = char(nonzero ? metal::clamp(int(metal::rint((v6 - base) * inv_step)), -128, 127) : 0);
    const char q7 = char(nonzero ? metal::clamp(int(metal::rint((v7 - base) * inv_step)), -128, 127) : 0);

    // Nibble-friendly lane permutation: [0, 2, 4, 6] then [1, 3, 5, 7].
    *reinterpret_cast<device char4*>(x_q + chunk_off + 0ul) = char4(q0, q2, q4, q6);
    *reinterpret_cast<device char4*>(x_q + chunk_off + 4ul) = char4(q1, q3, q5, q7);

    if (lane == 0u) {
        x_meta[meta_idx] = float4(step, base, bsum, 0.0f);
    }
}

// =============================================================================
// 3. int8_matmul_q8_g64_portable — Exact-Integer-Dot INT8 x Q8_0 (g32 / g64)
//    x_q [M_pad, K] (int8_t), x_meta [M_pad, K/64] (float4: step, base, sum_x, 0)
//    w_q [N, K] (int8_t), w_s [N, K / w_group_size] (half)
//    y   [M, N] (bfloat)
//    Grid: ((N + 3) / 4, M, 1), TG: (128, 1, 1) — 4 simdgroups/TG, 1 SG per (m, n).
// =============================================================================

kernel void int8_matmul_q8_g64_portable(
    const device char*         x_q    [[buffer(0)]],
    const device float4*       x_meta [[buffer(1)]],
    const device char*         w_q    [[buffer(2)]],
    const device half*         w_s    [[buffer(3)]],
    device bfloat*             y      [[buffer(4)]],
    constant Int8MatmulParams& p      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint n = tgid.x * 4u + sg;
    const uint m = tgid.y;
    if (m >= p.M || n >= p.N) {
        return;
    }

    const uint n_blocks = p.K >> 6;
    const bool g32 = (p.w_group_size == 32u);
    const uint w_scales_per_row = g32 ? (p.K >> 5) : n_blocks;

    const device char*   xr  = x_q + ulong(m) * ulong(p.K);
    const device float4* xm  = x_meta + ulong(m) * ulong(n_blocks);
    const device char*   wr  = w_q + ulong(n) * ulong(p.K);
    const device half*   wsr = w_s + ulong(n) * ulong(w_scales_per_row);

    float acc = 0.0f;

    for (uint blk = 0u; blk < n_blocks; ++blk) {
        const ulong off0 = ulong(blk) * 64ul + ulong(lane);
        const ulong off1 = off0 + 32ul;

        const int xq0 = int(xr[off0]);
        const int wq0 = int(wr[off0]);
        const int xq1 = int(xr[off1]);
        const int wq1 = int(wr[off1]);

        const int dot0  = metal::simd_sum(xq0 * wq0);
        const int sumw0 = metal::simd_sum(wq0);
        const int dot1  = metal::simd_sum(xq1 * wq1);
        const int sumw1 = metal::simd_sum(wq1);

        if (lane == 0u) {
            const float4 meta = xm[blk]; // (step, base, sum_x, 0)
            if (g32) {
                const float ws0 = float(wsr[blk * 2u]);
                const float ws1 = float(wsr[blk * 2u + 1u]);
                acc = metal::fma(ws0, metal::fma(meta.x, float(dot0), meta.y * float(sumw0)), acc);
                acc = metal::fma(ws1, metal::fma(meta.x, float(dot1), meta.y * float(sumw1)), acc);
            } else {
                const float ws = float(wsr[blk]);
                const int dot_all  = dot0 + dot1;
                const int sumw_all = sumw0 + sumw1;
                acc = metal::fma(ws, metal::fma(meta.x, float(dot_all), meta.y * float(sumw_all)), acc);
            }
        }
    }

    if (lane == 0u) {
        y[ulong(m) * ulong(p.N) + ulong(n)] = bfloat(acc);
    }
}

#if __METAL_VERSION__ >= 400
// =============================================================================
// 4. int8_matmul_q8_g64_m5 — Metal 4.0+ Double-Buffered TG-Staged INT8 x Q8_0
//    Stages ping-pong [2] tiles of x_q (32x64), x_meta (32), w_q (32x64), and
//    w_s (32x2) in threadgroup memory for Apple10 / M5 prefill matmul.
//    Tile: BM=32, BN=32, BK=64. TG: 128 threads (4 simdgroups, 8 outputs/thread).
//    Grid: ((N + 31) / 32, (M + 31) / 32, 1), TG: (128, 1, 1).
// =============================================================================

static inline int int8_dot4(char4 a, char4 b) {
    return int(a.x) * int(b.x) + int(a.y) * int(b.y) + int(a.z) * int(b.z) + int(a.w) * int(b.w);
}

static inline int int8_sum4(char4 v) {
    return int(v.x) + int(v.y) + int(v.z) + int(v.w);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void int8_matmul_q8_g64_m5(
    const device char*         x_q    [[buffer(0)]],
    const device float4*       x_meta [[buffer(1)]],
    const device char*         w_q    [[buffer(2)]],
    const device half*         w_s    [[buffer(3)]],
    device bfloat*             y      [[buffer(4)]],
    constant Int8MatmulParams& p      [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;

    const uint n0 = tgid.x * BN;
    const uint m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }

    const uint n_blocks = p.K >> 6;
    const bool g32 = (p.w_group_size == 32u);
    const uint w_scales_per_row = g32 ? (p.K >> 5) : n_blocks;

    // Double-buffered threadgroup staging (total ~9.75 KiB per threadgroup).
    alignas(16) threadgroup char   tg_x[2][BM * BK];
    alignas(16) threadgroup float4 tg_xm[2][BM];
    alignas(16) threadgroup char   tg_w[2][BN * BK];
    alignas(16) threadgroup float2 tg_ws[2][BN];

    // Cooperative load geometry: 128 threads load 32 rows x 64 bytes = 2048 B -> 16 B/thread.
    const uint load_row = tid >> 2;        // 0..31
    const uint load_col = (tid & 3u) * 16u; // 0, 16, 32, 48

    // Output tile ownership: 128 threads cover 32x32 = 1024 outputs -> 8 outputs/thread (2x4).
    const uint out_m_base = (tid >> 3) * 2u; // 0, 2, ..., 30 (16 groups along M)
    const uint out_n_base = (tid & 7u) * 4u; // 0, 4, ..., 28 (8 groups along N)

    float acc[2][4];
    for (uint im = 0u; im < 2u; ++im) {
        for (uint in = 0u; in < 4u; ++in) {
            acc[im][in] = 0.0f;
        }
    }

    // Helper lambda-equivalent inline macro via block index for prologue + main loop.
    if (n_blocks == 0u) {
        return;
    }

    // Stage 0 prologue load (blk = 0).
    {
        const uint gm = m0 + load_row;
        const uint gn = n0 + load_row;
        if (gm < p.M) {
            const ulong x_off = ulong(gm) * ulong(p.K) + ulong(load_col);
            *reinterpret_cast<threadgroup uint4*>(tg_x[0] + load_row * BK + load_col) =
                *reinterpret_cast<const device uint4*>(x_q + x_off);
            if ((tid & 3u) == 0u) {
                tg_xm[0][load_row] = x_meta[ulong(gm) * ulong(n_blocks)];
            }
        } else {
            *reinterpret_cast<threadgroup uint4*>(tg_x[0] + load_row * BK + load_col) = uint4(0u);
            if ((tid & 3u) == 0u) {
                tg_xm[0][load_row] = float4(0.0f);
            }
        }

        if (gn < p.N) {
            const ulong w_off = ulong(gn) * ulong(p.K) + ulong(load_col);
            *reinterpret_cast<threadgroup uint4*>(tg_w[0] + load_row * BK + load_col) =
                *reinterpret_cast<const device uint4*>(w_q + w_off);
            if ((tid & 3u) == 0u) {
                const device half* wsr = w_s + ulong(gn) * ulong(w_scales_per_row);
                const float ws0 = float(wsr[0]);
                const float ws1 = g32 ? float(wsr[1]) : ws0;
                tg_ws[0][load_row] = float2(ws0, ws1);
            }
        } else {
            *reinterpret_cast<threadgroup uint4*>(tg_w[0] + load_row * BK + load_col) = uint4(0u);
            if ((tid & 3u) == 0u) {
                tg_ws[0][load_row] = float2(0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint blk = 0u; blk < n_blocks; ++blk) {
        const uint cur = blk & 1u;
        const uint nxt = cur ^ 1u;

        // Overlap prefetch of next K-block into ping-pong stage `nxt`.
        if (blk + 1u < n_blocks) {
            const uint nblk = blk + 1u;
            const uint gm = m0 + load_row;
            const uint gn = n0 + load_row;
            if (gm < p.M) {
                const ulong x_off = ulong(gm) * ulong(p.K) + ulong(nblk) * ulong(BK) + ulong(load_col);
                *reinterpret_cast<threadgroup uint4*>(tg_x[nxt] + load_row * BK + load_col) =
                    *reinterpret_cast<const device uint4*>(x_q + x_off);
                if ((tid & 3u) == 0u) {
                    tg_xm[nxt][load_row] = x_meta[ulong(gm) * ulong(n_blocks) + ulong(nblk)];
                }
            } else {
                *reinterpret_cast<threadgroup uint4*>(tg_x[nxt] + load_row * BK + load_col) = uint4(0u);
                if ((tid & 3u) == 0u) {
                    tg_xm[nxt][load_row] = float4(0.0f);
                }
            }

            if (gn < p.N) {
                const ulong w_off = ulong(gn) * ulong(p.K) + ulong(nblk) * ulong(BK) + ulong(load_col);
                *reinterpret_cast<threadgroup uint4*>(tg_w[nxt] + load_row * BK + load_col) =
                    *reinterpret_cast<const device uint4*>(w_q + w_off);
                if ((tid & 3u) == 0u) {
                    const device half* wsr = w_s + ulong(gn) * ulong(w_scales_per_row);
                    const float ws0 = g32 ? float(wsr[nblk * 2u]) : float(wsr[nblk]);
                    const float ws1 = g32 ? float(wsr[nblk * 2u + 1u]) : ws0;
                    tg_ws[nxt][load_row] = float2(ws0, ws1);
                }
            } else {
                *reinterpret_cast<threadgroup uint4*>(tg_w[nxt] + load_row * BK + load_col) = uint4(0u);
                if ((tid & 3u) == 0u) {
                    tg_ws[nxt][load_row] = float2(0.0f);
                }
            }
        }

        // Compute 2x4 outputs from staged tile `cur` with exact int32 block dot products.
        for (uint in = 0u; in < 4u; ++in) {
            const uint ln = out_n_base + in;
            const threadgroup char4* w4 =
                reinterpret_cast<const threadgroup char4*>(tg_w[cur] + ln * BK);
            const float2 ws = tg_ws[cur][ln];

            int sumw0 = 0;
            int sumw1 = 0;
            char4 wv0[8];
            char4 wv1[8];
            for (uint k4 = 0u; k4 < 8u; ++k4) {
                wv0[k4] = w4[k4];
                wv1[k4] = w4[8u + k4];
                sumw0 += int8_sum4(wv0[k4]);
                sumw1 += int8_sum4(wv1[k4]);
            }

            for (uint im = 0u; im < 2u; ++im) {
                const uint lm = out_m_base + im;
                const threadgroup char4* x4 =
                    reinterpret_cast<const threadgroup char4*>(tg_x[cur] + lm * BK);
                const float4 meta = tg_xm[cur][lm];

                int dot0 = 0;
                int dot1 = 0;
                for (uint k4 = 0u; k4 < 8u; ++k4) {
                    dot0 += int8_dot4(x4[k4], wv0[k4]);
                    dot1 += int8_dot4(x4[8u + k4], wv1[k4]);
                }

                acc[im][in] = metal::fma(
                    ws.x,
                    metal::fma(meta.x, float(dot0), meta.y * float(sumw0)),
                    acc[im][in]);
                acc[im][in] = metal::fma(
                    ws.y,
                    metal::fma(meta.x, float(dot1), meta.y * float(sumw1)),
                    acc[im][in]);
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint im = 0u; im < 2u; ++im) {
        const uint gm = m0 + out_m_base + im;
        if (gm >= p.M) {
            continue;
        }
        for (uint in = 0u; in < 4u; ++in) {
            const uint gn = n0 + out_n_base + in;
            if (gn < p.N) {
                y[ulong(gm) * ulong(p.N) + ulong(gn)] = bfloat(acc[im][in]);
            }
        }
    }
}

// =============================================================================
// 5. int8_matmul_q4_g64_m5 — Metal 4.0+ Double-Buffered TG-Staged INT8 x Q4 Affine
//    Weights: packed nibbles w_q [N, K/2] (uchar, low nibble = even col, high = odd),
//             w_scales [N, K/64] (half), w_biases [N, K/64] (half).
//    Formula per 64-element block:
//      w_s * (step * dot(x_q, w_nib) + base * sum(w_nib)) + w_b * sum_x
//    Grid: ((N + 31) / 32, (M + 31) / 32, 1), TG: (128, 1, 1).
// =============================================================================

[[max_total_threads_per_threadgroup(128)]]
kernel void int8_matmul_q4_g64_m5(
    const device char*         x_q      [[buffer(0)]],
    const device float4*       x_meta   [[buffer(1)]],
    const device uchar*        w_q      [[buffer(2)]],
    const device half*         w_scales [[buffer(3)]],
    const device half*         w_biases [[buffer(4)]],
    device bfloat*             y        [[buffer(5)]],
    constant Int8MatmulParams& p        [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr uint BM = 32u;
    constexpr uint BN = 32u;
    constexpr uint BK = 64u;

    const uint n0 = tgid.x * BN;
    const uint m0 = tgid.y * BM;
    if (m0 >= p.M || n0 >= p.N) {
        return;
    }

    const uint n_blocks = p.K >> 6;
    if (n_blocks == 0u) {
        return;
    }

    // Double-buffered threadgroup staging (unpacked Q4 nibbles stored as int8 0..15).
    alignas(16) threadgroup char   tg_x[2][BM * BK];
    alignas(16) threadgroup float4 tg_xm[2][BM];
    alignas(16) threadgroup char   tg_w[2][BN * BK];
    alignas(16) threadgroup float2 tg_wm[2][BN]; // (w_scale, w_bias)

    const uint load_row = tid >> 2;         // 0..31
    const uint load_col = (tid & 3u) * 16u; // 0, 16, 32, 48
    const uint load_byte_col = (tid & 3u) * 8u; // 8 packed bytes -> 16 nibbles

    const uint out_m_base = (tid >> 3) * 2u;
    const uint out_n_base = (tid & 7u) * 4u;

    float acc[2][4];
    for (uint im = 0u; im < 2u; ++im) {
        for (uint in = 0u; in < 4u; ++in) {
            acc[im][in] = 0.0f;
        }
    }

    // Prologue: stage block 0 into stage 0.
    {
        const uint gm = m0 + load_row;
        const uint gn = n0 + load_row;
        if (gm < p.M) {
            const ulong x_off = ulong(gm) * ulong(p.K) + ulong(load_col);
            *reinterpret_cast<threadgroup uint4*>(tg_x[0] + load_row * BK + load_col) =
                *reinterpret_cast<const device uint4*>(x_q + x_off);
            if ((tid & 3u) == 0u) {
                tg_xm[0][load_row] = x_meta[ulong(gm) * ulong(n_blocks)];
            }
        } else {
            *reinterpret_cast<threadgroup uint4*>(tg_x[0] + load_row * BK + load_col) = uint4(0u);
            if ((tid & 3u) == 0u) {
                tg_xm[0][load_row] = float4(0.0f);
            }
        }

        if (gn < p.N) {
            const ulong w_off = ulong(gn) * ulong(p.K >> 1) + ulong(load_byte_col);
            threadgroup char* dst_w = tg_w[0] + load_row * BK + load_col;
            for (uint b = 0u; b < 8u; ++b) {
                const uchar packed = w_q[w_off + ulong(b)];
                dst_w[b * 2u]      = char(packed & 0x0Fu);
                dst_w[b * 2u + 1u] = char(packed >> 4u);
            }
            if ((tid & 3u) == 0u) {
                const ulong s_idx = ulong(gn) * ulong(n_blocks);
                tg_wm[0][load_row] = float2(float(w_scales[s_idx]), float(w_biases[s_idx]));
            }
        } else {
            *reinterpret_cast<threadgroup uint4*>(tg_w[0] + load_row * BK + load_col) = uint4(0u);
            if ((tid & 3u) == 0u) {
                tg_wm[0][load_row] = float2(0.0f);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint blk = 0u; blk < n_blocks; ++blk) {
        const uint cur = blk & 1u;
        const uint nxt = cur ^ 1u;

        if (blk + 1u < n_blocks) {
            const uint nblk = blk + 1u;
            const uint gm = m0 + load_row;
            const uint gn = n0 + load_row;
            if (gm < p.M) {
                const ulong x_off = ulong(gm) * ulong(p.K) + ulong(nblk) * ulong(BK) + ulong(load_col);
                *reinterpret_cast<threadgroup uint4*>(tg_x[nxt] + load_row * BK + load_col) =
                    *reinterpret_cast<const device uint4*>(x_q + x_off);
                if ((tid & 3u) == 0u) {
                    tg_xm[nxt][load_row] = x_meta[ulong(gm) * ulong(n_blocks) + ulong(nblk)];
                }
            } else {
                *reinterpret_cast<threadgroup uint4*>(tg_x[nxt] + load_row * BK + load_col) = uint4(0u);
                if ((tid & 3u) == 0u) {
                    tg_xm[nxt][load_row] = float4(0.0f);
                }
            }

            if (gn < p.N) {
                const ulong w_off = ulong(gn) * ulong(p.K >> 1) + ulong(nblk) * 32ul + ulong(load_byte_col);
                threadgroup char* dst_w = tg_w[nxt] + load_row * BK + load_col;
                for (uint b = 0u; b < 8u; ++b) {
                    const uchar packed = w_q[w_off + ulong(b)];
                    dst_w[b * 2u]      = char(packed & 0x0Fu);
                    dst_w[b * 2u + 1u] = char(packed >> 4u);
                }
                if ((tid & 3u) == 0u) {
                    const ulong s_idx = ulong(gn) * ulong(n_blocks) + ulong(nblk);
                    tg_wm[nxt][load_row] = float2(float(w_scales[s_idx]), float(w_biases[s_idx]));
                }
            } else {
                *reinterpret_cast<threadgroup uint4*>(tg_w[nxt] + load_row * BK + load_col) = uint4(0u);
                if ((tid & 3u) == 0u) {
                    tg_wm[nxt][load_row] = float2(0.0f);
                }
            }
        }

        for (uint in = 0u; in < 4u; ++in) {
            const uint ln = out_n_base + in;
            const threadgroup char4* w4 =
                reinterpret_cast<const threadgroup char4*>(tg_w[cur] + ln * BK);
            const float2 wm = tg_wm[cur][ln]; // (w_scale, w_bias)

            int sumw = 0;
            char4 wv[16];
            for (uint k4 = 0u; k4 < 16u; ++k4) {
                wv[k4] = w4[k4];
                sumw += int8_sum4(wv[k4]);
            }

            for (uint im = 0u; im < 2u; ++im) {
                const uint lm = out_m_base + im;
                const threadgroup char4* x4 =
                    reinterpret_cast<const threadgroup char4*>(tg_x[cur] + lm * BK);
                const float4 meta = tg_xm[cur][lm]; // (step, base, sum_x, 0)

                int dot_q = 0;
                for (uint k4 = 0u; k4 < 16u; ++k4) {
                    dot_q += int8_dot4(x4[k4], wv[k4]);
                }

                const float scaled = metal::fma(meta.x, float(dot_q), meta.y * float(sumw));
                acc[im][in] = metal::fma(wm.x, scaled, metal::fma(wm.y, meta.z, acc[im][in]));
            }
        }

        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint im = 0u; im < 2u; ++im) {
        const uint gm = m0 + out_m_base + im;
        if (gm >= p.M) {
            continue;
        }
        for (uint in = 0u; in < 4u; ++in) {
            const uint gn = n0 + out_n_base + in;
            if (gn < p.N) {
                y[ulong(gm) * ulong(p.N) + ulong(gn)] = bfloat(acc[im][in]);
            }
        }
    }
}
#endif // __METAL_VERSION__ >= 400
