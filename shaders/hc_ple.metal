// =============================================================================
// hc_ple.metal — HyperConnections (4-stream), Layer-1 PLE, & Ternary Engram
// Target: Apple Silicon Metal 3.1 / 3.2 (G13 / M1 Pro and newer)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

static inline float hc_sigmoid_f32(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

static inline half hc_to_half_clamped(float v) {
    return half(metal::clamp(v, -65504.0f, 65504.0f));
}

static inline float4 hc_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

static inline uint2 hc_f4_to_bf4(float4 v) {
    const ushort2 a = ushort2(as_type<ushort>(bfloat(v.x)), as_type<ushort>(bfloat(v.y)));
    const ushort2 b = ushort2(as_type<ushort>(bfloat(v.z)), as_type<ushort>(bfloat(v.w)));
    return uint2(as_type<uint>(a), as_type<uint>(b));
}

static inline half4 hc_bf4_to_h4(uint2 u2) {
    return half4(
        hc_to_half_clamped(as_type<float>(u2.x << 16)),
        hc_to_half_clamped(as_type<float>(u2.x & 0xFFFF0000u)),
        hc_to_half_clamped(as_type<float>(u2.y << 16)),
        hc_to_half_clamped(as_type<float>(u2.y & 0xFFFF0000u))
    );
}

static inline half4 hc_bf4_to_h4_fast(uint2 u2) {
    return half4(
        half(as_type<float>(u2.x << 16)),
        half(as_type<float>(u2.x & 0xFFFF0000u)),
        half(as_type<float>(u2.y << 16)),
        half(as_type<float>(u2.y & 0xFFFF0000u))
    );
}

static inline void hc_bf8_u4_to_tg_half4x2(uint4 xv, threadgroup half* dst) {
    *reinterpret_cast<threadgroup half4*>(dst + 0u) = hc_bf4_to_h4(xv.xy);
    *reinterpret_cast<threadgroup half4*>(dst + 4u) = hc_bf4_to_h4(xv.zw);
}

static inline float hc_dot_u32_f4(uint pw, float4 xf, float acc) {
    const float4 w = float4(as_type<uchar4>(pw)) - 127.0f;
    acc = metal::fma(w.x, xf.x, acc);
    acc = metal::fma(w.y, xf.y, acc);
    acc = metal::fma(w.z, xf.z, acc);
    acc = metal::fma(w.w, xf.w, acc);
    return acc;
}

static inline float hc_dot_u32_bf4(uint pw, uint2 u2, float acc) {
    return hc_dot_u32_f4(pw, hc_bf4_to_f4(u2), acc);
}

static inline float hc_dot_w4_u2(float4 w, uint2 u2, float acc) {
    acc = metal::fma(w.x, as_type<float>(u2.x << 16), acc);
    acc = metal::fma(w.y, as_type<float>(u2.x & 0xFFFF0000u), acc);
    acc = metal::fma(w.z, as_type<float>(u2.y << 16), acc);
    acc = metal::fma(w.w, as_type<float>(u2.y & 0xFFFF0000u), acc);
    return acc;
}

// =============================================================================
// 1. Fused HC Prologue: Grouped RMSNorm (4 x 2048) + Optional inj_w (1 Launch)
//    Vectorized uint2/float4 loads & stores (4x fewer memory ops)
// =============================================================================
// Grid:  threadgroups = (T, 1, 1), threadsPerThreadgroup = (256, 1, 1)

struct HcPrologueParams {
    uint  T;
    uint  has_inj; // 1 -> compute inj_w[T, 4], 0 -> skip
    float eps;     // 1e-6f
    uint  pad;
};

kernel void hc_prologue_8192(
    const device bfloat* x           [[buffer(0)]], // [T, 8192]
    const device float*  w_p1        [[buffer(1)]], // [8192] pre-added 1.0 + weight
    const device bfloat* inj_weight  [[buffer(2)]], // [4, 8192] (unused if has_inj == 0)
    device bfloat*       normed      [[buffer(3)]], // [T, 8192]
    device bfloat*       inj_w       [[buffer(4)]], // [T, 4]
    constant HcPrologueParams& p     [[buffer(5)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.T) {
        return;
    }
    const uint grp = sg >> 1;      // 0..3
    const uint sub = sg & 1u;      // 0..1 (1024 elems/SG -> 8 x float4 per lane)
    const ulong rbase_u2 = ulong(row) * 2048ul;
    const uint gbase_u2 = grp * 512u + sub * 256u;

    const device uint2*  x2    = reinterpret_cast<const device uint2*>(x) + rbase_u2;
    const device float4* w4    = reinterpret_cast<const device float4*>(w_p1);
    device uint2*        n2    = reinterpret_cast<device uint2*>(normed) + rbase_u2;
    const device uint2*  inj2  = reinterpret_cast<const device uint2*>(inj_weight);

    threadgroup float grp_ss[4][2];
    threadgroup float dot_sg[4][8];

    float4 vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint c4 = gbase_u2 + i * 32u + lane;
        const float4 v = hc_bf4_to_f4(x2[c4]);
        vals[i] = v;
        ss = metal::fma(v.x, v.x, ss);
        ss = metal::fma(v.y, v.y, ss);
        ss = metal::fma(v.z, v.z, ss);
        ss = metal::fma(v.w, v.w, ss);
    }
    ss = metal::simd_sum(ss);
    if (lane == 0u) {
        grp_ss[grp][sub] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = metal::rsqrt((grp_ss[grp][0] + grp_ss[grp][1]) * (1.0f / 2048.0f) + p.eps);

    if (p.has_inj != 0u) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint c4 = gbase_u2 + i * 32u + lane;
            const float4 nv = vals[i] * inv_rms * w4[c4];
            const uint2 nb2 = hc_f4_to_bf4(nv);
            n2[c4] = nb2;
            const float4 nf = hc_bf4_to_f4(nb2);
            d0 = hc_dot_w4_u2(nf, inj2[0ul * 2048ul + ulong(c4)], d0);
            d1 = hc_dot_w4_u2(nf, inj2[1ul * 2048ul + ulong(c4)], d1);
            d2 = hc_dot_w4_u2(nf, inj2[2ul * 2048ul + ulong(c4)], d2);
            d3 = hc_dot_w4_u2(nf, inj2[3ul * 2048ul + ulong(c4)], d3);
        }
        d0 = metal::simd_sum(d0);
        d1 = metal::simd_sum(d1);
        d2 = metal::simd_sum(d2);
        d3 = metal::simd_sum(d3);
        if (lane == 0u) {
            dot_sg[0][sg] = d0;
            dot_sg[1][sg] = d1;
            dot_sg[2][sg] = d2;
            dot_sg[3][sg] = d3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            const float sum = dot_sg[tid][0] + dot_sg[tid][1] + dot_sg[tid][2] + dot_sg[tid][3]
                            + dot_sg[tid][4] + dot_sg[tid][5] + dot_sg[tid][6] + dot_sg[tid][7];
            const float logit = sum * 0.25f;
            const float sig = 1.0f / (1.0f + metal::fast::exp(-logit));
            inj_w[ulong(row) * 4ul + ulong(tid)] = bfloat(2.0f * sig);
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint c4 = gbase_u2 + i * 32u + lane;
            const float4 nv = vals[i] * inv_rms * w4[c4];
            n2[c4] = hc_f4_to_bf4(nv);
        }
    }
}

// =============================================================================
// 1b. Fused Residual Inject + Next HC Prologue (1 Launch, 0 h_inout Re-Read!)
//     h_inout[t, s, c] += bfloat(prev_inj_w[t, s] * block_out[t, c])
//     -> grouped RMSNorm (4 x 2048) -> normed_out[T, 8192] + next_inj_w_out[T, 4]
// =============================================================================
// Grid:  threadgroups = (T, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void hc_inject_and_prologue_8192(
    device bfloat*       h_inout         [[buffer(0)]], // [T, 8192] in-place updated
    const device bfloat* block_out       [[buffer(1)]], // [T, 2048]
    const device bfloat* prev_inj_w      [[buffer(2)]], // [T, 4]
    const device float*  next_w_p1       [[buffer(3)]], // [8192] f32 pre-added 1.0 + weight
    const device bfloat* next_inj_weight [[buffer(4)]], // [4, 8192] bf16 (unused if has_inj == 0)
    device bfloat*       normed_out      [[buffer(5)]], // [T, 8192] bf16
    device bfloat*       next_inj_w_out  [[buffer(6)]], // [T, 4] bf16
    constant HcPrologueParams& p         [[buffer(7)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.T) {
        return;
    }
    const uint grp = sg >> 1;      // 0..3 (stream)
    const uint sub = sg & 1u;      // 0..1 (1024 elems/SG -> 8 x float4 per lane)
    const ulong rbase_u2 = ulong(row) * 2048ul;
    const uint gbase_u2  = grp * 512u + sub * 256u;
    const uint sbase_u2  = sub * 256u;

    device bfloat4*      h4    = reinterpret_cast<device bfloat4*>(h_inout) + rbase_u2;
    const device uint2*  blk2  = reinterpret_cast<const device uint2*>(block_out) + ulong(row) * 512ul;
    const device float4* w4    = reinterpret_cast<const device float4*>(next_w_p1);
    device uint2*        n2    = reinterpret_cast<device uint2*>(normed_out) + rbase_u2;
    const device uint2*  inj2  = reinterpret_cast<const device uint2*>(next_inj_weight);
    const float pw = float(prev_inj_w[ulong(row) * 4ul + ulong(grp)]);

    threadgroup float grp_ss[4][2];
    threadgroup float dot_sg[4][8];

    float4 vals[8];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint c4 = gbase_u2 + i * 32u + lane;
        const uint b4 = sbase_u2 + i * 32u + lane;
        const float4 h_old = float4(h4[c4]);
        const float4 sub_v = hc_bf4_to_f4(blk2[b4]);
        const bfloat4 h_new = bfloat4(metal::fma(sub_v, pw, h_old));
        h4[c4] = h_new;
        const float4 v = float4(h_new);
        vals[i] = v;
        ss = metal::fma(v.x, v.x, ss);
        ss = metal::fma(v.y, v.y, ss);
        ss = metal::fma(v.z, v.z, ss);
        ss = metal::fma(v.w, v.w, ss);
    }
    ss = metal::simd_sum(ss);
    if (lane == 0u) {
        grp_ss[grp][sub] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = metal::rsqrt((grp_ss[grp][0] + grp_ss[grp][1]) * (1.0f / 2048.0f) + p.eps);

    if (p.has_inj != 0u) {
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint c4 = gbase_u2 + i * 32u + lane;
            const float4 nv = vals[i] * inv_rms * w4[c4];
            const uint2 nb2 = hc_f4_to_bf4(nv);
            n2[c4] = nb2;
            const float4 nf = hc_bf4_to_f4(nb2);
            d0 = hc_dot_w4_u2(nf, inj2[0ul * 2048ul + ulong(c4)], d0);
            d1 = hc_dot_w4_u2(nf, inj2[1ul * 2048ul + ulong(c4)], d1);
            d2 = hc_dot_w4_u2(nf, inj2[2ul * 2048ul + ulong(c4)], d2);
            d3 = hc_dot_w4_u2(nf, inj2[3ul * 2048ul + ulong(c4)], d3);
        }
        d0 = metal::simd_sum(d0);
        d1 = metal::simd_sum(d1);
        d2 = metal::simd_sum(d2);
        d3 = metal::simd_sum(d3);
        if (lane == 0u) {
            dot_sg[0][sg] = d0;
            dot_sg[1][sg] = d1;
            dot_sg[2][sg] = d2;
            dot_sg[3][sg] = d3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 4u) {
            const float sum = dot_sg[tid][0] + dot_sg[tid][1] + dot_sg[tid][2] + dot_sg[tid][3]
                            + dot_sg[tid][4] + dot_sg[tid][5] + dot_sg[tid][6] + dot_sg[tid][7];
            const float logit = sum * 0.25f;
            const float sig = 1.0f / (1.0f + metal::fast::exp(-logit));
            next_inj_w_out[ulong(row) * 4ul + ulong(tid)] = bfloat(2.0f * sig);
        }
    } else {
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint c4 = gbase_u2 + i * 32u + lane;
            const float4 nv = vals[i] * inv_rms * w4[c4];
            n2[c4] = hc_f4_to_bf4(nv);
        }
    }
}

// =============================================================================
// 2. Fused HC down_proj [256, 8192] Q8 + silu(val * 0.25)
// =============================================================================
// hc_down_silu_q8:
//   - For B == 1: Grid threadgroups = (64, 1, 1), threadsPerThreadgroup = (128, 1, 1) (4 SGs/TG, 1 row/SG)
//   - For 2 <= B <= 8: hc_down_silu_q8_smallb with Grid = (256, 1, 1), threads = (128, 1, 1)
//     (32 active TGs x 8 rows/TG, K=256 hardware MMA -> zero stack spill, maxTG=1024!)

struct HcBatchParams {
    uint B;               // 1..8
    uint apply_silu_div4; // used by hc_up_mix_q8 (1 = apply silu(x*0.25), 0 = already applied)
    uint pad0;
    uint pad1;
};

kernel void hc_down_silu_q8(
    const device bfloat* normed_bf16 [[buffer(0)]], // [1, 8192]
    const device uchar*  q_u8        [[buffer(1)]], // [256, 8192]
    const device half*   scales_f16  [[buffer(2)]], // [256, 64]
    device float*        out_f32     [[buffer(3)]], // [1, 256]
    constant HcBatchParams& p        [[buffer(4)]],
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
    const device uint4* qp = reinterpret_cast<const device uint4*>(q_u8) + ulong(row) * 512ul;
    const device half*  sp = scales_f16 + ulong(row) * 64ul;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(normed_bf16);

    float acc = 0.0f;
    #pragma unroll 2
    for (uint ch = 0u; ch < 16u; ++ch) {
        const uint g = ch * 4u + grp_in_iter;
        const uint u4_idx = ch * 32u + lane;
        const uint4 v = qp[u4_idx];
        const float sc = float(sp[g]);
        const uint4 xa = x4[ulong(u4_idx) * 2ul];
        const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
        float d = 0.0f;
        d = hc_dot_u32_bf4(v.x, xa.xy, d);
        d = hc_dot_u32_bf4(v.y, xa.zw, d);
        d = hc_dot_u32_bf4(v.z, xc.xy, d);
        d = hc_dot_u32_bf4(v.w, xc.zw, d);
        acc = metal::fma(sc, d, acc);
    }

    const float s = metal::simd_sum(acc);
    if (lane == 0u) {
        const float z = s * 0.25f;
        const float sz = z / (1.0f + metal::fast::exp(-z));
        out_f32[row] = float(bfloat(sz));
    }
}

kernel void hc_down_silu_q8_smallb(
    const device bfloat* normed_bf16 [[buffer(0)]], // [B, 8192]
    const device uchar*  q_u8        [[buffer(1)]], // [256, 8192]
    const device half*   scales_f16  [[buffer(2)]], // [256, 64]
    device float*        out_f32     [[buffer(3)]], // [B, 256]
    constant HcBatchParams& p        [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    const uint B = p.B;
    const uint r0 = tg_id * 8u;
    if (r0 >= 256u || B == 0u) {
        return;
    }

    // 32 active TGs x 8 rows/TG (1 full 8x8 MMA tile per SG, 4 SGs split K=256).
    alignas(16) threadgroup half sX[8 * 264]; // 4,224 B
    alignas(16) threadgroup half sW[8 * 264]; // 4,224 B (2 TGs/core = 16.9 KB <= 32 KB)

    const device uint4* x4 = reinterpret_cast<const device uint4*>(normed_bf16);
    const device uint4* q4 = reinterpret_cast<const device uint4*>(q_u8);

    // 128 threads = 8 rows x 16 threads/row:
    //   X: 2 uint4s = 16 bfloats/thread -> 256 elems/batch
    //   W: 1 uint4  = 16 weights/thread -> 256 weights/row (2x 128B full cache lines!)
    const uint row_l = tid >> 4;  // 0..7
    const uint col_l = tid & 15u; // 0..15
    const bool x_valid = row_l < B;
    const device uint4* x4_row = x4 + ulong(row_l) * 1024ul;
    const device uint4* q4_row = q4 + ulong(r0 + row_l) * 512ul;
    const device half*  s_row  = scales_f16 + ulong(r0 + row_l) * 64ul;
    threadgroup half4* sx_dst  = reinterpret_cast<threadgroup half4*>(sX + row_l * 264u + col_l * 16u);
    threadgroup half4* sw_dst  = reinterpret_cast<threadgroup half4*>(sW + row_l * 264u + col_l * 16u);
    const uint g_off = col_l >> 3; // 0 for first 128-group, 1 for second 128-group

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const uint k_sg = sg * 64u;
    uint4 x0_cur = x_valid ? x4_row[col_l * 2u] : uint4(0u);
    uint4 x1_cur = x_valid ? x4_row[col_l * 2u + 1u] : uint4(0u);
    uint4 qv_cur = q4_row[col_l];
    half  sc_cur = s_row[g_off];

    for (uint k0 = 0u; k0 < 8192u; k0 += 256u) {
        sx_dst[0] = hc_bf4_to_h4_fast(x0_cur.xy);
        sx_dst[1] = hc_bf4_to_h4_fast(x0_cur.zw);
        sx_dst[2] = hc_bf4_to_h4_fast(x1_cur.xy);
        sx_dst[3] = hc_bf4_to_h4_fast(x1_cur.zw);

        const half4 sc4 = half4(sc_cur);
        const half4 nb4 = half4(-127.0h * sc_cur);
        sw_dst[0] = metal::fma(half4(as_type<uchar4>(qv_cur.x)), sc4, nb4);
        sw_dst[1] = metal::fma(half4(as_type<uchar4>(qv_cur.y)), sc4, nb4);
        sw_dst[2] = metal::fma(half4(as_type<uchar4>(qv_cur.z)), sc4, nb4);
        sw_dst[3] = metal::fma(half4(as_type<uchar4>(qv_cur.w)), sc4, nb4);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 + 256u < 8192u) {
            const uint kn = k0 + 256u;
            x0_cur = x_valid ? x4_row[(kn >> 3) + col_l * 2u] : uint4(0u);
            x1_cur = x_valid ? x4_row[(kn >> 3) + col_l * 2u + 1u] : uint4(0u);
            qv_cur = q4_row[(kn >> 4) + col_l];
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

    // Reduce 4 SGs x 2 accumulators via sX staging (8 * 64 floats = 2,048 B <= 4,224 B).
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

// =============================================================================
// 3. Fused HC (Optional silu(down*0.25)) + Permuted [2048, 4, 256] Q8 up_proj
//    + mean(sigmoid(up) * normed) -> [B, 2048] BF16 (1 <= B <= 8)
//    Shared 5,184 B TG SRAM:
//      - B == 1: low-register fast path (~14 regs, float4 TG loads, 6 TGs/core!)
//      - 2 <= B <= 8: 64-row (16-col) hardware MMA (6 TGs/core, 2.22 ms for 81x!)
// =============================================================================
// Grid:  threadgroups = (512, 1, 1), threadsPerThreadgroup = (128, 1, 1)

kernel void hc_up_mix_q8(
    const device float*  mid_in          [[buffer(0)]], // [B, 256] FP32
    const device bfloat* normed_bf16     [[buffer(1)]], // [B, 8192]
    const device uchar*  q_perm_u8       [[buffer(2)]], // [2048, 4, 256] permuted Q8
    const device half*   scales_perm_f16 [[buffer(3)]], // [2048, 4, 2]
    device bfloat*       mixed           [[buffer(4)]], // [B, 2048]
    constant HcBatchParams& p            [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B = p.B;
    if (B == 0u) {
        return;
    }

    // Single shared 5,184 B TG memory pool for both B == 1 (uses 1,024 B) and B >= 2 (uses 5,184 B).
    alignas(16) threadgroup half smem[64 * 36 + 8 * 36]; // 5,184 B total -> 6 TGs/core!

    // Fast path: B == 1 — ~14 live registers, zero multi-batch loop overhead, 6 TGs/core!
    if (B == 1u) {
        threadgroup float* tg_mid = reinterpret_cast<threadgroup float*>(smem); // 256 floats = 1,024 B
        if (p.apply_silu_div4 != 0u) {
            for (uint i = tid; i < 256u; i += 128u) {
                const float z = mid_in[i] * 0.25f;
                tg_mid[i] = float(bfloat(z / (1.0f + metal::fast::exp(-z))));
            }
        } else {
            for (uint i = tid; i < 256u; i += 128u) {
                tg_mid[i] = mid_in[i];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint col = tg_id * 4u + sg;
        if (col >= 2048u) {
            return;
        }

        const uint k   = lane >> 3; // 0..3 (stream)
        const uint sub = lane & 7u; // 0..7 (16-weight chunk inside each 128-group)

        const ulong row_u4 = (ulong(col) * 4ul + ulong(k)) * 16ul;
        const device uint4* qp = reinterpret_cast<const device uint4*>(q_perm_u8) + row_u4;
        const device half*  sp = scales_perm_f16 + (ulong(col) * 4ul + ulong(k)) * 2ul;

        const uint4 v0 = qp[sub];
        const uint4 v1 = qp[8u + sub];
        const float s0 = float(sp[0]);
        const float s1 = float(sp[1]);

        const threadgroup float4* tg_mid4 = reinterpret_cast<const threadgroup float4*>(tg_mid);
        const uint off4_0 = sub * 4u;
        const uint off4_1 = 32u + off4_0;

        float d0 = 0.0f;
        d0 = hc_dot_u32_f4(v0.x, tg_mid4[off4_0 + 0u], d0);
        d0 = hc_dot_u32_f4(v0.y, tg_mid4[off4_0 + 1u], d0);
        d0 = hc_dot_u32_f4(v0.z, tg_mid4[off4_0 + 2u], d0);
        d0 = hc_dot_u32_f4(v0.w, tg_mid4[off4_0 + 3u], d0);

        float d1 = 0.0f;
        d1 = hc_dot_u32_f4(v1.x, tg_mid4[off4_1 + 0u], d1);
        d1 = hc_dot_u32_f4(v1.y, tg_mid4[off4_1 + 1u], d1);
        d1 = hc_dot_u32_f4(v1.z, tg_mid4[off4_1 + 2u], d1);
        d1 = hc_dot_u32_f4(v1.w, tg_mid4[off4_1 + 3u], d1);

        float acc = metal::fma(s0, d0, s1 * d1);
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
            mixed[col] = bfloat(val * 0.25f);
        }
        return;
    }

    // 2 <= B <= 8: 128 active TGs x 16 cols/TG (= 64 rows/TG), K=32 hardware MMA!
    const uint c0 = tg_id * 16u;
    if (c0 >= 2048u) {
        return;
    }

    threadgroup half* sW = smem;               // [64 * 36] = 4,608 B
    threadgroup half* sM = smem + 64u * 36u;   // [ 8 * 36] =   576 B

    const uint wl = tid >> 1;  // 0..63 (16 cols x 4 streams)
    const uint wk = tid & 1u;  // 0..1 (x16 = 0..16 weights)
    const ulong global_r = ulong(c0) * 4ul + ulong(wl);
    const device uint4* q4_row = reinterpret_cast<const device uint4*>(q_perm_u8) + global_r * 16ul;
    const device half*  s_row  = scales_perm_f16 + global_r * 2ul;
    threadgroup half*   sw_dst = sW + wl * 36u + wk * 16u;

    const uint mb = tid >> 3;        // 0..7 for tid < 64
    const uint mk = (tid & 7u) * 4u; // 0..28
    const threadgroup half* sw0 = sW + (sg * 16u + 0u) * 36u;
    const threadgroup half* sw1 = sW + (sg * 16u + 8u) * 36u;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const half sc_lo = s_row[0];
    const half sc_hi = s_row[1];
    uint4 qv_cur = q4_row[wk];

    for (uint k0 = 0u; k0 < 256u; k0 += 32u) {
        if (tid < 64u) {
            threadgroup half4* sm_dst = reinterpret_cast<threadgroup half4*>(sM + mb * 36u + mk);
            if (mb < B) {
                const float4 mv = *reinterpret_cast<const device float4*>(mid_in + ulong(mb) * 256ul + ulong(k0 + mk));
                if (p.apply_silu_div4 != 0u) {
                    const float4 z = mv * 0.25f;
                    *sm_dst = half4(
                        hc_to_half_clamped(float(bfloat(z.x / (1.0f + metal::fast::exp(-z.x))))),
                        hc_to_half_clamped(float(bfloat(z.y / (1.0f + metal::fast::exp(-z.y))))),
                        hc_to_half_clamped(float(bfloat(z.z / (1.0f + metal::fast::exp(-z.z))))),
                        hc_to_half_clamped(float(bfloat(z.w / (1.0f + metal::fast::exp(-z.w)))))
                    );
                } else {
                    *sm_dst = half4(
                        hc_to_half_clamped(mv.x),
                        hc_to_half_clamped(mv.y),
                        hc_to_half_clamped(mv.z),
                        hc_to_half_clamped(mv.w)
                    );
                }
            } else {
                *sm_dst = half4(0.0h);
            }
        }

        const half sc = (k0 < 128u) ? sc_lo : sc_hi;
        *reinterpret_cast<threadgroup half4*>(sw_dst +  0u) = (half4(as_type<uchar4>(qv_cur.x)) - 127.0h) * sc;
        *reinterpret_cast<threadgroup half4*>(sw_dst +  4u) = (half4(as_type<uchar4>(qv_cur.y)) - 127.0h) * sc;
        *reinterpret_cast<threadgroup half4*>(sw_dst +  8u) = (half4(as_type<uchar4>(qv_cur.z)) - 127.0h) * sc;
        *reinterpret_cast<threadgroup half4*>(sw_dst + 12u) = (half4(as_type<uchar4>(qv_cur.w)) - 127.0h) * sc;
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (k0 + 32u < 256u) {
            qv_cur = q4_row[((k0 + 32u) >> 4) + wk];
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

    // Store C0, C1 ([8 batches, 16 = 4 cols x 4 streams]) per SG via sW staging (2,048 B <= 4,608 B).
    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 128u;
    simdgroup_store(C0, myC + 0u, 16ul);
    simdgroup_store(C1, myC + 8u, 16ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    // All 32 lanes in SG active: 8 batches x 4 local cols = 32 lanes -> 1 lane per (b, col)!
    const uint b  = lane >> 2;  // 0..7
    const uint lc = lane & 3u;  // 0..3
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
        mixed[ulong(b) * 2048ul + ulong(col)] = bfloat(acc * 0.25f);
    }
}

// =============================================================================
// 4. Prefill HC Helpers: silu(x * 0.25) & Epilogue Mix (T > 8)
// =============================================================================
// hc_silu_div4_bf16:    Grid threadgroups = ((count + 255) / 256, 1, 1), threads = (256, 1, 1)
// hc_epilogue_mix_8192: Grid threadgroups = (8, T, 1), threads = (256, 1, 1)

struct HcEpilogueParams {
    uint T;
    uint is_permuted_2048x4; // 1 -> up_logits is [T, 2048, 4]; 0 -> [T, 4, 2048]
    uint pad0;
    uint pad1;
};

kernel void hc_silu_div4_bf16(
    device bfloat*       x [[buffer(0)]],
    constant HcBatchParams& p [[buffer(1)]], // p.B = element count (T * 256)
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.B) {
        return;
    }
    const float z = float(x[gid]) * 0.25f;
    x[gid] = bfloat(z / (1.0f + metal::fast::exp(-z)));
}

kernel void hc_epilogue_mix_8192(
    const device bfloat* up_logits [[buffer(0)]], // [T, 2048, 4] or [T, 4, 2048]
    const device bfloat* normed    [[buffer(1)]], // [T, 4, 2048]
    device bfloat*       mixed     [[buffer(2)]], // [T, 2048]
    constant HcEpilogueParams& p   [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= 2048u || row >= p.T) {
        return;
    }
    const ulong n_base = ulong(row) * 8192ul + ulong(col);
    float acc = 0.0f;
    #pragma unroll
    for (uint k = 0u; k < 4u; ++k) {
        const ulong u_off = (p.is_permuted_2048x4 != 0u)
            ? (ulong(row) * 8192ul + ulong(col) * 4ul + ulong(k))
            : (n_base + ulong(k) * 2048ul);
        const float u = float(up_logits[u_off]);
        const float s = 1.0f / (1.0f + metal::fast::exp(-u));
        acc = metal::fma(float(bfloat(s)), float(normed[n_base + ulong(k) * 2048ul]), acc);
    }
    mixed[ulong(row) * 2048ul + ulong(col)] = bfloat(acc * 0.25f);
}

// =============================================================================
// 5. In-Place 4-Stream HC Residual Injection: h[t, s, c] += inj_w[t, s] * block_out[t, c]
// =============================================================================
// Grid:  threadgroups = (8, T, 1), threadsPerThreadgroup = (256, 1, 1)

struct HcInjectParams {
    uint T;
};

kernel void hc_residual_inject_8192(
    device bfloat*       h         [[buffer(0)]], // [T, 4, 2048] in-place
    const device bfloat* block_out [[buffer(1)]], // [T, 2048]
    const device bfloat* inj_w     [[buffer(2)]], // [T, 4]
    constant HcInjectParams& p     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= 2048u || t >= p.T) {
        return;
    }
    const float sub = float(block_out[ulong(t) * 2048ul + ulong(c)]);
    const ulong wbase = ulong(t) * 4ul;
    const float w0 = float(inj_w[wbase + 0ul]);
    const float w1 = float(inj_w[wbase + 1ul]);
    const float w2 = float(inj_w[wbase + 2ul]);
    const float w3 = float(inj_w[wbase + 3ul]);

    const ulong hbase = ulong(t) * 8192ul + ulong(c);
    h[hbase + 0ul * 2048ul] = bfloat(float(h[hbase + 0ul * 2048ul]) + float(bfloat(sub * w0)));
    h[hbase + 1ul * 2048ul] = bfloat(float(h[hbase + 1ul * 2048ul]) + float(bfloat(sub * w1)));
    h[hbase + 2ul * 2048ul] = bfloat(float(h[hbase + 2ul * 2048ul]) + float(bfloat(sub * w2)));
    h[hbase + 3ul * 2048ul] = bfloat(float(h[hbase + 3ul * 2048ul]) + float(bfloat(sub * w3)));
}

// =============================================================================
// 6. Layer-1 PLE Kernels:
//    - ple_gated_value: grouped norm_key & norm_query + signed-sqrt sigmoid gate
//                       + gated[T, 8192] + norm_conv(gated) -> gated_normed[T, 8192]
//    - ple_norm_conv_inject: dilated causal depthwise conv1d (k=4, d=3, state_len=9)
//                            + silu + h += gated + conv + state update (+ optional history)
//    - ple_rollback_conv_state: restores conv_state[9, 8192] from conv_history[keep..keep+9]
// =============================================================================
// ple_gated_value:      Grid threadgroups = (T * 4, 1, 1), threads = (512, 1, 1) (1 TG per (t, stream))
// ple_norm_conv_inject: Grid threadgroups = (32, T, 1),    threads = (256, 1, 1) (8192 channels)
// ple_rollback_conv_state: Grid threadgroups = (32, 9, 1), threads = (256, 1, 1)

struct PleGatedParams {
    uint  T;
    float eps; // 1e-6f
    uint  pad0;
    uint  pad1;
};

struct PleConvParams {
    uint T;
    uint write_history; // 1 -> also write conv_history[9 + T, 8192] for rollback
    uint keep;          // used by ple_rollback_conv_state
    uint pad;
};

kernel void ple_gated_value(
    const device bfloat* key_raw       [[buffer(0)]], // [T, 8192]
    const device bfloat* h             [[buffer(1)]], // [T, 8192]
    const device bfloat* value         [[buffer(2)]], // [T, 2048]
    const device float*  norm_key_p1   [[buffer(3)]], // [8192]
    const device float*  norm_query_p1 [[buffer(4)]], // [8192]
    const device float*  norm_conv_p1  [[buffer(5)]], // [8192]
    device bfloat*       out_gated     [[buffer(6)]], // [T, 8192]
    device bfloat*       out_normed    [[buffer(7)]], // [T, 8192]
    constant PleGatedParams& p         [[buffer(8)]],
    uint row  [[threadgroup_position_in_grid]],       // 0 .. T * 4 - 1
    uint tid  [[thread_position_in_threadgroup]],     // 0 .. 511
    uint sg   [[simdgroup_index_in_threadgroup]],     // 0 .. 15
    uint lane [[thread_index_in_simdgroup]])          // 0 .. 31
{
    if (row >= p.T * 4u) {
        return;
    }
    constexpr uint D = 2048u;
    constexpr uint NS = 16u;
    const uint t_idx = row >> 2;
    const uint hc = row & 3u;

    threadgroup float part_k[NS];
    threadgroup float part_q[NS];
    threadgroup float part_dot[NS];

    const device bfloat* rk_row = key_raw + ulong(row) * ulong(D);
    const device bfloat* h_row  = h + ulong(row) * ulong(D);
    const device bfloat* v_row  = value + ulong(t_idx) * ulong(D);
    const ulong w_off = ulong(hc) * ulong(D);

    float k_vals[4];
    float q_vals[4];
    float tot_k = 0.0f;
    float tot_q = 0.0f;
    const uint base_c = tid * 4u;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const float kv = float(rk_row[base_c + i]);
        const float qv = float(h_row[base_c + i]);
        k_vals[i] = kv;
        q_vals[i] = qv;
        tot_k = metal::fma(kv, kv, tot_k);
        tot_q = metal::fma(qv, qv, tot_q);
    }
    const float pk = metal::simd_sum(tot_k);
    const float pq = metal::simd_sum(tot_q);
    if (lane == 0u) {
        part_k[sg] = pk;
        part_q[sg] = pq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sum_k = metal::simd_sum((lane < NS) ? part_k[lane] : 0.0f);
    const float sum_q = metal::simd_sum((lane < NS) ? part_q[lane] : 0.0f);
    const float inv_d = 1.0f / 2048.0f;
    const float inv_k = metal::precise::rsqrt(sum_k * inv_d + p.eps);
    const float inv_q = metal::precise::rsqrt(sum_q * inv_d + p.eps);

    float dot_tot = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint idx = base_c + i;
        const float kn = float(bfloat((k_vals[i] * inv_k) * norm_key_p1[w_off + ulong(idx)]));
        const float qn = float(bfloat((q_vals[i] * inv_q) * norm_query_p1[w_off + ulong(idx)]));
        dot_tot = metal::fma(kn, qn, dot_tot);
    }
    const float pdot = metal::simd_sum(dot_tot);
    if (lane == 0u) {
        part_dot[sg] = pdot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float dot = metal::simd_sum((lane < NS) ? part_dot[lane] : 0.0f);
    const float g = dot / metal::precise::sqrt(2048.0f);
    const float ag = metal::abs(g);
    const float mg = metal::isnan(ag) ? ag : ((ag > 1e-6f) ? ag : 1e-6f);
    const float sqg = metal::precise::sqrt(mg);
    const float sg_sign = metal::isnan(g) ? g : ((g > 0.0f) ? 1.0f : ((g < 0.0f) ? -1.0f : 0.0f));
    const float g_nl = sqg * sg_sign;
    const float s_gate = hc_sigmoid_f32(g_nl);

    device bfloat* dst_gated  = out_gated  + ulong(row) * ulong(D);
    device bfloat* dst_normed = out_normed + ulong(row) * ulong(D);

    float g_vals[4];
    float tot_c = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint idx = base_c + i;
        const bfloat gv = bfloat(s_gate * float(v_row[idx]));
        dst_gated[idx] = gv;
        const float gf = float(gv);
        g_vals[i] = gf;
        tot_c = metal::fma(gf, gf, tot_c);
    }
    const float pc = metal::simd_sum(tot_c);
    if (lane == 0u) {
        part_k[sg] = pc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float sum_c = metal::simd_sum((lane < NS) ? part_k[lane] : 0.0f);
    const float inv_c = metal::precise::rsqrt(sum_c * inv_d + p.eps);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint idx = base_c + i;
        dst_normed[idx] = bfloat((g_vals[i] * inv_c) * norm_conv_p1[w_off + ulong(idx)]);
    }
}

kernel void ple_norm_conv_inject(
    const device bfloat* conv_state_in  [[buffer(0)]], // [9, 8192]
    const device bfloat* gated_normed   [[buffer(1)]], // [T, 8192] (output of ple_gated_value)
    const device bfloat* conv_w         [[buffer(2)]], // [8192, 4]
    const device bfloat* gated          [[buffer(3)]], // [T, 8192]
    device bfloat*       h_inout        [[buffer(4)]], // [T, 8192] in-place residual: h += gated + silu(conv)
    device bfloat*       conv_state_out [[buffer(5)]], // [9, 8192]
    device bfloat*       conv_history   [[buffer(6)]], // [9 + T, 8192] (written if write_history != 0)
    constant PleConvParams& p           [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    constexpr uint STATE_LEN = 9u;
    constexpr uint CH = 8192u;
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= CH || t >= p.T) {
        return;
    }
    const ulong c_sz = ulong(CH);
    const device bfloat* w_c = conv_w + ulong(c) * 4ul;

    // Causal dilated taps at (t - 9, t - 6, t - 3, t) over [conv_state_in, gated_normed]
    const float x0 = float((t < 9u) ? conv_state_in[ulong(t) * c_sz + ulong(c)]
                                    : gated_normed[ulong(t - 9u) * c_sz + ulong(c)]);
    const float x1 = float((t < 6u) ? conv_state_in[ulong(t + 3u) * c_sz + ulong(c)]
                                    : gated_normed[ulong(t - 6u) * c_sz + ulong(c)]);
    const float x2 = float((t < 3u) ? conv_state_in[ulong(t + 6u) * c_sz + ulong(c)]
                                    : gated_normed[ulong(t - 3u) * c_sz + ulong(c)]);
    const bfloat x3_bf = gated_normed[ulong(t) * c_sz + ulong(c)];
    const float x3 = float(x3_bf);

    float acc = x0 * float(w_c[0]);
    acc = metal::fma(x1, float(w_c[1]), acc);
    acc = metal::fma(x2, float(w_c[2]), acc);
    acc = metal::fma(x3, float(w_c[3]), acc);

    const bfloat sv = bfloat(acc * hc_sigmoid_f32(acc));
    const ulong idx = ulong(t) * c_sz + ulong(c);
    const bfloat ple = bfloat(float(gated[idx]) + float(sv));
    h_inout[idx] = bfloat(float(h_inout[idx]) + float(ple));

    if (t + 1u == p.T) {
        #pragma unroll
        for (uint s = 0u; s < STATE_LEN; ++s) {
            const uint pos = p.T + s;
            conv_state_out[ulong(s) * c_sz + ulong(c)] = (pos < STATE_LEN)
                ? conv_state_in[ulong(pos) * c_sz + ulong(c)]
                : gated_normed[ulong(pos - STATE_LEN) * c_sz + ulong(c)];
        }
    }

    if (p.write_history != 0u) {
        conv_history[ulong(STATE_LEN + t) * c_sz + ulong(c)] = x3_bf;
        if (t == 0u) {
            #pragma unroll
            for (uint s = 0u; s < STATE_LEN; ++s) {
                conv_history[ulong(s) * c_sz + ulong(c)] = conv_state_in[ulong(s) * c_sz + ulong(c)];
            }
        }
    }
}

kernel void ple_rollback_conv_state(
    const device bfloat* conv_history   [[buffer(0)]], // [9 + T, 8192]
    device bfloat*       conv_state_out [[buffer(1)]], // [9, 8192]
    constant PleConvParams& p           [[buffer(2)]], // p.keep = accepted token count
    uint2 gid [[thread_position_in_grid]])
{
    constexpr uint CH = 8192u;
    const uint c = gid.x;
    const uint s = gid.y;
    if (c >= CH || s >= 9u) {
        return;
    }
    conv_state_out[ulong(s) * ulong(CH) + ulong(c)] =
        conv_history[ulong(p.keep + s) * ulong(CH) + ulong(c)];
}

// =============================================================================
// 6b. Tree-Speculative Layer-1 PLE Dilated Conv1d (k=4, d=3, state_len=9)
//     Zero mutation of conv_state during verify; commits only accepted path!
// =============================================================================

struct PleTreeConvParams {
    uint T;
    uint pad0;
    uint pad1;
    uint pad2;
    int  ple_sel[36]; // [12 * 3]: for each node t, [9-back, 6-back, 3-back]
};

struct PleTreeCommitParams {
    int src_sel[9]; // <0 -> conv_state_in[9 + s], >=0 -> gated_normed_saved[s]
    int pad[3];
};

// Grid: threadgroups = (32, T, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void ple_norm_conv_inject_tree(
    const device bfloat* conv_state_in      [[buffer(0)]], // [9, 8192] READ-ONLY
    const device bfloat* gated_normed       [[buffer(1)]], // [T, 8192]
    const device bfloat* conv_w             [[buffer(2)]], // [8192, 4]
    const device bfloat* gated              [[buffer(3)]], // [T, 8192]
    device bfloat*       h_inout            [[buffer(4)]], // [T, 8192] in-place residual
    device bfloat*       gated_normed_saved [[buffer(5)]], // [T, 8192] saved for path commit
    constant PleTreeConvParams& p           [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    constexpr uint CH = 8192u;
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= CH || t >= p.T) {
        return;
    }
    const ulong c_sz = ulong(CH);
    const device bfloat* w_c = conv_w + ulong(c) * 4ul;

    const int s0 = p.ple_sel[t * 3u + 0u];
    const int s1 = p.ple_sel[t * 3u + 1u];
    const int s2 = p.ple_sel[t * 3u + 2u];

    const float x0 = float((s0 < 0) ? conv_state_in[ulong(9 + s0) * c_sz + ulong(c)]
                                    : gated_normed[ulong(s0) * c_sz + ulong(c)]);
    const float x1 = float((s1 < 0) ? conv_state_in[ulong(9 + s1) * c_sz + ulong(c)]
                                    : gated_normed[ulong(s1) * c_sz + ulong(c)]);
    const float x2 = float((s2 < 0) ? conv_state_in[ulong(9 + s2) * c_sz + ulong(c)]
                                    : gated_normed[ulong(s2) * c_sz + ulong(c)]);
    const bfloat x3_bf = gated_normed[ulong(t) * c_sz + ulong(c)];
    const float x3 = float(x3_bf);

    const ulong idx = ulong(t) * c_sz + ulong(c);
    gated_normed_saved[idx] = x3_bf;

    float acc = x0 * float(w_c[0]);
    acc = metal::fma(x1, float(w_c[1]), acc);
    acc = metal::fma(x2, float(w_c[2]), acc);
    acc = metal::fma(x3, float(w_c[3]), acc);

    const bfloat sv = bfloat(acc * hc_sigmoid_f32(acc));
    const bfloat ple = bfloat(float(gated[idx]) + float(sv));
    h_inout[idx] = bfloat(float(h_inout[idx]) + float(ple));
}

// Grid: threadgroups = (32, 9, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void ple_conv_commit_path(
    const device bfloat* conv_state_in      [[buffer(0)]], // [9, 8192]
    const device bfloat* gated_normed_saved [[buffer(1)]], // [T, 8192]
    device bfloat*       conv_state_out     [[buffer(2)]], // [9, 8192]
    constant PleTreeCommitParams& p         [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    constexpr uint CH = 8192u;
    const uint c = gid.x;
    const uint s = gid.y;
    if (c >= CH || s >= 9u) {
        return;
    }
    const int sel = p.src_sel[s];
    conv_state_out[ulong(s) * ulong(CH) + ulong(c)] = (sel < 0)
        ? conv_state_in[ulong(9 + sel) * ulong(CH) + ulong(c)]
        : gated_normed_saved[ulong(sel) * ulong(CH) + ulong(c)];
}

// =============================================================================
// 7. Zero-Sync GPU Ternary Engram Gather (4.42 GB, 128 Shards x 1,250,028 Rows)
// =============================================================================
// Grid:  threadgroups = (T * 16, 1, 1), threadsPerThreadgroup = (128, 1, 1)

struct EngramGatherParams {
    uint num_rows;        // T * 16
    uint rows_per_shard;  // 1250028
    uint trits_per_shard; // 32000717
    uint pad;
};

kernel void engram_ternary_gather(
    const device uchar* trits_lo   [[buffer(0)]], // [64, 32000717]
    const device uchar* trits_hi   [[buffer(1)]], // [64, 32000717]
    const device half*  scales_f16 [[buffer(2)]], // [128, 1250028]
    const device uint*  indices    [[buffer(3)]], // [T * 16]
    device bfloat*      out        [[buffer(4)]], // [T, 2048] == [T * 16, 128]
    constant EngramGatherParams& p [[buffer(5)]],
    uint q   [[threadgroup_position_in_grid]],
    uint col [[thread_position_in_threadgroup]])
{
    if (q >= p.num_rows || col >= 128u) {
        return;
    }
    const uint global_row = indices[q];
    const uint shard = global_row / p.rows_per_shard;
    const uint row   = global_row - shard * p.rows_per_shard;
    const ulong flat = ulong(row) * 128ul + ulong(col);
    const ulong boff = flat / 5ul;
    const uint digit = uint(flat - boff * 5ul);

    const uchar pow3[5] = {1, 3, 9, 27, 81};
    uint byte_val;
    if (shard < 64u) {
        byte_val = uint(trits_lo[ulong(shard) * ulong(p.trits_per_shard) + boff]);
    } else {
        byte_val = uint(trits_hi[ulong(shard - 64u) * ulong(p.trits_per_shard) + boff]);
    }
    const int trit = int((byte_val / uint(pow3[digit])) % 3u) - 1;
    float sc = float(scales_f16[ulong(shard) * ulong(p.rows_per_shard) + ulong(row)]);
    if (sc < 1e-8f) {
        sc = 1e-8f;
    }
    out[ulong(q) * 128ul + ulong(col)] = bfloat(float(trit) * sc);
}
