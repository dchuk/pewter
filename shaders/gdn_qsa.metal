// =============================================================================
// gdn_qsa.metal — Gated DeltaNet (30 layers) & QSA + TQ4 KV + Indexer (10 layers)
// Target: Apple Silicon Metal 3.1 / 3.2 (G13 / M1 Pro and newer)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_atomic>
using namespace metal;

#ifndef PUPS_COMMON_HELPERS_H
#define PUPS_COMMON_HELPERS_H

#ifndef M_LOG2E_F
#define M_LOG2E_F 1.4426950408889634f
#endif

static inline float pups_sigmoid_f32(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

static inline float pups_silu_f32(float x) {
    return x * pups_sigmoid_f32(x);
}

static inline float pups_softplus_f32(float x) {
    // Overflow-proof branchless softplus (Anemll/anemll-forge): relu(x) + log(1 + exp(-|x|))
    return metal::max(x, 0.0f) + metal::log(1.0f + metal::exp(-metal::fabs(x)));
}

constant float kTq4Centroids[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

constant half kTq4CentroidsH[16] = {
    half(-2.7325896f), half(-2.0690172f), half(-1.6180464f), half(-1.2562312f),
    half(-0.9423405f), half(-0.6567591f), half(-0.3880483f), half(-0.1283950f),
    half( 0.1283950f), half( 0.3880483f), half( 0.6567591f), half( 0.9423405f),
    half( 1.2562312f), half( 1.6180464f), half( 2.0690172f), half( 2.7325896f)
};

static inline float tq4_sign(uint g) {
    uint h = g * 0x9E3779B9u + 0x7F4A7C15u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

static inline uchar tq4_quantize_scalar(float w) {
    const float a = metal::abs(w);
    const uint mag = uint(a >= 0.2582217f) + uint(a >= 0.5224037f) + uint(a >= 0.7995498f)
                   + uint(a >= 1.0992858f) + uint(a >= 1.4371388f) + uint(a >= 1.8435318f)
                   + uint(a >= 2.4008034f);
    return uchar((w >= 0.0f) ? (8u + mag) : (7u - mag));
}

static inline void fwht_64_scaled(thread float& a, thread float& b, uint lane) {
    const float t0 = a + b;
    const float t1 = a - b;
    a = t0;
    b = t1;
    #pragma unroll
    for (ushort s = 1; s <= 16; s <<= 1) {
        const float oa = metal::simd_shuffle_xor(a, s);
        const float ob = metal::simd_shuffle_xor(b, s);
        const bool hi = (lane & uint(s)) != 0u;
        a = hi ? (oa - a) : (a + oa);
        b = hi ? (ob - b) : (b + ob);
    }
    a *= 0.125f;
    b *= 0.125f;
}

#endif // PUPS_COMMON_HELPERS_H

static inline half4 gdn_load_bf4_h4(const device bfloat* ptr) {
    const ushort4 u = ushort4(*reinterpret_cast<const device packed_ushort4*>(ptr));
    return half4(
        half(as_type<bfloat>(u.x)),
        half(as_type<bfloat>(u.y)),
        half(as_type<bfloat>(u.z)),
        half(as_type<bfloat>(u.w)));
}

static inline half4 gdn_bf4_u2_to_h4(uint2 u2) {
    return half4(
        half(as_type<float>(u2.x << 16)),
        half(as_type<float>(u2.x & 0xFFFF0000u)),
        half(as_type<float>(u2.y << 16)),
        half(as_type<float>(u2.y & 0xFFFF0000u)));
}

static inline float4 gdn_bf4_u2_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u));
}

static inline float4 gdn_load_bf4_f32(const device bfloat* ptr) {
    const ushort4 u = ushort4(*reinterpret_cast<const device packed_ushort4*>(ptr));
    return float4(
        float(as_type<bfloat>(u.x)),
        float(as_type<bfloat>(u.y)),
        float(as_type<bfloat>(u.z)),
        float(as_type<bfloat>(u.w)));
}

static inline void gdn_store_bf4_f32(device bfloat* dst, float4 v) {
    *reinterpret_cast<device packed_ushort4*>(dst) = packed_ushort4(
        as_type<ushort>(bfloat(v.x)),
        as_type<ushort>(bfloat(v.y)),
        as_type<ushort>(bfloat(v.z)),
        as_type<ushort>(bfloat(v.w)));
}

static inline uint qsa_ordered_key_32(float x) {
    const uint bits = as_type<uint>(x);
    // Bitwise IEEE-754 finite/sign check (-ffast-math safe):
    // Non-negative finite floats satisfy bits < 0x7F800000u and map monotonically to [0x80000000u..0xFF7FFFFFu].
    // Negative values (including -FLT_MAX sentinel), +/-Inf, and +/-NaN satisfy bits >= 0x7F800000u -> key 0.
    return (bits < 0x7F800000u) ? (bits | 0x80000000u) : 0u;
}

// =============================================================================
// PART A: GATED DELTANET (GDN) KERNELS (Hk=16, Hv=32, Dk=Dv=128, C=8192, k=4)
// =============================================================================

// -----------------------------------------------------------------------------
// 1. gdn_conv_and_gates: Causal Conv1d(k=4, 8192) + SiLU + Optional Q/K L2Norm
//    + FP32 g/beta Gates + Conv State Update (+ Optional Rollback History)
// -----------------------------------------------------------------------------
// Grid:  threadgroups = (1, (T + 3) / 4, 64), threadsPerThreadgroup = (32, 1, 1)
//        z = 0..63 covers 16 Q heads (0..15), 16 K heads (16..31), 32 V heads (32..63).

struct GdnConvGatesParams {
    uint T;
    uint qkv_stride;    // 8192 (separate mixed_qkv) or 12288 (fused in_proj_qkvz)
    uint apply_l2norm;  // 1 -> also L2-norm Q (* 1/sqrt(128)) and K in-register! 0 -> raw silu
    uint write_history; // 1 -> save conv_history[3 + T, 8192] for rollback
    uint keep;          // used by gdn_rollback_conv_state
    uint pad;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void gdn_conv_and_gates(
    const device bfloat* mixed_qkv      [[buffer(0)]], // [T, qkv_stride] (first 8192 = Q,K,V)
    const device bfloat* conv_state_in  [[buffer(1)]], // [3, 8192]
    const device bfloat* conv_w         [[buffer(2)]], // [8192, 4]
    const device bfloat* ab_in          [[buffer(3)]], // [T, 64] ([0..31]=a, [32..63]=b)
    const device float*  A_log          [[buffer(4)]], // [32]
    const device float*  dt_bias        [[buffer(5)]], // [32]
    device bfloat*       q_out          [[buffer(6)]], // [T, 16, 128]
    device bfloat*       k_out          [[buffer(7)]], // [T, 16, 128]
    device bfloat*       v_out          [[buffer(8)]], // [T, 32, 128]
    device float*        g_out          [[buffer(9)]], // [T, 32]
    device float*        beta_out       [[buffer(10)]], // [T, 32]
    device bfloat*       conv_state_out [[buffer(11)]], // [3, 8192]
    device bfloat*       conv_history   [[buffer(12)]], // [3 + T, 8192] (if write_history != 0)
    constant GdnConvGatesParams& p      [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint HK = 16u;
    constexpr uint HV = 32u;
    constexpr uint D  = 128u;
    constexpr uint C  = 8192u;
    constexpr float INV_SQRT_128 = 0.08838834764831845f;

    const uint tile = tgid.y;
    const uint head = tgid.z; // 0..63
    const uint t0 = tile * 4u;
    if (t0 >= p.T || head >= 64u) {
        return;
    }
    const uint u_cnt = (t0 + 4u <= p.T) ? 4u : (p.T - t0);
    const bool is_last_tile = (t0 + 4u >= p.T);
    const uint c0 = head * D + lane * 4u;

    float4 taps[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        taps[i] = gdn_load_bf4_f32(conv_w + ulong(c0 + i) * 4ul);
    }

    float4 raw_rows[7];
    const uint n_rows = u_cnt + 3u;
    #pragma unroll
    for (uint j = 0u; j < 7u; ++j) {
        if (j < n_rows) {
            const uint r = t0 + j;
            const device bfloat* src = (r < 3u)
                ? (conv_state_in + ulong(r) * ulong(C) + ulong(c0))
                : (mixed_qkv + ulong(r - 3u) * ulong(p.qkv_stride) + ulong(c0));
            raw_rows[j] = gdn_load_bf4_f32(src);
        }
    }

    if (is_last_tile) {
        float4 cs0, cs1, cs2;
        if (u_cnt == 4u) {
            cs0 = raw_rows[4]; cs1 = raw_rows[5]; cs2 = raw_rows[6];
        } else if (u_cnt == 3u) {
            cs0 = raw_rows[3]; cs1 = raw_rows[4]; cs2 = raw_rows[5];
        } else if (u_cnt == 2u) {
            cs0 = raw_rows[2]; cs1 = raw_rows[3]; cs2 = raw_rows[4];
        } else {
            cs0 = raw_rows[1]; cs1 = raw_rows[2]; cs2 = raw_rows[3];
        }
        gdn_store_bf4_f32(conv_state_out + 0ul * ulong(C) + ulong(c0), cs0);
        gdn_store_bf4_f32(conv_state_out + 1ul * ulong(C) + ulong(c0), cs1);
        gdn_store_bf4_f32(conv_state_out + 2ul * ulong(C) + ulong(c0), cs2);
    }

    if (p.write_history != 0u) {
        if (tile == 0u) {
            gdn_store_bf4_f32(conv_history + 0ul * ulong(C) + ulong(c0), raw_rows[0]);
            gdn_store_bf4_f32(conv_history + 1ul * ulong(C) + ulong(c0), raw_rows[1]);
            gdn_store_bf4_f32(conv_history + 2ul * ulong(C) + ulong(c0), raw_rows[2]);
        }
        for (uint u = 0u; u < u_cnt; ++u) {
            gdn_store_bf4_f32(conv_history + ulong(3u + t0 + u) * ulong(C) + ulong(c0), raw_rows[u + 3u]);
        }
    }

    const bool is_v = (head >= 32u);
    const bool is_q = (head < 16u);

    #pragma unroll
    for (uint u = 0u; u < 4u; ++u) {
        if (u >= u_cnt) {
            break;
        }
        float4 xv;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            float acc = raw_rows[u][i] * taps[i].x;
            acc = metal::fma(raw_rows[u + 1u][i], taps[i].y, acc);
            acc = metal::fma(raw_rows[u + 2u][i], taps[i].z, acc);
            acc = metal::fma(raw_rows[u + 3u][i], taps[i].w, acc);
            const float conv_f = float(bfloat(acc));
            xv[i] = float(bfloat(pups_silu_f32(conv_f)));
        }

        const ulong t_abs = ulong(t0 + u);
        if (is_v) {
            const uint hv = head - 32u;
            gdn_store_bf4_f32(v_out + (t_abs * ulong(HV) + ulong(hv)) * ulong(D) + ulong(lane) * 4ul, xv);
        } else {
            if (p.apply_l2norm != 0u) {
                const float sq = metal::fma(xv.x, xv.x, metal::fma(xv.y, xv.y, metal::fma(xv.z, xv.z, xv.w * xv.w)));
                float inv = metal::rsqrt(metal::simd_sum(sq) + 1e-6f);
                if (is_q) {
                    inv *= INV_SQRT_128;
                }
                xv *= inv;
            }
            device bfloat* dst = is_q ? q_out : k_out;
            const uint hk = is_q ? head : (head - HK);
            gdn_store_bf4_f32(dst + (t_abs * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul, xv);
        }
    }

    // Piggyback FP32 g & beta computation on V-head TGs (0 extra TGs).
    if (is_v && lane < u_cnt) {
        const uint hv = head - 32u;
        const ulong t_abs = ulong(t0 + lane);
        const ulong ab_row = t_abs * 64ul;
        const float a_val = float(ab_in[ab_row + ulong(hv)]);
        const float b_val = float(ab_in[ab_row + 32ul + ulong(hv)]);
        const float sp = pups_softplus_f32(a_val + dt_bias[hv]);
        const float neg_a_sp = -metal::exp(A_log[hv]) * sp;
        const ulong g_idx = t_abs * ulong(HV) + ulong(hv);
        g_out[g_idx] = (neg_a_sp < -104.0f) ? 0.0f : metal::exp(neg_a_sp);
        beta_out[g_idx] = pups_sigmoid_f32(b_val);
    }
}

// -----------------------------------------------------------------------------
// 1b. gdn_conv_and_gates_prefill: High-throughput prefill variant (16 toks/TG,
//     4 SGs = 4 heads/TG, rolling 4-row window -> 4x fewer conv_w reloads,
//     hardware fast::exp for BF16-rounded SiLU -> 1.78x faster at T=512!)
// -----------------------------------------------------------------------------
// Grid:  threadgroups = (1, (T + 15) / 16, 16), threadsPerThreadgroup = (32, 4, 1)

static inline float gdn_fast_sigmoid_f32(float x) {
    const float y = 1.0f / (1.0f + metal::fast::exp(metal::fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_conv_and_gates_prefill(
    const device bfloat* mixed_qkv      [[buffer(0)]], // [T, qkv_stride] (first 8192 = Q,K,V)
    const device bfloat* conv_state_in  [[buffer(1)]], // [3, 8192]
    const device bfloat* conv_w         [[buffer(2)]], // [8192, 4]
    const device bfloat* ab_in          [[buffer(3)]], // [T, 64] ([0..31]=a, [32..63]=b)
    const device float*  A_log          [[buffer(4)]], // [32]
    const device float*  dt_bias        [[buffer(5)]], // [32]
    device bfloat*       q_out          [[buffer(6)]], // [T, 16, 128]
    device bfloat*       k_out          [[buffer(7)]], // [T, 16, 128]
    device bfloat*       v_out          [[buffer(8)]], // [T, 32, 128]
    device float*        g_out          [[buffer(9)]], // [T, 32]
    device float*        beta_out       [[buffer(10)]], // [T, 32]
    device bfloat*       conv_state_out [[buffer(11)]], // [3, 8192]
    device bfloat*       conv_history   [[buffer(12)]], // [3 + T, 8192] (if write_history != 0)
    constant GdnConvGatesParams& p      [[buffer(13)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint HK = 16u;
    constexpr uint HV = 32u;
    constexpr uint D  = 128u;
    constexpr uint C  = 8192u;
    constexpr float INV_SQRT_128 = 0.08838834764831845f;

    const uint t0 = tgid.y * 16u;
    const uint head = tgid.z * 4u + sg; // 0..63
    if (t0 >= p.T || head >= 64u) {
        return;
    }
    const uint u_cnt = metal::min(16u, p.T - t0);
    const bool is_last_tile = (t0 + 16u >= p.T);
    const uint c0 = head * D + lane * 4u;

    float4 taps[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        taps[i] = gdn_load_bf4_f32(conv_w + ulong(c0 + i) * 4ul);
    }

    #define GDN_LOAD_CONV_ROW(R) gdn_load_bf4_f32(((R) < 3u) \
        ? (conv_state_in + ulong(R) * ulong(C) + ulong(c0)) \
        : (mixed_qkv + ulong((R) - 3u) * ulong(p.qkv_stride) + ulong(c0)))

    float4 r0 = GDN_LOAD_CONV_ROW(t0 + 0u);
    float4 r1 = GDN_LOAD_CONV_ROW(t0 + 1u);
    float4 r2 = GDN_LOAD_CONV_ROW(t0 + 2u);

    if (p.write_history != 0u && t0 == 0u) {
        gdn_store_bf4_f32(conv_history + 0ul * ulong(C) + ulong(c0), r0);
        gdn_store_bf4_f32(conv_history + 1ul * ulong(C) + ulong(c0), r1);
        gdn_store_bf4_f32(conv_history + 2ul * ulong(C) + ulong(c0), r2);
    }

    const bool is_v = (head >= 32u);
    const bool is_q = (head < 16u);

    for (uint u = 0u; u < u_cnt; ++u) {
        const float4 r3 = GDN_LOAD_CONV_ROW(t0 + u + 3u);
        if (p.write_history != 0u) {
            gdn_store_bf4_f32(conv_history + ulong(3u + t0 + u) * ulong(C) + ulong(c0), r3);
        }

        float4 xv;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            float acc = r0[i] * taps[i].x;
            acc = metal::fma(r1[i], taps[i].y, acc);
            acc = metal::fma(r2[i], taps[i].z, acc);
            acc = metal::fma(r3[i], taps[i].w, acc);
            const float conv_f = float(bfloat(acc));
            xv[i] = float(bfloat(conv_f * gdn_fast_sigmoid_f32(conv_f)));
        }

        const ulong t_abs = ulong(t0 + u);
        if (is_v) {
            const uint hv = head - 32u;
            gdn_store_bf4_f32(v_out + (t_abs * ulong(HV) + ulong(hv)) * ulong(D) + ulong(lane) * 4ul, xv);
        } else {
            if (p.apply_l2norm != 0u) {
                const float sq = metal::fma(xv.x, xv.x, metal::fma(xv.y, xv.y, metal::fma(xv.z, xv.z, xv.w * xv.w)));
                float inv = metal::rsqrt(metal::simd_sum(sq) + 1e-6f);
                if (is_q) {
                    inv *= INV_SQRT_128;
                }
                xv *= inv;
            }
            device bfloat* dst = is_q ? q_out : k_out;
            const uint hk = is_q ? head : (head - HK);
            gdn_store_bf4_f32(dst + (t_abs * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul, xv);
        }
        r0 = r1;
        r1 = r2;
        r2 = r3;
    }
    #undef GDN_LOAD_CONV_ROW

    if (is_last_tile) {
        gdn_store_bf4_f32(conv_state_out + 0ul * ulong(C) + ulong(c0), r0);
        gdn_store_bf4_f32(conv_state_out + 1ul * ulong(C) + ulong(c0), r1);
        gdn_store_bf4_f32(conv_state_out + 2ul * ulong(C) + ulong(c0), r2);
    }

    if (is_v && lane < u_cnt) {
        const uint hv = head - 32u;
        const ulong t_abs = ulong(t0 + lane);
        const ulong ab_row = t_abs * 64ul;
        const float a_val = float(ab_in[ab_row + ulong(hv)]);
        const float b_val = float(ab_in[ab_row + 32ul + ulong(hv)]);
        const float sp = pups_softplus_f32(a_val + dt_bias[hv]);
        const float neg_a_sp = -metal::exp(A_log[hv]) * sp;
        const ulong g_idx = t_abs * ulong(HV) + ulong(hv);
        g_out[g_idx] = (neg_a_sp < -104.0f) ? 0.0f : metal::exp(neg_a_sp);
        beta_out[g_idx] = pups_sigmoid_f32(b_val);
    }
}

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_rollback_conv_state(
    const device bfloat* conv_history   [[buffer(0)]], // [3 + T, 8192]
    device bfloat*       conv_state_out [[buffer(1)]], // [3, 8192]
    constant GdnConvGatesParams& p      [[buffer(2)]], // p.keep = accepted token count
    uint2 gid [[thread_position_in_grid]])
{
    constexpr uint C = 8192u;
    const uint c = gid.x;
    const uint s = gid.y;
    if (c >= C || s >= 3u) {
        return;
    }
    conv_state_out[ulong(s) * ulong(C) + ulong(c)] =
        conv_history[ulong(p.keep + s) * ulong(C) + ulong(c)];
}

// -----------------------------------------------------------------------------
// 2. gdn_l2norm_qk: Standalone L2-Norm on Q[T, 16, 128] (* 1/sqrt(128)) & K[T, 16, 128]
// -----------------------------------------------------------------------------
// Grid:  threadgroups = (T * 32, 1, 1), threadsPerThreadgroup = (32, 1, 1)
//        tg_id % 32: 0..15 = Q heads, 16..31 = K heads.

struct GdnL2NormParams {
    uint  T;
    float eps; // 1e-6f
};

[[max_total_threads_per_threadgroup(32)]]
kernel void gdn_l2norm_qk(
    device bfloat* q_inout    [[buffer(0)]], // [T, 16, 128] in-place
    device bfloat* k_inout    [[buffer(1)]], // [T, 16, 128] in-place
    constant GdnL2NormParams& p [[buffer(2)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    constexpr float INV_SQRT_128 = 0.08838834764831845f;
    if (tg_id >= p.T * 32u) {
        return;
    }
    const uint t = tg_id >> 5;
    const uint h = tg_id & 31u;
    const bool is_q = (h < 16u);
    const uint hk = is_q ? h : (h - 16u);
    device bfloat* ptr = (is_q ? q_inout : k_inout) + (ulong(t) * 16ul + ulong(hk)) * 128ul + ulong(lane) * 4ul;

    float4 v = gdn_load_bf4_f32(ptr);
    const float sq = metal::fma(v.x, v.x, metal::fma(v.y, v.y, metal::fma(v.z, v.z, v.w * v.w)));
    float inv = metal::rsqrt(metal::simd_sum(sq) + p.eps);
    if (is_q) {
        inv *= INV_SQRT_128;
    }
    gdn_store_bf4_f32(ptr, v * inv);
}

// -----------------------------------------------------------------------------
// 3. gdn_step_t1_fused: Fused T=1 GDN Megakernel (Delta Rule + Gated RMSNorm!)
//    1 TG of 128 threads (4 SGs) per hv in 0..31, 528 B TG SRAM!
// -----------------------------------------------------------------------------
// Grid:  threadgroups = (32, 1, 1), threadsPerThreadgroup = (128, 1, 1)

struct GdnStepT1Params {
    uint  z_offset;  // 0 if separate z[4096], or 8192 if reading straight from fused qkvz[12288]
    float eps;       // 1e-6f
    uint  prev_keep; // 0 -> normal T=1; >0 -> fold prev_keep accepted tokens from prev_* into S first
    uint  pad;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_step_t1_fused(
    const device bfloat* q_in      [[buffer(0)]], // [16, 128]
    const device bfloat* k_in      [[buffer(1)]], // [16, 128]
    const device bfloat* v_in      [[buffer(2)]], // [32, 128]
    const device float*  g_in      [[buffer(3)]], // [32]
    const device float*  beta_in   [[buffer(4)]], // [32]
    const device bfloat* z_in      [[buffer(5)]], // [4096] (or qkvz[12288] with z_offset=8192)
    const device bfloat* norm_w    [[buffer(6)]], // [128] raw weight (NO +1.0!)
    device float*        state     [[buffer(7)]], // [32, 128, 128] FP32 in-place
    device bfloat*       y_norm    [[buffer(8)]], // [4096] BF16
    const device bfloat* prev_k    [[buffer(9)]], // [prev_keep, 16, 128] (used when prev_keep > 0)
    const device bfloat* prev_v    [[buffer(10)]], // [prev_keep, 32, 128]
    const device float*  prev_g    [[buffer(11)]], // [prev_keep, 32]
    const device float*  prev_beta [[buffer(12)]], // [prev_keep, 32]
    constant GdnStepT1Params& p    [[buffer(13)]],
    uint hv   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (hv >= 32u) {
        return;
    }
    const uint hk = hv >> 1;
    const uint d0 = lane * 4u;

    // Keep q_in[128] and k_in[128] in registers (4 elems/lane across 32 lanes).
    const float4 qv = gdn_load_bf4_f32(q_in + ulong(hk) * 128ul + ulong(d0));
    const float4 kv = gdn_load_bf4_f32(k_in + ulong(hk) * 128ul + ulong(d0));
    // Single-reduction algebraic fusion: dot(sv + d*kv, qv) = dot(sv, qv) + d * dot(kv, qv).
    const float kq_dot = metal::simd_sum(metal::dot(kv, qv));
    const float gt = g_in[hv];
    const float bt = beta_in[hv];

    const device bfloat* v_head = v_in + ulong(hv) * 128ul;
    device float4* st4_head = reinterpret_cast<device float4*>(state + ulong(hv) * 16384ul);

    threadgroup float tg_y[128];
    threadgroup float tg_sq[4];

    // Each of the 4 SGs owns 32 contiguous dv rows; unroll 4x for 4x memory-level parallelism!
    const uint dv_start = sg * 32u;
    for (uint r = 0u; r < 32u; r += 4u) {
        const uint dv = dv_start + r;
        const ulong s_idx = ulong(dv) * 32ul + ulong(lane);
        float4 sv0 = st4_head[s_idx +  0ul];
        float4 sv1 = st4_head[s_idx + 32ul];
        float4 sv2 = st4_head[s_idx + 64ul];
        float4 sv3 = st4_head[s_idx + 96ul];

        // Optional lazy GDN commit: fold accepted tokens from previous verify round in registers.
        if (p.prev_keep > 0u) {
            const device bfloat* pk_ptr = prev_k + ulong(hk) * 128ul + ulong(d0);
            const device bfloat* pv_ptr = prev_v + ulong(hv) * 128ul + ulong(dv);
            const device float*  pg_ptr = prev_g;
            const device float*  pb_ptr = prev_beta;
            for (uint pt = 0u; pt < p.prev_keep; ++pt) {
                const float pgt = pg_ptr[hv];
                const float pbt = pb_ptr[hv];
                const float4 pkv = gdn_load_bf4_f32(pk_ptr);
                const float4 pvv = gdn_load_bf4_f32(pv_ptr);
                sv0 *= pgt;
                sv1 *= pgt;
                sv2 *= pgt;
                sv3 *= pgt;
                const float pd0 = (pvv.x - metal::simd_sum(metal::dot(sv0, pkv))) * pbt;
                const float pd1 = (pvv.y - metal::simd_sum(metal::dot(sv1, pkv))) * pbt;
                const float pd2 = (pvv.z - metal::simd_sum(metal::dot(sv2, pkv))) * pbt;
                const float pd3 = (pvv.w - metal::simd_sum(metal::dot(sv3, pkv))) * pbt;
                sv0 = metal::fma(pkv, float4(pd0), sv0);
                sv1 = metal::fma(pkv, float4(pd1), sv1);
                sv2 = metal::fma(pkv, float4(pd2), sv2);
                sv3 = metal::fma(pkv, float4(pd3), sv3);
                pk_ptr += 16ul * 128ul;
                pv_ptr += 32ul * 128ul;
                pg_ptr += 32ul;
                pb_ptr += 32ul;
            }
        }

        sv0 *= gt;
        sv1 *= gt;
        sv2 *= gt;
        sv3 *= gt;
        const float4 vv = gdn_load_bf4_f32(v_head + dv);

        // Compute dot(sv, kv) and dot(sv, qv) independently before updating sv so both
        // reductions overlap and y = sq_sum + d * kq_dot executes in parallel with sv' stores.
        const float sk0 = metal::dot(sv0, kv);
        const float sq0 = metal::dot(sv0, qv);
        const float sk1 = metal::dot(sv1, kv);
        const float sq1 = metal::dot(sv1, qv);
        const float sk2 = metal::dot(sv2, kv);
        const float sq2 = metal::dot(sv2, qv);
        const float sk3 = metal::dot(sv3, kv);
        const float sq3 = metal::dot(sv3, qv);

        const float d0v = (vv.x - metal::simd_sum(sk0)) * bt;
        const float d1v = (vv.y - metal::simd_sum(sk1)) * bt;
        const float d2v = (vv.z - metal::simd_sum(sk2)) * bt;
        const float d3v = (vv.w - metal::simd_sum(sk3)) * bt;

        const float y0 = metal::fma(d0v, kq_dot, metal::simd_sum(sq0));
        const float y1 = metal::fma(d1v, kq_dot, metal::simd_sum(sq1));
        const float y2 = metal::fma(d2v, kq_dot, metal::simd_sum(sq2));
        const float y3 = metal::fma(d3v, kq_dot, metal::simd_sum(sq3));

        st4_head[s_idx +  0ul] = metal::fma(kv, float4(d0v), sv0);
        st4_head[s_idx + 32ul] = metal::fma(kv, float4(d1v), sv1);
        st4_head[s_idx + 64ul] = metal::fma(kv, float4(d2v), sv2);
        st4_head[s_idx + 96ul] = metal::fma(kv, float4(d3v), sv3);

        if (lane == 0u) {
            tg_y[dv + 0u] = y0;
            tg_y[dv + 1u] = y1;
            tg_y[dv + 2u] = y2;
            tg_y[dv + 3u] = y3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused Qwen4RMSNormGated(y, z, norm_w, sigmoid) across all 128 threads (1 elem/thread).
    const float y_val = float(bfloat(tg_y[tid]));
    const float sq = metal::simd_sum(y_val * y_val);
    if (lane == 0u) {
        tg_sq[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_sq = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3];
    const float inv_rms = metal::rsqrt(tot_sq * (1.0f / 128.0f) + p.eps);
    const float normed = float(bfloat(y_val * inv_rms)) * float(norm_w[tid]);
    const float zv = float(z_in[ulong(p.z_offset) + ulong(hv) * 128ul + ulong(tid)]);
    const float sig = 1.0f / (1.0f + metal::fast::exp(-zv));
    y_norm[ulong(hv) * 128ul + ulong(tid)] = bfloat(normed * sig);
}

// -----------------------------------------------------------------------------
// 3b. gdn_fused_step_1: Super-Fused Single-Dispatch T=1 GDN Megakernel!
//     Collapses Conv1d(k=4) + SiLU + Q/K L2-Norm + FP32 g/beta + Conv State Update
//     + Optional Lazy prev_keep Fold + Delta-Rule SSM + Gated RMSNorm*Sigmoid
//     into ONE dispatch (cutting 30 dispatches + 30 barriers + 5 global scratch
//     buffer round-trips per T=1 token!). 1,304 B TG SRAM, 0-bit parity.
// -----------------------------------------------------------------------------
// Grid:  threadgroups = (32, 1, 1), threadsPerThreadgroup = (128, 1, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_fused_step_1(
    const device bfloat* mixed_qkv      [[buffer(0)]], // [12288] ([0..8191]=Q,K,V, [8192..12287]=Z)
    const device bfloat* conv_state_in  [[buffer(1)]], // [3, 8192]
    const device bfloat* conv_w         [[buffer(2)]], // [8192, 4]
    const device bfloat* ab_in          [[buffer(3)]], // [64] ([0..31]=a, [32..63]=b)
    const device float*  A_log          [[buffer(4)]], // [32]
    const device float*  dt_bias        [[buffer(5)]], // [32]
    const device bfloat* norm_w         [[buffer(6)]], // [128] raw weight (NO +1.0!)
    device float*        state          [[buffer(7)]], // [32, 128, 128] FP32 in-place
    device bfloat*       y_norm         [[buffer(8)]], // [4096] BF16
    device bfloat*       conv_state_out [[buffer(9)]], // [3, 8192]
    const device bfloat* prev_k         [[buffer(10)]], // [prev_keep, 16, 128]
    const device bfloat* prev_v         [[buffer(11)]], // [prev_keep, 32, 128]
    const device float*  prev_g         [[buffer(12)]], // [prev_keep, 32]
    const device float*  prev_beta      [[buffer(13)]], // [prev_keep, 32]
    constant GdnStepT1Params& p         [[buffer(14)]],
    uint hv   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (hv >= 32u) {
        return;
    }
    constexpr uint C = 8192u;
    constexpr uint D = 128u;
    constexpr float INV_SQRT_128 = 0.08838834764831845f;

    const uint hk = hv >> 1;
    const uint d0 = lane * 4u;

    alignas(16) threadgroup bfloat tg_q[128]; // 256 B
    alignas(16) threadgroup bfloat tg_k[128]; // 256 B
    alignas(16) threadgroup bfloat tg_v[128]; // 256 B
    threadgroup float tg_gb[2];               //   8 B
    threadgroup float tg_y[128];              // 512 B
    threadgroup float tg_sq[4];               //  16 B

    // Phase 1: Parallel 4-SG Conv1d(k=4) + SiLU + Q/K L2-Norm + FP32 g/beta + Conv State Update
    if (sg < 3u) {
        const uint head = (sg == 0u) ? hk : ((sg == 1u) ? (16u + hk) : (32u + hv));
        const uint c0 = head * D + d0;

        float4 taps[4];
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            taps[i] = gdn_load_bf4_f32(conv_w + ulong(c0 + i) * 4ul);
        }

        const float4 r0 = gdn_load_bf4_f32(conv_state_in + 0ul * ulong(C) + ulong(c0));
        const float4 r1 = gdn_load_bf4_f32(conv_state_in + 1ul * ulong(C) + ulong(c0));
        const float4 r2 = gdn_load_bf4_f32(conv_state_in + 2ul * ulong(C) + ulong(c0));
        const float4 r3 = gdn_load_bf4_f32(mixed_qkv + ulong(c0));

        // Update conv_state_out exactly once per channel across all 32 TGs (no races).
        if (sg == 2u || (hv & 1u) == 0u) {
            gdn_store_bf4_f32(conv_state_out + 0ul * ulong(C) + ulong(c0), r1);
            gdn_store_bf4_f32(conv_state_out + 1ul * ulong(C) + ulong(c0), r2);
            gdn_store_bf4_f32(conv_state_out + 2ul * ulong(C) + ulong(c0), r3);
        }

        float4 xv;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            float acc = r0[i] * taps[i].x;
            acc = metal::fma(r1[i], taps[i].y, acc);
            acc = metal::fma(r2[i], taps[i].z, acc);
            acc = metal::fma(r3[i], taps[i].w, acc);
            const float conv_f = float(bfloat(acc));
            xv[i] = float(bfloat(pups_silu_f32(conv_f)));
        }

        if (sg < 2u) {
            const float sq = metal::fma(xv.x, xv.x, metal::fma(xv.y, xv.y, metal::fma(xv.z, xv.z, xv.w * xv.w)));
            float inv = metal::rsqrt(metal::simd_sum(sq) + 1e-6f);
            if (sg == 0u) {
                inv *= INV_SQRT_128;
            }
            xv *= inv;
        }

        threadgroup bfloat* dst = (sg == 0u) ? tg_q : ((sg == 1u) ? tg_k : tg_v);
        *reinterpret_cast<threadgroup ushort4*>(dst + d0) = ushort4(
            as_type<ushort>(bfloat(xv.x)),
            as_type<ushort>(bfloat(xv.y)),
            as_type<ushort>(bfloat(xv.z)),
            as_type<ushort>(bfloat(xv.w)));
    } else if (lane == 0u) {
        const float a_val = float(ab_in[hv]);
        const float b_val = float(ab_in[32u + hv]);
        const float sp = pups_softplus_f32(a_val + dt_bias[hv]);
        const float neg_a_sp = -metal::exp(A_log[hv]) * sp;
        tg_gb[0] = (neg_a_sp < -104.0f) ? 0.0f : metal::exp(neg_a_sp);
        tg_gb[1] = pups_sigmoid_f32(b_val);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: Delta-Rule SSM (+ optional lazy prev_keep fold) + Gated RMSNorm*Sigmoid
    const float4 qv = gdn_bf4_u2_to_f4(*reinterpret_cast<const threadgroup uint2*>(tg_q + d0));
    const float4 kv = gdn_bf4_u2_to_f4(*reinterpret_cast<const threadgroup uint2*>(tg_k + d0));
    const float kq_dot = metal::simd_sum(metal::dot(kv, qv));
    const float gt = tg_gb[0];
    const float bt = tg_gb[1];

    device float4* st4_head = reinterpret_cast<device float4*>(state + ulong(hv) * 16384ul);

    const uint dv_start = sg * 32u;
    for (uint r = 0u; r < 32u; r += 4u) {
        const uint dv = dv_start + r;
        const ulong s_idx = ulong(dv) * 32ul + ulong(lane);
        float4 sv0 = st4_head[s_idx +  0ul];
        float4 sv1 = st4_head[s_idx + 32ul];
        float4 sv2 = st4_head[s_idx + 64ul];
        float4 sv3 = st4_head[s_idx + 96ul];

        if (p.prev_keep > 0u) {
            const device bfloat* pk_ptr = prev_k + ulong(hk) * 128ul + ulong(d0);
            const device bfloat* pv_ptr = prev_v + ulong(hv) * 128ul + ulong(dv);
            const device float*  pg_ptr = prev_g;
            const device float*  pb_ptr = prev_beta;
            for (uint pt = 0u; pt < p.prev_keep; ++pt) {
                const float pgt = pg_ptr[hv];
                const float pbt = pb_ptr[hv];
                const float4 pkv = gdn_load_bf4_f32(pk_ptr);
                const float4 pvv = gdn_load_bf4_f32(pv_ptr);
                sv0 *= pgt;
                sv1 *= pgt;
                sv2 *= pgt;
                sv3 *= pgt;
                const float pd0 = (pvv.x - metal::simd_sum(metal::dot(sv0, pkv))) * pbt;
                const float pd1 = (pvv.y - metal::simd_sum(metal::dot(sv1, pkv))) * pbt;
                const float pd2 = (pvv.z - metal::simd_sum(metal::dot(sv2, pkv))) * pbt;
                const float pd3 = (pvv.w - metal::simd_sum(metal::dot(sv3, pkv))) * pbt;
                sv0 = metal::fma(pkv, float4(pd0), sv0);
                sv1 = metal::fma(pkv, float4(pd1), sv1);
                sv2 = metal::fma(pkv, float4(pd2), sv2);
                sv3 = metal::fma(pkv, float4(pd3), sv3);
                pk_ptr += 16ul * 128ul;
                pv_ptr += 32ul * 128ul;
                pg_ptr += 32ul;
                pb_ptr += 32ul;
            }
        }

        sv0 *= gt;
        sv1 *= gt;
        sv2 *= gt;
        sv3 *= gt;
        const float4 vv = float4(float(tg_v[dv + 0u]), float(tg_v[dv + 1u]), float(tg_v[dv + 2u]), float(tg_v[dv + 3u]));

        const float sk0 = metal::dot(sv0, kv);
        const float sq0 = metal::dot(sv0, qv);
        const float sk1 = metal::dot(sv1, kv);
        const float sq1 = metal::dot(sv1, qv);
        const float sk2 = metal::dot(sv2, kv);
        const float sq2 = metal::dot(sv2, qv);
        const float sk3 = metal::dot(sv3, kv);
        const float sq3 = metal::dot(sv3, qv);

        const float d0v = (vv.x - metal::simd_sum(sk0)) * bt;
        const float d1v = (vv.y - metal::simd_sum(sk1)) * bt;
        const float d2v = (vv.z - metal::simd_sum(sk2)) * bt;
        const float d3v = (vv.w - metal::simd_sum(sk3)) * bt;

        const float y0 = metal::fma(d0v, kq_dot, metal::simd_sum(sq0));
        const float y1 = metal::fma(d1v, kq_dot, metal::simd_sum(sq1));
        const float y2 = metal::fma(d2v, kq_dot, metal::simd_sum(sq2));
        const float y3 = metal::fma(d3v, kq_dot, metal::simd_sum(sq3));

        st4_head[s_idx +  0ul] = metal::fma(kv, float4(d0v), sv0);
        st4_head[s_idx + 32ul] = metal::fma(kv, float4(d1v), sv1);
        st4_head[s_idx + 64ul] = metal::fma(kv, float4(d2v), sv2);
        st4_head[s_idx + 96ul] = metal::fma(kv, float4(d3v), sv3);

        if (lane == 0u) {
            tg_y[dv + 0u] = y0;
            tg_y[dv + 1u] = y1;
            tg_y[dv + 2u] = y2;
            tg_y[dv + 3u] = y3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float y_val = float(bfloat(tg_y[tid]));
    const float sq = metal::simd_sum(y_val * y_val);
    if (lane == 0u) {
        tg_sq[sg] = sq;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_sq = tg_sq[0] + tg_sq[1] + tg_sq[2] + tg_sq[3];
    const float inv_rms = metal::rsqrt(tot_sq * (1.0f / 128.0f) + p.eps);
    const float normed = float(bfloat(y_val * inv_rms)) * float(norm_w[tid]);
    const float zv = float(mixed_qkv[ulong(p.z_offset) + ulong(hv) * 128ul + ulong(tid)]);
    const float sig = 1.0f / (1.0f + metal::fast::exp(-zv));
    y_norm[ulong(hv) * 128ul + ulong(tid)] = bfloat(normed * sig);
}

// -----------------------------------------------------------------------------
// 3c. gdn_step_multi_fused: Fused T=1..8 GDN Recurrence + Lazy Commit + Gated RMSNorm!
//     1 TG of 256 threads (8 SGs) per hv in 0..31, 6,208 B TG SRAM:
//       - Loads Q/K/g/beta ONCE per head (8x fewer device loads vs 8 TGs/head!)
//       - Fuses gdn_norm_sigmoid_128 in-SRAM (cuts 30 dispatches + 30 barriers + attn_y RT!)
//       - Bit-exact parity with gdn_recurrence_multi + gdn_norm_sigmoid_128!
// -----------------------------------------------------------------------------
// Grid:  threadgroups = (32, 1, 1), threadsPerThreadgroup = (256, 1, 1)

struct GdnStepMultiParams {
    uint  T;           // 1..8
    uint  write_state; // 1 -> write updated post-round state; 0 -> skip post-round write
    uint  prev_keep;   // 0 -> normal; >0 -> fold prev_keep accepted tokens into S first
    uint  z_stride;    // 12288 (fused qkvz) or 4096
    uint  z_offset;    // 8192 (fused qkvz) or 0
    float eps;         // 1e-6f
    uint  pad0;
    uint  pad1;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_step_multi_fused(
    const device bfloat* q_in      [[buffer(0)]], // [T, 16, 128]
    const device bfloat* k_in      [[buffer(1)]], // [T, 16, 128]
    const device bfloat* v_in      [[buffer(2)]], // [T, 32, 128]
    const device float*  g_in      [[buffer(3)]], // [T, 32]
    const device float*  beta_in   [[buffer(4)]], // [T, 32]
    const device bfloat* z_in      [[buffer(5)]], // [T, z_stride]
    const device bfloat* norm_w    [[buffer(6)]], // [128] raw weight (NO +1.0!)
    const device float*  state_in  [[buffer(7)]], // [32, 128, 128] FP32
    device bfloat*       y_norm    [[buffer(8)]], // [T, 4096] BF16
    device float*        state_out [[buffer(9)]], // [32, 128, 128] FP32
    const device bfloat* prev_k    [[buffer(10)]], // [prev_keep, 16, 128]
    const device bfloat* prev_v    [[buffer(11)]], // [prev_keep, 32, 128]
    const device float*  prev_g    [[buffer(12)]], // [prev_keep, 32]
    const device float*  prev_beta [[buffer(13)]], // [prev_keep, 32]
    constant GdnStepMultiParams& p [[buffer(14)]],
    uint hv   [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint lane [[thread_index_in_simdgroup]])      // 0..31
{
    if (hv >= 32u || p.T == 0u || p.T > 8u) {
        return;
    }
    const uint hk = hv >> 1;

    alignas(16) threadgroup half   tg_k[8 * 128]; // 2,048 B
    alignas(16) threadgroup half   tg_q[8 * 128]; // 2,048 B
    alignas(16) threadgroup bfloat tg_y[8 * 128]; // 2,048 B
    threadgroup float tg_g[8];                    //    32 B
    threadgroup float tg_b[8];                    //    32 B

    // Cooperative load of all T <= 8 tokens' Q/K/g/beta in ONE pass (1 SG per token).
    if (sg < p.T) {
        const ulong tk = ulong(sg) * 2048ul + ulong(hk) * 128ul + ulong(lane) * 4ul;
        *reinterpret_cast<threadgroup half4*>(tg_k + sg * 128u + lane * 4u) = gdn_load_bf4_h4(k_in + tk);
        *reinterpret_cast<threadgroup half4*>(tg_q + sg * 128u + lane * 4u) = gdn_load_bf4_h4(q_in + tk);
        if (lane == 0u) {
            tg_g[sg] = g_in[ulong(sg) * 32ul + ulong(hv)];
            tg_b[sg] = beta_in[ulong(sg) * 32ul + ulong(hv)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint row_in_sg   = lane >> 3;       // 0..3 (4 dv rows per SG)
    const uint lane_in_row = lane & 7u;       // 0..7 (8 lanes/row -> 16 dk cols/lane)
    const uint d0          = lane_in_row * 16u;

    // 8 SGs x 4 dv rows = 32 dv rows per pass -> 4 passes cover all 128 dv rows!
    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint dv = pass * 32u + sg * 4u + row_in_sg;
        const ulong st_base = (ulong(hv) * 128ul + ulong(dv)) * 128ul + ulong(d0);

        float4 s0, s1, s2, s3;
        {
            const device float4* st_src4 = reinterpret_cast<const device float4*>(state_in + st_base);
            s0 = st_src4[0];
            s1 = st_src4[1];
            s2 = st_src4[2];
            s3 = st_src4[3];
        }

        // Lazy GDN commit: fold prev_keep accepted tokens from previous verify round in registers.
        if (p.prev_keep > 0u) {
            const device bfloat* pk_ptr = prev_k + ulong(hk) * 128ul + ulong(d0);
            const device bfloat* pv_ptr = prev_v + ulong(hv) * 128ul;
            const device float*  pg_ptr = prev_g;
            const device float*  pb_ptr = prev_beta;
            for (uint pt = 0u; pt < p.prev_keep; ++pt) {
                const float pgt = pg_ptr[hv];
                const float pbt = pb_ptr[hv];
                const float pvt = float(pv_ptr[dv]);
                const float4 pk0 = gdn_load_bf4_f32(pk_ptr +  0ul);
                const float4 pk1 = gdn_load_bf4_f32(pk_ptr +  4ul);
                const float4 pk2 = gdn_load_bf4_f32(pk_ptr +  8ul);
                const float4 pk3 = gdn_load_bf4_f32(pk_ptr + 12ul);
                s0 *= pgt;
                s1 *= pgt;
                s2 *= pgt;
                s3 *= pgt;
                float mem = (metal::dot(s0, pk0) + metal::dot(s1, pk1))
                          + (metal::dot(s2, pk2) + metal::dot(s3, pk3));
                mem += metal::simd_shuffle_xor(mem, ushort(1));
                mem += metal::simd_shuffle_xor(mem, ushort(2));
                mem += metal::simd_shuffle_xor(mem, ushort(4));
                const float delta = (pvt - mem) * pbt;
                const float4 d4 = float4(delta);
                s0 = metal::fma(pk0, d4, s0);
                s1 = metal::fma(pk1, d4, s1);
                s2 = metal::fma(pk2, d4, s2);
                s3 = metal::fma(pk3, d4, s3);
                pk_ptr += 16ul * 128ul;
                pv_ptr += 32ul * 128ul;
                pg_ptr += 32ul;
                pb_ptr += 32ul;
            }
            if (p.write_state == 0u) {
                device float4* st_dst4 = reinterpret_cast<device float4*>(state_out + st_base);
                st_dst4[0] = s0;
                st_dst4[1] = s1;
                st_dst4[2] = s2;
                st_dst4[3] = s3;
            }
        }

        float pending = 0.0f;
        for (uint u = 0u; u < p.T; ++u) {
            const float gt = tg_g[u];
            const float bt = tg_b[u];
            const float vt = float(v_in[ulong(u) * 4096ul + ulong(hv) * 128ul + ulong(dv)]);
            const threadgroup half4* kp = reinterpret_cast<const threadgroup half4*>(tg_k + u * 128u + d0);
            const threadgroup half4* qp = reinterpret_cast<const threadgroup half4*>(tg_q + u * 128u + d0);
            const half4 kh0 = kp[0];
            const half4 kh1 = kp[1];
            const half4 kh2 = kp[2];
            const half4 kh3 = kp[3];

            float mem = (metal::dot(s0, float4(kh0)) + metal::dot(s1, float4(kh1)))
                      + (metal::dot(s2, float4(kh2)) + metal::dot(s3, float4(kh3)));
            s0 *= gt;
            s1 *= gt;
            s2 *= gt;
            s3 *= gt;

            mem += metal::simd_shuffle_xor(mem, ushort(1));
            pending += metal::simd_shuffle_xor(pending, ushort(1));
            mem += metal::simd_shuffle_xor(mem, ushort(2));
            pending += metal::simd_shuffle_xor(pending, ushort(2));
            mem += metal::simd_shuffle_xor(mem, ushort(4));
            pending += metal::simd_shuffle_xor(pending, ushort(4));

            if (u > 0u && lane_in_row == 0u) {
                tg_y[(u - 1u) * 128u + dv] = bfloat(pending);
            }
            const float delta = (vt - mem * gt) * bt;
            s0 = metal::fma(float4(kh0), float4(delta), s0);
            s1 = metal::fma(float4(kh1), float4(delta), s1);
            s2 = metal::fma(float4(kh2), float4(delta), s2);
            s3 = metal::fma(float4(kh3), float4(delta), s3);

            pending = (metal::dot(s0, float4(qp[0])) + metal::dot(s1, float4(qp[1])))
                    + (metal::dot(s2, float4(qp[2])) + metal::dot(s3, float4(qp[3])));
        }

        pending += metal::simd_shuffle_xor(pending, ushort(1));
        pending += metal::simd_shuffle_xor(pending, ushort(2));
        pending += metal::simd_shuffle_xor(pending, ushort(4));
        if (lane_in_row == 0u) {
            tg_y[(p.T - 1u) * 128u + dv] = bfloat(pending);
        }

        if (p.write_state != 0u) {
            device float4* st_dst4 = reinterpret_cast<device float4*>(state_out + st_base);
            st_dst4[0] = s0;
            st_dst4[1] = s1;
            st_dst4[2] = s2;
            st_dst4[3] = s3;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Fused Gated RMSNorm*Sigmoid across all T tokens in parallel (1 SG = 1 token, 0 extra barriers!).
    if (sg < p.T) {
        const uint t = sg;
        const ulong z_base = ulong(t) * ulong(p.z_stride) + ulong(p.z_offset) + ulong(hv) * 128ul;
        const ulong y_base = (ulong(t) * 32ul + ulong(hv)) * 128ul;

        float xv[4];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint c = i * 32u + lane;
            const float v = float(tg_y[t * 128u + c]);
            xv[i] = v;
            ss = metal::fma(v, v, ss);
        }
        const float inv_rms = metal::rsqrt(metal::simd_sum(ss) * (1.0f / 128.0f) + p.eps);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint c = i * 32u + lane;
            const float n = float(bfloat(xv[i] * inv_rms)) * float(norm_w[c]);
            const float gv = float(z_in[z_base + ulong(c)]);
            const float sig = 1.0f / (1.0f + metal::fast::exp(-gv));
            y_norm[y_base + ulong(c)] = bfloat(n * sig);
        }
    }
}

// -----------------------------------------------------------------------------
// 4. gdn_recurrence_multi & gdn_norm_sigmoid_128 & gdn_replay_ssm
// -----------------------------------------------------------------------------
// gdn_recurrence_multi:
//   Grid: threadgroups = (1, 8, 32), threadsPerThreadgroup = (32, 4, 1)
//         (4 SGs/TG * 4 dv-rows/SG = 16 dv-rows/TG -> 8 TGs cover 128 dv rows; z = 0..31 hv)
// gdn_norm_sigmoid_128:
//   Grid: threadgroups = (T * 32, 1, 1), threadsPerThreadgroup = (32, 1, 1)
// gdn_replay_ssm:
//   Grid: threadgroups = (1, 8, 32), threadsPerThreadgroup = (32, 4, 1)

struct GdnRecurrenceParams {
    uint T;
    uint write_state; // 1 -> write updated state to state_out (may alias state_in); 0 -> skip post-round write
    uint prev_keep;   // 0 -> normal; >0 -> fold prev_keep accepted tokens from prev_* into S first (lazy commit)
    uint pad1;
};

struct GdnNormGatedParams {
    uint  T;
    uint  z_stride; // 4096 or 12288 (fused qkvz)
    uint  z_offset; // 0 or 8192
    float eps;      // 1e-6f
};

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_recurrence_multi(
    const device bfloat* q_in      [[buffer(0)]], // [T, 16, 128]
    const device bfloat* k_in      [[buffer(1)]], // [T, 16, 128]
    const device bfloat* v_in      [[buffer(2)]], // [T, 32, 128]
    const device float*  g_in      [[buffer(3)]], // [T, 32]
    const device float*  beta_in   [[buffer(4)]], // [T, 32]
    const device float*  state_in  [[buffer(5)]], // [32, 128, 128] FP32
    device bfloat*       y_out     [[buffer(6)]], // [T, 32, 128]
    device float*        state_out [[buffer(7)]], // [32, 128, 128] FP32 (written if write_state != 0 or prev_keep > 0)
    const device bfloat* prev_k    [[buffer(8)]], // [prev_keep, 16, 128] (used when prev_keep > 0)
    const device bfloat* prev_v    [[buffer(9)]], // [prev_keep, 32, 128]
    const device float*  prev_g    [[buffer(10)]], // [prev_keep, 32]
    const device float*  prev_beta [[buffer(11)]], // [prev_keep, 32]
    constant GdnRecurrenceParams& p [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint HV = 32u;
    const uint hv = tgid.z;
    if (hv >= HV || p.T == 0u) {
        return;
    }
    const uint hk = hv >> 1;
    const uint tid = sg * 32u + lane;
    const uint row_in_sg = lane >> 3;           // 0..3 (4 dv rows per SG)
    const uint lane_in_row = lane & 7u;         // 0..7 (8 lanes per dv row -> 16 dk cols/lane)
    const uint dv_base = tgid.y * 16u;          // 16 contiguous dv rows per TG
    const uint dv_loc  = sg * 4u + row_in_sg;   // 0..15
    const uint dv      = dv_base + dv_loc;      // 0..127
    if (dv >= 128u) {
        return;
    }
    const uint d0 = lane_in_row * 16u;          // 0, 16, ..., 112
    const ulong st_base = (ulong(hv) * 128ul + ulong(dv)) * 128ul + ulong(d0);

    float4 s0, s1, s2, s3;
    {
        const device float4* st_src4 = reinterpret_cast<const device float4*>(state_in + st_base);
        s0 = st_src4[0];
        s1 = st_src4[1];
        s2 = st_src4[2];
        s3 = st_src4[3];
    }

    // Lazy GDN commit: fold prev_keep accepted tokens from previous verify round directly in
    // registers (bit-exact match to gdn_replay_ssm!), commit S once, then step new tokens!
    if (p.prev_keep > 0u) {
        const ulong pk_step = 16ul * 128ul;
        const ulong pv_step = 32ul * 128ul;
        const ulong pg_step = 32ul;
        const device bfloat* pk_ptr = prev_k + ulong(hk) * 128ul + ulong(d0);
        const device bfloat* pv_ptr = prev_v + ulong(hv) * 128ul;
        const device float*  pg_ptr = prev_g;
        const device float*  pb_ptr = prev_beta;
        for (uint pt = 0u; pt < p.prev_keep; ++pt) {
            const float pgt = pg_ptr[hv];
            const float pbt = pb_ptr[hv];
            const float pvt = float(pv_ptr[dv]);
            const float4 pk0 = gdn_load_bf4_f32(pk_ptr +  0ul);
            const float4 pk1 = gdn_load_bf4_f32(pk_ptr +  4ul);
            const float4 pk2 = gdn_load_bf4_f32(pk_ptr +  8ul);
            const float4 pk3 = gdn_load_bf4_f32(pk_ptr + 12ul);
            s0 *= pgt;
            s1 *= pgt;
            s2 *= pgt;
            s3 *= pgt;
            float mem = (metal::dot(s0, pk0) + metal::dot(s1, pk1))
                      + (metal::dot(s2, pk2) + metal::dot(s3, pk3));
            mem += metal::simd_shuffle_xor(mem, ushort(1));
            mem += metal::simd_shuffle_xor(mem, ushort(2));
            mem += metal::simd_shuffle_xor(mem, ushort(4));
            const float delta = (pvt - mem) * pbt;
            const float4 d4 = float4(delta);
            s0 = metal::fma(pk0, d4, s0);
            s1 = metal::fma(pk1, d4, s1);
            s2 = metal::fma(pk2, d4, s2);
            s3 = metal::fma(pk3, d4, s3);
            pk_ptr += pk_step;
            pv_ptr += pv_step;
            pg_ptr += pg_step;
            pb_ptr += pg_step;
        }
        // When this round itself is speculative (write_state == 0), write committed S now;
        // when write_state != 0, the final post-round S will be written at the end instead.
        if (p.write_state == 0u) {
            device float4* st_dst4 = reinterpret_cast<device float4*>(state_out + st_base);
            st_dst4[0] = s0;
            st_dst4[1] = s1;
            st_dst4[2] = s2;
            st_dst4[3] = s3;
        }
    }

    // Cooperative BT=16 TG SRAM staging (9.3 KB): eliminates 16x redundant Q/K device reads & bf16 unpacks!
    // L2-normalized BF16 Q/K fit losslessly in FP16 (10-bit vs 7-bit mantissa), cutting TG SRAM & reg pressure in half.
    alignas(16) threadgroup half  tg_k[16 * 128]; // 4,096 B
    alignas(16) threadgroup half  tg_q[16 * 128]; // 4,096 B
    threadgroup float tg_v[16 * 16];              // 1,024 B
    threadgroup float tg_g[16];
    threadgroup float tg_b[16];

    const uint ld = (tid & 31u) * 4u;
    device bfloat* y_base = y_out + ulong(hv) * 128ul;
    float pending = 0.0f;

    for (uint t0 = 0u; t0 < p.T; t0 += 16u) {
        const uint cnt = metal::min(16u, p.T - t0);
        #pragma unroll
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint lt = pass * 4u + (tid >> 5);
            if (lt < cnt) {
                const ulong tk = ulong(t0 + lt) * 2048ul + ulong(hk) * 128ul + ulong(ld);
                *reinterpret_cast<threadgroup half4*>(tg_k + lt * 128u + ld) = gdn_load_bf4_h4(k_in + tk);
                *reinterpret_cast<threadgroup half4*>(tg_q + lt * 128u + ld) = gdn_load_bf4_h4(q_in + tk);
            }
        }
        {
            const uint vu0 = tid >> 4;
            const uint vd  = tid & 15u;
            if (vu0 < cnt) {
                tg_v[vu0 * 16u + vd] = float(v_in[ulong(t0 + vu0) * 4096ul + ulong(hv) * 128ul + ulong(dv_base + vd)]);
            }
            const uint vu1 = vu0 + 8u;
            if (vu1 < cnt) {
                tg_v[vu1 * 16u + vd] = float(v_in[ulong(t0 + vu1) * 4096ul + ulong(hv) * 128ul + ulong(dv_base + vd)]);
            }
            if (tid < cnt) {
                tg_g[tid] = g_in[ulong(t0 + tid) * 32ul + ulong(hv)];
                tg_b[tid] = beta_in[ulong(t0 + tid) * 32ul + ulong(hv)];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint u = 0u; u < cnt; ++u) {
            const uint t = t0 + u;
            const float gt = tg_g[u];
            const float bt = tg_b[u];
            const float vt = tg_v[u * 16u + dv_loc];
            const threadgroup half4* kp = reinterpret_cast<const threadgroup half4*>(tg_k + u * 128u + d0);
            const threadgroup half4* qp = reinterpret_cast<const threadgroup half4*>(tg_q + u * 128u + d0);
            const half4 kh0 = kp[0];
            const half4 kh1 = kp[1];
            const half4 kh2 = kp[2];
            const half4 kh3 = kp[3];

            // Factor gt out of dot(s, k) so s *= gt executes in parallel with the 3 simd_shuffle_xor latency cycles!
            float mem = (metal::dot(s0, float4(kh0)) + metal::dot(s1, float4(kh1)))
                      + (metal::dot(s2, float4(kh2)) + metal::dot(s3, float4(kh3)));
            s0 *= gt;
            s1 *= gt;
            s2 *= gt;
            s3 *= gt;

            mem += metal::simd_shuffle_xor(mem, ushort(1));
            pending += metal::simd_shuffle_xor(pending, ushort(1));
            mem += metal::simd_shuffle_xor(mem, ushort(2));
            pending += metal::simd_shuffle_xor(pending, ushort(2));
            mem += metal::simd_shuffle_xor(mem, ushort(4));
            pending += metal::simd_shuffle_xor(pending, ushort(4));

            if (t > 0u && lane_in_row == 0u) {
                y_base[ulong(t - 1u) * 4096ul + ulong(dv)] = bfloat(pending);
            }
            const float delta = (vt - mem * gt) * bt;
            s0 = metal::fma(float4(kh0), float4(delta), s0);
            s1 = metal::fma(float4(kh1), float4(delta), s1);
            s2 = metal::fma(float4(kh2), float4(delta), s2);
            s3 = metal::fma(float4(kh3), float4(delta), s3);

            pending = (metal::dot(s0, float4(qp[0])) + metal::dot(s1, float4(qp[1])))
                    + (metal::dot(s2, float4(qp[2])) + metal::dot(s3, float4(qp[3])));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    pending += metal::simd_shuffle_xor(pending, ushort(1));
    pending += metal::simd_shuffle_xor(pending, ushort(2));
    pending += metal::simd_shuffle_xor(pending, ushort(4));
    if (lane_in_row == 0u) {
        y_base[ulong(p.T - 1u) * 4096ul + ulong(dv)] = bfloat(pending);
    }

    if (p.write_state != 0u) {
        device float4* st_dst4 = reinterpret_cast<device float4*>(state_out + st_base);
        st_dst4[0] = s0;
        st_dst4[1] = s1;
        st_dst4[2] = s2;
        st_dst4[3] = s3;
    }
}

// -----------------------------------------------------------------------------
// 4b. gdn_recurrence_prefill_4lane: 4-lane/row FP32 GDN Recurrence (Prefill)
//     Grid:  threadgroups = (1, 4, 32), threadsPerThreadgroup = (32, 4, 1)
//     4 lanes/dv-row (32 dk cols/lane -> 8 dv rows/SG -> 32 dv rows/TG):
//       - Cuts simd_shuffle_xor chain from 3 -> 2 shuffles/dot (-33% latency!)
//       - Cuts global K/Q reads in half (4 TGs/head instead of 8 TGs/head)
//       - Buffers y in tg_y[16 * 32] for coalesced 64-bit BF16 stores
//       - Pure FP32 state S (state_max_err ~ 1e-7 vs gdn_recurrence_multi)
//       - Zero extra scratch RAM, reuses exact GdnRecurrenceParams & bindings!
// -----------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_recurrence_prefill_4lane(
    const device bfloat* q_in      [[buffer(0)]], // [T, 16, 128]
    const device bfloat* k_in      [[buffer(1)]], // [T, 16, 128]
    const device bfloat* v_in      [[buffer(2)]], // [T, 32, 128]
    const device float*  g_in      [[buffer(3)]], // [T, 32]
    const device float*  beta_in   [[buffer(4)]], // [T, 32]
    const device float*  state_in  [[buffer(5)]], // [32, 128, 128] FP32
    device bfloat*       y_out     [[buffer(6)]], // [T, 32, 128]
    device float*        state_out [[buffer(7)]], // [32, 128, 128] FP32 (written if write_state != 0)
    constant GdnRecurrenceParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint HV = 32u;
    const uint hv = tgid.z;
    const uint dv_base = tgid.y * 32u;
    if (hv >= HV || dv_base >= 128u || p.T == 0u) {
        return;
    }
    const uint hk = hv >> 1;
    const uint tid = sg * 32u + lane;
    const uint row_in_sg = lane >> 2;        // 0..7 (8 dv rows per SG)
    const uint lane_in_row = lane & 3u;      // 0..3 (4 lanes/row -> 32 dk cols/lane)
    const uint dv_loc = sg * 8u + row_in_sg; // 0..31
    const uint dv = dv_base + dv_loc;        // 0..127
    const uint d0 = lane_in_row * 32u;       // 0, 32, 64, 96
    const ulong st_base = (ulong(hv) * 128ul + ulong(dv)) * 128ul + ulong(d0);

    const device float4* st_src4 = reinterpret_cast<const device float4*>(state_in + st_base);
    float4 s0 = st_src4[0], s1 = st_src4[1], s2 = st_src4[2], s3 = st_src4[3];
    float4 s4 = st_src4[4], s5 = st_src4[5], s6 = st_src4[6], s7 = st_src4[7];

    // 10,368 B TG SRAM (down from 12,416 B -> 3 TGs/core on 32 KB TG SRAM!):
    // tg_v[u] is read strictly before tg_y[u-1] is written by the same 4-lane row, so tg_y aliases tg_v in-place!
    alignas(16) threadgroup half  tg_k[16 * 128]; // 4,096 B
    alignas(16) threadgroup half  tg_q[16 * 128]; // 4,096 B
    alignas(16) threadgroup float tg_vy[16 * 32]; // 2,048 B (V input -> Y output in-place)
    threadgroup float* tg_v = tg_vy;
    threadgroup float* tg_y = tg_vy;
    threadgroup float tg_g[16];
    threadgroup float tg_b[16];

    const uint ld = lane * 4u;
    const uint c4_32 = (tid & 7u) * 4u;
    const uint r0_32 = tid >> 3; // 0..15

    for (uint t0 = 0u; t0 < p.T; t0 += 16u) {
        const uint cnt = metal::min(16u, p.T - t0);
        #pragma unroll
        for (uint pass = 0u; pass < 4u; ++pass) {
            const uint lt = pass * 4u + sg;
            if (lt < cnt) {
                const ulong tk = ulong(t0 + lt) * 2048ul + ulong(hk) * 128ul + ulong(ld);
                *reinterpret_cast<threadgroup half4*>(tg_k + lt * 128u + ld) = gdn_load_bf4_h4(k_in + tk);
                *reinterpret_cast<threadgroup half4*>(tg_q + lt * 128u + ld) = gdn_load_bf4_h4(q_in + tk);
            }
        }
        if (r0_32 < cnt) {
            *reinterpret_cast<threadgroup float4*>(tg_v + r0_32 * 32u + c4_32) =
                gdn_load_bf4_f32(v_in + ulong(t0 + r0_32) * 4096ul + ulong(hv) * 128ul + ulong(dv_base + c4_32));
        }
        if (tid < cnt) {
            tg_g[tid] = g_in[ulong(t0 + tid) * 32ul + ulong(hv)];
            tg_b[tid] = beta_in[ulong(t0 + tid) * 32ul + ulong(hv)];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        float pending = 0.0f;
        for (uint u = 0u; u < cnt; ++u) {
            const float gt = tg_g[u];
            const float bt = tg_b[u];
            const float vt = tg_v[u * 32u + dv_loc];
            const threadgroup half4* kp = reinterpret_cast<const threadgroup half4*>(tg_k + u * 128u + d0);
            const threadgroup half4* qp = reinterpret_cast<const threadgroup half4*>(tg_q + u * 128u + d0);
            const float4 k0 = float4(kp[0]), k1 = float4(kp[1]), k2 = float4(kp[2]), k3 = float4(kp[3]);
            const float4 k4 = float4(kp[4]), k5 = float4(kp[5]), k6 = float4(kp[6]), k7 = float4(kp[7]);

            float mem = ((metal::dot(s0, k0) + metal::dot(s1, k1)) + (metal::dot(s2, k2) + metal::dot(s3, k3)))
                      + ((metal::dot(s4, k4) + metal::dot(s5, k5)) + (metal::dot(s6, k6) + metal::dot(s7, k7)));
            s0 *= gt; s1 *= gt; s2 *= gt; s3 *= gt;
            s4 *= gt; s5 *= gt; s6 *= gt; s7 *= gt;

            mem += metal::simd_shuffle_xor(mem, ushort(1));
            pending += metal::simd_shuffle_xor(pending, ushort(1));
            mem += metal::simd_shuffle_xor(mem, ushort(2));
            pending += metal::simd_shuffle_xor(pending, ushort(2));

            if (u > 0u && lane_in_row == 0u) {
                tg_y[(u - 1u) * 32u + dv_loc] = pending;
            }
            const float delta = (vt - mem * gt) * bt;
            const float4 d4 = float4(delta);
            s0 = metal::fma(k0, d4, s0); s1 = metal::fma(k1, d4, s1);
            s2 = metal::fma(k2, d4, s2); s3 = metal::fma(k3, d4, s3);
            s4 = metal::fma(k4, d4, s4); s5 = metal::fma(k5, d4, s5);
            s6 = metal::fma(k6, d4, s6); s7 = metal::fma(k7, d4, s7);

            pending = ((metal::dot(s0, float4(qp[0])) + metal::dot(s1, float4(qp[1])))
                    +  (metal::dot(s2, float4(qp[2])) + metal::dot(s3, float4(qp[3]))))
                    + ((metal::dot(s4, float4(qp[4])) + metal::dot(s5, float4(qp[5])))
                    +  (metal::dot(s6, float4(qp[6])) + metal::dot(s7, float4(qp[7]))));
        }
        pending += metal::simd_shuffle_xor(pending, ushort(1));
        pending += metal::simd_shuffle_xor(pending, ushort(2));
        if (lane_in_row == 0u) {
            tg_y[(cnt - 1u) * 32u + dv_loc] = pending;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (r0_32 < cnt) {
            const float4 yv = *reinterpret_cast<const threadgroup float4*>(tg_y + r0_32 * 32u + c4_32);
            gdn_store_bf4_f32(y_out + ulong(t0 + r0_32) * 4096ul + ulong(hv) * 128ul + ulong(dv_base + c4_32), yv);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.write_state != 0u) {
        device float4* st_dst4 = reinterpret_cast<device float4*>(state_out + st_base);
        st_dst4[0] = s0; st_dst4[1] = s1; st_dst4[2] = s2; st_dst4[3] = s3;
        st_dst4[4] = s4; st_dst4[5] = s5; st_dst4[6] = s6; st_dst4[7] = s7;
    }
}

// -----------------------------------------------------------------------------
// 4c. gdn_recurrence_prefill_wy16: Chunk-16 WY simdgroup_float8x8 GDN Prefill
//     Grid:  threadgroups = (1, 8, 32), threadsPerThreadgroup = (32, 8, 1)
//     C = 16 tokens/chunk, V = 16 dv-rows/TG, 8 SGs (each SG holds 16x16 slice
//     of S[V, Dk=128] in 4 native FP32 simdgroup_float8x8 tiles!).
//     TG SRAM: 13,504 B (13.2 KiB <= 16 KiB -> 2 TGs/core on Apple7 M1 Pro!).
//     Division-free cumulative decay matrix G[16][16] + exact FP32 WY solve.
// -----------------------------------------------------------------------------
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_recurrence_prefill_wy16(
    const device bfloat* q_in      [[buffer(0)]], // [T, 16, 128]
    const device bfloat* k_in      [[buffer(1)]], // [T, 16, 128]
    const device bfloat* v_in      [[buffer(2)]], // [T, 32, 128]
    const device float*  g_in      [[buffer(3)]], // [T, 32]
    const device float*  beta_in   [[buffer(4)]], // [T, 32]
    const device float*  state_in  [[buffer(5)]], // [32, 128, 128] FP32
    device bfloat*       y_out     [[buffer(6)]], // [T, 32, 128]
    device float*        state_out [[buffer(7)]], // [32, 128, 128] FP32 (written if write_state != 0)
    constant GdnRecurrenceParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7 (dk slice sg*16 .. sg*16+15)
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint HV = 32u;
    const uint hv = tgid.z;
    const uint dv_base = tgid.y * 16u;
    if (hv >= HV || dv_base >= 128u || p.T == 0u) {
        return;
    }
    const uint hk = hv >> 1;
    const uint tid = sg * 32u + lane; // 0..255

    // Load SG's [16, 16] slice of FP32 state S[dv_base..+16, sg*16..+16] into 4 float8x8 tiles.
    simdgroup_float8x8 S[2][2];
    const ulong st_sg_off = ulong(hv) * 16384ul + ulong(dv_base) * 128ul + ulong(sg) * 16ul;
    const device float* st_src = state_in + st_sg_off;
    #pragma unroll
    for (uint rb = 0u; rb < 2u; ++rb) {
        #pragma unroll
        for (uint db = 0u; db < 2u; ++db) {
            simdgroup_load(S[rb][db], st_src + ulong(rb * 8u) * 128ul + ulong(db * 8u), 128ul);
        }
    }

    // Total TG SRAM = 8,192 + 5 * 1,024 + 192 = 13,504 B (13.2 KiB <= 16 KiB).
    // smem_main is reused sequentially for K[16,128], KK_part[8,256], SK_part[8,256],
    // Q[16,128], QK_part[8,256], SQ_part[8,256], and (diag[64] + G[256]) during Step 4-5.
    alignas(16) threadgroup float smem_main[8 * 256]; // 8,192 B
    alignas(16) threadgroup float tg_kk[256];         // 1,024 B: K@K^T -> W_kk
    alignas(16) threadgroup float tg_sk[256];         // 1,024 B: S@K^T -> U_dec^T
    alignas(16) threadgroup float tg_qk[256];         // 1,024 B: Q@K^T -> W_qk
    alignas(16) threadgroup float tg_sq[256];         // 1,024 B: S@Q^T
    alignas(16) threadgroup float tg_v[256];          // 1,024 B: V[16,16] -> Y[16,16] in-place
    threadgroup float tg_g[16];                       //    64 B
    threadgroup float tg_b[16];                       //    64 B
    threadgroup float tg_gamma[16];                   //    64 B

    threadgroup float* tg_diag = smem_main;           // [64] floats
    threadgroup float* tg_G    = smem_main + 64u;     // [256] floats

    const uint v_row = tid >> 4;   // 0..15
    const uint v_col = tid & 15u;  // 0..15

    for (uint t0 = 0u; t0 < p.T; t0 += 16u) {
        const uint cnt = metal::min(16u, p.T - t0);

        // 1. Load K[16, 128] -> smem_main (single-pass 16B uint4 vectorized load!), V[16, 16] -> tg_v, g/beta -> tg_g/tg_b.
        {
            const uint lt = tid >> 4;
            const uint ld = (tid & 15u) * 8u;
            float4 kv0 = float4(0.0f), kv1 = float4(0.0f);
            if (lt < cnt) {
                const uint4 raw = *reinterpret_cast<const device uint4*>(
                    k_in + ulong(t0 + lt) * 2048ul + ulong(hk) * 128ul + ulong(ld));
                kv0 = gdn_bf4_u2_to_f4(raw.xy);
                kv1 = gdn_bf4_u2_to_f4(raw.zw);
            }
            threadgroup float4* k_dst4 = reinterpret_cast<threadgroup float4*>(smem_main + lt * 128u + ld);
            k_dst4[0] = kv0;
            k_dst4[1] = kv1;
        }
        tg_v[tid] = (v_row < cnt)
            ? float(v_in[ulong(t0 + v_row) * 4096ul + ulong(hv) * 128ul + ulong(dv_base + v_col)])
            : 0.0f;
        if (tid < 16u) {
            tg_g[tid] = (tid < cnt) ? g_in[ulong(t0 + tid) * 32ul + ulong(hv)] : 1.0f;
            tg_b[tid] = (tid < cnt) ? beta_in[ulong(t0 + tid) * 32ul + ulong(hv)] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Load K_sg[2][2] and K_sg^T[2][2] into SG registers.
        simdgroup_float8x8 k_mat[2][2];
        simdgroup_float8x8 kt_mat[2][2];
        #pragma unroll
        for (uint ib = 0u; ib < 2u; ++ib) {
            #pragma unroll
            for (uint db = 0u; db < 2u; ++db) {
                const threadgroup float* kp = smem_main + (ib * 8u) * 128u + sg * 16u + db * 8u;
                simdgroup_load(k_mat[ib][db], kp, 128ul);
                simdgroup_load(kt_mat[db][ib], kp, 128ul, ulong2(0, 0), true);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2a. KK_sg = K_sg @ K_sg^T -> reduce across 8 SGs -> tg_kk[16, 16].
        #pragma unroll
        for (uint ib = 0u; ib < 2u; ++ib) {
            #pragma unroll
            for (uint jb = 0u; jb < 2u; ++jb) {
                simdgroup_float8x8 acc;
                simdgroup_multiply(acc, k_mat[ib][0], kt_mat[0][jb]);
                simdgroup_multiply_accumulate(acc, k_mat[ib][1], kt_mat[1][jb], acc);
                simdgroup_store(acc, smem_main + sg * 256u + (ib * 8u) * 16u + jb * 8u, 16ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_kk[tid] = ((smem_main[0u * 256u + tid] + smem_main[1u * 256u + tid])
                    + (smem_main[2u * 256u + tid] + smem_main[3u * 256u + tid]))
                   + ((smem_main[4u * 256u + tid] + smem_main[5u * 256u + tid])
                    + (smem_main[6u * 256u + tid] + smem_main[7u * 256u + tid]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2b. SK_sg = S_sg @ K_sg^T -> reduce across 8 SGs -> tg_sk[r * 16 + i].
        #pragma unroll
        for (uint rb = 0u; rb < 2u; ++rb) {
            #pragma unroll
            for (uint ib = 0u; ib < 2u; ++ib) {
                simdgroup_float8x8 acc;
                simdgroup_multiply(acc, S[rb][0], kt_mat[0][ib]);
                simdgroup_multiply_accumulate(acc, S[rb][1], kt_mat[1][ib], acc);
                simdgroup_store(acc, smem_main + sg * 256u + (rb * 8u) * 16u + ib * 8u, 16ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_sk[tid] = ((smem_main[0u * 256u + tid] + smem_main[1u * 256u + tid])
                    + (smem_main[2u * 256u + tid] + smem_main[3u * 256u + tid]))
                   + ((smem_main[4u * 256u + tid] + smem_main[5u * 256u + tid])
                    + (smem_main[6u * 256u + tid] + smem_main[7u * 256u + tid]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Load Q[16, 128] -> smem_main (single-pass 16B uint4 vectorized load!), load Q_sg & Q_sg^T, compute QK and SQ.
        {
            const uint lt = tid >> 4;
            const uint ld = (tid & 15u) * 8u;
            float4 qv0 = float4(0.0f), qv1 = float4(0.0f);
            if (lt < cnt) {
                const uint4 raw = *reinterpret_cast<const device uint4*>(
                    q_in + ulong(t0 + lt) * 2048ul + ulong(hk) * 128ul + ulong(ld));
                qv0 = gdn_bf4_u2_to_f4(raw.xy);
                qv1 = gdn_bf4_u2_to_f4(raw.zw);
            }
            threadgroup float4* q_dst4 = reinterpret_cast<threadgroup float4*>(smem_main + lt * 128u + ld);
            q_dst4[0] = qv0;
            q_dst4[1] = qv1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 q_mat[2][2];
        simdgroup_float8x8 qt_mat[2][2];
        #pragma unroll
        for (uint ib = 0u; ib < 2u; ++ib) {
            #pragma unroll
            for (uint db = 0u; db < 2u; ++db) {
                const threadgroup float* qp = smem_main + (ib * 8u) * 128u + sg * 16u + db * 8u;
                simdgroup_load(q_mat[ib][db], qp, 128ul);
                simdgroup_load(qt_mat[db][ib], qp, 128ul, ulong2(0, 0), true);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3a. QK_sg = Q_sg @ K_sg^T -> reduce -> tg_qk[16, 16].
        #pragma unroll
        for (uint ib = 0u; ib < 2u; ++ib) {
            #pragma unroll
            for (uint jb = 0u; jb < 2u; ++jb) {
                simdgroup_float8x8 acc;
                simdgroup_multiply(acc, q_mat[ib][0], kt_mat[0][jb]);
                simdgroup_multiply_accumulate(acc, q_mat[ib][1], kt_mat[1][jb], acc);
                simdgroup_store(acc, smem_main + sg * 256u + (ib * 8u) * 16u + jb * 8u, 16ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_qk[tid] = ((smem_main[0u * 256u + tid] + smem_main[1u * 256u + tid])
                    + (smem_main[2u * 256u + tid] + smem_main[3u * 256u + tid]))
                   + ((smem_main[4u * 256u + tid] + smem_main[5u * 256u + tid])
                    + (smem_main[6u * 256u + tid] + smem_main[7u * 256u + tid]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3b. SQ_sg = S_sg @ Q_sg^T -> reduce -> tg_sq[r * 16 + i].
        #pragma unroll
        for (uint rb = 0u; rb < 2u; ++rb) {
            #pragma unroll
            for (uint ib = 0u; ib < 2u; ++ib) {
                simdgroup_float8x8 acc;
                simdgroup_multiply(acc, S[rb][0], qt_mat[0][ib]);
                simdgroup_multiply_accumulate(acc, S[rb][1], qt_mat[1][ib], acc);
                simdgroup_store(acc, smem_main + sg * 256u + (rb * 8u) * 16u + ib * 8u, 16ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        tg_sq[tid] = ((smem_main[0u * 256u + tid] + smem_main[1u * 256u + tid])
                    + (smem_main[2u * 256u + tid] + smem_main[3u * 256u + tid]))
                   + ((smem_main[4u * 256u + tid] + smem_main[5u * 256u + tid])
                    + (smem_main[6u * 256u + tid] + smem_main[7u * 256u + tid]));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Division-free cumulative decay matrix G[i, j] = prod_{m=j+1..i} g[m] and gamma[i] = prod_{m=0..i} g[m].
        if (tid < 16u) {
            const uint j = tid;
            float cur = 1.0f;
            for (uint i = 0u; i < 16u; ++i) {
                if (i < cnt && i >= j) {
                    if (i > j) {
                        cur *= tg_g[i];
                    }
                    tg_G[i * 16u + j] = cur;
                } else {
                    tg_G[i * 16u + j] = 0.0f;
                }
            }
            if (j == 0u) {
                float gam = 1.0f;
                for (uint i = 0u; i < 16u; ++i) {
                    if (i < cnt) {
                        gam *= tg_g[i];
                    }
                    tg_gamma[i] = gam;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Weight KK (strictly lower triangular) and QK (lower triangular incl. diagonal) by G[i, j],
        // and prepare 256-thread parallel closed-form Neumann inverse (Anemll/anemll-forge):
        //   (I + N)^-1 = (I - N)(I + N^2)(I + N^4)(I + N^8)  for 16x16 strictly lower-triangular N.
        // Zero extra TG SRAM: reuses free smem_main[320..1088) for M, P, and tmp!
        threadgroup float* tg_M   = smem_main + 320u; // [256] floats: (I + N)^-1
        threadgroup float* tg_P   = smem_main + 576u; // [256] floats: A^(2^s) where A = -N
        threadgroup float* tg_tmp = smem_main + 832u; // [256] floats: scratch / U[16, 16]
        {
            const float gij = tg_G[tid];
            const float a_val = (v_col < v_row && v_row < cnt)
                ? -(tg_b[v_row] * gij * tg_kk[tid])
                : 0.0f;
            tg_P[tid] = a_val;
            tg_M[tid] = (v_row == v_col) ? 1.0f : a_val;
            tg_qk[tid] = (v_col <= v_row && v_row < cnt) ? (gij * tg_qk[tid]) : 0.0f;
            // Store RHS[i=v_row, r=v_col] in-place into tg_kk (already consumed above).
            tg_kk[tid] = (v_row < cnt)
                ? (tg_v[tid] - tg_gamma[v_row] * tg_sk[v_col * 16u + v_row]) * tg_b[v_row]
                : 0.0f;
        }
        // Build 8x8 diagonal matrix for gamma[cnt - 1] in tg_diag[0..63] simultaneously.
        if (tid < 64u) {
            const uint dr = tid >> 3;
            const uint dc = tid & 7u;
            tg_diag[tid] = (dr == dc) ? tg_gamma[cnt - 1u] : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 1: P2 = A^2, M = M + M @ P2 (exact for distances < 4).
        {
            float p2 = 0.0f;
            if (v_row >= v_col + 2u && v_row < cnt) {
                for (uint k = v_col + 1u; k < v_row; ++k) {
                    p2 = metal::fma(tg_P[v_row * 16u + k], tg_P[k * 16u + v_col], p2);
                }
            }
            tg_tmp[tid] = p2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float m1 = tg_M[tid];
            if (v_row >= v_col + 2u && v_row < cnt) {
                for (uint k = v_col + 2u; k <= v_row; ++k) {
                    m1 = metal::fma(tg_M[v_row * 16u + k], tg_tmp[k * 16u + v_col], m1);
                }
            }
            tg_P[tid] = tg_tmp[tid];
            tg_M[tid] = m1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 2: P4 = A^4, M = M + M @ P4 (exact for distances < 8).
        {
            float p4 = 0.0f;
            if (v_row >= v_col + 4u && v_row < cnt) {
                for (uint k = v_col + 2u; k <= v_row - 2u; ++k) {
                    p4 = metal::fma(tg_P[v_row * 16u + k], tg_P[k * 16u + v_col], p4);
                }
            }
            tg_tmp[tid] = p4;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float m2 = tg_M[tid];
            if (v_row >= v_col + 4u && v_row < cnt) {
                for (uint k = v_col + 4u; k <= v_row; ++k) {
                    m2 = metal::fma(tg_M[v_row * 16u + k], tg_tmp[k * 16u + v_col], m2);
                }
            }
            tg_P[tid] = tg_tmp[tid];
            tg_M[tid] = m2;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Pass 3: P8 = A^8, M = M + M @ P8 (exact 16x16 inverse (I + N)^-1).
        {
            float p8 = 0.0f;
            if (v_row >= v_col + 8u && v_row < cnt) {
                for (uint k = v_col + 4u; k <= v_row - 4u; ++k) {
                    p8 = metal::fma(tg_P[v_row * 16u + k], tg_P[k * 16u + v_col], p8);
                }
            }
            tg_tmp[tid] = p8;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        {
            float m3 = tg_M[tid];
            if (v_row >= v_col + 8u && v_row < cnt) {
                for (uint k = v_col + 8u; k <= v_row; ++k) {
                    m3 = metal::fma(tg_M[v_row * 16u + k], tg_tmp[k * 16u + v_col], m3);
                }
            }
            tg_M[tid] = m3;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel U[i, r] = sum_{j<=i} M[i, j] * RHS[j, r] across all 256 threads.
        {
            float u_ir = 0.0f;
            if (v_row < cnt) {
                for (uint j = 0u; j <= v_row; ++j) {
                    u_ir = metal::fma(tg_M[v_row * 16u + j], tg_kk[j * 16u + v_col], u_ir);
                }
            }
            tg_tmp[tid] = u_ir;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Parallel Y[i, r] and U_dec^T[r, j] across all 256 threads (100% thread utilization).
        {
            const uint last = cnt - 1u;
            float y_ir = 0.0f;
            if (v_row < cnt) {
                y_ir = tg_gamma[v_row] * tg_sq[v_col * 16u + v_row];
                for (uint j = 0u; j <= v_row; ++j) {
                    y_ir = metal::fma(tg_qk[v_row * 16u + j], tg_tmp[j * 16u + v_col], y_ir);
                }
            }
            tg_v[tid] = y_ir;
            tg_sk[v_col * 16u + v_row] = (v_row < cnt) ? (tg_G[last * 16u + v_row] * tg_tmp[tid]) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Update S_sg = gamma_last * S_sg + U_dec^T @ K_sg via native FP32 float8x8 MMA,
        //    and coalesce-store Y[0..cnt, dv_base..+16] to y_out!
        {
            simdgroup_float8x8 g_diag;
            simdgroup_load(g_diag, tg_diag, 8ul);
            simdgroup_float8x8 u_mat[2][2];
            #pragma unroll
            for (uint rb = 0u; rb < 2u; ++rb) {
                #pragma unroll
                for (uint jb = 0u; jb < 2u; ++jb) {
                    simdgroup_load(u_mat[rb][jb], tg_sk + (rb * 8u) * 16u + jb * 8u, 16ul);
                }
            }
            #pragma unroll
            for (uint rb = 0u; rb < 2u; ++rb) {
                #pragma unroll
                for (uint db = 0u; db < 2u; ++db) {
                    simdgroup_float8x8 s_new;
                    simdgroup_multiply(s_new, g_diag, S[rb][db]);
                    simdgroup_multiply_accumulate(s_new, u_mat[rb][0], k_mat[0][db], s_new);
                    simdgroup_multiply_accumulate(s_new, u_mat[rb][1], k_mat[1][db], s_new);
                    S[rb][db] = s_new;
                }
            }
        }

        if (tid < 64u) {
            const uint yi_row = tid >> 2;
            const uint yc4 = (tid & 3u) * 4u;
            if (yi_row < cnt) {
                const float4 yv = *reinterpret_cast<const threadgroup float4*>(tg_v + yi_row * 16u + yc4);
                gdn_store_bf4_f32(
                    y_out + ulong(t0 + yi_row) * 4096ul + ulong(hv) * 128ul + ulong(dv_base + yc4),
                    yv);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.write_state != 0u) {
        device float* st_dst = state_out + st_sg_off;
        #pragma unroll
        for (uint rb = 0u; rb < 2u; ++rb) {
            #pragma unroll
            for (uint db = 0u; db < 2u; ++db) {
                simdgroup_store(S[rb][db], st_dst + ulong(rb * 8u) * 128ul + ulong(db * 8u), 128ul);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void gdn_norm_sigmoid_128(
    const device bfloat* x       [[buffer(0)]], // [T, 32, 128]
    const device bfloat* z       [[buffer(1)]], // [T, z_stride]
    const device bfloat* norm_w  [[buffer(2)]], // [128] raw weight (NO +1.0!)
    device bfloat*       out     [[buffer(3)]], // [T, 4096]
    constant GdnNormGatedParams& p [[buffer(4)]],
    uint row  [[threadgroup_position_in_grid]], // 0 .. T * 32 - 1
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.T * 32u) {
        return;
    }
    const uint t = row >> 5;
    const uint hv = row & 31u;
    const ulong x_base = ulong(row) * 128ul;
    const ulong z_base = ulong(t) * ulong(p.z_stride) + ulong(p.z_offset) + ulong(hv) * 128ul;

    float xv[4];
    float ss = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint c = i * 32u + lane;
        const float v = float(x[x_base + ulong(c)]);
        xv[i] = v;
        ss = metal::fma(v, v, ss);
    }
    const float inv_rms = metal::rsqrt(metal::simd_sum(ss) * (1.0f / 128.0f) + p.eps);
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        const uint c = i * 32u + lane;
        const float n = float(bfloat(xv[i] * inv_rms)) * float(norm_w[c]);
        const float gv = float(z[z_base + ulong(c)]);
        const float sig = 1.0f / (1.0f + metal::fast::exp(-gv));
        out[x_base + ulong(c)] = bfloat(n * sig);
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_replay_ssm(
    const device bfloat* k_in      [[buffer(0)]], // [keep, 16, 128]
    const device bfloat* v_in      [[buffer(1)]], // [keep, 32, 128]
    const device float*  g_in      [[buffer(2)]], // [keep, 32]
    const device float*  beta_in   [[buffer(3)]], // [keep, 32]
    const device float*  state_in  [[buffer(4)]], // [32, 128, 128] FP32
    device float*        state_out [[buffer(5)]], // [32, 128, 128] FP32
    constant GdnRecurrenceParams& p [[buffer(6)]], // p.T = keep
    uint3 gid  [[thread_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint HK = 16u;
    constexpr uint HV = 32u;
    const uint hv = gid.z;
    if (hv >= HV) {
        return;
    }
    const uint hk = hv >> 1;
    const uint row_in_sg = lane >> 3;
    const uint lane_in_row = lane & 7u;
    const uint dv = gid.y * 4u + row_in_sg;
    if (dv >= 128u) {
        return;
    }
    const uint d0 = lane_in_row * 16u;
    const ulong st_base = (ulong(hv) * 128ul + ulong(dv)) * 128ul + ulong(d0);

    float4 s[4];
    const device float4* st_src4 = reinterpret_cast<const device float4*>(state_in + st_base);
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        s[c] = st_src4[c];
    }

    const ulong k_step = ulong(HK) * 128ul;
    const ulong v_step = ulong(HV) * 128ul;
    const ulong g_step = ulong(HV);
    const device bfloat* k_ptr = k_in + ulong(hk) * 128ul + ulong(d0);
    const device bfloat* v_ptr = v_in + ulong(hv) * 128ul;
    const device float* g_ptr = g_in;
    const device float* b_ptr = beta_in;

    for (uint t = 0u; t < p.T; ++t) {
        const float gt = g_ptr[hv];
        const float bt = b_ptr[hv];
        const float vt = float(v_ptr[dv]);

        float4 key[4];
        float sums[4];
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            key[c] = gdn_load_bf4_f32(k_ptr + ulong(c) * 4ul);
            const float4 sv = s[c] * gt;
            s[c] = sv;
            sums[c] = metal::dot(sv, key[c]);
        }
        float mem = (sums[0] + sums[1]) + (sums[2] + sums[3]);
        mem += metal::simd_shuffle_xor(mem, ushort(1));
        mem += metal::simd_shuffle_xor(mem, ushort(2));
        mem += metal::simd_shuffle_xor(mem, ushort(4));

        const float delta = (vt - mem) * bt;
        #pragma unroll
        for (uint c = 0u; c < 4u; ++c) {
            s[c] = metal::fma(key[c], float4(delta), s[c]);
        }
        k_ptr += k_step;
        v_ptr += v_step;
        g_ptr += g_step;
        b_ptr += g_step;
    }

    device float4* st_dst4 = reinterpret_cast<device float4*>(state_out + st_base);
    #pragma unroll
    for (uint c = 0u; c < 4u; ++c) {
        st_dst4[c] = s[c];
    }
}

// =============================================================================
// PART B: QSA FULL ATTENTION + TQ4 KV CACHE + SPARSE INDEXER (10 layers)
//   Hq=16, Hkv=2, D=256, rotary_dim=64, rope_theta=1e7, compress_ratio=4
// =============================================================================

// -----------------------------------------------------------------------------
// 5. qsa_qk_norm_rope_tq4_pack: Fused Q/gate split + Zero-Centered Q/K Norm
//    + Partial NeoX RoPE (dims=64, base=1e7) + Direct Block-H64 TQ4 KV Pack!
// -----------------------------------------------------------------------------
// Grid:  threadgroups = (20, T, 1), threadsPerThreadgroup = (128, 1, 1)
//        tg_x = 0..15: Q head h + gate split; 16..17: K head + TQ4 pack; 18..19: V head + TQ4 pack.

struct QsaPrepPackParams {
    uint  T;
    uint  pos0;          // starting sequence position in KV cache
    uint  k_cap;         // allocated KV cache token capacity
    uint  q_row_stride;  // 8192 (separate q_gate) or 9216 (fused in_proj_qkv)
    uint  k_row_stride;  // 512  (separate k) or 9216 (fused in_proj_qkv)
    uint  v_row_stride;  // 512  (separate v) or 9216 (fused in_proj_qkv)
    float eps;           // 1e-6f
    float neg_log2_step; // -log2(1e7) / 32.0f = -0.726671574f
};

[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_qk_norm_rope_tq4_pack(
    const device bfloat* q_in      [[buffer(0)]], // [T, q_row_stride] (first 8192 = [16, 512])
    const device bfloat* k_in      [[buffer(1)]], // [T, k_row_stride] (first 512  = [2, 256])
    const device bfloat* v_in      [[buffer(2)]], // [T, v_row_stride] (first 512  = [2, 256])
    const device float*  q_norm_p1 [[buffer(3)]], // [256] pre-added 1.0 + q_norm.weight
    const device float*  k_norm_p1 [[buffer(4)]], // [256] pre-added 1.0 + k_norm.weight
    device bfloat*       q_out     [[buffer(5)]], // [16, T, 256] head-major
    device bfloat*       gate_out  [[buffer(6)]], // [T, 4096]
    device uchar*        k_codes   [[buffer(7)]], // [2, k_cap, 128]
    device half*         k_scales  [[buffer(8)]], // [2, k_cap, 4]
    device uchar*        v_codes   [[buffer(9)]], // [2, k_cap, 128]
    device half*         v_scales  [[buffer(10)]], // [2, k_cap, 4]
    constant QsaPrepPackParams& p  [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3 (64-dim block b = sg)
    uint  lane [[thread_index_in_simdgroup]])      // 0..31 (2 elems/lane)
{
    const uint kind = tgid.x;
    const uint t    = tgid.y;
    if (kind >= 20u || t >= p.T) {
        return;
    }
    const uint g0 = sg * 64u + lane * 2u;
    const uint pos = p.pos0 + t;

    threadgroup float tg_ss[4];

    if (kind < 16u) {
        // Q head + gate split
        const uint h = kind;
        const device bfloat* src = q_in + ulong(t) * ulong(p.q_row_stride) + ulong(h) * 512ul;
        float a = float(src[g0]);
        float b = float(src[g0 + 1u]);

        // Copy gate [256..511] -> gate_out[t, h, 0..255] via 32-bit coalesced load/store
        device bfloat* g_dst = gate_out + (ulong(t) * 16ul + ulong(h)) * 256ul;
        *reinterpret_cast<device uint*>(g_dst + g0) = *reinterpret_cast<const device uint*>(src + 256u + g0);

        const float ss = metal::simd_sum(a * a + b * b);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = metal::precise::rsqrt(
            (tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) * (1.0f / 256.0f) + p.eps);

        a = float(bfloat((a * inv_rms) * q_norm_p1[g0]));
        b = float(bfloat((b * inv_rms) * q_norm_p1[g0 + 1u]));

        // Partial NeoX RoPE on sg == 0 (dims 0..63): pairs (d, d+32) map to lane ^ 16!
        if (sg == 0u) {
            const float pa = metal::simd_shuffle_xor(a, ushort(16));
            const float pb = metal::simd_shuffle_xor(b, ushort(16));
            const uint f0 = (lane & 15u) * 2u;
            const float pos_f = float(pos);
            const float ang0 = pos_f * metal::precise::exp2(float(f0) * p.neg_log2_step);
            const float ang1 = pos_f * metal::precise::exp2(float(f0 + 1u) * p.neg_log2_step);
            const float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
            const float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
            if (lane < 16u) {
                a = a * c0 - pa * s0;
                b = b * c1 - pb * s1;
            } else {
                a = pa * s0 + a * c0;
                b = pb * s1 + b * c1;
            }
        }

        device bfloat* dst = q_out + (ulong(h) * ulong(p.T) + ulong(t)) * 256ul;
        dst[g0]      = bfloat(a);
        dst[g0 + 1u] = bfloat(b);
    } else if (kind < 18u) {
        // K head -> zero-centered RMSNorm -> partial NeoX RoPE -> direct Block-H64 TQ4 pack!
        const uint kv_h = kind - 16u;
        const device bfloat* src = k_in + ulong(t) * ulong(p.k_row_stride) + ulong(kv_h) * 256ul;
        float a = float(src[g0]);
        float b = float(src[g0 + 1u]);

        const float ss = metal::simd_sum(a * a + b * b);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = metal::precise::rsqrt(
            (tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) * (1.0f / 256.0f) + p.eps);

        a = float(bfloat((a * inv_rms) * k_norm_p1[g0]));
        b = float(bfloat((b * inv_rms) * k_norm_p1[g0 + 1u]));

        if (sg == 0u) {
            const float pa = metal::simd_shuffle_xor(a, ushort(16));
            const float pb = metal::simd_shuffle_xor(b, ushort(16));
            const uint f0 = (lane & 15u) * 2u;
            const float pos_f = float(pos);
            const float ang0 = pos_f * metal::precise::exp2(float(f0) * p.neg_log2_step);
            const float ang1 = pos_f * metal::precise::exp2(float(f0 + 1u) * p.neg_log2_step);
            const float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
            const float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
            if (lane < 16u) {
                a = a * c0 - pa * s0;
                b = b * c1 - pb * s1;
            } else {
                a = pa * s0 + a * c0;
                b = pb * s1 + b * c1;
            }
        }
        a = float(bfloat(a));
        b = float(bfloat(b));

        // Block-H64 TQ4 pack (per 64-dim block sg in 0..3)
        const float b_ss = metal::simd_sum(a * a + b * b);
        const half s_f16 = half(metal::sqrt(b_ss / 64.0f) + 1e-8f);
        const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);
        a = a * inv_s * tq4_sign(g0);
        b = b * inv_s * tq4_sign(g0 + 1u);
        fwht_64_scaled(a, b, lane);

        const uchar c0 = tq4_quantize_scalar(a);
        const uchar c1 = tq4_quantize_scalar(b);
        const ulong tok_slot = ulong(kv_h) * ulong(p.k_cap) + ulong(pos);
        k_codes[tok_slot * 128ul + ulong(sg) * 32ul + ulong(lane)] = uchar(c0 | (c1 << 4));
        if (lane == 0u) {
            k_scales[tok_slot * 4ul + ulong(sg)] = s_f16;
        }
    } else {
        // V head -> direct Block-H64 TQ4 pack!
        const uint kv_h = kind - 18u;
        const device bfloat* src = v_in + ulong(t) * ulong(p.v_row_stride) + ulong(kv_h) * 256ul;
        float a = float(src[g0]);
        float b = float(src[g0 + 1u]);

        const float b_ss = metal::simd_sum(a * a + b * b);
        const half s_f16 = half(metal::sqrt(b_ss / 64.0f) + 1e-8f);
        const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);
        a = a * inv_s * tq4_sign(g0);
        b = b * inv_s * tq4_sign(g0 + 1u);
        fwht_64_scaled(a, b, lane);

        const uchar c0 = tq4_quantize_scalar(a);
        const uchar c1 = tq4_quantize_scalar(b);
        const ulong tok_slot = ulong(kv_h) * ulong(p.k_cap) + ulong(pos);
        v_codes[tok_slot * 128ul + ulong(sg) * 32ul + ulong(lane)] = uchar(c0 | (c1 << 4));
        if (lane == 0u) {
            v_scales[tok_slot * 4ul + ulong(sg)] = s_f16;
        }
    }
}

// -----------------------------------------------------------------------------
// 6. qsa_tq4_attn_decode (+ qsa_tq4_attn_decode_p2 for Split-KV)
//    Fused Hadamard-Domain TQ4 GQA-8 Attention (D=256, Direct-L1 0 B SRAM,
//    0 TG barriers, 4-token unrolled branchless KV decode + clean <4 tail,
//    token-outer/block-inner 128B L1 cache-line locality, inspired by
//    Kith-Precision-Services/annul metal_attn.metal)
//    + Fused attn * sigmoid(gate) -> [T, 4096] BF16!
// -----------------------------------------------------------------------------
// Pass 1 Grid: threadgroups = (1, 2, T * splits), threadsPerThreadgroup = (32, 8, 1) (256 threads)
// Pass 2 Grid: threadgroups = (1, 16, T),         threadsPerThreadgroup = (32, 4, 1) (128 threads, 4 SGs = 4 H64 blocks)

struct QsaTq4AttnParams {
    uint  l_q;        // T
    uint  k_cap;      // KV buffer token capacity (bounded HorizonKV gpu_cap or full ctx)
    int   k_sel;      // number of selected blocks per query (e.g. 512 when sparse)
    int   past_len;   // number of tokens preceding query 0
    uint  splits;     // split-KV count (1 for short ctx, 4/8/16 for long ctx decode)
    uint  has_sparse; // 1 -> use sel_blocks, 0 -> dense causal
    uint  has_gate;   // 1 -> fuse attn * sigmoid(gate) -> [T, 4096]; 0 -> [16, T, 256]
    float scale;      // 0.0625f = 1 / sqrt(256)
};

// Single-token Hadamard-domain K dot across all 4 H64 blocks (one 128B L1 cache line).
static inline float qsa_tq4_kdot_tok(
    const device uchar* kcp,
    float4 sk,
    const thread float (&qa)[4],
    const thread float (&qb)[4])
{
    const uchar b0 = kcp[0u];
    const uchar b1 = kcp[32u];
    const uchar b2 = kcp[64u];
    const uchar b3 = kcp[96u];
    float dot = metal::fma(qa[0], kTq4Centroids[b0 & 0x0Fu], qb[0] * kTq4Centroids[b0 >> 4]) * sk.x;
    dot = metal::fma(metal::fma(qa[1], kTq4Centroids[b1 & 0x0Fu], qb[1] * kTq4Centroids[b1 >> 4]), sk.y, dot);
    dot = metal::fma(metal::fma(qa[2], kTq4Centroids[b2 & 0x0Fu], qb[2] * kTq4Centroids[b2 >> 4]), sk.z, dot);
    dot = metal::fma(metal::fma(qa[3], kTq4Centroids[b3 & 0x0Fu], qb[3] * kTq4Centroids[b3 >> 4]), sk.w, dot);
    return dot;
}

// Single-token Hadamard-domain V accumulation across all 4 H64 blocks (one 128B L1 cache line).
static inline void qsa_tq4_vacc_tok(
    const device uchar* vcp,
    float4 sv,
    thread float (&acca)[4],
    thread float (&accb)[4])
{
    const uchar b0 = vcp[0u];
    const uchar b1 = vcp[32u];
    const uchar b2 = vcp[64u];
    const uchar b3 = vcp[96u];
    acca[0] = metal::fma(sv.x, kTq4Centroids[b0 & 0x0Fu], acca[0]);
    accb[0] = metal::fma(sv.x, kTq4Centroids[b0 >> 4],    accb[0]);
    acca[1] = metal::fma(sv.y, kTq4Centroids[b1 & 0x0Fu], acca[1]);
    accb[1] = metal::fma(sv.y, kTq4Centroids[b1 >> 4],    accb[1]);
    acca[2] = metal::fma(sv.z, kTq4Centroids[b2 & 0x0Fu], acca[2]);
    accb[2] = metal::fma(sv.z, kTq4Centroids[b2 >> 4],    accb[2]);
    acca[3] = metal::fma(sv.w, kTq4Centroids[b3 & 0x0Fu], acca[3]);
    accb[3] = metal::fma(sv.w, kTq4Centroids[b3 >> 4],    accb[3]);
}

// Branchless 4-token unrolled online base-2 softmax + V accumulation step.
// Uses finite-math-safe `l > 0.0f` guard (-ffast-math / MTLMathMode::Fast safe).
static inline void qsa_tq4_step4_branchless(
    const device uchar* kc0,
    const device half4* ks4,
    const device uchar* vc0,
    const device half4* vs4,
    const thread float (&qa)[4],
    const thread float (&qb)[4],
    thread float (&acca)[4],
    thread float (&accb)[4],
    thread float& m,
    thread float& l)
{
    const float d0 = metal::simd_sum(qsa_tq4_kdot_tok(kc0 +   0ul, float4(ks4[0]), qa, qb));
    const float d1 = metal::simd_sum(qsa_tq4_kdot_tok(kc0 + 128ul, float4(ks4[1]), qa, qb));
    const float d2 = metal::simd_sum(qsa_tq4_kdot_tok(kc0 + 256ul, float4(ks4[2]), qa, qb));
    const float d3 = metal::simd_sum(qsa_tq4_kdot_tok(kc0 + 384ul, float4(ks4[3]), qa, qb));

    const float m4 = metal::max(metal::max(d0, d1), metal::max(d2, d3));
    const bool has_m = (l > 0.0f);
    const float new_m = has_m ? metal::max(m, m4) : m4;
    const float alpha = has_m ? metal::fast::exp2(m - new_m) : 0.0f;
    const float p0 = metal::fast::exp2(d0 - new_m);
    const float p1 = metal::fast::exp2(d1 - new_m);
    const float p2 = metal::fast::exp2(d2 - new_m);
    const float p3 = metal::fast::exp2(d3 - new_m);
    l = metal::fma(l, alpha, (p0 + p1) + (p2 + p3));
    m = new_m;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        acca[b] *= alpha;
        accb[b] *= alpha;
    }
    qsa_tq4_vacc_tok(vc0 +   0ul, float4(vs4[0]) * p0, acca, accb);
    qsa_tq4_vacc_tok(vc0 + 128ul, float4(vs4[1]) * p1, acca, accb);
    qsa_tq4_vacc_tok(vc0 + 256ul, float4(vs4[2]) * p2, acca, accb);
    qsa_tq4_vacc_tok(vc0 + 384ul, float4(vs4[3]) * p3, acca, accb);
}

// Clean single-token online base-2 softmax + V step for remaining <4 causal tail tokens.
static inline void qsa_tq4_step1_tail(
    const device uchar* kcp,
    const device half4* ksp,
    const device uchar* vcp,
    const device half4* vsp,
    const thread float (&qa)[4],
    const thread float (&qb)[4],
    thread float (&acca)[4],
    thread float (&accb)[4],
    thread float& m,
    thread float& l)
{
    const float dot = metal::simd_sum(qsa_tq4_kdot_tok(kcp, float4(*ksp), qa, qb));
    const bool has_m = (l > 0.0f);
    const float new_m = has_m ? metal::max(m, dot) : dot;
    const float alpha = has_m ? metal::fast::exp2(m - new_m) : 0.0f;
    const float pr = metal::fast::exp2(dot - new_m);
    l = metal::fma(l, alpha, pr);
    m = new_m;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        acca[b] *= alpha;
        accb[b] *= alpha;
    }
    qsa_tq4_vacc_tok(vcp, float4(*vsp) * pr, acca, accb);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_tq4_attn_decode(
    const device bfloat* q          [[buffer(0)]], // [16, T, 256]
    const device uchar*  k_codes    [[buffer(1)]], // [2, k_cap, 128]
    const device half*   k_scales   [[buffer(2)]], // [2, k_cap, 4]
    const device uchar*  v_codes    [[buffer(3)]], // [2, k_cap, 128]
    const device half*   v_scales   [[buffer(4)]], // [2, k_cap, 4]
    const device int*    sel_blocks [[buffer(5)]], // [T, k_sel] (unused if has_sparse == 0)
    const device bfloat* gate       [[buffer(6)]], // [T, 4096]  (unused if has_gate == 0)
    device bfloat*       out_direct [[buffer(7)]], // [T, 4096] if has_gate else [16, T, 256] (used when splits == 1)
    device float*        part_o     [[buffer(8)]], // [16, T, splits, 256] (used when splits > 1)
    device float*        part_m     [[buffer(9)]], // [16, T, splits]
    device float*        part_l     [[buffer(10)]], // [16, T, splits]
    constant QsaTq4AttnParams& p    [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7 (GQA=8)
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr int D = 256;
    constexpr int NB = 4;
    constexpr int C_TOK = 128;
    constexpr int COMPRESS = 4;

    const uint kv_h = tgid.y;
    const uint q_sp = tgid.z;
    const uint q_idx = q_sp / p.splits;
    const uint sp    = q_sp % p.splits;
    if (kv_h >= 2u || q_idx >= p.l_q) {
        return;
    }
    const uint q_h = kv_h * 8u + sg;
    const float scale_log2 = p.scale * M_LOG2E_F;

    // Transform Q ONCE via Rademacher signs + orthonormal H_64 and pre-fold scale * log2(e).
    const device bfloat* qp = q + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D);
    float qa[NB], qb[NB], acca[NB], accb[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint g0 = uint(b) * 64u + lane * 2u;
        qa[b] = float(qp[g0]) * tq4_sign(g0);
        qb[b] = float(qp[g0 + 1u]) * tq4_sign(g0 + 1u);
        fwht_64_scaled(qa[b], qb[b], lane);
        qa[b] *= scale_log2;
        qb[b] *= scale_log2;
        acca[b] = 0.0f;
        accb[b] = 0.0f;
    }
    float m = -1e30f;
    float l = 0.0f;

    const device uchar* kc_head = k_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK) + ulong(lane);
    const device half4* ks_head = reinterpret_cast<const device half4*>(
        k_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB));
    const device uchar* vc_head = v_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK) + ulong(lane);
    const device half4* vs_head = reinterpret_cast<const device half4*>(
        v_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB));

    const int q_end = p.past_len + int(q_idx) + 1;
    const int complete_blks = q_end / COMPRESS;

    if (p.has_sparse == 0u) {
        // Dense causal path: contiguous token range [b_start*4 .. tok_end), branchless 4-token
        // unrolled main loop + clean <4 tail loop on the last split.
        const int b_start = (int(sp) * complete_blks) / int(p.splits);
        const int b_end   = ((int(sp) + 1) * complete_blks) / int(p.splits);
        const int tok_end = (sp + 1u == p.splits) ? q_end : (b_end * COMPRESS);
        int tok = b_start * COMPRESS;
        const device uchar* kc_p = kc_head + ulong(tok) * ulong(C_TOK);
        const device half4* ks_p = ks_head + ulong(tok);
        const device uchar* vc_p = vc_head + ulong(tok) * ulong(C_TOK);
        const device half4* vs_p = vs_head + ulong(tok);
        for (; tok + 4 <= tok_end; tok += 4, kc_p += 512ul, ks_p += 4ul, vc_p += 512ul, vs_p += 4ul) {
            qsa_tq4_step4_branchless(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
        }
        for (; tok < tok_end; ++tok, kc_p += 128ul, ks_p += 1ul, vc_p += 128ul, vs_p += 1ul) {
            qsa_tq4_step1_tail(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
        }
    } else {
        // Sparse top-k block traversal: each valid block holds 4 contiguous tokens [blk*4..blk*4+3].
        const ulong blk_base = ulong(q_idx) * ulong(p.k_sel);
        const int b_start = (int(sp) * p.k_sel) / int(p.splits);
        const int b_end   = ((int(sp) + 1) * p.k_sel) / int(p.splits);
        for (int bi = b_start; bi < b_end; ++bi) {
            const int blk = sel_blocks[blk_base + ulong(bi)];
            if (blk >= 0 && blk < complete_blks) {
                const ulong tok0 = ulong(blk) * 4ul;
                qsa_tq4_step4_branchless(
                    kc_head + tok0 * ulong(C_TOK),
                    ks_head + tok0,
                    vc_head + tok0 * ulong(C_TOK),
                    vs_head + tok0,
                    qa, qb, acca, accb, m, l);
            }
        }
        // Last split handles the incomplete causal tail [complete_blks * 4 .. q_end).
        if (sp + 1u == p.splits) {
            const int tail_start = complete_blks * COMPRESS;
            const device uchar* kc_p = kc_head + ulong(tail_start) * ulong(C_TOK);
            const device half4* ks_p = ks_head + ulong(tail_start);
            const device uchar* vc_p = vc_head + ulong(tail_start) * ulong(C_TOK);
            const device half4* vs_p = vs_head + ulong(tail_start);
            for (int tok = tail_start; tok < q_end; ++tok, kc_p += 128ul, ks_p += 1ul, vc_p += 128ul, vs_p += 1ul) {
                qsa_tq4_step1_tail(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
            }
        }
    }

    if (p.splits == 1u) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const ulong gate_base = (ulong(q_idx) * 16ul + ulong(q_h)) * ulong(D);
        device bfloat* op = (p.has_gate != 0u)
            ? (out_direct + gate_base)
            : (out_direct + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D));
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            float a = acca[b] * inv_l;
            float bv = accb[b] * inv_l;
            fwht_64_scaled(a, bv, lane);
            const uint g0 = uint(b) * 64u + lane * 2u;
            float oa = a * tq4_sign(g0);
            float ob = bv * tq4_sign(g0 + 1u);
            if (p.has_gate != 0u) {
                oa *= pups_sigmoid_f32(float(gate[gate_base + ulong(g0)]));
                ob *= pups_sigmoid_f32(float(gate[gate_base + ulong(g0 + 1u)]));
            }
            op[g0]      = bfloat(oa);
            op[g0 + 1u] = bfloat(ob);
        }
    } else {
        const ulong slot = (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
        device float* po = part_o + slot * ulong(D);
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint g0 = uint(b) * 64u + lane * 2u;
            po[g0]      = acca[b];
            po[g0 + 1u] = accb[b];
        }
        if (lane == 0u) {
            part_m[slot] = (l > 0.0f) ? m : -INFINITY;
            part_l[slot] = l;
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_tq4_attn_decode_p2(
    const device float*  part_o  [[buffer(0)]], // [16, T, splits, 256]
    const device float*  part_m  [[buffer(1)]], // [16, T, splits]
    const device float*  part_l  [[buffer(2)]], // [16, T, splits]
    const device bfloat* gate    [[buffer(3)]], // [T, 4096]
    device bfloat*       out     [[buffer(4)]], // [T, 4096] if has_gate else [16, T, 256]
    constant QsaTq4AttnParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  b    [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint D = 256u;
    const uint q_h   = tgid.y;
    const uint q_idx = tgid.z;
    if (q_h >= 16u || q_idx >= p.l_q) {
        return;
    }
    const ulong base = (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(p.splits);
    const uint g0 = b * 64u + lane * 2u;

    float g_max = -INFINITY;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        const float mv = part_m[base + ulong(sp)];
        if (mv > g_max) g_max = mv;
    }
    float g_l = 0.0f;
    float ga = 0.0f;
    float gb = 0.0f;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        const float lv = part_l[base + ulong(sp)];
        if (lv <= 0.0f) continue;
        const float w = metal::fast::exp2(part_m[base + ulong(sp)] - g_max);
        g_l += w * lv;
        const ulong off = (base + ulong(sp)) * ulong(D) + ulong(g0);
        ga = metal::fma(w, part_o[off], ga);
        gb = metal::fma(w, part_o[off + 1u], gb);
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    ga *= inv_l;
    gb *= inv_l;
    fwht_64_scaled(ga, gb, lane);
    float oa = ga * tq4_sign(g0);
    float ob = gb * tq4_sign(g0 + 1u);

    if (p.has_gate != 0u) {
        const ulong out_base = (ulong(q_idx) * 16ul + ulong(q_h)) * ulong(D);
        oa *= pups_sigmoid_f32(float(gate[out_base + ulong(g0)]));
        ob *= pups_sigmoid_f32(float(gate[out_base + ulong(g0 + 1u)]));
        device bfloat* op = out + out_base;
        op[g0]      = bfloat(oa);
        op[g0 + 1u] = bfloat(ob);
    } else {
        device bfloat* op = out + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D);
        op[g0]      = bfloat(oa);
        op[g0 + 1u] = bfloat(ob);
    }
}

// Pass 2 + Zero-Drop Cold-Tail Value Moment Residual online log-sum-exp merge (HorizonKV / HKV).
// Reduces Split-KV partial accumulators across ANY `p.splits >= 1`, applies inverse H_64 + signs
// into raw value space, merges `(res_v, res_log2z)` BEFORE `sigmoid(gate)` when `res_log2z` is
// finite, and writes BF16 output. When `res_log2z == -INFINITY`, output is bit-exact with
// `qsa_tq4_attn_decode_p2`.
//
// Buffer bindings:
//   buffer(0): part_o        [16, T, splits, 256] FP32
//   buffer(1): part_m        [16, T, splits]      FP32
//   buffer(2): part_l        [16, T, splits]      FP32
//   buffer(3): res_v         [16, T, 256]         FP32 (raw value space)
//   buffer(4): res_log2z_buf [16, T]              FP32 (-INFINITY when disabled/empty)
//   buffer(5): gate          [T, 4096]            BF16 (unused if has_gate == 0)
//   buffer(6): out           [T, 4096] if has_gate else [16, T, 256] BF16
//   buffer(7): QsaTq4AttnParams
// Grid: threadgroups = (1, 16, T), threadsPerThreadgroup = (32, 4, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_tq4_attn_decode_p2_hkv(
    const device float*  part_o        [[buffer(0)]], // [16, T, splits, 256]
    const device float*  part_m        [[buffer(1)]], // [16, T, splits]
    const device float*  part_l        [[buffer(2)]], // [16, T, splits]
    const device float*  res_v         [[buffer(3)]], // [16, T, 256] raw value space
    const device float*  res_log2z_buf [[buffer(4)]], // [16, T] (-INFINITY when disabled)
    const device bfloat* gate          [[buffer(5)]], // [T, 4096]
    device bfloat*       out           [[buffer(6)]], // [T, 4096] if has_gate else [16, T, 256]
    constant QsaTq4AttnParams& p       [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  b    [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint D = 256u;
    const uint q_h   = tgid.y;
    const uint q_idx = tgid.z;
    if (q_h >= 16u || q_idx >= p.l_q) {
        return;
    }
    const ulong head_tok = ulong(q_h) * ulong(p.l_q) + ulong(q_idx);
    const ulong base = head_tok * ulong(p.splits);
    const uint g0 = b * 64u + lane * 2u;

    float g_max = -INFINITY;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        const float mv = part_m[base + ulong(sp)];
        if (mv > g_max) g_max = mv;
    }
    float g_l = 0.0f;
    float ga = 0.0f;
    float gb = 0.0f;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        const float lv = part_l[base + ulong(sp)];
        if (lv <= 0.0f) continue;
        const float w = metal::fast::exp2(part_m[base + ulong(sp)] - g_max);
        g_l += w * lv;
        const ulong off = (base + ulong(sp)) * ulong(D) + ulong(g0);
        ga = metal::fma(w, part_o[off], ga);
        gb = metal::fma(w, part_o[off + 1u], gb);
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    ga *= inv_l;
    gb *= inv_l;
    fwht_64_scaled(ga, gb, lane);
    float oa = ga * tq4_sign(g0);
    float ob = gb * tq4_sign(g0 + 1u);

    // Online log-sum-exp merge with cold-tail Value Moment Residual in raw value space
    // BEFORE sigmoid(gate). Uses bitwise IEEE-754 finiteness test (-ffast-math safe).
    const float res_log2z = res_log2z_buf[head_tok];
    const uint res_bits = as_type<uint>(res_log2z);
    if ((res_bits & 0x7F800000u) != 0x7F800000u) {
        const ulong res_base = head_tok * ulong(D);
        if (g_l > 0.0f) {
            const float new_m   = metal::max(g_max, res_log2z);
            const float w_exact = metal::fast::exp2(g_max - new_m) * g_l;
            const float w_res   = metal::fast::exp2(res_log2z - new_m);
            const float inv_tot = 1.0f / (w_exact + w_res);
            oa = (oa * w_exact + res_v[res_base + ulong(g0)]      * w_res) * inv_tot;
            ob = (ob * w_exact + res_v[res_base + ulong(g0 + 1u)] * w_res) * inv_tot;
        } else {
            oa = res_v[res_base + ulong(g0)];
            ob = res_v[res_base + ulong(g0 + 1u)];
        }
    }

    if (p.has_gate != 0u) {
        const ulong out_base = (ulong(q_idx) * 16ul + ulong(q_h)) * ulong(D);
        oa *= pups_sigmoid_f32(float(gate[out_base + ulong(g0)]));
        ob *= pups_sigmoid_f32(float(gate[out_base + ulong(g0 + 1u)]));
        device bfloat* op = out + out_base;
        op[g0]      = bfloat(oa);
        op[g0 + 1u] = bfloat(ob);
    } else {
        device bfloat* op = out + head_tok * ulong(D);
        op[g0]      = bfloat(oa);
        op[g0 + 1u] = bfloat(ob);
    }
}

// -----------------------------------------------------------------------------
// 6b. qsa_tq4_attn_decode_gqa8: Grouped 8-Q-Head-per-KV-Tile Split-KV MMA Decode
//     Loads/decodes each 16-token TQ4 KV tile ONCE per KV head cooperatively across
//     128 threads (4 SGs = 4 Hadamard blocks), scores all 8 Q heads via hardware
//     simdgroup_half8x8 MMA, and emits Split-KV partial accumulators compatible with
//     qsa_tq4_attn_decode_p2 / qsa_tq4_attn_decode_p2_hkv (or fused gated output
//     directly when splits == 1).
// -----------------------------------------------------------------------------
// Pass 1 Grid: threadgroups = (1, 2, T * splits), threadsPerThreadgroup = (32, 4, 1) (128 threads)

[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_tq4_attn_decode_gqa8(
    const device bfloat* q          [[buffer(0)]], // [16, T, 256]
    const device uchar*  k_codes    [[buffer(1)]], // [2, k_cap, 128]
    const device half*   k_scales   [[buffer(2)]], // [2, k_cap, 4]
    const device uchar*  v_codes    [[buffer(3)]], // [2, k_cap, 128]
    const device half*   v_scales   [[buffer(4)]], // [2, k_cap, 4]
    const device int*    sel_blocks [[buffer(5)]], // [T, k_sel] (unused if has_sparse == 0)
    const device bfloat* gate       [[buffer(6)]], // [T, 4096]  (unused if has_gate == 0)
    device bfloat*       out_direct [[buffer(7)]], // [T, 4096] if has_gate else [16, T, 256] (used when splits == 1)
    device float*        part_o     [[buffer(8)]], // [16, T, splits, 256] (used when splits > 1)
    device float*        part_m     [[buffer(9)]], // [16, T, splits]
    device float*        part_l     [[buffer(10)]], // [16, T, splits]
    constant QsaTq4AttnParams& p    [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3 (owns Hadamard block b = sg)
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint D = 256u;
    constexpr uint BK = 16u;
    constexpr float kPrescale = 1024.0f;
    constexpr float kInvPrescale = 1.0f / 1024.0f;
    const float kNegMax = as_type<float>(0xFF7FFFFFu);

    const uint kv_h  = tgid.y;
    const uint q_sp  = tgid.z;
    const uint q_idx = q_sp / p.splits;
    const uint sp    = q_sp % p.splits;
    if (kv_h >= 2u || q_idx >= p.l_q) {
        return;
    }
    const uint tid = sg * 32u + lane;
    const float scale_log2 = p.scale * M_LOG2E_F;

    threadgroup uint smem[2048];          // 8 KB: Q[8,256] -> K[16,256] -> V[16,256] half -> O[8,256] f32
    threadgroup half*  kv_s  = reinterpret_cast<threadgroup half*>(smem);
    threadgroup float* out_s = reinterpret_cast<threadgroup float*>(smem);
    threadgroup float s_sg[4 * 8 * 16];   // 2 KB
    threadgroup half  p_s[8 * 16];        // 256 B
    threadgroup float diag_m[64];         // 256 B
    threadgroup float row_m[8];
    threadgroup float row_l[8];
    threadgroup atomic_uint need_rescale;

    if (tid < 64u) diag_m[tid] = 0.0f;
    if (tid < 8u) { row_m[tid] = kNegMax; row_l[tid] = 0.0f; }

    for (uint r = 0u; r < 8u; ++r) {
        const uint q_h = kv_h * 8u + r;
        const device bfloat* qp = q + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D);
        const uint g0 = sg * 64u + lane * 2u;
        float qa = float(qp[g0]) * tq4_sign(g0);
        float qb = float(qp[g0 + 1u]) * tq4_sign(g0 + 1u);
        fwht_64_scaled(qa, qb, lane);
        kv_s[r * D + g0]      = half(metal::clamp(qa, -65504.0f, 65504.0f));
        kv_s[r * D + g0 + 1u] = half(metal::clamp(qb, -65504.0f, 65504.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8  q_mat[8];
    simdgroup_float8x8 o_mat[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_load(q_mat[c], kv_s + sg * 64u + uint(c) * 8u, ulong(D));
        o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int q_end = p.past_len + int(q_idx) + 1;
    const int complete_blks = q_end / 4;
    const int tail_start = complete_blks * 4;
    const int tail_len = q_end - tail_start;
    const int total_blks = (p.has_sparse != 0u) ? p.k_sel : complete_blks;
    const int b_start = (int(sp) * total_blks) / int(p.splits);
    const int b_end   = ((int(sp) + 1) * total_blks) / int(p.splits);
    const int sp_blks = b_end - b_start;
    const int n_tiles = (sp_blks + 3) / 4;
    const bool run_tail = (sp + 1u == p.splits) && (tail_len > 0);
    const int ti_loop_end = n_tiles + (run_tail ? 1 : 0);
    const ulong blk_base = ulong(q_idx) * ulong(p.k_sel);

    const device uchar* kc_head = k_codes  + ulong(kv_h) * ulong(p.k_cap) * 128ul;
    const device half*  ks_head = k_scales + ulong(kv_h) * ulong(p.k_cap) * 4ul;
    const device uchar* vc_head = v_codes  + ulong(kv_h) * ulong(p.k_cap) * 128ul;
    const device half*  vs_head = v_scales + ulong(kv_h) * ulong(p.k_cap) * 4ul;

    const uint u_tok = tid >> 3u;
    const uint u_ch  = tid & 7u;
    const uint u_hb  = u_ch >> 1u;
    const uint u_hh  = u_ch & 1u;
    threadgroup half4* u_dst4 = reinterpret_cast<threadgroup half4*>(kv_s + u_tok * D + u_ch * 32u);

    const uint sm_r = tid >> 4u;
    const uint sm_t = tid & 15u;

    for (int ti = 0; ti < ti_loop_end; ++ti) {
        const bool is_tail = run_tail && (ti == n_tiles);
        if (tid == 0u) atomic_store_explicit(&need_rescale, 0u, memory_order_relaxed);

        const int u_bi = b_start + ti * 4 + int(u_tok >> 2u);
        const int u_blk = is_tail ? 0
            : ((u_bi >= b_end) ? -1 : ((p.has_sparse != 0u) ? sel_blocks[blk_base + ulong(u_bi)] : u_bi));
        const bool u_valid = is_tail ? (int(u_tok) < tail_len) : (u_blk >= 0 && u_blk < complete_blks);
        const ulong u_tpos = is_tail ? (ulong(tail_start) + ulong(u_tok)) : (ulong(u_blk) * 4ul + ulong(u_tok & 3u));

        // Cooperative K unpack ONCE for all 8 Q heads (128-bit uint4 load + 8 half4 centroid LUTs)
        if (u_valid) {
            const half4 sk4 = half4(ks_head[u_tpos * 4ul + ulong(u_hb)]);
            const uint4 qv = *reinterpret_cast<const device uint4*>(
                kc_head + u_tpos * 128ul + ulong(u_hb) * 32ul + ulong(u_hh) * 16ul);
            const uchar4 b0 = as_type<uchar4>(qv.x);
            const uchar4 b1 = as_type<uchar4>(qv.y);
            const uchar4 b2 = as_type<uchar4>(qv.z);
            const uchar4 b3 = as_type<uchar4>(qv.w);
            u_dst4[0] = half4(kTq4CentroidsH[b0.x & 0x0Fu], kTq4CentroidsH[b0.x >> 4], kTq4CentroidsH[b0.y & 0x0Fu], kTq4CentroidsH[b0.y >> 4]) * sk4;
            u_dst4[1] = half4(kTq4CentroidsH[b0.z & 0x0Fu], kTq4CentroidsH[b0.z >> 4], kTq4CentroidsH[b0.w & 0x0Fu], kTq4CentroidsH[b0.w >> 4]) * sk4;
            u_dst4[2] = half4(kTq4CentroidsH[b1.x & 0x0Fu], kTq4CentroidsH[b1.x >> 4], kTq4CentroidsH[b1.y & 0x0Fu], kTq4CentroidsH[b1.y >> 4]) * sk4;
            u_dst4[3] = half4(kTq4CentroidsH[b1.z & 0x0Fu], kTq4CentroidsH[b1.z >> 4], kTq4CentroidsH[b1.w & 0x0Fu], kTq4CentroidsH[b1.w >> 4]) * sk4;
            u_dst4[4] = half4(kTq4CentroidsH[b2.x & 0x0Fu], kTq4CentroidsH[b2.x >> 4], kTq4CentroidsH[b2.y & 0x0Fu], kTq4CentroidsH[b2.y >> 4]) * sk4;
            u_dst4[5] = half4(kTq4CentroidsH[b2.z & 0x0Fu], kTq4CentroidsH[b2.z >> 4], kTq4CentroidsH[b2.w & 0x0Fu], kTq4CentroidsH[b2.w >> 4]) * sk4;
            u_dst4[6] = half4(kTq4CentroidsH[b3.x & 0x0Fu], kTq4CentroidsH[b3.x >> 4], kTq4CentroidsH[b3.y & 0x0Fu], kTq4CentroidsH[b3.y >> 4]) * sk4;
            u_dst4[7] = half4(kTq4CentroidsH[b3.z & 0x0Fu], kTq4CentroidsH[b3.z >> 4], kTq4CentroidsH[b3.w & 0x0Fu], kTq4CentroidsH[b3.w >> 4]) * sk4;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) u_dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_half8x8 k0, k1;
            simdgroup_load(k0, kv_s + sg * 64u + uint(c) * 8u, ulong(D), ulong2(0, 0), true);
            simdgroup_load(k1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[c], k0, s0);
            simdgroup_multiply_accumulate(s1, q_mat[c], k1, s1);
        }
        simdgroup_store(s0, s_sg + sg * 128u, ulong(BK));
        simdgroup_store(s1, s_sg + sg * 128u + 8u, ulong(BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // FP32 online base-2 softmax (fast::exp2, -ffast-math safe via row_l > 0.0f guard)
        {
            const int sm_bi = b_start + ti * 4 + int(sm_t >> 2u);
            const int sm_blk = is_tail ? 0
                : ((sm_bi >= b_end) ? -1 : ((p.has_sparse != 0u) ? sel_blocks[blk_base + ulong(sm_bi)] : sm_bi));
            const bool valid = is_tail ? (int(sm_t) < tail_len) : (sm_blk >= 0 && sm_blk < complete_blks);
            uint any_v = uint(valid);
            any_v |= metal::simd_shuffle_xor(any_v, ushort(8));
            any_v |= metal::simd_shuffle_xor(any_v, ushort(4));
            any_v |= metal::simd_shuffle_xor(any_v, ushort(2));
            any_v |= metal::simd_shuffle_xor(any_v, ushort(1));
            if (any_v != 0u) {
                float sc = kNegMax;
                if (valid) {
                    const uint idx = sm_r * BK + sm_t;
                    sc = (s_sg[idx] + s_sg[128u + idx] + s_sg[256u + idx] + s_sg[384u + idx]) * scale_log2;
                }
                float tmax = sc;
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(8)));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(4)));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
                const float old_l = row_l[sm_r];
                const bool has_m = (old_l > 0.0f);
                const float old_m = row_m[sm_r];
                const float new_m = has_m ? metal::max(old_m, tmax) : tmax;
                const float alpha = has_m ? metal::fast::exp2(old_m - new_m) : 0.0f;
                const float pv = valid ? metal::fast::exp2(sc - new_m) : 0.0f;
                const half ph = half(pv * kPrescale);
                float tsum = float(ph);
                tsum += metal::simd_shuffle_xor(tsum, ushort(8));
                tsum += metal::simd_shuffle_xor(tsum, ushort(4));
                tsum += metal::simd_shuffle_xor(tsum, ushort(2));
                tsum += metal::simd_shuffle_xor(tsum, ushort(1));
                p_s[sm_r * BK + sm_t] = ph;
                if (sm_t == 0u) {
                    if (has_m && new_m > old_m) {
                        atomic_store_explicit(&need_rescale, 1u, memory_order_relaxed);
                    }
                    diag_m[sm_r * 8u + sm_r] = alpha;
                    row_m[sm_r] = new_m;
                    row_l[sm_r] = metal::fma(old_l, alpha, tsum);
                }
            } else {
                p_s[sm_r * BK + sm_t] = half(0.0h);
                if (sm_t == 0u) {
                    diag_m[sm_r * 8u + sm_r] = 1.0f;
                }
            }
        }

        // Cooperative V unpack ONCE for all 8 Q heads (overlapped before P*V barrier)
        if (u_valid) {
            const half4 sv4 = half4(vs_head[u_tpos * 4ul + ulong(u_hb)]);
            const uint4 qv = *reinterpret_cast<const device uint4*>(
                vc_head + u_tpos * 128ul + ulong(u_hb) * 32ul + ulong(u_hh) * 16ul);
            const uchar4 b0 = as_type<uchar4>(qv.x);
            const uchar4 b1 = as_type<uchar4>(qv.y);
            const uchar4 b2 = as_type<uchar4>(qv.z);
            const uchar4 b3 = as_type<uchar4>(qv.w);
            u_dst4[0] = half4(kTq4CentroidsH[b0.x & 0x0Fu], kTq4CentroidsH[b0.x >> 4], kTq4CentroidsH[b0.y & 0x0Fu], kTq4CentroidsH[b0.y >> 4]) * sv4;
            u_dst4[1] = half4(kTq4CentroidsH[b0.z & 0x0Fu], kTq4CentroidsH[b0.z >> 4], kTq4CentroidsH[b0.w & 0x0Fu], kTq4CentroidsH[b0.w >> 4]) * sv4;
            u_dst4[2] = half4(kTq4CentroidsH[b1.x & 0x0Fu], kTq4CentroidsH[b1.x >> 4], kTq4CentroidsH[b1.y & 0x0Fu], kTq4CentroidsH[b1.y >> 4]) * sv4;
            u_dst4[3] = half4(kTq4CentroidsH[b1.z & 0x0Fu], kTq4CentroidsH[b1.z >> 4], kTq4CentroidsH[b1.w & 0x0Fu], kTq4CentroidsH[b1.w >> 4]) * sv4;
            u_dst4[4] = half4(kTq4CentroidsH[b2.x & 0x0Fu], kTq4CentroidsH[b2.x >> 4], kTq4CentroidsH[b2.y & 0x0Fu], kTq4CentroidsH[b2.y >> 4]) * sv4;
            u_dst4[5] = half4(kTq4CentroidsH[b2.z & 0x0Fu], kTq4CentroidsH[b2.z >> 4], kTq4CentroidsH[b2.w & 0x0Fu], kTq4CentroidsH[b2.w >> 4]) * sv4;
            u_dst4[6] = half4(kTq4CentroidsH[b3.x & 0x0Fu], kTq4CentroidsH[b3.x >> 4], kTq4CentroidsH[b3.y & 0x0Fu], kTq4CentroidsH[b3.y >> 4]) * sv4;
            u_dst4[7] = half4(kTq4CentroidsH[b3.z & 0x0Fu], kTq4CentroidsH[b3.z >> 4], kTq4CentroidsH[b3.w & 0x0Fu], kTq4CentroidsH[b3.w >> 4]) * sv4;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) u_dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1;
        simdgroup_load(p0, p_s, ulong(BK));
        simdgroup_load(p1, p_s + 8u, ulong(BK));
        const bool do_scale = (atomic_load_explicit(&need_rescale, memory_order_relaxed) != 0u);
        if (do_scale) {
            simdgroup_float8x8 a_diag;
            simdgroup_load(a_diag, diag_m, 8ul);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, a_diag, o_mat[c]);
                simdgroup_half8x8 v0, v1;
                simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, ulong(D));
                simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D));
                simdgroup_multiply_accumulate(scaled, p0, v0, scaled);
                simdgroup_multiply_accumulate(scaled, p1, v1, scaled);
                o_mat[c] = scaled;
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                simdgroup_half8x8 v0, v1;
                simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, ulong(D));
                simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D));
                simdgroup_multiply_accumulate(o_mat[c], p0, v0, o_mat[c]);
                simdgroup_multiply_accumulate(o_mat[c], p1, v1, o_mat[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.splits == 1u) {
        if (tid < 8u) {
            const float lv = row_l[tid];
            diag_m[tid * 8u + tid] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 inv_diag;
        simdgroup_load(inv_diag, diag_m, 8ul);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_float8x8 norm_o;
            simdgroup_multiply(norm_o, inv_diag, o_mat[c]);
            simdgroup_store(norm_o, out_s + sg * 64u + uint(c) * 8u, ulong(D));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g0 = sg * 64u + lane * 2u;
        for (uint r = 0u; r < 8u; ++r) {
            float a = out_s[r * D + g0];
            float b = out_s[r * D + g0 + 1u];
            fwht_64_scaled(a, b, lane);
            const uint q_h = kv_h * 8u + r;
            float oa = a * tq4_sign(g0);
            float ob = b * tq4_sign(g0 + 1u);
            if (p.has_gate != 0u) {
                const ulong out_base = (ulong(q_idx) * 16ul + ulong(q_h)) * ulong(D);
                oa *= pups_sigmoid_f32(float(gate[out_base + ulong(g0)]));
                ob *= pups_sigmoid_f32(float(gate[out_base + ulong(g0 + 1u)]));
                device bfloat* op = out_direct + out_base;
                op[g0]      = bfloat(oa);
                op[g0 + 1u] = bfloat(ob);
            } else {
                device bfloat* op = out_direct + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D);
                op[g0]      = bfloat(oa);
                op[g0 + 1u] = bfloat(ob);
            }
        }
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_store(o_mat[c], out_s + sg * 64u + uint(c) * 8u, ulong(D));
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint g0 = sg * 64u + lane * 2u;
        for (uint r = 0u; r < 8u; ++r) {
            const uint q_h = kv_h * 8u + r;
            const ulong slot = (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
            device float* po = part_o + slot * ulong(D);
            po[g0]      = out_s[r * D + g0] * kInvPrescale;
            po[g0 + 1u] = out_s[r * D + g0 + 1u] * kInvPrescale;
        }
        if (sg == 0u && lane < 8u) {
            const uint q_h = kv_h * 8u + lane;
            const ulong slot = (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
            const float lv = row_l[lane] * kInvPrescale;
            part_m[slot] = (lv > 0.0f) ? row_m[lane] : -INFINITY;
            part_l[slot] = lv;
        }
    }
}

// -----------------------------------------------------------------------------
// 7. qsa_tq4_attn_prefill: Zero-Unpack Hadamard-Domain simdgroup_half8x8 MMA
//    TQ4 GQA-8 Attention (10.58 KB TG SRAM, BK=16, dense causal OR sparse!)
// -----------------------------------------------------------------------------
// Grid:  threadgroups = (1, 2, T), threadsPerThreadgroup = (32, 4, 1) (128 threads)

[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_tq4_attn_prefill(
    const device bfloat* q          [[buffer(0)]], // [16, T, 256]
    const device uchar*  k_codes    [[buffer(1)]], // [2, k_cap, 128]
    const device half*   k_scales   [[buffer(2)]], // [2, k_cap, 4]
    const device uchar*  v_codes    [[buffer(3)]], // [2, k_cap, 128]
    const device half*   v_scales   [[buffer(4)]], // [2, k_cap, 4]
    const device int*    sel_blocks [[buffer(5)]], // [T, k_sel] (unused if has_sparse == 0)
    const device bfloat* gate       [[buffer(6)]], // [T, 4096]
    device bfloat*       out        [[buffer(7)]], // [T, 4096] if has_gate else [16, T, 256]
    constant QsaTq4AttnParams& p    [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3 (owns Hadamard block b = sg)
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint D = 256u;
    constexpr uint BK = 16u;
    const uint kv_h  = tgid.y;
    const uint q_idx = tgid.z;
    if (kv_h >= 2u || q_idx >= p.l_q) {
        return;
    }
    const uint tid = sg * 32u + lane;

    threadgroup uint smem[2048];          // 8 KB: K[16,256] -> V[16,256] half -> O[8,256] f32
    threadgroup half*  kv_s  = reinterpret_cast<threadgroup half*>(smem);
    threadgroup float* out_s = reinterpret_cast<threadgroup float*>(smem);
    threadgroup float s_sg[4 * 8 * 16];   // 2 KB
    threadgroup half  p_s[8 * 16];        // 256 B
    threadgroup float diag_m[64];         // 256 B
    threadgroup float row_m[8];
    threadgroup float row_l[8];
    threadgroup atomic_uint need_rescale;

    if (tid < 64u) diag_m[tid] = 0.0f;
    if (tid < 8u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; }

    for (uint r = 0u; r < 8u; ++r) {
        const uint q_h = kv_h * 8u + r;
        const device bfloat* qp = q + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D);
        const uint g0 = sg * 64u + lane * 2u;
        float qa = float(qp[g0]) * tq4_sign(g0);
        float qb = float(qp[g0 + 1u]) * tq4_sign(g0 + 1u);
        fwht_64_scaled(qa, qb, lane);
        kv_s[r * D + g0]      = half(metal::clamp(qa, -65504.0f, 65504.0f));
        kv_s[r * D + g0 + 1u] = half(metal::clamp(qb, -65504.0f, 65504.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8  q_mat[8];
    simdgroup_float8x8 o_mat[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_load(q_mat[c], kv_s + sg * 64u + uint(c) * 8u, ulong(D));
        o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const int q_end = p.past_len + int(q_idx) + 1;
    const int complete_blks = q_end / 4;
    const int tail_start = complete_blks * 4;
    const int tail_len = q_end - tail_start;
    const int n_blks = (p.has_sparse != 0u) ? p.k_sel : complete_blks;
    const int n_tiles = (n_blks + 3) / 4;
    const bool run_tail = (tail_len > 0);
    const int ti_loop_end = n_tiles + (run_tail ? 1 : 0);
    const ulong blk_base = ulong(q_idx) * ulong(p.k_sel);

    const device uchar* kc_head = k_codes  + ulong(kv_h) * ulong(p.k_cap) * 128ul;
    const device half*  ks_head = k_scales + ulong(kv_h) * ulong(p.k_cap) * 4ul;
    const device uchar* vc_head = v_codes  + ulong(kv_h) * ulong(p.k_cap) * 128ul;
    const device half*  vs_head = v_scales + ulong(kv_h) * ulong(p.k_cap) * 4ul;

    // Precompute per-thread cooperative unpack coordinates (128 threads = 16 toks x 8 chunks of 32 dims)
    const uint u_tok = tid >> 3u;
    const uint u_ch  = tid & 7u;
    const uint u_hb  = u_ch >> 1u;
    const uint u_hh  = u_ch & 1u;
    threadgroup half4* u_dst4 = reinterpret_cast<threadgroup half4*>(kv_s + u_tok * D + u_ch * 32u);

    // Precompute per-thread softmax coordinates (128 threads = 8 rows x 16 cols)
    const uint sm_r = tid >> 4u;
    const uint sm_t = tid & 15u;

    for (int ti = 0; ti < ti_loop_end; ++ti) {
        const bool is_tail = run_tail && (ti == n_tiles);
        if (tid == 0u) atomic_store_explicit(&need_rescale, 0u, memory_order_relaxed);

        // Compute block directly in registers (eliminates tile_blks TG barrier!)
        const int u_bi = ti * 4 + int(u_tok >> 2u);
        const int u_blk = is_tail ? 0
            : ((u_bi >= n_blks) ? -1 : ((p.has_sparse != 0u) ? sel_blocks[blk_base + ulong(u_bi)] : u_bi));
        const bool u_valid = is_tail ? (int(u_tok) < tail_len) : (u_blk >= 0 && u_blk < complete_blks);
        const ulong u_tpos = is_tail ? (ulong(tail_start) + ulong(u_tok)) : (ulong(u_blk) * 4ul + ulong(u_tok & 3u));

        // Cooperative K unpack: single 128-bit uint4 load + 8 vectorized half4 muls & TG stores!
        if (u_valid) {
            const half4 sk4 = half4(ks_head[u_tpos * 4ul + ulong(u_hb)]);
            const uint4 qv = *reinterpret_cast<const device uint4*>(
                kc_head + u_tpos * 128ul + ulong(u_hb) * 32ul + ulong(u_hh) * 16ul);
            const uchar4 b0 = as_type<uchar4>(qv.x);
            const uchar4 b1 = as_type<uchar4>(qv.y);
            const uchar4 b2 = as_type<uchar4>(qv.z);
            const uchar4 b3 = as_type<uchar4>(qv.w);
            u_dst4[0] = half4(kTq4CentroidsH[b0.x & 0x0Fu], kTq4CentroidsH[b0.x >> 4], kTq4CentroidsH[b0.y & 0x0Fu], kTq4CentroidsH[b0.y >> 4]) * sk4;
            u_dst4[1] = half4(kTq4CentroidsH[b0.z & 0x0Fu], kTq4CentroidsH[b0.z >> 4], kTq4CentroidsH[b0.w & 0x0Fu], kTq4CentroidsH[b0.w >> 4]) * sk4;
            u_dst4[2] = half4(kTq4CentroidsH[b1.x & 0x0Fu], kTq4CentroidsH[b1.x >> 4], kTq4CentroidsH[b1.y & 0x0Fu], kTq4CentroidsH[b1.y >> 4]) * sk4;
            u_dst4[3] = half4(kTq4CentroidsH[b1.z & 0x0Fu], kTq4CentroidsH[b1.z >> 4], kTq4CentroidsH[b1.w & 0x0Fu], kTq4CentroidsH[b1.w >> 4]) * sk4;
            u_dst4[4] = half4(kTq4CentroidsH[b2.x & 0x0Fu], kTq4CentroidsH[b2.x >> 4], kTq4CentroidsH[b2.y & 0x0Fu], kTq4CentroidsH[b2.y >> 4]) * sk4;
            u_dst4[5] = half4(kTq4CentroidsH[b2.z & 0x0Fu], kTq4CentroidsH[b2.z >> 4], kTq4CentroidsH[b2.w & 0x0Fu], kTq4CentroidsH[b2.w >> 4]) * sk4;
            u_dst4[6] = half4(kTq4CentroidsH[b3.x & 0x0Fu], kTq4CentroidsH[b3.x >> 4], kTq4CentroidsH[b3.y & 0x0Fu], kTq4CentroidsH[b3.y >> 4]) * sk4;
            u_dst4[7] = half4(kTq4CentroidsH[b3.z & 0x0Fu], kTq4CentroidsH[b3.z >> 4], kTq4CentroidsH[b3.w & 0x0Fu], kTq4CentroidsH[b3.w >> 4]) * sk4;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) u_dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_half8x8 k0, k1;
            simdgroup_load(k0, kv_s + sg * 64u + uint(c) * 8u, ulong(D), ulong2(0, 0), true);
            simdgroup_load(k1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[c], k0, s0);
            simdgroup_multiply_accumulate(s1, q_mat[c], k1, s1);
        }
        simdgroup_store(s0, s_sg + sg * 128u, ulong(BK));
        simdgroup_store(s1, s_sg + sg * 128u + 8u, ulong(BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // FP32 online softmax (128 threads = 8 rows x 16 cols) using hardware fast::exp2!
        {
            const int sm_bi = ti * 4 + int(sm_t >> 2u);
            const int sm_blk = is_tail ? 0
                : ((sm_bi >= n_blks) ? -1 : ((p.has_sparse != 0u) ? sel_blocks[blk_base + ulong(sm_bi)] : sm_bi));
            const bool valid = is_tail ? (int(sm_t) < tail_len) : (sm_blk >= 0 && sm_blk < complete_blks);
            float sc = -INFINITY;
            if (valid) {
                const uint idx = sm_r * BK + sm_t;
                sc = (s_sg[idx] + s_sg[128u + idx] + s_sg[256u + idx] + s_sg[384u + idx]) * p.scale;
            }
            float tmax = sc;
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(8)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(4)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
            const float old_m = row_m[sm_r];
            const float new_m = metal::max(old_m, tmax);
            const float alpha = (old_m == -INFINITY) ? 0.0f : metal::exp(old_m - new_m);
            const float pv = (sc == -INFINITY) ? 0.0f : metal::exp(sc - new_m);
            // Prescale by 1024.0f before FP16 cast to preserve 10 bits of subnormal softmax range
            // on Apple7/8 (FTZ on FP16 subnormals); 1024.0f cancels identically in O / l!
            const half ph = half(pv * 1024.0f);
            float tsum = float(ph);
            tsum += metal::simd_shuffle_xor(tsum, ushort(8));
            tsum += metal::simd_shuffle_xor(tsum, ushort(4));
            tsum += metal::simd_shuffle_xor(tsum, ushort(2));
            tsum += metal::simd_shuffle_xor(tsum, ushort(1));
            p_s[sm_r * BK + sm_t] = ph;
            if (sm_t == 0u) {
                if (old_m != -INFINITY && new_m > old_m) {
                    atomic_store_explicit(&need_rescale, 1u, memory_order_relaxed);
                }
                diag_m[sm_r * 8u + sm_r] = alpha;
                row_m[sm_r] = new_m;
                row_l[sm_r] = row_l[sm_r] * alpha + tsum;
            }
        }

        // Cooperative V unpack: single 128-bit uint4 load + 8 vectorized half4 muls & TG stores!
        if (u_valid) {
            const half4 sv4 = half4(vs_head[u_tpos * 4ul + ulong(u_hb)]);
            const uint4 qv = *reinterpret_cast<const device uint4*>(
                vc_head + u_tpos * 128ul + ulong(u_hb) * 32ul + ulong(u_hh) * 16ul);
            const uchar4 b0 = as_type<uchar4>(qv.x);
            const uchar4 b1 = as_type<uchar4>(qv.y);
            const uchar4 b2 = as_type<uchar4>(qv.z);
            const uchar4 b3 = as_type<uchar4>(qv.w);
            u_dst4[0] = half4(kTq4CentroidsH[b0.x & 0x0Fu], kTq4CentroidsH[b0.x >> 4], kTq4CentroidsH[b0.y & 0x0Fu], kTq4CentroidsH[b0.y >> 4]) * sv4;
            u_dst4[1] = half4(kTq4CentroidsH[b0.z & 0x0Fu], kTq4CentroidsH[b0.z >> 4], kTq4CentroidsH[b0.w & 0x0Fu], kTq4CentroidsH[b0.w >> 4]) * sv4;
            u_dst4[2] = half4(kTq4CentroidsH[b1.x & 0x0Fu], kTq4CentroidsH[b1.x >> 4], kTq4CentroidsH[b1.y & 0x0Fu], kTq4CentroidsH[b1.y >> 4]) * sv4;
            u_dst4[3] = half4(kTq4CentroidsH[b1.z & 0x0Fu], kTq4CentroidsH[b1.z >> 4], kTq4CentroidsH[b1.w & 0x0Fu], kTq4CentroidsH[b1.w >> 4]) * sv4;
            u_dst4[4] = half4(kTq4CentroidsH[b2.x & 0x0Fu], kTq4CentroidsH[b2.x >> 4], kTq4CentroidsH[b2.y & 0x0Fu], kTq4CentroidsH[b2.y >> 4]) * sv4;
            u_dst4[5] = half4(kTq4CentroidsH[b2.z & 0x0Fu], kTq4CentroidsH[b2.z >> 4], kTq4CentroidsH[b2.w & 0x0Fu], kTq4CentroidsH[b2.w >> 4]) * sv4;
            u_dst4[6] = half4(kTq4CentroidsH[b3.x & 0x0Fu], kTq4CentroidsH[b3.x >> 4], kTq4CentroidsH[b3.y & 0x0Fu], kTq4CentroidsH[b3.y >> 4]) * sv4;
            u_dst4[7] = half4(kTq4CentroidsH[b3.z & 0x0Fu], kTq4CentroidsH[b3.z >> 4], kTq4CentroidsH[b3.w & 0x0Fu], kTq4CentroidsH[b3.w >> 4]) * sv4;
        } else {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) u_dst4[i] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1;
        simdgroup_load(p0, p_s, ulong(BK));
        simdgroup_load(p1, p_s + 8u, ulong(BK));
        const bool do_scale = (atomic_load_explicit(&need_rescale, memory_order_relaxed) != 0u);
        if (do_scale) {
            simdgroup_float8x8 a_diag;
            simdgroup_load(a_diag, diag_m, 8ul);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, a_diag, o_mat[c]);
                simdgroup_half8x8 v0, v1;
                simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, ulong(D));
                simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D));
                simdgroup_multiply_accumulate(scaled, p0, v0, scaled);
                simdgroup_multiply_accumulate(scaled, p1, v1, scaled);
                o_mat[c] = scaled;
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                simdgroup_half8x8 v0, v1;
                simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, ulong(D));
                simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D));
                simdgroup_multiply_accumulate(o_mat[c], p0, v0, o_mat[c]);
                simdgroup_multiply_accumulate(o_mat[c], p1, v1, o_mat[c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid < 8u) {
        const float lv = row_l[tid];
        diag_m[tid * 8u + tid] = (lv > 0.0f) ? (1.0f / lv) : 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 inv_diag;
    simdgroup_load(inv_diag, diag_m, 8ul);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_float8x8 norm_o;
        simdgroup_multiply(norm_o, inv_diag, o_mat[c]);
        simdgroup_store(norm_o, out_s + sg * 64u + uint(c) * 8u, ulong(D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint r = 0u; r < 8u; ++r) {
        const uint g0 = sg * 64u + lane * 2u;
        float a = out_s[r * D + g0];
        float b = out_s[r * D + g0 + 1u];
        fwht_64_scaled(a, b, lane);
        const uint q_h = kv_h * 8u + r;
        float oa = a * tq4_sign(g0);
        float ob = b * tq4_sign(g0 + 1u);
        if (p.has_gate != 0u) {
            const ulong out_base = (ulong(q_idx) * 16ul + ulong(q_h)) * ulong(D);
            oa *= pups_sigmoid_f32(float(gate[out_base + ulong(g0)]));
            ob *= pups_sigmoid_f32(float(gate[out_base + ulong(g0 + 1u)]));
            device bfloat* op = out + out_base;
            op[g0]      = bfloat(oa);
            op[g0 + 1u] = bfloat(ob);
        } else {
            device bfloat* op = out + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D);
            op[g0]      = bfloat(oa);
            op[g0 + 1u] = bfloat(ob);
        }
    }
}

// -----------------------------------------------------------------------------
// 8. QSA Sparse Indexer Kernels:
//    - qsa_indexer_pool_k: pools 4-token blocks of raw_k[128] -> norm -> RoPE -> pooled_k
//    - qsa_indexer_q_norm_rope: idx_q[T, 4, 128] zero-centered norm + partial NeoX RoPE
//    - qsa_indexer_score: ReLU-summed 4-head block scores (* 1/sqrt(128)) + causal mask
//    - qsa_indexer_topk: 4-pass 8-bit radix top-k -> ascending sel_blocks[T, k_sel] (-1 sentinel)
// -----------------------------------------------------------------------------

struct QsaIdxPoolParams {
    uint  n_new_blks;    // number of complete 4-token blocks to pool
    uint  blk_off;       // destination block index offset in pooled_k
    uint  raw_stride;    // 128 (contiguous raw_k) or 640 (reading directly from index_qk[T, 640])
    uint  raw_offset;    // 0 (contiguous raw_k) or 512 (offset of K inside index_qk[T, 640])
    float eps;           // 1e-6f
    float neg_log2_step; // -log2(1e7) / 32.0f
};

// Grid: threadgroups = (1, (n_new_blks + 3) / 4, 1), threadsPerThreadgroup = (32, 4, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_indexer_pool_k(
    const device bfloat* raw_k     [[buffer(0)]], // [n_new_blks * 4, raw_stride]
    const device float*  k_norm_p1 [[buffer(1)]], // [128] pre-added 1.0 + idx_k_norm.weight
    device bfloat*       pooled_k  [[buffer(2)]], // [blk_cap, 128] (written at blk_off + blk)
    constant QsaIdxPoolParams& p   [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.y * 4u + sg;
    if (blk >= p.n_new_blks) {
        return;
    }
    const ulong tok0 = ulong(blk) * 4ul;

    float m0 = 0.0f, m1 = 0.0f, m2 = 0.0f, m3 = 0.0f;
    #pragma unroll
    for (uint t = 0u; t < 4u; ++t) {
        const device bfloat* rk = raw_k + (tok0 + ulong(t)) * ulong(p.raw_stride) + ulong(p.raw_offset);
        m0 += float(rk[lane]);
        m1 += float(rk[lane + 32u]);
        m2 += float(rk[lane + 64u]);
        m3 += float(rk[lane + 96u]);
    }
    float y0 = float(bfloat(m0 * 0.25f));
    float y1 = float(bfloat(m1 * 0.25f));
    float y2 = float(bfloat(m2 * 0.25f));
    float y3 = float(bfloat(m3 * 0.25f));

    const float ss = metal::simd_sum(y0 * y0 + y1 * y1 + y2 * y2 + y3 * y3);
    const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
    y0 = float(bfloat((y0 * inv_rms) * k_norm_p1[lane]));
    y1 = float(bfloat((y1 * inv_rms) * k_norm_p1[lane + 32u]));
    y2 = float(bfloat((y2 * inv_rms) * k_norm_p1[lane + 64u]));
    y3 = float(bfloat((y3 * inv_rms) * k_norm_p1[lane + 96u]));

    // Partial NeoX RoPE (dims=64, pos = (blk_off + blk) * 4)
    const float pos = float(p.blk_off + blk) * 4.0f;
    const float angle = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);

    device bfloat* dst = pooled_k + ulong(p.blk_off + blk) * 128ul;
    dst[lane]       = bfloat(y0 * c - y1 * s);
    dst[lane + 32u] = bfloat(y0 * s + y1 * c);
    dst[lane + 64u] = bfloat(y2);
    dst[lane + 96u] = bfloat(y3);
}

struct QsaIdxScoreTopkParams {
    uint  T;             // number of queries
    uint  n_blks;        // total pooled blocks available
    uint  k_sel;         // blocks to select (e.g. 512)
    int   pos0;          // sequence offset of query 0
    uint  q_raw_stride;  // 512 (separate idx_q_raw) or 640 (fused index_qk[T, 640])
    float eps;           // 1e-6f
    float neg_log2_step; // -log2(1e7) / 32.0f
    uint  pad;
};

// Grid: threadgroups = (1, (T * 4 + 3) / 4, 1), threadsPerThreadgroup = (32, 4, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_indexer_q_norm_rope(
    const device bfloat* idx_q_raw [[buffer(0)]], // [T, q_raw_stride] (first 512 = [4, 128])
    const device float*  q_norm_p1 [[buffer(1)]], // [128]
    device bfloat*       idx_q_out [[buffer(2)]], // [T, 4, 128]
    constant QsaIdxScoreTopkParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.y * 4u + sg;
    if (row >= p.T * 4u) {
        return;
    }
    const uint t = row >> 2;
    const uint h = row & 3u;
    const device bfloat* src = idx_q_raw + ulong(t) * ulong(p.q_raw_stride) + ulong(h) * 128ul;

    float v0 = float(src[lane]);
    float v1 = float(src[lane + 32u]);
    float v2 = float(src[lane + 64u]);
    float v3 = float(src[lane + 96u]);

    const float ss = metal::simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
    v0 = float(bfloat((v0 * inv_rms) * q_norm_p1[lane]));
    v1 = float(bfloat((v1 * inv_rms) * q_norm_p1[lane + 32u]));
    v2 = float(bfloat((v2 * inv_rms) * q_norm_p1[lane + 64u]));
    v3 = float(bfloat((v3 * inv_rms) * q_norm_p1[lane + 96u]));

    const float pos = float(p.pos0 + int(t));
    const float angle = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);

    device bfloat* dst = idx_q_out + ulong(row) * 128ul;
    dst[lane]       = bfloat(v0 * c - v1 * s);
    dst[lane + 32u] = bfloat(v0 * s + v1 * c);
    dst[lane + 64u] = bfloat(v2);
    dst[lane + 96u] = bfloat(v3);
}

// Grid: threadgroups = ((n_blks + 15) / 16, T, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_indexer_score(
    const device bfloat* idx_q    [[buffer(0)]], // [T, 4, 128]
    const device bfloat* pooled_k [[buffer(1)]], // [n_blks, 128]
    device float*        scores   [[buffer(2)]], // [T, n_blks]
    constant QsaIdxScoreTopkParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float kSentinel = as_type<float>(0xFF7FFFFFu);

    const uint tile_n = tgid.x;
    const uint qi     = tgid.y;
    if (qi >= p.T || tile_n * 16u >= p.n_blks) {
        return;
    }

    // Stage query qi [4, 128] into 1 KB TG SRAM via 16B coalesced uint4 bursts (64 threads x 16B)
    alignas(16) threadgroup bfloat q_s[4 * 128];
    const device uint4* q_row4 = reinterpret_cast<const device uint4*>(idx_q + ulong(qi) * 512ul);
    threadgroup uint4*  q_s4   = reinterpret_cast<threadgroup uint4*>(q_s);
    if (tid < 64u) {
        q_s4[tid] = q_row4[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint b0 = tile_n * 16u + sg * 4u;
    if (b0 >= p.n_blks) {
        return;
    }
    const int complete = (p.pos0 + int(qi) + 1) / 4;

    bool v[4];
    float4 kv[4];
    bool any_v = false;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const uint blk = b0 + j;
        v[j] = (blk < p.n_blks && int(blk) < complete);
        if (v[j]) {
            kv[j] = gdn_load_bf4_f32(pooled_k + ulong(blk) * 128ul + ulong(lane) * 4ul);
            any_v = true;
        } else {
            kv[j] = float4(0.0f);
            if (blk < p.n_blks && lane == 0u) {
                scores[ulong(qi) * ulong(p.n_blks) + ulong(blk)] = kSentinel;
            }
        }
    }
    if (!any_v) {
        return;
    }

    float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
    #pragma unroll
    for (uint h = 0u; h < 4u; ++h) {
        const threadgroup bfloat* qp = q_s + h * 128u + lane * 4u;
        const float4 qf = float4(float(qp[0]), float(qp[1]), float(qp[2]), float(qp[3]));
        const float d0 = metal::simd_sum(metal::dot(qf, kv[0]));
        const float d1 = metal::simd_sum(metal::dot(qf, kv[1]));
        const float d2 = metal::simd_sum(metal::dot(qf, kv[2]));
        const float d3 = metal::simd_sum(metal::dot(qf, kv[3]));
        if (d0 > 0.0f) t0 += d0;
        if (d1 > 0.0f) t1 += d1;
        if (d2 > 0.0f) t2 += d2;
        if (d3 > 0.0f) t3 += d3;
    }

    if (lane == 0u) {
        const float ts[4] = {t0, t1, t2, t3};
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            if (v[j]) {
                scores[ulong(qi) * ulong(p.n_blks) + ulong(b0 + j)] = ts[j] * kInvSqrt128;
            }
        }
    }
}

// Shared 4-Query QSA Index-Scorer (MMA): loads each pooled_k[16, 128] tile ONCE
// and scores up to 4 queries x 4 heads (16 rows) via hardware simdgroup_half8x8 MMA
// accumulating in FP32. Exact for RMS-normalized BF16 (10-bit half mantissa > 7-bit BF16).
// Grid: threadgroups = ((n_blks + 15) / 16, (T + 3) / 4, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_indexer_score_t4(
    const device bfloat* idx_q    [[buffer(0)]], // [T, 4, 128]
    const device bfloat* pooled_k [[buffer(1)]], // [n_blks, 128]
    device float*        scores   [[buffer(2)]], // [T, n_blks]
    constant QsaIdxScoreTopkParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    constexpr float kInvSqrt128 = 0.08838834764831845f;
    const float kSentinel = as_type<float>(0xFF7FFFFFu);

    const uint tile_n = tgid.x;
    const uint q_base = tgid.y * 4u;
    const uint b0 = tile_n * 16u;
    if (q_base >= p.T || b0 >= p.n_blks) {
        return;
    }
    const uint q_cnt = metal::min(4u, p.T - q_base);
    const int max_complete = (p.pos0 + int(q_base + q_cnt - 1u) + 1) / 4;

    // Fast exit if the entire 16-block tile is causally masked for all q_cnt queries.
    if (int(b0) >= max_complete) {
        if (tid < 64u) {
            const uint u = tid >> 4u;
            const uint j = tid & 15u;
            if (u < q_cnt && (b0 + j) < p.n_blks) {
                scores[ulong(q_base + u) * ulong(p.n_blks) + ulong(b0 + j)] = kSentinel;
            }
        }
        return;
    }

    // Stage Q[16, 128] and K[16, 128] as half (9 KB total TG SRAM with s_mat).
    threadgroup half  q_s[16 * 128];
    threadgroup half  k_s[16 * 128];
    threadgroup float s_mat[16 * 16];

    // 128 threads = 16 rows x 8 chunks of 16 dims (each thread loads 2x 16B uint4 = 16 BF16s).
    const uint row = tid >> 3u;
    const uint col0 = (tid & 7u) * 16u;
    const uint q_rows = q_cnt * 4u;
    threadgroup half4* q_dst4 = reinterpret_cast<threadgroup half4*>(q_s + row * 128u + col0);
    if (row < q_rows) {
        const device uint4* q_src4 = reinterpret_cast<const device uint4*>(
            idx_q + ulong(q_base * 4u + row) * 128ul + ulong(col0));
        const uint4 qv0 = q_src4[0];
        const uint4 qv1 = q_src4[1];
        q_dst4[0] = gdn_bf4_u2_to_h4(qv0.xy);
        q_dst4[1] = gdn_bf4_u2_to_h4(qv0.zw);
        q_dst4[2] = gdn_bf4_u2_to_h4(qv1.xy);
        q_dst4[3] = gdn_bf4_u2_to_h4(qv1.zw);
    } else {
        q_dst4[0] = half4(0.0h);
        q_dst4[1] = half4(0.0h);
        q_dst4[2] = half4(0.0h);
        q_dst4[3] = half4(0.0h);
    }

    const uint blk = b0 + row;
    threadgroup half4* k_dst4 = reinterpret_cast<threadgroup half4*>(k_s + row * 128u + col0);
    if (blk < p.n_blks && int(blk) < max_complete) {
        const device uint4* k_src4 = reinterpret_cast<const device uint4*>(
            pooled_k + ulong(blk) * 128ul + ulong(col0));
        const uint4 kv0 = k_src4[0];
        const uint4 kv1 = k_src4[1];
        k_dst4[0] = gdn_bf4_u2_to_h4(kv0.xy);
        k_dst4[1] = gdn_bf4_u2_to_h4(kv0.zw);
        k_dst4[2] = gdn_bf4_u2_to_h4(kv1.xy);
        k_dst4[3] = gdn_bf4_u2_to_h4(kv1.zw);
    } else {
        k_dst4[0] = half4(0.0h);
        k_dst4[1] = half4(0.0h);
        k_dst4[2] = half4(0.0h);
        k_dst4[3] = half4(0.0h);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4 SGs compute the 2x2 grid of 8x8 tiles covering [16 Q-rows x 16 K-blocks].
    const uint sg_r = (sg >> 1u) * 8u;
    const uint sg_c = (sg & 1u) * 8u;
    simdgroup_float8x8 acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    #pragma unroll
    for (uint k = 0u; k < 128u; k += 8u) {
        simdgroup_half8x8 qm, km;
        simdgroup_load(qm, q_s + sg_r * 128u + k, 128ul);
        simdgroup_load(km, k_s + sg_c * 128u + k, 128ul, ulong2(0, 0), true);
        simdgroup_multiply_accumulate(acc, qm, km, acc);
    }
    simdgroup_store(acc, s_mat + sg_r * 16u + sg_c, 16ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // First 64 threads = 4 queries x 16 blocks: ReLU-sum the 4 heads and apply causal mask.
    if (tid < 64u) {
        const uint u = tid >> 4u;
        const uint j = tid & 15u;
        const uint out_blk = b0 + j;
        if (u < q_cnt && out_blk < p.n_blks) {
            const uint qi = q_base + u;
            const int complete = (p.pos0 + int(qi) + 1) / 4;
            float val = kSentinel;
            if (int(out_blk) < complete) {
                const uint r0 = u * 4u;
                float sum = 0.0f;
                const float d0 = s_mat[(r0 + 0u) * 16u + j];
                const float d1 = s_mat[(r0 + 1u) * 16u + j];
                const float d2 = s_mat[(r0 + 2u) * 16u + j];
                const float d3 = s_mat[(r0 + 3u) * 16u + j];
                if (d0 > 0.0f) sum += d0;
                if (d1 > 0.0f) sum += d1;
                if (d2 > 0.0f) sum += d2;
                if (d3 > 0.0f) sum += d3;
                val = sum * kInvSqrt128;
            }
            scores[ulong(qi) * ulong(p.n_blks) + ulong(out_blk)] = val;
        }
    }
}

// 4-Pass 8-bit Radix Top-K (256 threads, 1.1 KB TG SRAM) -> Ascending int32 sel_blocks[T, k_sel] (-1 sentinel)
// Grid: threadgroups = (1, T, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_indexer_score_topk(
    const device float* scores     [[buffer(0)]], // [T, n_blks]
    device int*         sel_blocks [[buffer(1)]], // [T, k_sel]
    constant QsaIdxScoreTopkParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint THREADS = 256u;
    constexpr uint kSimdgroups = 8u;
    const uint qi = tgid.y;
    const uint K = p.n_blks;
    const uint topk = p.k_sel;
    if (qi >= p.T || topk == 0u) {
        return;
    }
    const int complete_blks = (p.pos0 + int(qi) + 1) / 4;
    device int* row_out = sel_blocks + ulong(qi) * ulong(topk);

    // Fast path when total blocks <= k_sel: emit all valid blocks directly.
    if (K <= topk) {
        for (uint i = tid; i < topk; i += THREADS) {
            row_out[i] = (i < K && int(i) < complete_blks) ? int(i) : -1;
        }
        return;
    }

    threadgroup atomic_uint hist[256];
    threadgroup uint state[2];
    threadgroup uint partial_a[kSimdgroups];
    threadgroup uint partial_b[kSimdgroups];

    if (tid == 0u) {
        state[0] = 0u;
        state[1] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint logical_tid = (THREADS - 1u) - tid;
    const uint segment = (K + THREADS - 1u) / THREADS;
    const uint start = logical_tid * segment;
    const uint stop  = metal::min(start + segment, K);
    const uint count = (start < K) ? (stop - start) : 0u;
    const device float* row_scores = scores + ulong(qi) * ulong(K);

    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint prefix = state[0];
        const uint greater_before = state[1];
        for (uint index = tid; index < K; index += THREADS) {
            const uint key = qsa_ordered_key_32(row_scores[index]);
            const bool prefix_match = (shift == 24)
                || ((key >> uint(shift + 8)) == (prefix >> uint(shift + 8)));
            if (prefix_match) {
                atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint byte = 255u - tid;
        const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
        uint above = metal::simd_prefix_exclusive_sum(bucket);
        if (lane == 31u) {
            partial_a[sg] = above + bucket;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < sg; ++s) {
            above += partial_a[s];
        }
        if (greater_before + above < topk && greater_before + above + bucket >= topk) {
            state[0] = prefix | (byte << uint(shift));
            state[1] = greater_before + above;
        } else if (tid == THREADS - 1u && greater_before + above + bucket < topk) {
            state[1] = greater_before + above + bucket;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = state[0];
    const uint greater_total = state[1];
    uint local_greater = 0u;
    uint local_ties = 0u;
    for (uint step = 0u; step < count; ++step) {
        const uint index = stop - 1u - step;
        const uint key = qsa_ordered_key_32(row_scores[index]);
        local_greater += (key > threshold) ? 1u : 0u;
        local_ties    += (key == threshold) ? 1u : 0u;
    }

    uint pre_ties = metal::simd_prefix_exclusive_sum(local_ties);
    if (lane == 31u) partial_b[sg] = pre_ties + local_ties;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint gt_v = (lane < kSimdgroups) ? partial_b[lane] : 0u;
        const uint gp_v = metal::simd_prefix_exclusive_sum(gt_v);
        if (lane < kSimdgroups) partial_b[lane] = gp_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pre_ties += partial_b[sg];

    const uint tie_budget = topk - greater_total;
    const uint selected_ties = (pre_ties >= tie_budget)
        ? 0u
        : metal::min(local_ties, tie_budget - pre_ties);
    const uint local_selected = local_greater + selected_ties;

    uint pre_selected = metal::simd_prefix_exclusive_sum(local_selected);
    if (lane == 31u) partial_a[sg] = pre_selected + local_selected;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint gs_v = (lane < kSimdgroups) ? partial_a[lane] : 0u;
        const uint gp_v = metal::simd_prefix_exclusive_sum(gs_v);
        if (lane < kSimdgroups) partial_a[lane] = gp_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint output_pos = partial_a[sg] + pre_selected;
    uint ties_seen  = pre_ties;
    for (uint step = 0u; step < count; ++step) {
        const uint index = stop - 1u - step;
        const uint key = qsa_ordered_key_32(row_scores[index]);
        bool selected = (key > threshold);
        if (key == threshold) {
            selected = (ties_seen < tie_budget);
            ties_seen++;
        }
        if (selected) {
            row_out[topk - 1u - output_pos] = (int(index) < complete_blks) ? int(index) : -1;
            output_pos++;
        }
    }
}

// One-Pass Sampled-Floor Top-K for >= 64K Context (`n_blks >= 16384`, `jundot/omlx` PR #7134).
// 1. Sample 2,048 evenly-spaced scores -> 2-pass 8-bit radix select for conservative 16-bit floor
//    (`qsa_ordered_key_32`, preserving `-ffast-math`-safe bitwise IEEE-754 ordering).
// 2. Single vectorized `float4` pass collects all candidates with `key >= floor_key` into TG SRAM
//    (`<= 3,072` candidates; ~25.0 KB TG SRAM, fits Apple7 32 KB limit).
// 3. Exact 4-pass radix Top-K + exact highest-index tie-break + ascending bitonic sort in TG SRAM.
// 4. Runtime exactness certificate: `topk <= total_cands <= 3072` guarantees 100% bit-exact parity
//    with `qsa_indexer_score_topk`; otherwise falls back cleanly to the exact full-scan 4-pass radix.
// Grid: threadgroups = (1, T, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_indexer_score_topk_sampled_floor(
    const device float* scores     [[buffer(0)]], // [T, n_blks]
    device int*         sel_blocks [[buffer(1)]], // [T, k_sel]
    constant QsaIdxScoreTopkParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint THREADS = 256u;
    constexpr uint kSimdgroups = 8u;
    constexpr uint SAMPLE_N = 2048u; // 8 samples per thread
    constexpr uint CAND_CAP = 3072u; // 12 elems/thread max

    const uint qi = tgid.y;
    const uint K = p.n_blks;
    const uint topk = p.k_sel;
    if (qi >= p.T || topk == 0u) {
        return;
    }
    const int complete_blks = (p.pos0 + int(qi) + 1) / 4;
    device int* row_out = sel_blocks + ulong(qi) * ulong(topk);

    // Fast path when total blocks <= k_sel: emit all valid blocks directly.
    if (K <= topk) {
        for (uint i = tid; i < topk; i += THREADS) {
            row_out[i] = (i < K && int(i) < complete_blks) ? int(i) : -1;
        }
        return;
    }

    threadgroup uint        cand_key[CAND_CAP]; // 12,288 B
    threadgroup uint        cand_idx[CAND_CAP]; // 12,288 B
    threadgroup atomic_uint hist[256];          //  1,024 B
    threadgroup uint        state[4];           //     16 B
    threadgroup uint        partial_a[kSimdgroups]; // 32 B
    threadgroup uint        partial_b[kSimdgroups]; // 32 B
    threadgroup atomic_uint cand_count;         //      4 B

    const device float* row_scores = scores + ulong(qi) * ulong(K);

    // Sampled-floor one-pass path when K > CAND_CAP and topk <= 2048.
    if (K > CAND_CAP && topk <= 2048u) {
        // Stage 1: Sample 2,048 evenly-spaced scores into registers (8/thread).
        uint sk[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint s = tid + i * THREADS;
            const uint idx = uint((ulong(s) * ulong(K)) >> 11);
            sk[i] = qsa_ordered_key_32(row_scores[idx]);
        }

        // Target ~1,536 candidates (3x topk, safely inside [topk, 3072]).
        const uint target_cands = metal::min(CAND_CAP - 512u, metal::max(topk * 3u, topk + 512u));
        const uint raw_rank = uint((ulong(SAMPLE_N) * ulong(target_cands) + ulong(K) - 1ul) / ulong(K));
        const uint sample_rank = metal::clamp(raw_rank, 16u, SAMPLE_N);

        if (tid == 0u) {
            state[0] = 0u;
            state[1] = 0u;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2-pass 8-bit radix select over registers for conservative 16-bit ordered floor.
        for (int shift = 24; shift >= 16; shift -= 8) {
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint prefix = state[0];
            const uint greater_before = state[1];
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint key = sk[i];
                const bool prefix_match = (shift == 24)
                    || ((key >> uint(shift + 8)) == (prefix >> uint(shift + 8)));
                if (prefix_match) {
                    atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint byte = 255u - tid;
            const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
            uint above = metal::simd_prefix_exclusive_sum(bucket);
            if (lane == 31u) {
                partial_a[sg] = above + bucket;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < sg; ++s) {
                above += partial_a[s];
            }
            if (greater_before + above < sample_rank && greater_before + above + bucket >= sample_rank) {
                state[0] = prefix | (byte << uint(shift));
                state[1] = greater_before + above;
            } else if (tid == THREADS - 1u && greater_before + above + bucket < sample_rank) {
                state[1] = greater_before + above + bucket;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }

        // Clamp floor 0 (masked sentinel) to +0.0f (0x80000000u) so masked queries still filter cleanly.
        const uint floor_key = (state[0] == 0u) ? 0x80000000u : state[0];

        // Stage 2: One vectorized float4 pass collecting all candidates with key >= floor_key.
        if (tid == 0u) {
            atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n4 = K >> 2;
        const uint n4_aligned = ((n4 + THREADS - 1u) / THREADS) * THREADS;
        for (uint v_idx = tid; v_idx < n4_aligned; v_idx += THREADS) {
            uint k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
            uint base = 0u;
            if (v_idx < n4) {
                base = v_idx << 2;
                const float4 sv = float4(*reinterpret_cast<const device packed_float4*>(row_scores + base));
                k0 = qsa_ordered_key_32(sv.x);
                k1 = qsa_ordered_key_32(sv.y);
                k2 = qsa_ordered_key_32(sv.z);
                k3 = qsa_ordered_key_32(sv.w);
                m0 = (k0 >= floor_key) ? 1u : 0u;
                m1 = (k1 >= floor_key) ? 1u : 0u;
                m2 = (k2 >= floor_key) ? 1u : 0u;
                m3 = (k3 >= floor_key) ? 1u : 0u;
            }
            const uint local_cnt = m0 + m1 + m2 + m3;
            const uint sg_tot = metal::simd_sum(local_cnt);
            if (sg_tot != 0u) {
                const uint sg_off = metal::simd_prefix_exclusive_sum(local_cnt);
                uint sg_base = 0u;
                if (lane == 0u) {
                    sg_base = atomic_fetch_add_explicit(&cand_count, sg_tot, memory_order_relaxed);
                }
                sg_base = metal::simd_broadcast_first(sg_base);
                uint dst = sg_base + sg_off;
                if (m0 != 0u) { if (dst < CAND_CAP) { cand_key[dst] = k0; cand_idx[dst] = base + 0u; } dst++; }
                if (m1 != 0u) { if (dst < CAND_CAP) { cand_key[dst] = k1; cand_idx[dst] = base + 1u; } dst++; }
                if (m2 != 0u) { if (dst < CAND_CAP) { cand_key[dst] = k2; cand_idx[dst] = base + 2u; } dst++; }
                if (m3 != 0u) { if (dst < CAND_CAP) { cand_key[dst] = k3; cand_idx[dst] = base + 3u; } dst++; }
            }
        }
        const uint tail_base = n4 << 2;
        const uint tail_rem = K - tail_base;
        if (tail_rem > 0u && tid < tail_rem) {
            const uint idx = tail_base + tid;
            const uint k = qsa_ordered_key_32(row_scores[idx]);
            if (k >= floor_key) {
                const uint dst = atomic_fetch_add_explicit(&cand_count, 1u, memory_order_relaxed);
                if (dst < CAND_CAP) {
                    cand_key[dst] = k;
                    cand_idx[dst] = idx;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint total_cands = atomic_load_explicit(&cand_count, memory_order_relaxed);

        // Stage 3: Runtime exactness certificate -> 4-pass radix Top-K + exact tie-break in SRAM.
        if (total_cands >= topk && total_cands <= CAND_CAP) {
            if (tid == 0u) {
                state[0] = 0u;
                state[1] = 0u;
                state[2] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int shift = 24; shift >= 0; shift -= 8) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint prefix = state[0];
                const uint greater_before = state[1];
                for (uint index = tid; index < total_cands; index += THREADS) {
                    const uint key = cand_key[index];
                    const bool prefix_match = (shift == 24)
                        || ((key >> uint(shift + 8)) == (prefix >> uint(shift + 8)));
                    if (prefix_match) {
                        atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint byte = 255u - tid;
                const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
                uint above = metal::simd_prefix_exclusive_sum(bucket);
                if (lane == 31u) {
                    partial_a[sg] = above + bucket;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0u; s < sg; ++s) {
                    above += partial_a[s];
                }
                if (greater_before + above < topk && greater_before + above + bucket >= topk) {
                    state[0] = prefix | (byte << uint(shift));
                    state[1] = greater_before + above;
                    if (shift == 0) {
                        state[2] = bucket;
                    }
                } else if (tid == THREADS - 1u && greater_before + above + bucket < topk) {
                    state[1] = greater_before + above + bucket;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }

            const uint threshold = state[0];
            const uint greater_total = state[1];
            const uint total_ties = state[2];
            const uint tie_budget = topk - greater_total;

            // Exact highest-index tie-break in SRAM whenever total_ties > tie_budget.
            uint tie_idx_thresh = 0u;
            if (total_ties > tie_budget) {
                if (tid == 0u) {
                    state[0] = 0u;
                    state[1] = 0u;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                for (int shift = 24; shift >= 0; shift -= 8) {
                    atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const uint prefix = state[0];
                    const uint greater_before = state[1];
                    for (uint index = tid; index < total_cands; index += THREADS) {
                        if (cand_key[index] == threshold) {
                            const uint idx_key = cand_idx[index];
                            const bool prefix_match = (shift == 24)
                                || ((idx_key >> uint(shift + 8)) == (prefix >> uint(shift + 8)));
                            if (prefix_match) {
                                atomic_fetch_add_explicit(&hist[(idx_key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                            }
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    const uint byte = 255u - tid;
                    const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
                    uint above = metal::simd_prefix_exclusive_sum(bucket);
                    if (lane == 31u) {
                        partial_a[sg] = above + bucket;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                    for (uint s = 0u; s < sg; ++s) {
                        above += partial_a[s];
                    }
                    if (greater_before + above < tie_budget && greater_before + above + bucket >= tie_budget) {
                        state[0] = prefix | (byte << uint(shift));
                        state[1] = greater_before + above;
                    } else if (tid == THREADS - 1u && greater_before + above + bucket < tie_budget) {
                        state[1] = greater_before + above + bucket;
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
                tie_idx_thresh = state[0];
            }

            // Stage selected original indices into registers (<= 12 per thread).
            uint my_sel[12];
            uint my_cnt = 0u;
            for (uint index = tid; index < total_cands; index += THREADS) {
                const uint k = cand_key[index];
                const uint orig_idx = cand_idx[index];
                if (k > threshold || (k == threshold && orig_idx >= tie_idx_thresh)) {
                    my_sel[my_cnt++] = orig_idx;
                }
            }

            uint pre_sel = metal::simd_prefix_exclusive_sum(my_cnt);
            if (lane == 31u) partial_a[sg] = pre_sel + my_cnt;
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg == 0u) {
                const uint v = (lane < kSimdgroups) ? partial_a[lane] : 0u;
                const uint p_v = metal::simd_prefix_exclusive_sum(v);
                if (lane < kSimdgroups) partial_a[lane] = p_v;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Reuse cand_key[0..sort_n) to bitonic-sort selected block indices ascending.
            uint sort_n = 1u;
            while (sort_n < topk) {
                sort_n <<= 1;
            }
            const uint dst_base = partial_a[sg] + pre_sel;
            for (uint i = 0u; i < my_cnt; ++i) {
                cand_key[dst_base + i] = my_sel[i];
            }
            for (uint i = topk + tid; i < sort_n; i += THREADS) {
                cand_key[i] = 0xFFFFFFFFu;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (uint k_step = 2u; k_step <= sort_n; k_step <<= 1) {
                for (uint j = k_step >> 1; j > 0u; j >>= 1) {
                    for (uint p_idx = tid; p_idx < (sort_n >> 1); p_idx += THREADS) {
                        const uint low_mask = j - 1u;
                        const uint i = ((p_idx & ~low_mask) << 1) | (p_idx & low_mask);
                        const uint ixj = i | j;
                        const uint a = cand_key[i];
                        const uint b = cand_key[ixj];
                        const bool dir_asc = ((i & k_step) == 0u);
                        if ((dir_asc && a > b) || (!dir_asc && a < b)) {
                            cand_key[i] = b;
                            cand_key[ixj] = a;
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }

            for (uint i = tid; i < topk; i += THREADS) {
                const uint idx = cand_key[i];
                row_out[i] = (int(idx) < complete_blks) ? int(idx) : -1;
            }
            return;
        }
    }

    // Stage 4: Exact Full-Scan Fallback (if candidate count < topk or > CAND_CAP).
    if (tid == 0u) {
        state[0] = 0u;
        state[1] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint logical_tid = (THREADS - 1u) - tid;
    const uint segment = (K + THREADS - 1u) / THREADS;
    const uint start = logical_tid * segment;
    const uint stop  = metal::min(start + segment, K);
    const uint count = (start < K) ? (stop - start) : 0u;

    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint prefix = state[0];
        const uint greater_before = state[1];
        for (uint index = tid; index < K; index += THREADS) {
            const uint key = qsa_ordered_key_32(row_scores[index]);
            const bool prefix_match = (shift == 24)
                || ((key >> uint(shift + 8)) == (prefix >> uint(shift + 8)));
            if (prefix_match) {
                atomic_fetch_add_explicit(&hist[(key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint byte = 255u - tid;
        const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
        uint above = metal::simd_prefix_exclusive_sum(bucket);
        if (lane == 31u) {
            partial_a[sg] = above + bucket;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint s = 0u; s < sg; ++s) {
            above += partial_a[s];
        }
        if (greater_before + above < topk && greater_before + above + bucket >= topk) {
            state[0] = prefix | (byte << uint(shift));
            state[1] = greater_before + above;
        } else if (tid == THREADS - 1u && greater_before + above + bucket < topk) {
            state[1] = greater_before + above + bucket;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const uint threshold = state[0];
    const uint greater_total = state[1];
    uint local_greater = 0u;
    uint local_ties = 0u;
    for (uint step = 0u; step < count; ++step) {
        const uint index = stop - 1u - step;
        const uint key = qsa_ordered_key_32(row_scores[index]);
        local_greater += (key > threshold) ? 1u : 0u;
        local_ties    += (key == threshold) ? 1u : 0u;
    }

    uint pre_ties = metal::simd_prefix_exclusive_sum(local_ties);
    if (lane == 31u) partial_b[sg] = pre_ties + local_ties;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint gt_v = (lane < kSimdgroups) ? partial_b[lane] : 0u;
        const uint gp_v = metal::simd_prefix_exclusive_sum(gt_v);
        if (lane < kSimdgroups) partial_b[lane] = gp_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pre_ties += partial_b[sg];

    const uint tie_budget = topk - greater_total;
    const uint selected_ties = (pre_ties >= tie_budget)
        ? 0u
        : metal::min(local_ties, tie_budget - pre_ties);
    const uint local_selected = local_greater + selected_ties;

    uint pre_selected = metal::simd_prefix_exclusive_sum(local_selected);
    if (lane == 31u) partial_a[sg] = pre_selected + local_selected;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint gs_v = (lane < kSimdgroups) ? partial_a[lane] : 0u;
        const uint gp_v = metal::simd_prefix_exclusive_sum(gs_v);
        if (lane < kSimdgroups) partial_a[lane] = gp_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint output_pos = partial_a[sg] + pre_selected;
    uint ties_seen  = pre_ties;
    for (uint step = 0u; step < count; ++step) {
        const uint index = stop - 1u - step;
        const uint key = qsa_ordered_key_32(row_scores[index]);
        bool selected = (key > threshold);
        if (key == threshold) {
            selected = (ties_seen < tie_budget);
            ties_seen++;
        }
        if (selected) {
            row_out[topk - 1u - output_pos] = (int(index) < complete_blks) ? int(index) : -1;
            output_pos++;
        }
    }
}

// -----------------------------------------------------------------------------
// 8b. 16-TG Split Exact MSD Radix-Select for Long Contexts (`n_blks >= 2048`,
//     `rows <= 16`; gated by `PUPS_QSA_SPLIT_RADIX`, default ON).
//     - Pass 1 (`qsa_indexer_score_topk_split_p1`): 16 TGs/query row saturate all
//       14 M1 Pro cores in parallel, building exact 2048-bin (11-bit+sentinel)
//       coarse MSD histograms in 8 KB TG SRAM with zero cross-TG atomics.
//     - Pass 2 (`qsa_indexer_score_topk_split_merge`): 1 TG/query row merges the
//       16 histograms to pinpoint the exact 12-bit prefix (`thresh_bin`), filters
//       candidates in one vectorized `float4` pass into 24 KB SRAM (`<= 3072`
//       candidates) for exact in-SRAM refinement + ascending bitonic sort, with
//       exact 3-pass remaining-bit fallback on massive ties -> 100% bit-exact
//       index parity with 1-TG `qsa_indexer_score_topk`!
// -----------------------------------------------------------------------------

static inline uint qsa_coarse_bin_11(uint key) {
    // Monotonic 2048-bin coarse MSD mapping:
    //   key == 0 (sentinel/neg/NaN/Inf) -> bin 0
    //   key in [0x80000000..0xFF7FFFFF] -> bin 1 + ((key & 0x7FFFFFFFu) >> 20) in [1..2040]
    return (key == 0u) ? 0u : (1u + ((key & 0x7FFFFFFFu) >> 20));
}

// Pass 1 Grid: threadgroups = (16, T, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_indexer_score_topk_split_p1(
    const device float* scores      [[buffer(0)]], // [T, n_blks]
    device uint*        per_tg_hist [[buffer(1)]], // [T, 16, 2048]
    constant QsaIdxScoreTopkParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    constexpr uint THREADS = 256u;
    constexpr uint SPLITS  = 16u;
    constexpr uint BINS    = 2048u;

    const uint sp = tgid.x;
    const uint qi = tgid.y;
    const uint K  = p.n_blks;
    if (qi >= p.T || sp >= SPLITS) {
        return;
    }

    threadgroup atomic_uint hist[BINS]; // 8,192 B (4 TGs/core on Apple7)
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        atomic_store_explicit(&hist[i * THREADS + tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint s_start = uint((ulong(sp) * ulong(K)) >> 4);
    const uint s_end   = uint((ulong(sp + 1u) * ulong(K)) >> 4);
    const device float* row_scores = scores + ulong(qi) * ulong(K);

    // Vectorized 16B float4 scan across slice [s_start .. s_end)
    const uint s_len = s_end - s_start;
    const uint n4 = s_len >> 2;
    for (uint v = tid; v < n4; v += THREADS) {
        const uint idx = s_start + (v << 2);
        const float4 sv = float4(*reinterpret_cast<const device packed_float4*>(row_scores + idx));
        atomic_fetch_add_explicit(&hist[qsa_coarse_bin_11(qsa_ordered_key_32(sv.x))], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[qsa_coarse_bin_11(qsa_ordered_key_32(sv.y))], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[qsa_coarse_bin_11(qsa_ordered_key_32(sv.z))], 1u, memory_order_relaxed);
        atomic_fetch_add_explicit(&hist[qsa_coarse_bin_11(qsa_ordered_key_32(sv.w))], 1u, memory_order_relaxed);
    }
    const uint tail_start = s_start + (n4 << 2);
    const uint tail_rem = s_end - tail_start;
    if (tid < tail_rem) {
        const uint key = qsa_ordered_key_32(row_scores[tail_start + tid]);
        atomic_fetch_add_explicit(&hist[qsa_coarse_bin_11(key)], 1u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    device uint* dst = per_tg_hist + (ulong(qi) * ulong(SPLITS) + ulong(sp)) * ulong(BINS);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint b = i * THREADS + tid;
        dst[b] = atomic_load_explicit(&hist[b], memory_order_relaxed);
    }
}

// Pass 2 Merge Grid: threadgroups = (1, T, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_indexer_score_topk_split_merge(
    const device float* scores      [[buffer(0)]], // [T, n_blks]
    const device uint*  per_tg_hist [[buffer(1)]], // [T, 16, 2048]
    device int*         sel_blocks  [[buffer(2)]], // [T, k_sel]
    constant QsaIdxScoreTopkParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint THREADS     = 256u;
    constexpr uint kSimdgroups = 8u;
    constexpr uint SPLITS      = 16u;
    constexpr uint BINS        = 2048u;
    constexpr uint CAND_CAP    = 3072u;

    const uint qi   = tgid.y;
    const uint K    = p.n_blks;
    const uint topk = p.k_sel;
    if (qi >= p.T || topk == 0u) {
        return;
    }
    const int complete_blks = (p.pos0 + int(qi) + 1) / 4;
    device int* row_out = sel_blocks + ulong(qi) * ulong(topk);

    if (K <= topk) {
        for (uint i = tid; i < topk; i += THREADS) {
            row_out[i] = (i < K && int(i) < complete_blks) ? int(i) : -1;
        }
        return;
    }

    // Total TG SRAM: 24,576 + 1,024 + 16 + 64 + 4 = 25,684 B (<= 32 KB Apple7 limit).
    threadgroup union {
        uint coarse_hist[BINS]; // 8,192 B (Stage 1)
        struct {
            uint key[CAND_CAP]; // 12,288 B (Stage 2-3)
            uint idx[CAND_CAP]; // 12,288 B (Stage 2-3)
        } cand;
    } smem;
    threadgroup atomic_uint hist[256];
    threadgroup uint        state[4];
    threadgroup uint        partial_a[kSimdgroups];
    threadgroup uint        partial_b[kSimdgroups];
    threadgroup atomic_uint cand_count;

    // Stage 1: Merge 16 per-TG 2048-bin histograms -> exact 11-bit+sentinel threshold bin!
    const device uint* row_hists = per_tg_hist + ulong(qi) * ulong(SPLITS * BINS);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint b = i * THREADS + tid;
        uint sum = 0u;
        #pragma unroll
        for (uint sp = 0u; sp < SPLITS; ++sp) {
            sum += row_hists[ulong(sp) * ulong(BINS) + ulong(b)];
        }
        smem.coarse_hist[b] = sum;
    }
    if (tid < 4u) {
        state[tid] = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Descending prefix sum over 2048 bins (each thread owns 8 contiguous descending bins).
    uint bcnt[8];
    uint grp_sum = 0u;
    const uint desc_base = tid * 8u;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint c = smem.coarse_hist[(BINS - 1u) - (desc_base + j)];
        bcnt[j] = c;
        grp_sum += c;
    }
    uint above_grp = metal::simd_prefix_exclusive_sum(grp_sum);
    if (lane == 31u) {
        partial_a[sg] = above_grp + grp_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint s = 0u; s < sg; ++s) {
        above_grp += partial_a[s];
    }

    uint running = above_grp;
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        const uint c = bcnt[j];
        if (running < topk && running + c >= topk) {
            state[0] = (BINS - 1u) - (desc_base + j); // exact thresh_bin
            state[1] = running;                       // exact count with bin > thresh_bin
            state[2] = c;                             // exact count with bin == thresh_bin
        }
        running += c;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint thresh_bin        = state[0];
    const uint greater_bin_total = state[1];
    const uint eq_bin_total      = state[2];
    const uint exact_cands       = greater_bin_total + eq_bin_total;
    const device float* row_scores = scores + ulong(qi) * ulong(K);

    // Stage 2: Fast in-SRAM refinement when exact candidate set fits in CAND_CAP (<= 3072).
    if (exact_cands <= CAND_CAP && topk <= 2048u) {
        if (tid == 0u) {
            atomic_store_explicit(&cand_count, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n4 = K >> 2;
        const uint n4_aligned = ((n4 + THREADS - 1u) / THREADS) * THREADS;
        for (uint v_idx = tid; v_idx < n4_aligned; v_idx += THREADS) {
            uint k0 = 0u, k1 = 0u, k2 = 0u, k3 = 0u;
            uint m0 = 0u, m1 = 0u, m2 = 0u, m3 = 0u;
            uint base = 0u;
            if (v_idx < n4) {
                base = v_idx << 2;
                const float4 sv = float4(*reinterpret_cast<const device packed_float4*>(row_scores + base));
                k0 = qsa_ordered_key_32(sv.x);
                k1 = qsa_ordered_key_32(sv.y);
                k2 = qsa_ordered_key_32(sv.z);
                k3 = qsa_ordered_key_32(sv.w);
                m0 = (qsa_coarse_bin_11(k0) >= thresh_bin) ? 1u : 0u;
                m1 = (qsa_coarse_bin_11(k1) >= thresh_bin) ? 1u : 0u;
                m2 = (qsa_coarse_bin_11(k2) >= thresh_bin) ? 1u : 0u;
                m3 = (qsa_coarse_bin_11(k3) >= thresh_bin) ? 1u : 0u;
            }
            const uint local_cnt = m0 + m1 + m2 + m3;
            const uint sg_tot = metal::simd_sum(local_cnt);
            if (sg_tot != 0u) {
                const uint sg_off = metal::simd_prefix_exclusive_sum(local_cnt);
                uint sg_base = 0u;
                if (lane == 0u) {
                    sg_base = atomic_fetch_add_explicit(&cand_count, sg_tot, memory_order_relaxed);
                }
                sg_base = metal::simd_broadcast_first(sg_base);
                uint dst = sg_base + sg_off;
                if (m0 != 0u) { smem.cand.key[dst] = k0; smem.cand.idx[dst] = base + 0u; dst++; }
                if (m1 != 0u) { smem.cand.key[dst] = k1; smem.cand.idx[dst] = base + 1u; dst++; }
                if (m2 != 0u) { smem.cand.key[dst] = k2; smem.cand.idx[dst] = base + 2u; dst++; }
                if (m3 != 0u) { smem.cand.key[dst] = k3; smem.cand.idx[dst] = base + 3u; dst++; }
            }
        }
        const uint tail_base = n4 << 2;
        const uint tail_rem  = K - tail_base;
        if (tail_rem > 0u && tid < tail_rem) {
            const uint idx = tail_base + tid;
            const uint k = qsa_ordered_key_32(row_scores[idx]);
            if (qsa_coarse_bin_11(k) >= thresh_bin) {
                const uint dst = atomic_fetch_add_explicit(&cand_count, 1u, memory_order_relaxed);
                smem.cand.key[dst] = k;
                smem.cand.idx[dst] = idx;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint total_cands = atomic_load_explicit(&cand_count, memory_order_relaxed);

        // Refine exact 32-bit threshold in SRAM (0 DRAM reads!).
        if (thresh_bin == 0u) {
            if (tid == 0u) {
                state[0] = 0u;
                state[1] = greater_bin_total;
                state[2] = eq_bin_total;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        } else {
            if (tid == 0u) {
                state[0] = 0x80000000u | ((thresh_bin - 1u) << 20);
                state[1] = greater_bin_total;
                state[2] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            // Only 3 remaining MSD passes (bits 19..12, 11..4, 3..0) over SRAM candidates!
            const uint shifts[3] = { 12u, 4u, 0u };
            const uint pshifts[3] = { 20u, 12u, 4u };
            const uint masks[3]  = { 0xFFu, 0xFFu, 0xFu };
            for (uint pass = 0u; pass < 3u; ++pass) {
                const uint sh = shifts[pass];
                const uint psh = pshifts[pass];
                const uint msk = masks[pass];
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint prefix = state[0];
                const uint greater_before = state[1];
                for (uint i = tid; i < total_cands; i += THREADS) {
                    const uint key = smem.cand.key[i];
                    if ((key >> psh) == (prefix >> psh)) {
                        atomic_fetch_add_explicit(&hist[(key >> sh) & msk], 1u, memory_order_relaxed);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint byte = 255u - tid;
                const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
                uint above = metal::simd_prefix_exclusive_sum(bucket);
                if (lane == 31u) {
                    partial_a[sg] = above + bucket;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0u; s < sg; ++s) {
                    above += partial_a[s];
                }
                if (greater_before + above < topk && greater_before + above + bucket >= topk) {
                    state[0] = prefix | (byte << sh);
                    state[1] = greater_before + above;
                    if (pass == 2u) {
                        state[2] = bucket;
                    }
                } else if (tid == THREADS - 1u && greater_before + above + bucket < topk) {
                    state[1] = greater_before + above + bucket;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        const uint threshold     = state[0];
        const uint greater_total = state[1];
        const uint total_ties    = state[2];
        const uint tie_budget    = topk - greater_total;

        // Exact highest-index tie-break in SRAM (100% parity with 1-TG qsa_indexer_score_topk).
        uint tie_idx_thresh = 0u;
        if (total_ties > tie_budget) {
            if (tid == 0u) {
                state[0] = 0u;
                state[1] = 0u;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            for (int shift = 24; shift >= 0; shift -= 8) {
                atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint prefix = state[0];
                const uint greater_before = state[1];
                for (uint i = tid; i < total_cands; i += THREADS) {
                    if (smem.cand.key[i] == threshold) {
                        const uint idx_key = smem.cand.idx[i];
                        const bool prefix_match = (shift == 24)
                            || ((idx_key >> uint(shift + 8)) == (prefix >> uint(shift + 8)));
                        if (prefix_match) {
                            atomic_fetch_add_explicit(&hist[(idx_key >> uint(shift)) & 255u], 1u, memory_order_relaxed);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                const uint byte = 255u - tid;
                const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
                uint above = metal::simd_prefix_exclusive_sum(bucket);
                if (lane == 31u) {
                    partial_a[sg] = above + bucket;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                for (uint s = 0u; s < sg; ++s) {
                    above += partial_a[s];
                }
                if (greater_before + above < tie_budget && greater_before + above + bucket >= tie_budget) {
                    state[0] = prefix | (byte << uint(shift));
                    state[1] = greater_before + above;
                } else if (tid == THREADS - 1u && greater_before + above + bucket < tie_budget) {
                    state[1] = greater_before + above + bucket;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
            tie_idx_thresh = state[0];
        }

        uint my_sel[12];
        uint my_cnt = 0u;
        for (uint i = tid; i < total_cands; i += THREADS) {
            const uint k = smem.cand.key[i];
            const uint orig_idx = smem.cand.idx[i];
            if (k > threshold || (k == threshold && orig_idx >= tie_idx_thresh)) {
                my_sel[my_cnt++] = orig_idx;
            }
        }

        uint pre_sel = metal::simd_prefix_exclusive_sum(my_cnt);
        if (lane == 31u) partial_a[sg] = pre_sel + my_cnt;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint v = (lane < kSimdgroups) ? partial_a[lane] : 0u;
            const uint p_v = metal::simd_prefix_exclusive_sum(v);
            if (lane < kSimdgroups) partial_a[lane] = p_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint sort_n = 1u;
        while (sort_n < topk) {
            sort_n <<= 1;
        }
        const uint dst_base = partial_a[sg] + pre_sel;
        for (uint i = 0u; i < my_cnt; ++i) {
            smem.cand.key[dst_base + i] = my_sel[i];
        }
        for (uint i = topk + tid; i < sort_n; i += THREADS) {
            smem.cand.key[i] = 0xFFFFFFFFu;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint k_step = 2u; k_step <= sort_n; k_step <<= 1) {
            for (uint j = k_step >> 1; j > 0u; j >>= 1) {
                for (uint p_idx = tid; p_idx < (sort_n >> 1); p_idx += THREADS) {
                    const uint low_mask = j - 1u;
                    const uint i = ((p_idx & ~low_mask) << 1) | (p_idx & low_mask);
                    const uint ixj = i | j;
                    const uint a = smem.cand.key[i];
                    const uint b = smem.cand.key[ixj];
                    const bool dir_asc = ((i & k_step) == 0u);
                    if ((dir_asc && a > b) || (!dir_asc && a < b)) {
                        smem.cand.key[i] = b;
                        smem.cand.key[ixj] = a;
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        for (uint i = tid; i < topk; i += THREADS) {
            const uint idx = smem.cand.key[i];
            row_out[i] = (int(idx) < complete_blks) ? int(idx) : -1;
        }
        return;
    }

    // Stage 3: Exact remaining-bit full-scan fallback (massive ties > CAND_CAP in thresh_bin).
    if (thresh_bin == 0u) {
        if (tid == 0u) {
            state[0] = 0u;
            state[1] = greater_bin_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    } else {
        if (tid == 0u) {
            state[0] = 0x80000000u | ((thresh_bin - 1u) << 20);
            state[1] = greater_bin_total;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint shifts[3]  = { 12u, 4u, 0u };
        const uint pshifts[3] = { 20u, 12u, 4u };
        const uint masks[3]   = { 0xFFu, 0xFFu, 0xFu };
        for (uint pass = 0u; pass < 3u; ++pass) {
            const uint sh = shifts[pass];
            const uint psh = pshifts[pass];
            const uint msk = masks[pass];
            atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint prefix = state[0];
            const uint greater_before = state[1];
            for (uint index = tid; index < K; index += THREADS) {
                const uint key = qsa_ordered_key_32(row_scores[index]);
                if ((key >> psh) == (prefix >> psh)) {
                    atomic_fetch_add_explicit(&hist[(key >> sh) & msk], 1u, memory_order_relaxed);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint byte = 255u - tid;
            const uint bucket = atomic_load_explicit(&hist[byte], memory_order_relaxed);
            uint above = metal::simd_prefix_exclusive_sum(bucket);
            if (lane == 31u) {
                partial_a[sg] = above + bucket;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            for (uint s = 0u; s < sg; ++s) {
                above += partial_a[s];
            }
            if (greater_before + above < topk && greater_before + above + bucket >= topk) {
                state[0] = prefix | (byte << sh);
                state[1] = greater_before + above;
            } else if (tid == THREADS - 1u && greater_before + above + bucket < topk) {
                state[1] = greater_before + above + bucket;
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    const uint threshold     = state[0];
    const uint greater_total = state[1];
    const uint logical_tid = (THREADS - 1u) - tid;
    const uint segment = (K + THREADS - 1u) / THREADS;
    const uint start = logical_tid * segment;
    const uint stop  = metal::min(start + segment, K);
    const uint count = (start < K) ? (stop - start) : 0u;

    uint local_greater = 0u;
    uint local_ties = 0u;
    for (uint step = 0u; step < count; ++step) {
        const uint index = stop - 1u - step;
        const uint key = qsa_ordered_key_32(row_scores[index]);
        local_greater += (key > threshold) ? 1u : 0u;
        local_ties    += (key == threshold) ? 1u : 0u;
    }

    uint pre_ties = metal::simd_prefix_exclusive_sum(local_ties);
    if (lane == 31u) partial_b[sg] = pre_ties + local_ties;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint gt_v = (lane < kSimdgroups) ? partial_b[lane] : 0u;
        const uint gp_v = metal::simd_prefix_exclusive_sum(gt_v);
        if (lane < kSimdgroups) partial_b[lane] = gp_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    pre_ties += partial_b[sg];

    const uint tie_budget = topk - greater_total;
    const uint selected_ties = (pre_ties >= tie_budget)
        ? 0u
        : metal::min(local_ties, tie_budget - pre_ties);
    const uint local_selected = local_greater + selected_ties;

    uint pre_selected = metal::simd_prefix_exclusive_sum(local_selected);
    if (lane == 31u) partial_a[sg] = pre_selected + local_selected;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const uint gs_v = (lane < kSimdgroups) ? partial_a[lane] : 0u;
        const uint gp_v = metal::simd_prefix_exclusive_sum(gs_v);
        if (lane < kSimdgroups) partial_a[lane] = gp_v;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint output_pos = partial_a[sg] + pre_selected;
    uint ties_seen  = pre_ties;
    for (uint step = 0u; step < count; ++step) {
        const uint index = stop - 1u - step;
        const uint key = qsa_ordered_key_32(row_scores[index]);
        bool selected = (key > threshold);
        if (key == threshold) {
            selected = (ties_seen < tie_budget);
            ties_seen++;
        }
        if (selected) {
            row_out[topk - 1u - output_pos] = (int(index) < complete_blks) ? int(index) : -1;
            output_pos++;
        }
    }
}

// -----------------------------------------------------------------------------
// 9. Training-Free Quest Level-2 Super-Box & Page Upper-Bound Scoring Kernel
//    1 SIMD-group of 32 threads per box/superbox, zero threadgroup barriers!
//    Computes exact admissible upper bound:
//      score(q, box) = sum_{i=0..head_dim-1} max(q[i] * k_min[i], q[i] * k_max[i])
//    Works on head_dim=128 (Muse Glimmer), head_dim=256 (Pack-of-Pups QSA),
//    and arbitrary head_dim. Supports dense scan (use_indices=0) and Stage-2
//    indexed L1 page gather (use_indices=1) across multi-head batches.
//    Grid: threadgroups = ((n_boxes + sgs_per_tg - 1) / sgs_per_tg, n_heads, 1)
//    TG:   threadsPerThreadgroup = (32, 1, 1) or (128, 1, 1) (1..4 SGs/TG)
// -----------------------------------------------------------------------------

struct QuestScoreParams {
    uint n_boxes;      // number of boxes (or indexed pages) to score per head
    uint head_dim;     // e.g. 128 (Muse Glimmer) or 256 (Pack-of-Pups QSA)
    uint n_heads;      // number of KV heads (1 for single-head dispatch)
    uint box_stride;   // boxes per head in k_min/k_max (>= n_boxes for dense)
    uint use_indices;  // 0 = dense 0..n_boxes, 1 = gather via box_indices[head, i]
    uint pad0;
    uint pad1;
    uint pad2;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void quest_score_boxes_f16(
    const device float*  q           [[buffer(0)]], // [n_heads, head_dim]
    const device half*   k_min       [[buffer(1)]], // [n_heads, box_stride, head_dim]
    const device half*   k_max       [[buffer(2)]], // [n_heads, box_stride, head_dim]
    const device uint*   box_indices [[buffer(3)]], // [n_heads, n_boxes] (used if use_indices != 0)
    device float*        scores      [[buffer(4)]], // [n_heads, n_boxes]
    constant QuestScoreParams& p     [[buffer(5)]],
    uint2 tgid       [[threadgroup_position_in_grid]],
    uint  sg         [[simdgroup_index_in_threadgroup]],
    uint  sgs_per_tg [[simdgroups_per_threadgroup]],
    uint  lane       [[thread_index_in_simdgroup]])
{
    const uint head = tgid.y;
    const uint out_idx = tgid.x * sgs_per_tg + sg;
    if (head >= p.n_heads || out_idx >= p.n_boxes) {
        return;
    }
    const uint box_idx = (p.use_indices != 0u)
        ? box_indices[ulong(head) * ulong(p.n_boxes) + ulong(out_idx)]
        : out_idx;
    const ulong q_base = ulong(head) * ulong(p.head_dim);
    const ulong box_base = (ulong(head) * ulong(p.box_stride) + ulong(box_idx)) * ulong(p.head_dim);

    float acc = 0.0f;
    if ((p.head_dim & 7u) == 0u) {
        // 16B vectorized uint4 (8 halfs) + 2x float4 bursts for head_dim=128/256
        const uint dim8 = p.head_dim >> 3;
        const device float4* q4   = reinterpret_cast<const device float4*>(q + q_base);
        const device uint4*  lo16 = reinterpret_cast<const device uint4*>(k_min + box_base);
        const device uint4*  hi16 = reinterpret_cast<const device uint4*>(k_max + box_base);
        for (uint i = lane; i < dim8; i += 32u) {
            const float4 qv0 = q4[i * 2u + 0u];
            const float4 qv1 = q4[i * 2u + 1u];
            const uint4 lraw = lo16[i];
            const uint4 hraw = hi16[i];
            const float4 mn0 = float4(as_type<half4>(lraw.xy));
            const float4 mn1 = float4(as_type<half4>(lraw.zw));
            const float4 mx0 = float4(as_type<half4>(hraw.xy));
            const float4 mx1 = float4(as_type<half4>(hraw.zw));
            const float4 b0 = metal::max(qv0 * mn0, qv0 * mx0);
            const float4 b1 = metal::max(qv1 * mn1, qv1 * mx1);
            acc += ((b0.x + b0.y) + (b0.z + b0.w)) + ((b1.x + b1.y) + (b1.z + b1.w));
        }
    } else if ((p.head_dim & 3u) == 0u) {
        const uint dim4 = p.head_dim >> 2;
        const device float4* q4  = reinterpret_cast<const device float4*>(q + q_base);
        const device half4*  lo4 = reinterpret_cast<const device half4*>(k_min + box_base);
        const device half4*  hi4 = reinterpret_cast<const device half4*>(k_max + box_base);
        for (uint i = lane; i < dim4; i += 32u) {
            const float4 qv   = q4[i];
            const float4 mn   = float4(lo4[i]);
            const float4 mx   = float4(hi4[i]);
            const float4 best = metal::max(qv * mn, qv * mx);
            acc += (best.x + best.y) + (best.z + best.w);
        }
    } else {
        for (uint i = lane; i < p.head_dim; i += 32u) {
            const float qv = q[q_base + ulong(i)];
            const float mn = float(k_min[box_base + ulong(i)]);
            const float mx = float(k_max[box_base + ulong(i)]);
            acc += metal::max(qv * mn, qv * mx);
        }
    }

    const float total = metal::simd_sum(acc);
    if (lane == 0u) {
        scores[ulong(head) * ulong(p.n_boxes) + ulong(out_idx)] = total;
    }
}

// =============================================================================
// 11. In-CB GPU Grammar Bitmask + Exact ArgMax (`pups_grammar_mask_argmax_f32`)
// =============================================================================
// Takes FP32 logits `[B, vocab_stride]` and compact u32 bitmask `[B, mask_words]`
// where bit `(i & 31)` of `mask[row * mask_words + (i >> 5)]` is 1 iff token `i`
// is allowed by the active grammar. Disallowed tokens are conceptually masked to
// -INFINITY and skipped at word granularity (`m == 0u`), then reduced to the exact
// lowest-index argmax token ID (`0xFFFFFFFFu` if no token is allowed).
//
// Grid: (B, 1, 1) threadgroups of (256, 1, 1) threads.

struct GrammarMaskArgmaxParams {
    uint B;
    uint vocab_stride;
    uint valid_vocab;
    uint mask_words;
};

static inline bool pups_grammar_is_nan_f32(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

static inline bool pups_grammar_better(float cur_v, uint cur_i, float best_v, uint best_i) {
    if (cur_i == 0xFFFFFFFFu) {
        return false;
    }
    if (best_i == 0xFFFFFFFFu) {
        return true;
    }
    const bool cur_nan = pups_grammar_is_nan_f32(cur_v);
    const bool best_nan = pups_grammar_is_nan_f32(best_v);
    if (cur_nan != best_nan) {
        // Non-NaN (including -INFINITY) always beats NaN.
        return !cur_nan;
    }
    if (cur_nan) {
        // Both NaN: lowest allowed token index wins.
        return cur_i < best_i;
    }
    return (cur_v > best_v) || ((cur_v == best_v) && (cur_i < best_i));
}

[[max_total_threads_per_threadgroup(256)]]
kernel void pups_grammar_mask_argmax_f32(
    const device float*                logits  [[buffer(0)]],
    const device uint*                 bitmask [[buffer(1)]],
    device uint*                       out_ids [[buffer(2)]],
    constant GrammarMaskArgmaxParams&  p       [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.B) {
        return;
    }
    const device float* rptr = logits  + ulong(row) * ulong(p.vocab_stride);
    const device uint*  mptr = bitmask + ulong(row) * ulong(p.mask_words);
    const uint valid_v = p.valid_vocab;
    const uint n_words = p.mask_words;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;

    for (uint w = tid; w < n_words; w += 256u) {
        uint m = mptr[w];
        if (m == 0u) {
            continue;
        }
        const uint base = w << 5;
        if (base >= valid_v) {
            continue;
        }
        const uint rem = valid_v - base;
        if (rem < 32u) {
            m &= (1u << rem) - 1u;
        }
        while (m != 0u) {
            const uint bit = metal::ctz(m);
            m &= (m - 1u);
            const uint idx = base + bit;
            const float v = rptr[idx];
            if (pups_grammar_better(v, idx, best_v, best_i)) {
                best_v = v;
                best_i = idx;
            }
        }
    }

    // Simdgroup reduction (32 lanes)
    #pragma unroll
    for (ushort s = 16; s >= 1; s >>= 1) {
        const float ov = metal::simd_shuffle_xor(best_v, s);
        const uint  oi = metal::simd_shuffle_xor(best_i, s);
        if (pups_grammar_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }

    threadgroup float tg_v[8];
    threadgroup uint  tg_i[8];
    if (lane == 0u) {
        tg_v[sg] = best_v;
        tg_i[sg] = best_i;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float sv = (lane < 8u) ? tg_v[lane] : -INFINITY;
        uint  si = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (ushort s = 4; s >= 1; s >>= 1) {
            const float ov = metal::simd_shuffle_xor(sv, s);
            const uint  oi = metal::simd_shuffle_xor(si, s);
            if (pups_grammar_better(ov, oi, sv, si)) {
                sv = ov;
                si = oi;
            }
        }
        if (lane == 0u) {
            out_ids[row] = si;
        }
    }
}

// =============================================================================
// 12. Zero-Rollback Tree-GDN Delta Fold & Tree-Masked QSA Kernels
//     (PUPS_TREE_GDN=1, inspired by luokelabs/qwen3.5-4b-ane tree_build.py + fold.c)
// =============================================================================

struct GdnTreeConvParams {
    uint T;            // 2..=12
    uint qkv_stride;   // 8192 or 12288 (fused in_proj_qkvz)
    uint apply_l2norm; // 1 -> L2-norm Q (* 1/sqrt(128)) and K in-register
    uint pad;
    int  conv_sel[36]; // [12 * 3]: for each node t, [1-back, 2-back, 3-back] (>=0 tree row, -1/-2/-3 -> conv_state[2/1/0])
};

// Grid: threadgroups = (1, T, 64), threadsPerThreadgroup = (32, 1, 1)
// READ-ONLY conv_state_in (zero mutation during tree verify!); saves qkv_raw_saved[T, 8192] for path commit.
[[max_total_threads_per_threadgroup(32)]]
kernel void gdn_conv_and_gates_tree(
    const device bfloat* mixed_qkv     [[buffer(0)]], // [T, qkv_stride] (first 8192 = Q,K,V)
    const device bfloat* conv_state_in [[buffer(1)]], // [3, 8192] READ-ONLY
    const device bfloat* conv_w        [[buffer(2)]], // [8192, 4]
    const device bfloat* ab_in         [[buffer(3)]], // [T, 64] ([0..31]=a, [32..63]=b)
    const device float*  A_log         [[buffer(4)]], // [32]
    const device float*  dt_bias       [[buffer(5)]], // [32]
    device bfloat*       q_out         [[buffer(6)]], // [T, 16, 128]
    device bfloat*       k_out         [[buffer(7)]], // [T, 16, 128]
    device bfloat*       v_out         [[buffer(8)]], // [T, 32, 128]
    device float*        g_out         [[buffer(9)]], // [T, 32]
    device float*        beta_out      [[buffer(10)]], // [T, 32]
    device bfloat*       qkv_raw_saved [[buffer(11)]], // [T, 8192]
    constant GdnTreeConvParams& p      [[buffer(12)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint HK = 16u;
    constexpr uint HV = 32u;
    constexpr uint D  = 128u;
    constexpr uint C  = 8192u;
    constexpr float INV_SQRT_128 = 0.08838834764831845f;

    const uint t    = tgid.y;
    const uint head = tgid.z; // 0..63
    if (t >= p.T || head >= 64u) {
        return;
    }
    const uint c0 = head * D + lane * 4u;

    float4 taps[4];
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        taps[i] = gdn_load_bf4_f32(conv_w + ulong(c0 + i) * 4ul);
    }

    const int s1 = p.conv_sel[t * 3u + 0u]; // 1-back -> r2
    const int s2 = p.conv_sel[t * 3u + 1u]; // 2-back -> r1
    const int s3 = p.conv_sel[t * 3u + 2u]; // 3-back -> r0

    const float4 r0 = gdn_load_bf4_f32((s3 < 0)
        ? (conv_state_in + ulong(3 + s3) * ulong(C) + ulong(c0))
        : (mixed_qkv + ulong(s3) * ulong(p.qkv_stride) + ulong(c0)));
    const float4 r1 = gdn_load_bf4_f32((s2 < 0)
        ? (conv_state_in + ulong(3 + s2) * ulong(C) + ulong(c0))
        : (mixed_qkv + ulong(s2) * ulong(p.qkv_stride) + ulong(c0)));
    const float4 r2 = gdn_load_bf4_f32((s1 < 0)
        ? (conv_state_in + ulong(3 + s1) * ulong(C) + ulong(c0))
        : (mixed_qkv + ulong(s1) * ulong(p.qkv_stride) + ulong(c0)));
    const float4 r3 = gdn_load_bf4_f32(mixed_qkv + ulong(t) * ulong(p.qkv_stride) + ulong(c0));

    // Save raw QKV row for exact zero-rollback conv_state commit along accepted path.
    gdn_store_bf4_f32(qkv_raw_saved + ulong(t) * ulong(C) + ulong(c0), r3);

    float4 xv;
    #pragma unroll
    for (uint i = 0u; i < 4u; ++i) {
        float acc = r0[i] * taps[i].x;
        acc = metal::fma(r1[i], taps[i].y, acc);
        acc = metal::fma(r2[i], taps[i].z, acc);
        acc = metal::fma(r3[i], taps[i].w, acc);
        const float conv_f = float(bfloat(acc));
        xv[i] = float(bfloat(pups_silu_f32(conv_f)));
    }

    const bool is_v = (head >= 32u);
    const bool is_q = (head < 16u);
    const ulong t_abs = ulong(t);

    if (is_v) {
        const uint hv = head - 32u;
        gdn_store_bf4_f32(v_out + (t_abs * ulong(HV) + ulong(hv)) * ulong(D) + ulong(lane) * 4ul, xv);
        if (lane == 0u) {
            const ulong ab_row = t_abs * 64ul;
            const float a_val = float(ab_in[ab_row + ulong(hv)]);
            const float b_val = float(ab_in[ab_row + 32ul + ulong(hv)]);
            const float sp = pups_softplus_f32(a_val + dt_bias[hv]);
            const float neg_a_sp = -metal::exp(A_log[hv]) * sp;
            const ulong g_idx = t_abs * ulong(HV) + ulong(hv);
            g_out[g_idx] = (neg_a_sp < -104.0f) ? 0.0f : metal::exp(neg_a_sp);
            beta_out[g_idx] = pups_sigmoid_f32(b_val);
        }
    } else {
        if (p.apply_l2norm != 0u) {
            const float sq = metal::fma(xv.x, xv.x, metal::fma(xv.y, xv.y, metal::fma(xv.z, xv.z, xv.w * xv.w)));
            float inv = metal::rsqrt(metal::simd_sum(sq) + 1e-6f);
            if (is_q) {
                inv *= INV_SQRT_128;
            }
            xv *= inv;
        }
        device bfloat* dst = is_q ? q_out : k_out;
        const uint hk = is_q ? head : (head - HK);
        gdn_store_bf4_f32(dst + (t_abs * ulong(HK) + ulong(hk)) * ulong(D) + ulong(lane) * 4ul, xv);
    }
}

struct GdnTreeStepParams {
    uint  T;            // 2..=12
    uint  z_stride;     // 12288 (fused qkvz) or 4096
    uint  z_offset;     // 8192 (fused qkvz) or 0
    float eps;          // 1e-6f
    int   parent[12];   // topological parent indices: parent[0] = -1, parent[i] < i
    uint  anc_mask[12]; // bit j set iff j is ancestor-or-self of i
};

// Exact tree chunkwise Gated DeltaNet verify (1 TG = 128 threads per hv in 0..31).
// Streams state_in[hv, dv, dk] ONCE read-only (ZERO mutation of ssm_state!), solves exact
// FP32 tree-masked (I + N) vn = rhs along all root-to-node paths, applies fused Qwen4 gated
// RMSNorm * sigmoid(z) -> y_norm, and writes compact FP32 delta outputs (kh_out, vn_out, cum_out)
// for O(1) zero-rollback accepted-path folding!
// Grid: threadgroups = (32, 1, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_step_tree_verify(
    const device bfloat* q_in      [[buffer(0)]], // [T, 16, 128]
    const device bfloat* k_in      [[buffer(1)]], // [T, 16, 128]
    const device bfloat* v_in      [[buffer(2)]], // [T, 32, 128]
    const device float*  g_in      [[buffer(3)]], // [T, 32]
    const device float*  beta_in   [[buffer(4)]], // [T, 32]
    const device bfloat* z_in      [[buffer(5)]], // [T, z_stride]
    const device bfloat* norm_w    [[buffer(6)]], // [128] raw weight (NO +1.0!)
    const device float*  state_in  [[buffer(7)]], // [32, 128, 128] FP32 READ-ONLY
    device bfloat*       y_norm    [[buffer(8)]], // [T, 4096] BF16
    device float*        kh_out    [[buffer(9)]], // [16, 12, 128] FP32
    device float*        vn_out    [[buffer(10)]], // [32, 12, 128] FP32
    device float*        cum_out   [[buffer(11)]], // [32, 12] FP32 (cumulative gamma[i])
    constant GdnTreeStepParams& p  [[buffer(12)]],
    uint hv   [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint lane [[thread_index_in_simdgroup]])      // 0..31
{
    const uint T = p.T;
    if (hv >= 32u || T == 0u || T > 12u) {
        return;
    }
    const uint hk = hv >> 1;

    // 11,088 B TG SRAM -> 2-3 TGs/core on Apple7 (32 KB TG SRAM), 0-ULP BF16 Q/K staging.
    alignas(16) threadgroup bfloat tg_k[12 * 128]; // 3,072 B
    alignas(16) threadgroup bfloat tg_q[12 * 128]; // 3,072 B
    alignas(16) threadgroup bfloat tg_y[12 * 128]; // 3,072 B
    threadgroup float tg_pair[12 * 12];            //   576 B
    threadgroup float tg_N[12 * 12];               //   576 B
    threadgroup float tg_A[12 * 12];               //   576 B
    threadgroup float tg_g[12];                    //    48 B
    threadgroup float tg_b[12];                    //    48 B
    threadgroup float tg_gamma[12];                //    48 B

    // 1. Cooperative load of all T <= 12 nodes' Q and K (and save FP32 kh_out once per hk).
    const bool write_kh = ((hv & 1u) == 0u);
    for (uint i = sg; i < T; i += 4u) {
        const ulong src_off = ulong(i) * 2048ul + ulong(hk) * 128ul + ulong(lane) * 4ul;
        const float4 kf = gdn_load_bf4_f32(k_in + src_off);
        const float4 qf = gdn_load_bf4_f32(q_in + src_off);
        *reinterpret_cast<threadgroup ushort4*>(tg_k + i * 128u + lane * 4u) = ushort4(
            as_type<ushort>(bfloat(kf.x)),
            as_type<ushort>(bfloat(kf.y)),
            as_type<ushort>(bfloat(kf.z)),
            as_type<ushort>(bfloat(kf.w)));
        *reinterpret_cast<threadgroup ushort4*>(tg_q + i * 128u + lane * 4u) = ushort4(
            as_type<ushort>(bfloat(qf.x)),
            as_type<ushort>(bfloat(qf.y)),
            as_type<ushort>(bfloat(qf.z)),
            as_type<ushort>(bfloat(qf.w)));
        if (write_kh) {
            *reinterpret_cast<device float4*>(
                kh_out + (ulong(hk) * 12ul + ulong(i)) * 128ul + ulong(lane) * 4ul) = kf;
        }
    }

    // 2. Division-free tree cumulative decay gamma[i] and pairwise path decay pair[i, j].
    if (tid == 0u) {
        for (uint i = 0u; i < T; ++i) {
            const float gi = g_in[ulong(i) * 32ul + ulong(hv)];
            const float bi = beta_in[ulong(i) * 32ul + ulong(hv)];
            tg_g[i] = gi;
            tg_b[i] = bi;
            const int pi = p.parent[i];
            const float gam = (pi < 0) ? gi : (tg_gamma[uint(pi)] * gi);
            tg_gamma[i] = gam;
            cum_out[ulong(hv) * 12ul + ulong(i)] = gam;
            const uint mask = p.anc_mask[i];
            for (uint j = 0u; j < T; ++j) {
                if (j == i) {
                    tg_pair[i * 12u + j] = 1.0f;
                } else if (pi >= 0 && ((mask >> j) & 1u) != 0u) {
                    tg_pair[i * 12u + j] = tg_pair[uint(pi) * 12u + j] * gi;
                } else {
                    tg_pair[i * 12u + j] = 0.0f;
                }
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 3. Parallel computation of strictly-lower tree Gram matrix N[i, j] and output matrix A[i, j].
    const uint total_pairs = T * T;
    for (uint pair_idx = sg; pair_idx < total_pairs; pair_idx += 4u) {
        const uint i = pair_idx / T;
        const uint j = pair_idx - i * T;
        const uint mask = p.anc_mask[i];
        if (((mask >> j) & 1u) != 0u) {
            const float4 qi = gdn_bf4_u2_to_f4(*reinterpret_cast<const threadgroup uint2*>(tg_q + i * 128u + lane * 4u));
            const float4 kj = gdn_bf4_u2_to_f4(*reinterpret_cast<const threadgroup uint2*>(tg_k + j * 128u + lane * 4u));
            const float qk = metal::simd_sum(metal::dot(qi, kj));
            float kk = 0.0f;
            if (j < i) {
                const float4 ki = gdn_bf4_u2_to_f4(*reinterpret_cast<const threadgroup uint2*>(tg_k + i * 128u + lane * 4u));
                kk = metal::simd_sum(metal::dot(ki, kj));
            }
            if (lane == 0u) {
                const float pij = tg_pair[i * 12u + j];
                tg_N[i * 12u + j] = (j < i) ? (tg_b[i] * pij * kk) : 0.0f;
                tg_A[i * 12u + j] = pij * qk;
            }
        } else if (lane == 0u) {
            tg_N[i * 12u + j] = 0.0f;
            tg_A[i * 12u + j] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 4. Stream state_in[hv, dv, :] ONCE read-only (8 passes x 4 SGs x 4 dv rows = 128 dv rows).
    const uint row_in_sg   = lane >> 3;       // 0..3
    const uint lane_in_row = lane & 7u;       // 0..7 (8 lanes/row -> 16 dk cols/lane)
    const uint d0          = lane_in_row * 16u;

    for (uint pass = 0u; pass < 8u; ++pass) {
        const uint dv = pass * 16u + sg * 4u + row_in_sg;
        const ulong st_base = (ulong(hv) * 128ul + ulong(dv)) * 128ul + ulong(d0);
        const device float4* st_src4 = reinterpret_cast<const device float4*>(state_in + st_base);
        const float4 s0 = st_src4[0];
        const float4 s1 = st_src4[1];
        const float4 s2 = st_src4[2];
        const float4 s3 = st_src4[3];

        float vn[12];
        for (uint i = 0u; i < T; ++i) {
            const threadgroup uint2* kp = reinterpret_cast<const threadgroup uint2*>(tg_k + i * 128u + d0);
            const threadgroup uint2* qp = reinterpret_cast<const threadgroup uint2*>(tg_q + i * 128u + d0);
            float sk = (metal::dot(s0, gdn_bf4_u2_to_f4(kp[0])) + metal::dot(s1, gdn_bf4_u2_to_f4(kp[1])))
                     + (metal::dot(s2, gdn_bf4_u2_to_f4(kp[2])) + metal::dot(s3, gdn_bf4_u2_to_f4(kp[3])));
            float sq = (metal::dot(s0, gdn_bf4_u2_to_f4(qp[0])) + metal::dot(s1, gdn_bf4_u2_to_f4(qp[1])))
                     + (metal::dot(s2, gdn_bf4_u2_to_f4(qp[2])) + metal::dot(s3, gdn_bf4_u2_to_f4(qp[3])));

            sk += metal::simd_shuffle_xor(sk, ushort(1));
            sq += metal::simd_shuffle_xor(sq, ushort(1));
            sk += metal::simd_shuffle_xor(sk, ushort(2));
            sq += metal::simd_shuffle_xor(sq, ushort(2));
            sk += metal::simd_shuffle_xor(sk, ushort(4));
            sq += metal::simd_shuffle_xor(sq, ushort(4));

            if (lane_in_row == 0u) {
                const float vi = float(v_in[ulong(i) * 4096ul + ulong(hv) * 128ul + ulong(dv)]);
                const float gam = tg_gamma[i];
                float delta = (vi - gam * sk) * tg_b[i];
                const uint row_off = i * 12u;
                for (uint j = 0u; j < i; ++j) {
                    delta = metal::fma(-tg_N[row_off + j], vn[j], delta);
                }
                vn[i] = delta;
                vn_out[(ulong(hv) * 12ul + ulong(i)) * 128ul + ulong(dv)] = delta;

                float yi = gam * sq;
                for (uint j = 0u; j <= i; ++j) {
                    yi = metal::fma(tg_A[row_off + j], vn[j], yi);
                }
                tg_y[i * 128u + dv] = bfloat(yi);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 5. Fused Qwen4 Gated RMSNorm * sigmoid(z) across all T tree nodes (exact match to gdn_step_multi_fused).
    for (uint t = sg; t < T; t += 4u) {
        const ulong z_base = ulong(t) * ulong(p.z_stride) + ulong(p.z_offset) + ulong(hv) * 128ul;
        const ulong y_base = (ulong(t) * 32ul + ulong(hv)) * 128ul;

        float xv[4];
        float ss = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint c = i * 32u + lane;
            const float v = float(tg_y[t * 128u + c]);
            xv[i] = v;
            ss = metal::fma(v, v, ss);
        }
        const float inv_rms = metal::rsqrt(metal::simd_sum(ss) * (1.0f / 128.0f) + p.eps);
        #pragma unroll
        for (uint i = 0u; i < 4u; ++i) {
            const uint c = i * 32u + lane;
            const float n = float(bfloat(xv[i] * inv_rms)) * float(norm_w[c]);
            const float gv = float(z_in[z_base + ulong(c)]);
            const float sig = 1.0f / (1.0f + metal::fast::exp(-gv));
            y_norm[y_base + ulong(c)] = bfloat(n * sig);
        }
    }
}

struct GdnTreeFoldParams {
    uint n_acc;    // 1..=12
    uint pad0;
    uint pad1;
    uint pad2;
    uint path[12]; // accepted tree node indices path[0..n_acc-1]
};

// Zero-rollback FP32 delta fold: folds ONLY the accepted path[0..n_acc-1] into ssm_state in-place!
// Zero cross-lane dot reductions, zero exp() calls, exact division-free suffix decay products.
// Grid: threadgroups = (1, 8, 32), threadsPerThreadgroup = (32, 4, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void gdn_tree_fold_accepted_path(
    const device float* kh_in       [[buffer(0)]], // [16, 12, 128] FP32
    const device float* vn_in       [[buffer(1)]], // [32, 12, 128] FP32
    const device float* g_in        [[buffer(2)]], // [T, 32] FP32
    device float*       state_inout [[buffer(3)]], // [32, 128, 128] FP32 in-place
    constant GdnTreeFoldParams& p   [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint hv = tgid.z;
    if (hv >= 32u || p.n_acc == 0u || p.n_acc > 12u) {
        return;
    }
    const uint hk = hv >> 1;
    const uint row_in_sg   = lane >> 3;
    const uint lane_in_row = lane & 7u;
    const uint dv = tgid.y * 16u + sg * 4u + row_in_sg;
    if (dv >= 128u) {
        return;
    }
    const uint d0 = lane_in_row * 16u;
    const ulong st_base = (ulong(hv) * 128ul + ulong(dv)) * 128ul + ulong(d0);

    float w[12];
    float prod = 1.0f;
    for (int m = int(p.n_acc) - 1; m >= 0; --m) {
        w[m] = prod;
        prod *= g_in[ulong(p.path[m]) * 32ul + ulong(hv)];
    }
    const float keep = prod;

    device float4* st4 = reinterpret_cast<device float4*>(state_inout + st_base);
    float4 s0 = st4[0] * keep;
    float4 s1 = st4[1] * keep;
    float4 s2 = st4[2] * keep;
    float4 s3 = st4[3] * keep;

    for (uint m = 0u; m < p.n_acc; ++m) {
        const uint node = p.path[m];
        const float vs = w[m] * vn_in[(ulong(hv) * 12ul + ulong(node)) * 128ul + ulong(dv)];
        const float4 vs4 = float4(vs);
        const device float4* kp = reinterpret_cast<const device float4*>(
            kh_in + (ulong(hk) * 12ul + ulong(node)) * 128ul + ulong(d0));
        s0 = metal::fma(kp[0], vs4, s0);
        s1 = metal::fma(kp[1], vs4, s1);
        s2 = metal::fma(kp[2], vs4, s2);
        s3 = metal::fma(kp[3], vs4, s3);
    }

    st4[0] = s0;
    st4[1] = s1;
    st4[2] = s2;
    st4[3] = s3;
}

struct GdnConvCommitParams {
    int src_sel[3]; // for s in 0..3: <0 -> conv_state_in[3 + src_sel[s]], >=0 -> qkv_raw_saved[src_sel[s]]
    int pad;
};

// Commits the exact last 3 conv rows of [old_conv_state ; qkv_raw[path[0..n_acc-1]]] into conv_state_out.
// Grid: threadgroups = (32, 3, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void gdn_conv_commit_path(
    const device bfloat* conv_state_in  [[buffer(0)]], // [3, 8192]
    const device bfloat* qkv_raw_saved  [[buffer(1)]], // [T, 8192]
    device bfloat*       conv_state_out [[buffer(2)]], // [3, 8192]
    constant GdnConvCommitParams& p     [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    constexpr uint C = 8192u;
    const uint c = gid.x;
    const uint s = gid.y;
    if (c >= C || s >= 3u) {
        return;
    }
    const int sel = p.src_sel[s];
    conv_state_out[ulong(s) * ulong(C) + ulong(c)] = (sel < 0)
        ? conv_state_in[ulong(3 + sel) * ulong(C) + ulong(c)]
        : qkv_raw_saved[ulong(sel) * ulong(C) + ulong(c)];
}

// -----------------------------------------------------------------------------
// 12b. Tree-Speculative QSA Kernels:
//      - qsa_qk_norm_rope_tq4_pack_tree (per-node depth RoPE, scratch KV slots pos0..pos0+T-1)
//      - qsa_indexer_q_norm_rope_tree   (per-node depth RoPE for sparse indexer queries)
//      - qsa_tq4_attn_decode_tree       (history [0..past_len) + anc_mask[q_idx] tree masking)
//      - qsa_tree_kv_compact            (TG-staged race-free KV compaction along path[0..n_acc-1])
// -----------------------------------------------------------------------------

struct QsaTreePrepPackParams {
    uint  T;
    uint  pos0;          // base_pos in KV cache
    uint  k_cap;         // allocated KV cache token capacity
    uint  q_row_stride;  // 9216
    uint  k_row_stride;  // 9216
    uint  v_row_stride;  // 9216
    float eps;           // 1e-6f
    float neg_log2_step; // -log2(1e7) / 32.0f
    uint  depth[12];     // RoPE pos = pos0 + depth[t]; KV slot = pos0 + t
};

// Grid: threadgroups = (20, T, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_qk_norm_rope_tq4_pack_tree(
    const device bfloat* q_in          [[buffer(0)]],
    const device bfloat* k_in          [[buffer(1)]],
    const device bfloat* v_in          [[buffer(2)]],
    const device float*  q_norm_p1     [[buffer(3)]],
    const device float*  k_norm_p1     [[buffer(4)]],
    device bfloat*       q_out         [[buffer(5)]],
    device bfloat*       gate_out      [[buffer(6)]],
    device uchar*        k_codes       [[buffer(7)]],
    device half*         k_scales      [[buffer(8)]],
    device uchar*        v_codes       [[buffer(9)]],
    device half*         v_scales      [[buffer(10)]],
    constant QsaTreePrepPackParams& p  [[buffer(11)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint kind = tgid.x;
    const uint t    = tgid.y;
    if (kind >= 20u || t >= p.T) {
        return;
    }
    const uint g0 = sg * 64u + lane * 2u;
    const uint rope_pos = p.pos0 + p.depth[t];
    const uint kv_slot  = p.pos0 + t;

    threadgroup float tg_ss[4];

    if (kind < 16u) {
        const uint h = kind;
        const device bfloat* src = q_in + ulong(t) * ulong(p.q_row_stride) + ulong(h) * 512ul;
        float a = float(src[g0]);
        float b = float(src[g0 + 1u]);

        device bfloat* g_dst = gate_out + (ulong(t) * 16ul + ulong(h)) * 256ul;
        *reinterpret_cast<device uint*>(g_dst + g0) = *reinterpret_cast<const device uint*>(src + 256u + g0);

        const float ss = metal::simd_sum(a * a + b * b);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = metal::precise::rsqrt(
            (tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) * (1.0f / 256.0f) + p.eps);

        a = float(bfloat((a * inv_rms) * q_norm_p1[g0]));
        b = float(bfloat((b * inv_rms) * q_norm_p1[g0 + 1u]));

        if (sg == 0u) {
            const float pa = metal::simd_shuffle_xor(a, ushort(16));
            const float pb = metal::simd_shuffle_xor(b, ushort(16));
            const uint f0 = (lane & 15u) * 2u;
            const float pos_f = float(rope_pos);
            const float ang0 = pos_f * metal::precise::exp2(float(f0) * p.neg_log2_step);
            const float ang1 = pos_f * metal::precise::exp2(float(f0 + 1u) * p.neg_log2_step);
            const float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
            const float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
            if (lane < 16u) {
                a = a * c0 - pa * s0;
                b = b * c1 - pb * s1;
            } else {
                a = pa * s0 + a * c0;
                b = pb * s1 + b * c1;
            }
        }

        device bfloat* dst = q_out + (ulong(h) * ulong(p.T) + ulong(t)) * 256ul;
        dst[g0]      = bfloat(a);
        dst[g0 + 1u] = bfloat(b);
    } else if (kind < 18u) {
        const uint kv_h = kind - 16u;
        const device bfloat* src = k_in + ulong(t) * ulong(p.k_row_stride) + ulong(kv_h) * 256ul;
        float a = float(src[g0]);
        float b = float(src[g0 + 1u]);

        const float ss = metal::simd_sum(a * a + b * b);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = metal::precise::rsqrt(
            (tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) * (1.0f / 256.0f) + p.eps);

        a = float(bfloat((a * inv_rms) * k_norm_p1[g0]));
        b = float(bfloat((b * inv_rms) * k_norm_p1[g0 + 1u]));

        if (sg == 0u) {
            const float pa = metal::simd_shuffle_xor(a, ushort(16));
            const float pb = metal::simd_shuffle_xor(b, ushort(16));
            const uint f0 = (lane & 15u) * 2u;
            const float pos_f = float(rope_pos);
            const float ang0 = pos_f * metal::precise::exp2(float(f0) * p.neg_log2_step);
            const float ang1 = pos_f * metal::precise::exp2(float(f0 + 1u) * p.neg_log2_step);
            const float c0 = metal::precise::cos(ang0), s0 = metal::precise::sin(ang0);
            const float c1 = metal::precise::cos(ang1), s1 = metal::precise::sin(ang1);
            if (lane < 16u) {
                a = a * c0 - pa * s0;
                b = b * c1 - pb * s1;
            } else {
                a = pa * s0 + a * c0;
                b = pb * s1 + b * c1;
            }
        }
        a = float(bfloat(a));
        b = float(bfloat(b));

        const float b_ss = metal::simd_sum(a * a + b * b);
        const half s_f16 = half(metal::sqrt(b_ss / 64.0f) + 1e-8f);
        const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);
        a = a * inv_s * tq4_sign(g0);
        b = b * inv_s * tq4_sign(g0 + 1u);
        fwht_64_scaled(a, b, lane);

        const uchar c0 = tq4_quantize_scalar(a);
        const uchar c1 = tq4_quantize_scalar(b);
        const ulong tok_slot = ulong(kv_h) * ulong(p.k_cap) + ulong(kv_slot);
        k_codes[tok_slot * 128ul + ulong(sg) * 32ul + ulong(lane)] = uchar(c0 | (c1 << 4));
        if (lane == 0u) {
            k_scales[tok_slot * 4ul + ulong(sg)] = s_f16;
        }
    } else {
        const uint kv_h = kind - 18u;
        const device bfloat* src = v_in + ulong(t) * ulong(p.v_row_stride) + ulong(kv_h) * 256ul;
        float a = float(src[g0]);
        float b = float(src[g0 + 1u]);

        const float b_ss = metal::simd_sum(a * a + b * b);
        const half s_f16 = half(metal::sqrt(b_ss / 64.0f) + 1e-8f);
        const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);
        a = a * inv_s * tq4_sign(g0);
        b = b * inv_s * tq4_sign(g0 + 1u);
        fwht_64_scaled(a, b, lane);

        const uchar c0 = tq4_quantize_scalar(a);
        const uchar c1 = tq4_quantize_scalar(b);
        const ulong tok_slot = ulong(kv_h) * ulong(p.k_cap) + ulong(kv_slot);
        v_codes[tok_slot * 128ul + ulong(sg) * 32ul + ulong(lane)] = uchar(c0 | (c1 << 4));
        if (lane == 0u) {
            v_scales[tok_slot * 4ul + ulong(sg)] = s_f16;
        }
    }
}

struct QsaTreeIdxQParams {
    uint  T;
    int   pos0;
    uint  q_raw_stride;
    float eps;
    float neg_log2_step;
    uint  pad0;
    uint  pad1;
    uint  pad2;
    uint  depth[12];
};

// Grid: threadgroups = (1, T, 1), threadsPerThreadgroup = (32, 4, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_indexer_q_norm_rope_tree(
    const device bfloat* idx_q_raw    [[buffer(0)]],
    const device float*  q_norm_p1    [[buffer(1)]],
    device bfloat*       idx_q_out    [[buffer(2)]],
    constant QsaTreeIdxQParams& p     [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.y * 4u + sg;
    if (row >= p.T * 4u) {
        return;
    }
    const uint t = row >> 2;
    const uint h = row & 3u;
    const device bfloat* src = idx_q_raw + ulong(t) * ulong(p.q_raw_stride) + ulong(h) * 128ul;

    float v0 = float(src[lane]);
    float v1 = float(src[lane + 32u]);
    float v2 = float(src[lane + 64u]);
    float v3 = float(src[lane + 96u]);

    const float ss = metal::simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
    const float inv_rms = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
    v0 = float(bfloat((v0 * inv_rms) * q_norm_p1[lane]));
    v1 = float(bfloat((v1 * inv_rms) * q_norm_p1[lane + 32u]));
    v2 = float(bfloat((v2 * inv_rms) * q_norm_p1[lane + 64u]));
    v3 = float(bfloat((v3 * inv_rms) * q_norm_p1[lane + 96u]));

    const float pos = float(p.pos0 + int(p.depth[t]));
    const float angle = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
    const float c = metal::precise::cos(angle);
    const float s = metal::precise::sin(angle);

    device bfloat* dst = idx_q_out + ulong(row) * 128ul;
    dst[lane]       = bfloat(v0 * c - v1 * s);
    dst[lane + 32u] = bfloat(v0 * s + v1 * c);
    dst[lane + 64u] = bfloat(v2);
    dst[lane + 96u] = bfloat(v3);
}

struct QsaTreeAttnParams {
    uint  l_q;          // T (2..=12)
    uint  k_cap;
    int   k_sel;
    int   past_len;     // base_pos (committed history [0..past_len) visible to all tree nodes)
    uint  splits;
    uint  has_sparse;
    uint  has_gate;
    float scale;        // 0.0625f
    uint  anc_mask[12]; // bit j set iff tree node j is ancestor-or-self of q_idx
};

// Tree-masked Hadamard-domain TQ4 GQA-8 Attention (compatible with qsa_tq4_attn_decode_p2 when splits > 1).
// Grid: threadgroups = (1, 2, T * splits), threadsPerThreadgroup = (32, 8, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_tq4_attn_decode_tree(
    const device bfloat* q          [[buffer(0)]], // [16, T, 256]
    const device uchar*  k_codes    [[buffer(1)]], // [2, k_cap, 128]
    const device half*   k_scales   [[buffer(2)]], // [2, k_cap, 4]
    const device uchar*  v_codes    [[buffer(3)]], // [2, k_cap, 128]
    const device half*   v_scales   [[buffer(4)]], // [2, k_cap, 4]
    const device int*    sel_blocks [[buffer(5)]], // [T, k_sel] (unused if has_sparse == 0)
    const device bfloat* gate       [[buffer(6)]], // [T, 4096]
    device bfloat*       out_direct [[buffer(7)]], // [T, 4096] if has_gate else [16, T, 256]
    device float*        part_o     [[buffer(8)]], // [16, T, splits, 256]
    device float*        part_m     [[buffer(9)]], // [16, T, splits]
    device float*        part_l     [[buffer(10)]], // [16, T, splits]
    constant QsaTreeAttnParams& p   [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr int D = 256;
    constexpr int NB = 4;
    constexpr int C_TOK = 128;
    constexpr int COMPRESS = 4;

    const uint kv_h  = tgid.y;
    const uint q_sp  = tgid.z;
    const uint q_idx = q_sp / p.splits;
    const uint sp    = q_sp % p.splits;
    if (kv_h >= 2u || q_idx >= p.l_q) {
        return;
    }
    const uint q_h = kv_h * 8u + sg;
    const float scale_log2 = p.scale * M_LOG2E_F;

    const device bfloat* qp = q + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D);
    float qa[NB], qb[NB], acca[NB], accb[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint g0 = uint(b) * 64u + lane * 2u;
        qa[b] = float(qp[g0]) * tq4_sign(g0);
        qb[b] = float(qp[g0 + 1u]) * tq4_sign(g0 + 1u);
        fwht_64_scaled(qa[b], qb[b], lane);
        qa[b] *= scale_log2;
        qb[b] *= scale_log2;
        acca[b] = 0.0f;
        accb[b] = 0.0f;
    }
    float m = -1e30f;
    float l = 0.0f;

    const device uchar* kc_head = k_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK) + ulong(lane);
    const device half4* ks_head = reinterpret_cast<const device half4*>(
        k_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB));
    const device uchar* vc_head = v_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK) + ulong(lane);
    const device half4* vs_head = reinterpret_cast<const device half4*>(
        v_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB));

    const int hist_len = p.past_len;
    const int complete_blks = hist_len / COMPRESS;

    if (p.has_sparse == 0u) {
        const int b_start = (int(sp) * complete_blks) / int(p.splits);
        const int b_end   = ((int(sp) + 1) * complete_blks) / int(p.splits);
        const int tok_end = (sp + 1u == p.splits) ? hist_len : (b_end * COMPRESS);
        int tok = b_start * COMPRESS;
        const device uchar* kc_p = kc_head + ulong(tok) * ulong(C_TOK);
        const device half4* ks_p = ks_head + ulong(tok);
        const device uchar* vc_p = vc_head + ulong(tok) * ulong(C_TOK);
        const device half4* vs_p = vs_head + ulong(tok);
        for (; tok + 4 <= tok_end; tok += 4, kc_p += 512ul, ks_p += 4ul, vc_p += 512ul, vs_p += 4ul) {
            qsa_tq4_step4_branchless(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
        }
        for (; tok < tok_end; ++tok, kc_p += 128ul, ks_p += 1ul, vc_p += 128ul, vs_p += 1ul) {
            qsa_tq4_step1_tail(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
        }
    } else {
        const ulong blk_base = ulong(q_idx) * ulong(p.k_sel);
        const int b_start = (int(sp) * p.k_sel) / int(p.splits);
        const int b_end   = ((int(sp) + 1) * p.k_sel) / int(p.splits);
        for (int bi = b_start; bi < b_end; ++bi) {
            const int blk = sel_blocks[blk_base + ulong(bi)];
            if (blk >= 0 && blk < complete_blks) {
                const ulong tok0 = ulong(blk) * 4ul;
                qsa_tq4_step4_branchless(
                    kc_head + tok0 * ulong(C_TOK),
                    ks_head + tok0,
                    vc_head + tok0 * ulong(C_TOK),
                    vs_head + tok0,
                    qa, qb, acca, accb, m, l);
            }
        }
        if (sp + 1u == p.splits) {
            const int tail_start = complete_blks * COMPRESS;
            const device uchar* kc_p = kc_head + ulong(tail_start) * ulong(C_TOK);
            const device half4* ks_p = ks_head + ulong(tail_start);
            const device uchar* vc_p = vc_head + ulong(tail_start) * ulong(C_TOK);
            const device half4* vs_p = vs_head + ulong(tail_start);
            for (int tok = tail_start; tok < hist_len; ++tok, kc_p += 128ul, ks_p += 1ul, vc_p += 128ul, vs_p += 1ul) {
                qsa_tq4_step1_tail(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
            }
        }
    }

    // Last split attends to strictly masked tree ancestors (anc_mask[q_idx]) at slots past_len + j.
    if (sp + 1u == p.splits) {
        const uint mask = p.anc_mask[q_idx];
        for (uint j = 0u; j <= q_idx; ++j) {
            if (((mask >> j) & 1u) != 0u) {
                const ulong t_slot = ulong(hist_len) + ulong(j);
                qsa_tq4_step1_tail(
                    kc_head + t_slot * ulong(C_TOK),
                    ks_head + t_slot,
                    vc_head + t_slot * ulong(C_TOK),
                    vs_head + t_slot,
                    qa, qb, acca, accb, m, l);
            }
        }
    }

    if (p.splits == 1u) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const ulong gate_base = (ulong(q_idx) * 16ul + ulong(q_h)) * ulong(D);
        device bfloat* op = (p.has_gate != 0u)
            ? (out_direct + gate_base)
            : (out_direct + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D));
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            float a = acca[b] * inv_l;
            float bv = accb[b] * inv_l;
            fwht_64_scaled(a, bv, lane);
            const uint g0 = uint(b) * 64u + lane * 2u;
            float oa = a * tq4_sign(g0);
            float ob = bv * tq4_sign(g0 + 1u);
            if (p.has_gate != 0u) {
                oa *= pups_sigmoid_f32(float(gate[gate_base + ulong(g0)]));
                ob *= pups_sigmoid_f32(float(gate[gate_base + ulong(g0 + 1u)]));
            }
            op[g0]      = bfloat(oa);
            op[g0 + 1u] = bfloat(ob);
        }
    } else {
        const ulong slot = (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
        device float* po = part_o + slot * ulong(D);
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint g0 = uint(b) * 64u + lane * 2u;
            po[g0]      = acca[b];
            po[g0 + 1u] = accb[b];
        }
        if (lane == 0u) {
            part_m[slot] = (l > 0.0f) ? m : -INFINITY;
            part_l[slot] = l;
        }
    }
}

struct QsaTreeCompactParams {
    uint pos0;
    uint k_cap;
    uint n_acc;    // 1..=12
    uint pad;
    uint path[12]; // src slot = pos0 + path[m], dst slot = pos0 + m
};

// Race-free TG-SRAM-staged KV compaction along accepted tree path[0..n_acc-1].
// Grid: threadgroups = (2, 1, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void qsa_tree_kv_compact(
    device uchar*                  k_codes  [[buffer(0)]], // [2, k_cap, 128]
    device half*                   k_scales [[buffer(1)]], // [2, k_cap, 4]
    device uchar*                  v_codes  [[buffer(2)]], // [2, k_cap, 128]
    device half*                   v_scales [[buffer(3)]], // [2, k_cap, 4]
    constant QsaTreeCompactParams& p        [[buffer(4)]],
    uint kv_h [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]])
{
    if (kv_h >= 2u || p.n_acc == 0u || p.n_acc > 12u) {
        return;
    }
    threadgroup uchar tg_kc[12 * 128]; // 1,536 B
    threadgroup uchar tg_vc[12 * 128]; // 1,536 B
    threadgroup half  tg_ks[12 * 4];   //    96 B
    threadgroup half  tg_vs[12 * 4];   //    96 B

    const ulong head_tok_base = ulong(kv_h) * ulong(p.k_cap);
    for (uint m = 0u; m < p.n_acc; ++m) {
        const ulong src_tok = head_tok_base + ulong(p.pos0 + p.path[m]);
        tg_kc[m * 128u + tid] = k_codes[src_tok * 128ul + ulong(tid)];
        tg_vc[m * 128u + tid] = v_codes[src_tok * 128ul + ulong(tid)];
        if (tid < 4u) {
            tg_ks[m * 4u + tid] = k_scales[src_tok * 4ul + ulong(tid)];
            tg_vs[m * 4u + tid] = v_scales[src_tok * 4ul + ulong(tid)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint m = 0u; m < p.n_acc; ++m) {
        const ulong dst_tok = head_tok_base + ulong(p.pos0 + m);
        k_codes[dst_tok * 128ul + ulong(tid)] = tg_kc[m * 128u + tid];
        v_codes[dst_tok * 128ul + ulong(tid)] = tg_vc[m * 128u + tid];
        if (tid < 4u) {
            k_scales[dst_tok * 4ul + ulong(tid)] = tg_ks[m * 4u + tid];
            v_scales[dst_tok * 4ul + ulong(tid)] = tg_vs[m * 4u + tid];
        }
    }
}

// =============================================================================
// Opt-In Non-Temporal Streaming-KV QSA TQ4 Decode (`PEWTER_NONTEMPORAL_LOADS=1`,
// `trymirai/uzu` Apple GPU cache-control): streams cold KV cache blocks with
// `__builtin_nontemporal_load` so active weights & states stay hot in L2 (0-ULP).
// =============================================================================

static inline float qsa_tq4_kdot_tok_nt(
    const device uchar* kcp,
    float4 sk,
    const thread float (&qa)[4],
    const thread float (&qb)[4])
{
    const uchar b0 = __builtin_nontemporal_load(kcp + 0u);
    const uchar b1 = __builtin_nontemporal_load(kcp + 32u);
    const uchar b2 = __builtin_nontemporal_load(kcp + 64u);
    const uchar b3 = __builtin_nontemporal_load(kcp + 96u);
    float dot = metal::fma(qa[0], kTq4Centroids[b0 & 0x0Fu], qb[0] * kTq4Centroids[b0 >> 4]) * sk.x;
    dot = metal::fma(metal::fma(qa[1], kTq4Centroids[b1 & 0x0Fu], qb[1] * kTq4Centroids[b1 >> 4]), sk.y, dot);
    dot = metal::fma(metal::fma(qa[2], kTq4Centroids[b2 & 0x0Fu], qb[2] * kTq4Centroids[b2 >> 4]), sk.z, dot);
    dot = metal::fma(metal::fma(qa[3], kTq4Centroids[b3 & 0x0Fu], qb[3] * kTq4Centroids[b3 >> 4]), sk.w, dot);
    return dot;
}

static inline void qsa_tq4_vacc_tok_nt(
    const device uchar* vcp,
    float4 sv,
    thread float (&acca)[4],
    thread float (&accb)[4])
{
    const uchar b0 = __builtin_nontemporal_load(vcp + 0u);
    const uchar b1 = __builtin_nontemporal_load(vcp + 32u);
    const uchar b2 = __builtin_nontemporal_load(vcp + 64u);
    const uchar b3 = __builtin_nontemporal_load(vcp + 96u);
    acca[0] = metal::fma(sv.x, kTq4Centroids[b0 & 0x0Fu], acca[0]);
    accb[0] = metal::fma(sv.x, kTq4Centroids[b0 >> 4],    accb[0]);
    acca[1] = metal::fma(sv.y, kTq4Centroids[b1 & 0x0Fu], acca[1]);
    accb[1] = metal::fma(sv.y, kTq4Centroids[b1 >> 4],    accb[1]);
    acca[2] = metal::fma(sv.z, kTq4Centroids[b2 & 0x0Fu], acca[2]);
    accb[2] = metal::fma(sv.z, kTq4Centroids[b2 >> 4],    accb[2]);
    acca[3] = metal::fma(sv.w, kTq4Centroids[b3 & 0x0Fu], acca[3]);
    accb[3] = metal::fma(sv.w, kTq4Centroids[b3 >> 4],    accb[3]);
}

static inline void qsa_tq4_step4_branchless_nt(
    const device uchar* kc0,
    const device half4* ks4,
    const device uchar* vc0,
    const device half4* vs4,
    const thread float (&qa)[4],
    const thread float (&qb)[4],
    thread float (&acca)[4],
    thread float (&accb)[4],
    thread float& m,
    thread float& l)
{
    const float d0 = metal::simd_sum(qsa_tq4_kdot_tok_nt(kc0 +   0ul, float4(__builtin_nontemporal_load(ks4 + 0)), qa, qb));
    const float d1 = metal::simd_sum(qsa_tq4_kdot_tok_nt(kc0 + 128ul, float4(__builtin_nontemporal_load(ks4 + 1)), qa, qb));
    const float d2 = metal::simd_sum(qsa_tq4_kdot_tok_nt(kc0 + 256ul, float4(__builtin_nontemporal_load(ks4 + 2)), qa, qb));
    const float d3 = metal::simd_sum(qsa_tq4_kdot_tok_nt(kc0 + 384ul, float4(__builtin_nontemporal_load(ks4 + 3)), qa, qb));

    const float m4 = metal::max(metal::max(d0, d1), metal::max(d2, d3));
    const bool has_m = (l > 0.0f);
    const float new_m = has_m ? metal::max(m, m4) : m4;
    const float alpha = has_m ? metal::fast::exp2(m - new_m) : 0.0f;
    const float p0 = metal::fast::exp2(d0 - new_m);
    const float p1 = metal::fast::exp2(d1 - new_m);
    const float p2 = metal::fast::exp2(d2 - new_m);
    const float p3 = metal::fast::exp2(d3 - new_m);
    l = metal::fma(l, alpha, (p0 + p1) + (p2 + p3));
    m = new_m;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        acca[b] *= alpha;
        accb[b] *= alpha;
    }
    qsa_tq4_vacc_tok_nt(vc0 +   0ul, float4(__builtin_nontemporal_load(vs4 + 0)) * p0, acca, accb);
    qsa_tq4_vacc_tok_nt(vc0 + 128ul, float4(__builtin_nontemporal_load(vs4 + 1)) * p1, acca, accb);
    qsa_tq4_vacc_tok_nt(vc0 + 256ul, float4(__builtin_nontemporal_load(vs4 + 2)) * p2, acca, accb);
    qsa_tq4_vacc_tok_nt(vc0 + 384ul, float4(__builtin_nontemporal_load(vs4 + 3)) * p3, acca, accb);
}

static inline void qsa_tq4_step1_tail_nt(
    const device uchar* kcp,
    const device half4* ksp,
    const device uchar* vcp,
    const device half4* vsp,
    const thread float (&qa)[4],
    const thread float (&qb)[4],
    thread float (&acca)[4],
    thread float (&accb)[4],
    thread float& m,
    thread float& l)
{
    const float dot = metal::simd_sum(qsa_tq4_kdot_tok_nt(kcp, float4(__builtin_nontemporal_load(ksp)), qa, qb));
    const bool has_m = (l > 0.0f);
    const float new_m = has_m ? metal::max(m, dot) : dot;
    const float alpha = has_m ? metal::fast::exp2(m - new_m) : 0.0f;
    const float pr = metal::fast::exp2(dot - new_m);
    l = metal::fma(l, alpha, pr);
    m = new_m;

    #pragma unroll
    for (int b = 0; b < 4; ++b) {
        acca[b] *= alpha;
        accb[b] *= alpha;
    }
    qsa_tq4_vacc_tok_nt(vcp, float4(__builtin_nontemporal_load(vsp)) * pr, acca, accb);
}

[[max_total_threads_per_threadgroup(256)]]
kernel void qsa_tq4_attn_decode_nt(
    const device bfloat* q          [[buffer(0)]],
    const device uchar*  k_codes    [[buffer(1)]],
    const device half*   k_scales   [[buffer(2)]],
    const device uchar*  v_codes    [[buffer(3)]],
    const device half*   v_scales   [[buffer(4)]],
    const device int*    sel_blocks [[buffer(5)]],
    const device bfloat* gate       [[buffer(6)]],
    device bfloat*       out_direct [[buffer(7)]],
    device float*        part_o     [[buffer(8)]],
    device float*        part_m     [[buffer(9)]],
    device float*        part_l     [[buffer(10)]],
    constant QsaTq4AttnParams& p    [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr int D = 256;
    constexpr int NB = 4;
    constexpr int C_TOK = 128;
    constexpr int COMPRESS = 4;

    const uint kv_h = tgid.y;
    const uint q_sp = tgid.z;
    const uint q_idx = q_sp / p.splits;
    const uint sp    = q_sp % p.splits;
    if (kv_h >= 2u || q_idx >= p.l_q) {
        return;
    }
    const uint q_h = kv_h * 8u + sg;
    const float scale_log2 = p.scale * M_LOG2E_F;

    const device bfloat* qp = q + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D);
    float qa[NB], qb[NB], acca[NB], accb[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint g0 = uint(b) * 64u + lane * 2u;
        qa[b] = float(qp[g0]) * tq4_sign(g0);
        qb[b] = float(qp[g0 + 1u]) * tq4_sign(g0 + 1u);
        fwht_64_scaled(qa[b], qb[b], lane);
        qa[b] *= scale_log2;
        qb[b] *= scale_log2;
        acca[b] = 0.0f;
        accb[b] = 0.0f;
    }
    float m = -1e30f;
    float l = 0.0f;

    const device uchar* kc_head = k_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK) + ulong(lane);
    const device half4* ks_head = reinterpret_cast<const device half4*>(
        k_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB));
    const device uchar* vc_head = v_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK) + ulong(lane);
    const device half4* vs_head = reinterpret_cast<const device half4*>(
        v_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB));

    const int q_end = p.past_len + int(q_idx) + 1;
    const int complete_blks = q_end / COMPRESS;

    if (p.has_sparse == 0u) {
        const int b_start = (int(sp) * complete_blks) / int(p.splits);
        const int b_end   = ((int(sp) + 1) * complete_blks) / int(p.splits);
        const int tok_end = (sp + 1u == p.splits) ? q_end : (b_end * COMPRESS);
        int tok = b_start * COMPRESS;
        const device uchar* kc_p = kc_head + ulong(tok) * ulong(C_TOK);
        const device half4* ks_p = ks_head + ulong(tok);
        const device uchar* vc_p = vc_head + ulong(tok) * ulong(C_TOK);
        const device half4* vs_p = vs_head + ulong(tok);
        for (; tok + 4 <= tok_end; tok += 4, kc_p += 512ul, ks_p += 4ul, vc_p += 512ul, vs_p += 4ul) {
            qsa_tq4_step4_branchless_nt(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
        }
        for (; tok < tok_end; ++tok, kc_p += 128ul, ks_p += 1ul, vc_p += 128ul, vs_p += 1ul) {
            qsa_tq4_step1_tail_nt(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
        }
    } else {
        const ulong blk_base = ulong(q_idx) * ulong(p.k_sel);
        const int b_start = (int(sp) * p.k_sel) / int(p.splits);
        const int b_end   = ((int(sp) + 1) * p.k_sel) / int(p.splits);
        for (int bi = b_start; bi < b_end; ++bi) {
            const int blk = sel_blocks[blk_base + ulong(bi)];
            if (blk >= 0 && blk < complete_blks) {
                const ulong tok0 = ulong(blk) * 4ul;
                qsa_tq4_step4_branchless_nt(
                    kc_head + tok0 * ulong(C_TOK),
                    ks_head + tok0,
                    vc_head + tok0 * ulong(C_TOK),
                    vs_head + tok0,
                    qa, qb, acca, accb, m, l);
            }
        }
        if (sp + 1u == p.splits) {
            const int tail_start = complete_blks * COMPRESS;
            const device uchar* kc_p = kc_head + ulong(tail_start) * ulong(C_TOK);
            const device half4* ks_p = ks_head + ulong(tail_start);
            const device uchar* vc_p = vc_head + ulong(tail_start) * ulong(C_TOK);
            const device half4* vs_p = vs_head + ulong(tail_start);
            for (int tok = tail_start; tok < q_end; ++tok, kc_p += 128ul, ks_p += 1ul, vc_p += 128ul, vs_p += 1ul) {
                qsa_tq4_step1_tail_nt(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
            }
        }
    }

    if (p.splits == 1u) {
        const float inv_l = (l > 0.0f) ? (1.0f / l) : 0.0f;
        const ulong gate_base = (ulong(q_idx) * 16ul + ulong(q_h)) * ulong(D);
        device bfloat* op = (p.has_gate != 0u)
            ? (out_direct + gate_base)
            : (out_direct + (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(D));
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            float a = acca[b] * inv_l;
            float bv = accb[b] * inv_l;
            fwht_64_scaled(a, bv, lane);
            const uint g0 = uint(b) * 64u + lane * 2u;
            float oa = a * tq4_sign(g0);
            float ob = bv * tq4_sign(g0 + 1u);
            if (p.has_gate != 0u) {
                oa *= pups_sigmoid_f32(float(gate[gate_base + ulong(g0)]));
                ob *= pups_sigmoid_f32(float(gate[gate_base + ulong(g0 + 1u)]));
            }
            op[g0]      = bfloat(oa);
            op[g0 + 1u] = bfloat(ob);
        }
    } else {
        const ulong slot = (ulong(q_h) * ulong(p.l_q) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
        device float* po = part_o + slot * ulong(D);
        #pragma unroll
        for (int b = 0; b < NB; ++b) {
            const uint g0 = uint(b) * 64u + lane * 2u;
            po[g0]      = acca[b];
            po[g0 + 1u] = accb[b];
        }
        if (lane == 0u) {
            part_m[slot] = (l > 0.0f) ? m : -INFINITY;
            part_l[slot] = l;
        }
    }
}
