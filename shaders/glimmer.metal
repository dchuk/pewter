// =============================================================================
// glimmer.metal — Muse Glimmer 1.5-30B + DFlash-2 (block_size=16) Metal Kernels
// Target: Apple Silicon Metal 3.1 / 3.2 (G13 / M1 Pro and newer, <= 12 KB SRAM)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_atomic>
using namespace metal;

#ifndef GLIMMER_COMMON_HELPERS_H
#define GLIMMER_COMMON_HELPERS_H

static inline float glimmer_sigmoid_f32(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

static inline float glimmer_silu_f32(float x) {
    return x * glimmer_sigmoid_f32(x);
}

static inline half glimmer_to_half_clamped(float v) {
    return half(metal::clamp(v, -65504.0f, 65504.0f));
}

static inline float4 glimmer_bf4_u2_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u));
}

static inline half4 glimmer_bf4_u2_to_h4_fast(uint2 u2) {
    return half4(
        half(as_type<float>(u2.x << 16)),
        half(as_type<float>(u2.x & 0xFFFF0000u)),
        half(as_type<float>(u2.y << 16)),
        half(as_type<float>(u2.y & 0xFFFF0000u)));
}

static inline float4 glimmer_load_bf4_f32(const device bfloat* ptr) {
    const ushort4 u = ushort4(*reinterpret_cast<const device packed_ushort4*>(ptr));
    return float4(
        float(as_type<bfloat>(u.x)),
        float(as_type<bfloat>(u.y)),
        float(as_type<bfloat>(u.z)),
        float(as_type<bfloat>(u.w)));
}

static inline half4 glimmer_load_bf4_h4(const device bfloat* ptr) {
    const ushort4 u = ushort4(*reinterpret_cast<const device packed_ushort4*>(ptr));
    return half4(
        glimmer_to_half_clamped(float(as_type<bfloat>(u.x))),
        glimmer_to_half_clamped(float(as_type<bfloat>(u.y))),
        glimmer_to_half_clamped(float(as_type<bfloat>(u.z))),
        glimmer_to_half_clamped(float(as_type<bfloat>(u.w))));
}

static inline void glimmer_store_bf4_f32(device bfloat* dst, float4 v) {
    *reinterpret_cast<device packed_ushort4*>(dst) = packed_ushort4(
        as_type<ushort>(bfloat(v.x)),
        as_type<ushort>(bfloat(v.y)),
        as_type<ushort>(bfloat(v.z)),
        as_type<ushort>(bfloat(v.w)));
}

// Bit-level NaN / finite checks (safe under -ffast-math / -ffinite-math-only).
static inline bool glimmer_is_nan_f32(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

static inline bool glimmer_is_finite_f32(float x) {
    return (as_type<uint>(x) & 0x7F800000u) != 0x7F800000u;
}

// Exact NaN-aware, lowest-index-wins argmax comparator (matches common.metal).
static inline bool glimmer_argmax_better(float cur_v, uint cur_i, float best_v, uint best_i) {
    if (cur_i == 0xFFFFFFFFu) {
        return false;
    }
    if (best_i == 0xFFFFFFFFu) {
        return true;
    }
    const bool cur_nan  = glimmer_is_nan_f32(cur_v);
    const bool best_nan = glimmer_is_nan_f32(best_v);
    if (cur_nan) {
        return (!best_nan) || (cur_i < best_i);
    }
    if (best_nan) {
        return false;
    }
    return (cur_v > best_v) || ((cur_v == best_v) && (cur_i < best_i));
}

// Strict descending top-k comparator: finite/inf descending, lowest index wins ties, NaN last.
static inline bool glimmer_topk_better(float cur_v, uint cur_i, float best_v, uint best_i) {
    if (cur_i == 0xFFFFFFFFu) {
        return false;
    }
    if (best_i == 0xFFFFFFFFu) {
        return true;
    }
    const bool cur_nan  = glimmer_is_nan_f32(cur_v);
    const bool best_nan = glimmer_is_nan_f32(best_v);
    if (cur_nan) {
        return best_nan && (cur_i < best_i);
    }
    if (best_nan) {
        return true;
    }
    return (cur_v > best_v) || ((cur_v == best_v) && (cur_i < best_i));
}

// Apply NORM (interleaved consecutive pairs 2i, 2i+1) or NeoX (split-half i, i+64)
// RoPE in-register across a 32-lane simdgroup holding head_dim=128 as:
//   v0 = x[lane], v1 = x[lane + 32], v2 = x[lane + 64], v3 = x[lane + 96].
static inline void glimmer_apply_rope_128(
    thread float& v0,
    thread float& v1,
    thread float& v2,
    thread float& v3,
    float pos_f,
    float neg_log2_step,
    uint  rope_mode, // 0 = NoPE, 1 = NORM (interleaved), 2 = NeoX (split-half)
    uint  lane)
{
    if (rope_mode == 1u) {
        // LLAMA_ROPE_TYPE_NORM: consecutive pairs (2i, 2i+1), i in 0..63
        const uint p0 = lane >> 1;
        const bool odd = (lane & 1u) != 0u;

        const float a0 = pos_f * metal::precise::exp2(float(p0) * neg_log2_step);
        const float a1 = pos_f * metal::precise::exp2(float(p0 + 16u) * neg_log2_step);
        const float a2 = pos_f * metal::precise::exp2(float(p0 + 32u) * neg_log2_step);
        const float a3 = pos_f * metal::precise::exp2(float(p0 + 48u) * neg_log2_step);

        const float c0 = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
        const float c1 = metal::precise::cos(a1), s1 = metal::precise::sin(a1);
        const float c2 = metal::precise::cos(a2), s2 = metal::precise::sin(a2);
        const float c3 = metal::precise::cos(a3), s3 = metal::precise::sin(a3);

        const float q0 = metal::simd_shuffle_xor(v0, ushort(1));
        const float q1 = metal::simd_shuffle_xor(v1, ushort(1));
        const float q2 = metal::simd_shuffle_xor(v2, ushort(1));
        const float q3 = metal::simd_shuffle_xor(v3, ushort(1));

        v0 = odd ? (q0 * s0 + v0 * c0) : (v0 * c0 - q0 * s0);
        v1 = odd ? (q1 * s1 + v1 * c1) : (v1 * c1 - q1 * s1);
        v2 = odd ? (q2 * s2 + v2 * c2) : (v2 * c2 - q2 * s2);
        v3 = odd ? (q3 * s3 + v3 * c3) : (v3 * c3 - q3 * s3);
    } else if (rope_mode == 2u) {
        // LLAMA_ROPE_TYPE_NEOX: split-half pairs (i, i+64), i in 0..63
        const float a0 = pos_f * metal::precise::exp2(float(lane) * neg_log2_step);
        const float a1 = pos_f * metal::precise::exp2(float(lane + 32u) * neg_log2_step);
        const float c0 = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
        const float c1 = metal::precise::cos(a1), s1 = metal::precise::sin(a1);

        const float n0 = v0 * c0 - v2 * s0;
        const float n2 = v0 * s0 + v2 * c0;
        const float n1 = v1 * c1 - v3 * s1;
        const float n3 = v1 * s1 + v3 * c1;
        v0 = n0;
        v1 = n1;
        v2 = n2;
        v3 = n3;
    }
}

// Apply NORM (interleaved pairs 2i, 2i+1) or NeoX (split-half i, i+64) RoPE
// in-register across a 32-lane simdgroup where lane holds 4 CONSECUTIVE dims:
//   v = (x[4*lane + 0], x[4*lane + 1], x[4*lane + 2], x[4*lane + 3]).
// For NORM (mode=1), each lane holds 2 complete pairs -> ZERO shuffles & 2x fewer trig ops!
static inline void glimmer_apply_rope_128_vec4(
    thread float4& v,
    float pos_f,
    float neg_log2_step,
    uint  rope_mode, // 0 = NoPE, 1 = NORM (interleaved), 2 = NeoX (split-half)
    uint  lane)
{
    if (rope_mode == 1u) {
        const uint p0 = lane * 2u;
        const float a0 = pos_f * metal::precise::exp2(float(p0) * neg_log2_step);
        const float a1 = pos_f * metal::precise::exp2(float(p0 + 1u) * neg_log2_step);
        float c0, c1;
        const float s0 = metal::precise::sincos(a0, c0);
        const float s1 = metal::precise::sincos(a1, c1);
        v = float4(
            v.x * c0 - v.y * s0,
            v.x * s0 + v.y * c0,
            v.z * c1 - v.w * s1,
            v.z * s1 + v.w * c1);
    } else if (rope_mode == 2u) {
        const uint p0 = (lane & 15u) * 4u;
        const bool hi = (lane >= 16u);
        const float a0 = pos_f * metal::precise::exp2(float(p0 + 0u) * neg_log2_step);
        const float a1 = pos_f * metal::precise::exp2(float(p0 + 1u) * neg_log2_step);
        const float a2 = pos_f * metal::precise::exp2(float(p0 + 2u) * neg_log2_step);
        const float a3 = pos_f * metal::precise::exp2(float(p0 + 3u) * neg_log2_step);
        float c0, c1, c2, c3;
        const float s0 = metal::precise::sincos(a0, c0);
        const float s1 = metal::precise::sincos(a1, c1);
        const float s2 = metal::precise::sincos(a2, c2);
        const float s3 = metal::precise::sincos(a3, c3);
        const float q0 = metal::simd_shuffle_xor(v.x, ushort(16));
        const float q1 = metal::simd_shuffle_xor(v.y, ushort(16));
        const float q2 = metal::simd_shuffle_xor(v.z, ushort(16));
        const float q3 = metal::simd_shuffle_xor(v.w, ushort(16));
        v.x = hi ? (q0 * s0 + v.x * c0) : (v.x * c0 - q0 * s0);
        v.y = hi ? (q1 * s1 + v.y * c1) : (v.y * c1 - q1 * s1);
        v.z = hi ? (q2 * s2 + v.z * c2) : (v.z * c2 - q2 * s2);
        v.w = hi ? (q3 * s3 + v.w * c3) : (v.w * c3 - q3 * s3);
    }
}

// -----------------------------------------------------------------------------
// Block-H64 TurboQuant 4-bit KV Helpers (Exact Lloyd-Max Centroids + FWHT-64)
// Exact 16-centroid codebook matching Pack-of-Pups TQ4 (`shaders/common.metal`).
// -----------------------------------------------------------------------------

constant float kTq4Centroids[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

static inline float glimmer_tq4_sign(uint g) {
    uint h = g * 0x9E3779B9u + 0x7F4A7C15u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

static inline uchar glimmer_tq4_quantize_scalar(float w) {
    const float a = metal::abs(w);
    const uint mag = uint(a >= 0.2582217f) + uint(a >= 0.5224037f) + uint(a >= 0.7995498f)
                   + uint(a >= 1.0992858f) + uint(a >= 1.4371388f) + uint(a >= 1.8435318f)
                   + uint(a >= 2.4008034f);
    return uchar((w >= 0.0f) ? (8u + mag) : (7u - mag));
}

// Orthonormal involutory 64-dim Walsh-Hadamard transform: H_64 = (1/8) * H_{2^6}.
static inline void glimmer_fwht_64_scaled(thread float& a, thread float& b, uint lane) {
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

// Zero-shuffle NORM/NeoX RoPE for block-64 pair layout across 32 lanes:
//   (a0, b0) = (x[2*lane], x[2*lane + 1]), (a1, b1) = (x[64 + 2*lane], x[64 + 2*lane + 1]).
static inline void glimmer_apply_rope_128_blk64(
    thread float& a0,
    thread float& b0,
    thread float& a1,
    thread float& b1,
    float pos_f,
    float neg_log2_step,
    uint  rope_mode,
    uint  lane)
{
    if (rope_mode == 1u) {
        const float ang0 = pos_f * metal::precise::exp2(float(lane) * neg_log2_step);
        const float ang1 = pos_f * metal::precise::exp2(float(lane + 32u) * neg_log2_step);
        float c0, c1;
        const float s0 = metal::precise::sincos(ang0, c0);
        const float s1 = metal::precise::sincos(ang1, c1);
        const float na0 = a0 * c0 - b0 * s0;
        const float nb0 = a0 * s0 + b0 * c0;
        const float na1 = a1 * c1 - b1 * s1;
        const float nb1 = a1 * s1 + b1 * c1;
        a0 = na0; b0 = nb0;
        a1 = na1; b1 = nb1;
    } else if (rope_mode == 2u) {
        const float ang0 = pos_f * metal::precise::exp2(float(lane * 2u) * neg_log2_step);
        const float ang1 = pos_f * metal::precise::exp2(float(lane * 2u + 1u) * neg_log2_step);
        float c0, c1;
        const float s0 = metal::precise::sincos(ang0, c0);
        const float s1 = metal::precise::sincos(ang1, c1);
        const float na0 = a0 * c0 - a1 * s0;
        const float na1 = a0 * s0 + a1 * c0;
        const float nb0 = b0 * c1 - b1 * s1;
        const float nb1 = b0 * s1 + b1 * c1;
        a0 = na0; a1 = na1;
        b0 = nb0; b1 = nb1;
    }
}

#endif // GLIMMER_COMMON_HELPERS_H

// =============================================================================
// 1. glimmer_rmsnorm: Weightless (embd_norm) or F32-Weighted RMSNorm
// =============================================================================
// Supports any T, any D (e.g. 6656), custom eps (e.g. 1e-5f), and in-place out == x.
// Vectorized 128-bit uint4 (8 BF16) / 64-bit packed_ushort4 register-cached single-pass
// + single-barrier 8-SG simd_sum reduction!
// Grid:  threadgroups = (T, 1, 1), threadsPerThreadgroup = (256, 1, 1)

struct GlimmerRmsNormParams {
    uint  T;
    uint  D;
    uint  has_weight; // 0 -> weightless (embd_norm); 1 -> multiply by F32 w[D]
    float eps;        // e.g. 1e-5f
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_rmsnorm(
    const device bfloat* x          [[buffer(0)]], // [T, D]
    const device float*  w          [[buffer(1)]], // [D] F32 (unused if has_weight == 0)
    device bfloat*       out        [[buffer(2)]], // [T, D] (may alias x)
    constant GlimmerRmsNormParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (tg_id >= p.T) {
        return;
    }
    const ulong base = ulong(tg_id) * ulong(p.D);
    threadgroup float sg_ss[8];

    // Fast path 1: 128-bit uint4 (8 BF16/load) single-pass register-cached (covers D=6656!)
    if ((p.D & 7u) == 0u && p.D <= 8192u &&
        ((reinterpret_cast<ulong>(x + base) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(out + base) & 15ul) == 0ul)) {
        const uint n8 = p.D >> 3;
        const device uint4* x8 = reinterpret_cast<const device uint4*>(x + base);
        device uint4* o8 = reinterpret_cast<device uint4*>(out + base);

        uint4 cache[4];
        float ss = 0.0f;
        uint cnt = 0u;
        for (uint c8 = tid; c8 < n8; c8 += 256u) {
            const uint4 u = x8[c8];
            cache[cnt++] = u;
            const float4 v0 = glimmer_bf4_u2_to_f4(u.xy);
            const float4 v1 = glimmer_bf4_u2_to_f4(u.zw);
            ss = metal::fma(v0.x, v0.x, metal::fma(v0.y, v0.y, metal::fma(v0.z, v0.z, metal::fma(v0.w, v0.w, ss))));
            ss = metal::fma(v1.x, v1.x, metal::fma(v1.y, v1.y, metal::fma(v1.z, v1.z, metal::fma(v1.w, v1.w, ss))));
        }
        ss = metal::simd_sum(ss);
        if (lane == 0u) {
            sg_ss[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_ss  = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
        const float inv_rms = metal::precise::rsqrt(tot_ss / float(p.D) + p.eps);

        const device packed_float4* w4 = reinterpret_cast<const device packed_float4*>(w);
        uint idx = 0u;
        for (uint c8 = tid; c8 < n8; c8 += 256u) {
            const uint4 u = cache[idx++];
            float4 r0 = glimmer_bf4_u2_to_f4(u.xy) * inv_rms;
            float4 r1 = glimmer_bf4_u2_to_f4(u.zw) * inv_rms;
            if (p.has_weight != 0u) {
                r0 *= float4(w4[c8 * 2u + 0u]);
                r1 *= float4(w4[c8 * 2u + 1u]);
            }
            const ushort4 b0 = ushort4(
                as_type<ushort>(bfloat(r0.x)), as_type<ushort>(bfloat(r0.y)),
                as_type<ushort>(bfloat(r0.z)), as_type<ushort>(bfloat(r0.w)));
            const ushort4 b1 = ushort4(
                as_type<ushort>(bfloat(r1.x)), as_type<ushort>(bfloat(r1.y)),
                as_type<ushort>(bfloat(r1.z)), as_type<ushort>(bfloat(r1.w)));
            o8[c8] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
        }
        return;
    }

    // Fast path 2: 64-bit packed_ushort4 (4 BF16/load) for any 4-multiple D <= 8192
    if ((p.D & 3u) == 0u && p.D <= 8192u) {
        const uint n4 = p.D >> 2;
        const device packed_ushort4* x4 = reinterpret_cast<const device packed_ushort4*>(x + base);
        device packed_ushort4* o4 = reinterpret_cast<device packed_ushort4*>(out + base);

        ushort4 cache[8];
        float ss = 0.0f;
        uint cnt = 0u;
        for (uint c4 = tid; c4 < n4; c4 += 256u) {
            const ushort4 u = ushort4(x4[c4]);
            cache[cnt++] = u;
            const float4 v = float4(
                float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)),
                float(as_type<bfloat>(u.z)), float(as_type<bfloat>(u.w)));
            ss = metal::fma(v.x, v.x, metal::fma(v.y, v.y, metal::fma(v.z, v.z, metal::fma(v.w, v.w, ss))));
        }
        ss = metal::simd_sum(ss);
        if (lane == 0u) {
            sg_ss[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_ss  = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
        const float inv_rms = metal::precise::rsqrt(tot_ss / float(p.D) + p.eps);

        const device packed_float4* w4 = reinterpret_cast<const device packed_float4*>(w);
        uint idx = 0u;
        for (uint c4 = tid; c4 < n4; c4 += 256u) {
            const ushort4 u = cache[idx++];
            float4 r = float4(
                float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)),
                float(as_type<bfloat>(u.z)), float(as_type<bfloat>(u.w))) * inv_rms;
            if (p.has_weight != 0u) {
                r *= float4(w4[c4]);
            }
            o4[c4] = packed_ushort4(
                as_type<ushort>(bfloat(r.x)), as_type<ushort>(bfloat(r.y)),
                as_type<ushort>(bfloat(r.z)), as_type<ushort>(bfloat(r.w)));
        }
        return;
    }

    // Generic fallback for arbitrary D (including non-multiple-of-4 or D > 8192)
    float ss = 0.0f;
    for (uint c = tid; c < p.D; c += 256u) {
        const float v = float(x[base + ulong(c)]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (lane == 0u) {
        sg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_ss  = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
    const float inv_rms = metal::precise::rsqrt(tot_ss / float(p.D) + p.eps);
    if (p.has_weight != 0u) {
        for (uint c = tid; c < p.D; c += 256u) {
            const float v = float(x[base + ulong(c)]);
            out[base + ulong(c)] = bfloat((v * inv_rms) * w[c]);
        }
    } else {
        for (uint c = tid; c < p.D; c += 256u) {
            const float v = float(x[base + ulong(c)]);
            out[base + ulong(c)] = bfloat(v * inv_rms);
        }
    }
}

// =============================================================================
// 2. glimmer_post_norm_add: Fused h[t, d] += RMSNorm(sub[t, d], w_f32[d], eps)
// =============================================================================
// Used for post_attention_norm and post_ffw_norm (eps = 1e-8f) in-place on h.
// Vectorized 128-bit uint4 (8 BF16) / 64-bit packed_ushort4 register-cached single-pass
// + single-barrier 8-SG simd_sum reduction!
// Grid:  threadgroups = (T, 1, 1), threadsPerThreadgroup = (256, 1, 1)

struct GlimmerPostNormAddParams {
    uint  T;
    uint  D;   // 6656
    float eps; // 1e-8f
    uint  pad;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_post_norm_add(
    device bfloat*       h              [[buffer(0)]], // [T, D] updated in-place
    const device bfloat* sub            [[buffer(1)]], // [T, D] sublayer output
    const device float*  w              [[buffer(2)]], // [D] F32 norm weight
    constant GlimmerPostNormAddParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (tg_id >= p.T) {
        return;
    }
    const ulong base = ulong(tg_id) * ulong(p.D);
    threadgroup float sg_ss[8];

    // Fast path 1: 128-bit uint4 (8 BF16/load) single-pass register-cached (covers D=6656!)
    if ((p.D & 7u) == 0u && p.D <= 8192u &&
        ((reinterpret_cast<ulong>(h + base) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(sub + base) & 15ul) == 0ul)) {
        const uint n8 = p.D >> 3;
        device uint4* h8 = reinterpret_cast<device uint4*>(h + base);
        const device uint4* s8 = reinterpret_cast<const device uint4*>(sub + base);
        const device packed_float4* w4 = reinterpret_cast<const device packed_float4*>(w);

        uint4 cache[4];
        float ss = 0.0f;
        uint cnt = 0u;
        for (uint c8 = tid; c8 < n8; c8 += 256u) {
            const uint4 u = s8[c8];
            cache[cnt++] = u;
            const float4 v0 = glimmer_bf4_u2_to_f4(u.xy);
            const float4 v1 = glimmer_bf4_u2_to_f4(u.zw);
            ss = metal::fma(v0.x, v0.x, metal::fma(v0.y, v0.y, metal::fma(v0.z, v0.z, metal::fma(v0.w, v0.w, ss))));
            ss = metal::fma(v1.x, v1.x, metal::fma(v1.y, v1.y, metal::fma(v1.z, v1.z, metal::fma(v1.w, v1.w, ss))));
        }
        ss = metal::simd_sum(ss);
        if (lane == 0u) {
            sg_ss[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_ss  = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
        const float inv_rms = metal::precise::rsqrt(tot_ss / float(p.D) + p.eps);

        uint idx = 0u;
        for (uint c8 = tid; c8 < n8; c8 += 256u) {
            const uint4 u  = cache[idx++];
            const uint4 hu = h8[c8];
            const float4 r0 = glimmer_bf4_u2_to_f4(hu.xy) + (glimmer_bf4_u2_to_f4(u.xy) * inv_rms) * float4(w4[c8 * 2u + 0u]);
            const float4 r1 = glimmer_bf4_u2_to_f4(hu.zw) + (glimmer_bf4_u2_to_f4(u.zw) * inv_rms) * float4(w4[c8 * 2u + 1u]);
            const ushort4 b0 = ushort4(
                as_type<ushort>(bfloat(r0.x)), as_type<ushort>(bfloat(r0.y)),
                as_type<ushort>(bfloat(r0.z)), as_type<ushort>(bfloat(r0.w)));
            const ushort4 b1 = ushort4(
                as_type<ushort>(bfloat(r1.x)), as_type<ushort>(bfloat(r1.y)),
                as_type<ushort>(bfloat(r1.z)), as_type<ushort>(bfloat(r1.w)));
            h8[c8] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
        }
        return;
    }

    // Fast path 2: 64-bit packed_ushort4 (4 BF16/load) for any 4-multiple D <= 8192
    if ((p.D & 3u) == 0u && p.D <= 8192u) {
        const uint n4 = p.D >> 2;
        device packed_ushort4* h4 = reinterpret_cast<device packed_ushort4*>(h + base);
        const device packed_ushort4* s4 = reinterpret_cast<const device packed_ushort4*>(sub + base);
        const device packed_float4* w4 = reinterpret_cast<const device packed_float4*>(w);

        ushort4 cache[8];
        float ss = 0.0f;
        uint cnt = 0u;
        for (uint c4 = tid; c4 < n4; c4 += 256u) {
            const ushort4 u = ushort4(s4[c4]);
            cache[cnt++] = u;
            const float4 v = float4(
                float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)),
                float(as_type<bfloat>(u.z)), float(as_type<bfloat>(u.w)));
            ss = metal::fma(v.x, v.x, metal::fma(v.y, v.y, metal::fma(v.z, v.z, metal::fma(v.w, v.w, ss))));
        }
        ss = metal::simd_sum(ss);
        if (lane == 0u) {
            sg_ss[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_ss  = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
        const float inv_rms = metal::precise::rsqrt(tot_ss / float(p.D) + p.eps);

        uint idx = 0u;
        for (uint c4 = tid; c4 < n4; c4 += 256u) {
            const ushort4 u  = cache[idx++];
            const ushort4 hu = ushort4(h4[c4]);
            const float4 sv = float4(
                float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)),
                float(as_type<bfloat>(u.z)), float(as_type<bfloat>(u.w)));
            const float4 hv = float4(
                float(as_type<bfloat>(hu.x)), float(as_type<bfloat>(hu.y)),
                float(as_type<bfloat>(hu.z)), float(as_type<bfloat>(hu.w)));
            const float4 r = hv + (sv * inv_rms) * float4(w4[c4]);
            h4[c4] = packed_ushort4(
                as_type<ushort>(bfloat(r.x)), as_type<ushort>(bfloat(r.y)),
                as_type<ushort>(bfloat(r.z)), as_type<ushort>(bfloat(r.w)));
        }
        return;
    }

    // Generic fallback
    float ss = 0.0f;
    for (uint c = tid; c < p.D; c += 256u) {
        const float v = float(sub[base + ulong(c)]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (lane == 0u) {
        sg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_ss  = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
    const float inv_rms = metal::precise::rsqrt(tot_ss / float(p.D) + p.eps);
    for (uint c = tid; c < p.D; c += 256u) {
        const ulong idx = base + ulong(c);
        const float normed = (float(sub[idx]) * inv_rms) * w[c];
        h[idx] = bfloat(float(h[idx]) + normed);
    }
}

// =============================================================================
// 2b. glimmer_post_norm_add_prenorm:
//     Fused h[t, d] += RMSNorm(sub[t, d], w_post[d], eps_post)
//       -> optional inline BF16 DFlash-2 tap write (eliminates mid-pass blit!)
//       -> optional x_norm[t, d] = RMSNorm(bfloat(h[t, d]), w_next[d], eps_next)
//     100% bit-exact with separate glimmer_post_norm_add + blit + glimmer_rmsnorm!
// =============================================================================
// Grid:  threadgroups = (T, 1, 1), threadsPerThreadgroup = (256, 1, 1)

struct GlimmerPostNormAddPreNormParams {
    uint  T;
    uint  D;               // 6656
    float eps_post;        // 1e-8f
    float eps_next;        // 1e-5f
    uint  next_norm_mode;  // 0 = skip next norm, 1 = all rows -> x_norm[tg_id], 2 = last row only -> x_norm[0]
    uint  write_tap;       // 0 = skip tap write, 1 = write BF16 h to tap_dst
    uint  tap_row_stride;  // element stride per token row in tap_dst (e.g. 5 * D)
    uint  tap_slot_offset; // element offset for tap slot (e.g. slot * D)
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_post_norm_add_prenorm(
    device bfloat*       h         [[buffer(0)]], // [T, D] updated in-place
    const device bfloat* sub       [[buffer(1)]], // [T, D] sublayer output
    const device float*  w_post    [[buffer(2)]], // [D] F32 post-norm weight
    const device float*  w_next    [[buffer(3)]], // [D] F32 next pre-norm weight (unused if next_norm_mode == 0)
    device bfloat*       x_norm    [[buffer(4)]], // [T, D] or [1, D] output (unused if next_norm_mode == 0)
    device bfloat*       tap_dst   [[buffer(5)]], // [T, 5 * D] optional tap destination (unused if write_tap == 0)
    constant GlimmerPostNormAddPreNormParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (tg_id >= p.T) {
        return;
    }
    const ulong base     = ulong(tg_id) * ulong(p.D);
    const bool  do_next  = (p.next_norm_mode == 1u) || (p.next_norm_mode == 2u && (tg_id + 1u == p.T));
    const ulong out_base = (p.next_norm_mode == 2u) ? 0ul : base;
    const ulong tap_base = ulong(tg_id) * ulong(p.tap_row_stride) + ulong(p.tap_slot_offset);

    // Separate TG reduction arrays prevent any WAR hazard between Barrier 1 and Barrier 2.
    threadgroup float sg_ss_post[8];
    threadgroup float sg_ss_next[8];

    // Fast path 1: 128-bit uint4 (8 BF16/load) register-cached single-dispatch (covers D=6656!)
    if ((p.D & 7u) == 0u && p.D <= 8192u &&
        ((reinterpret_cast<ulong>(h + base) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(sub + base) & 15ul) == 0ul) &&
        (!do_next || ((reinterpret_cast<ulong>(x_norm + out_base) & 15ul) == 0ul)) &&
        (p.write_tap == 0u || ((reinterpret_cast<ulong>(tap_dst + tap_base) & 15ul) == 0ul))) {
        const uint n8 = p.D >> 3;
        device uint4* h8 = reinterpret_cast<device uint4*>(h + base);
        const device uint4* s8 = reinterpret_cast<const device uint4*>(sub + base);
        const device packed_float4* w_post4 = reinterpret_cast<const device packed_float4*>(w_post);
        device uint4* tap8 = (p.write_tap != 0u)
            ? reinterpret_cast<device uint4*>(tap_dst + tap_base)
            : nullptr;

        uint4 cache[4];
        float ss = 0.0f;
        uint cnt = 0u;
        for (uint c8 = tid; c8 < n8; c8 += 256u) {
            const uint4 u = s8[c8];
            cache[cnt++] = u;
            const float4 v0 = glimmer_bf4_u2_to_f4(u.xy);
            const float4 v1 = glimmer_bf4_u2_to_f4(u.zw);
            ss = metal::fma(v0.x, v0.x, metal::fma(v0.y, v0.y, metal::fma(v0.z, v0.z, metal::fma(v0.w, v0.w, ss))));
            ss = metal::fma(v1.x, v1.x, metal::fma(v1.y, v1.y, metal::fma(v1.z, v1.z, metal::fma(v1.w, v1.w, ss))));
        }
        ss = metal::simd_sum(ss);
        if (lane == 0u) {
            sg_ss_post[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_ss       = metal::simd_sum((lane < 8u) ? sg_ss_post[lane] : 0.0f);
        const float inv_rms_post = metal::precise::rsqrt(tot_ss / float(p.D) + p.eps_post);

        float ss_next = 0.0f;
        uint idx = 0u;
        for (uint c8 = tid; c8 < n8; c8 += 256u) {
            const uint4 u  = cache[idx];
            const uint4 hu = h8[c8];
            const float4 r0 = glimmer_bf4_u2_to_f4(hu.xy) + (glimmer_bf4_u2_to_f4(u.xy) * inv_rms_post) * float4(w_post4[c8 * 2u + 0u]);
            const float4 r1 = glimmer_bf4_u2_to_f4(hu.zw) + (glimmer_bf4_u2_to_f4(u.zw) * inv_rms_post) * float4(w_post4[c8 * 2u + 1u]);
            const ushort4 b0 = ushort4(
                as_type<ushort>(bfloat(r0.x)), as_type<ushort>(bfloat(r0.y)),
                as_type<ushort>(bfloat(r0.z)), as_type<ushort>(bfloat(r0.w)));
            const ushort4 b1 = ushort4(
                as_type<ushort>(bfloat(r1.x)), as_type<ushort>(bfloat(r1.y)),
                as_type<ushort>(bfloat(r1.z)), as_type<ushort>(bfloat(r1.w)));
            const uint4 h_out = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
            h8[c8] = h_out;
            if (p.write_tap != 0u) {
                tap8[c8] = h_out;
            }
            if (do_next) {
                cache[idx] = h_out;
                const float4 v0 = glimmer_bf4_u2_to_f4(h_out.xy);
                const float4 v1 = glimmer_bf4_u2_to_f4(h_out.zw);
                ss_next = metal::fma(v0.x, v0.x, metal::fma(v0.y, v0.y, metal::fma(v0.z, v0.z, metal::fma(v0.w, v0.w, ss_next))));
                ss_next = metal::fma(v1.x, v1.x, metal::fma(v1.y, v1.y, metal::fma(v1.z, v1.z, metal::fma(v1.w, v1.w, ss_next))));
            }
            idx++;
        }
        if (!do_next) {
            return;
        }
        ss_next = metal::simd_sum(ss_next);
        if (lane == 0u) {
            sg_ss_next[sg] = ss_next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_ss_next  = metal::simd_sum((lane < 8u) ? sg_ss_next[lane] : 0.0f);
        const float inv_rms_next = metal::precise::rsqrt(tot_ss_next / float(p.D) + p.eps_next);

        const device packed_float4* w_next4 = reinterpret_cast<const device packed_float4*>(w_next);
        device uint4* o8 = reinterpret_cast<device uint4*>(x_norm + out_base);
        idx = 0u;
        for (uint c8 = tid; c8 < n8; c8 += 256u) {
            const uint4 u = cache[idx++];
            const float4 nr0 = (glimmer_bf4_u2_to_f4(u.xy) * inv_rms_next) * float4(w_next4[c8 * 2u + 0u]);
            const float4 nr1 = (glimmer_bf4_u2_to_f4(u.zw) * inv_rms_next) * float4(w_next4[c8 * 2u + 1u]);
            const ushort4 nb0 = ushort4(
                as_type<ushort>(bfloat(nr0.x)), as_type<ushort>(bfloat(nr0.y)),
                as_type<ushort>(bfloat(nr0.z)), as_type<ushort>(bfloat(nr0.w)));
            const ushort4 nb1 = ushort4(
                as_type<ushort>(bfloat(nr1.x)), as_type<ushort>(bfloat(nr1.y)),
                as_type<ushort>(bfloat(nr1.z)), as_type<ushort>(bfloat(nr1.w)));
            o8[c8] = uint4(as_type<uint2>(nb0), as_type<uint2>(nb1));
        }
        return;
    }

    // Fast path 2: 64-bit packed_ushort4 (4 BF16/load) for any 4-multiple D <= 8192
    if ((p.D & 3u) == 0u && p.D <= 8192u) {
        const uint n4 = p.D >> 2;
        device packed_ushort4* h4 = reinterpret_cast<device packed_ushort4*>(h + base);
        const device packed_ushort4* s4 = reinterpret_cast<const device packed_ushort4*>(sub + base);
        const device packed_float4* w_post4 = reinterpret_cast<const device packed_float4*>(w_post);
        device packed_ushort4* tap4 = (p.write_tap != 0u)
            ? reinterpret_cast<device packed_ushort4*>(tap_dst + tap_base)
            : nullptr;

        ushort4 cache[8];
        float ss = 0.0f;
        uint cnt = 0u;
        for (uint c4 = tid; c4 < n4; c4 += 256u) {
            const ushort4 u = ushort4(s4[c4]);
            cache[cnt++] = u;
            const float4 v = float4(
                float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)),
                float(as_type<bfloat>(u.z)), float(as_type<bfloat>(u.w)));
            ss = metal::fma(v.x, v.x, metal::fma(v.y, v.y, metal::fma(v.z, v.z, metal::fma(v.w, v.w, ss))));
        }
        ss = metal::simd_sum(ss);
        if (lane == 0u) {
            sg_ss_post[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_ss       = metal::simd_sum((lane < 8u) ? sg_ss_post[lane] : 0.0f);
        const float inv_rms_post = metal::precise::rsqrt(tot_ss / float(p.D) + p.eps_post);

        float ss_next = 0.0f;
        uint idx = 0u;
        for (uint c4 = tid; c4 < n4; c4 += 256u) {
            const ushort4 u  = cache[idx];
            const ushort4 hu = ushort4(h4[c4]);
            const float4 sv = float4(
                float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)),
                float(as_type<bfloat>(u.z)), float(as_type<bfloat>(u.w)));
            const float4 hv = float4(
                float(as_type<bfloat>(hu.x)), float(as_type<bfloat>(hu.y)),
                float(as_type<bfloat>(hu.z)), float(as_type<bfloat>(hu.w)));
            const float4 r = hv + (sv * inv_rms_post) * float4(w_post4[c4]);
            const ushort4 h_out = ushort4(
                as_type<ushort>(bfloat(r.x)), as_type<ushort>(bfloat(r.y)),
                as_type<ushort>(bfloat(r.z)), as_type<ushort>(bfloat(r.w)));
            const packed_ushort4 hp = packed_ushort4(h_out.x, h_out.y, h_out.z, h_out.w);
            h4[c4] = hp;
            if (p.write_tap != 0u) {
                tap4[c4] = hp;
            }
            if (do_next) {
                cache[idx] = h_out;
                const float4 nv = float4(
                    float(as_type<bfloat>(h_out.x)), float(as_type<bfloat>(h_out.y)),
                    float(as_type<bfloat>(h_out.z)), float(as_type<bfloat>(h_out.w)));
                ss_next = metal::fma(nv.x, nv.x, metal::fma(nv.y, nv.y, metal::fma(nv.z, nv.z, metal::fma(nv.w, nv.w, ss_next))));
            }
            idx++;
        }
        if (!do_next) {
            return;
        }
        ss_next = metal::simd_sum(ss_next);
        if (lane == 0u) {
            sg_ss_next[sg] = ss_next;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_ss_next  = metal::simd_sum((lane < 8u) ? sg_ss_next[lane] : 0.0f);
        const float inv_rms_next = metal::precise::rsqrt(tot_ss_next / float(p.D) + p.eps_next);

        const device packed_float4* w_next4 = reinterpret_cast<const device packed_float4*>(w_next);
        device packed_ushort4* o4 = reinterpret_cast<device packed_ushort4*>(x_norm + out_base);
        idx = 0u;
        for (uint c4 = tid; c4 < n4; c4 += 256u) {
            const ushort4 u = cache[idx++];
            const float4 nr = (float4(
                float(as_type<bfloat>(u.x)), float(as_type<bfloat>(u.y)),
                float(as_type<bfloat>(u.z)), float(as_type<bfloat>(u.w))) * inv_rms_next) * float4(w_next4[c4]);
            o4[c4] = packed_ushort4(
                as_type<ushort>(bfloat(nr.x)), as_type<ushort>(bfloat(nr.y)),
                as_type<ushort>(bfloat(nr.z)), as_type<ushort>(bfloat(nr.w)));
        }
        return;
    }

    // Generic fallback for arbitrary D
    float ss = 0.0f;
    for (uint c = tid; c < p.D; c += 256u) {
        const float v = float(sub[base + ulong(c)]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (lane == 0u) {
        sg_ss_post[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_ss       = metal::simd_sum((lane < 8u) ? sg_ss_post[lane] : 0.0f);
    const float inv_rms_post = metal::precise::rsqrt(tot_ss / float(p.D) + p.eps_post);
    float ss_next = 0.0f;
    for (uint c = tid; c < p.D; c += 256u) {
        const ulong idx = base + ulong(c);
        const float normed = (float(sub[idx]) * inv_rms_post) * w_post[c];
        const bfloat hb = bfloat(float(h[idx]) + normed);
        h[idx] = hb;
        if (p.write_tap != 0u) {
            tap_dst[tap_base + ulong(c)] = hb;
        }
        if (do_next) {
            const float hv = float(hb);
            ss_next = metal::fma(hv, hv, ss_next);
        }
    }
    if (!do_next) {
        return;
    }
    ss_next = metal::simd_sum(ss_next);
    if (lane == 0u) {
        sg_ss_next[sg] = ss_next;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_ss_next  = metal::simd_sum((lane < 8u) ? sg_ss_next[lane] : 0.0f);
    const float inv_rms_next = metal::precise::rsqrt(tot_ss_next / float(p.D) + p.eps_next);
    for (uint c = tid; c < p.D; c += 256u) {
        const float hv = float(h[base + ulong(c)]);
        x_norm[out_base + ulong(c)] = bfloat((hv * inv_rms_next) * w_next[c]);
    }
}

// =============================================================================
// 3. glimmer_qk_norm_rope_kv_write:
//    Fused QK-RMSNorm (F32 weights) + Conditional NORM/NeoX RoPE + Q8_0 KV Write
//    (4 groups of 32 dims: int8_t[Hkv, k_cap, 128] + half[Hkv, k_cap, 4])
//    Supports circular local sliding window (window = 2048) and global (window = 0).
// =============================================================================
// Grid:  threadgroups = (num_q_heads + 2 * num_kv_heads, T, 1)  (e.g. (36, T, 1))
//        threadsPerThreadgroup = (32, 1, 1)

struct GlimmerQkRopeKvParams {
    uint  T;
    uint  pos0;          // absolute sequence position of token 0
    uint  k_cap;         // KV cache capacity per head (local: >= window + max_batch, e.g. 2048 for T=1 or 2560 for T<=512; global: max_seq)
    uint  window;        // 2048 for circular local layers (wraps % k_cap), 0 for linear global layers
    uint  num_q_heads;   // 32
    uint  num_kv_heads;  // 2
    uint  q_row_stride;  // element stride per token in q_in (e.g. 4096)
    uint  k_row_stride;  // element stride per token in k_in (e.g. 256)
    uint  v_row_stride;  // element stride per token in v_in (e.g. 256)
    uint  rope_mode;     // 0 = NoPE, 1 = NORM (interleaved 2i,2i+1), 2 = NeoX (i,i+64)
    float eps;           // 1e-5f
    float neg_log2_step; // -log2(500000.0) / 64.0f = -0.295805759f
    uint4 tree_depths;   // 16 packed u8 tree depths (used when is_tree != 0)
    uint  is_tree;       // 0 = linear (rope_pos = pos0 + t), 1 = tree (rope_pos = pos0 + depth[t])
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

static inline uint glimmer_unpack_u8_16(uint4 packed, uint idx) {
    const uint w = packed[idx >> 2];
    return (w >> ((idx & 3u) * 8u)) & 0xFFu;
}

[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_qk_norm_rope_kv_write(
    const device bfloat* q_in          [[buffer(0)]], // [T, q_row_stride]
    const device bfloat* k_in          [[buffer(1)]], // [T, k_row_stride]
    const device bfloat* v_in          [[buffer(2)]], // [T, v_row_stride]
    const device float*  q_norm        [[buffer(3)]], // [128] F32
    const device float*  k_norm        [[buffer(4)]], // [128] F32
    device bfloat*       q_out         [[buffer(5)]], // [T, num_q_heads, 128] (may alias q_in)
    device char*         k_q           [[buffer(6)]], // [num_kv_heads, k_cap, 128] int8
    device half*         k_s           [[buffer(7)]], // [num_kv_heads, k_cap, 4]   fp16
    device char*         v_q           [[buffer(8)]], // [num_kv_heads, k_cap, 128] int8
    device half*         v_s           [[buffer(9)]], // [num_kv_heads, k_cap, 4]   fp16
    constant GlimmerQkRopeKvParams& p  [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint kind = tgid.x;
    const uint t    = tgid.y;
    const uint total_heads = p.num_q_heads + 2u * p.num_kv_heads;
    if (kind >= total_heads || t >= p.T) {
        return;
    }

    const uint slot_pos = p.pos0 + t;
    const uint pos = (p.is_tree != 0u) ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, t)) : slot_pos;
    // Circular local layers wrap modulo k_cap (k_cap >= window + max_batch prevents
    // batch writes from overwriting older tokens still inside token 0's sliding window).
    const uint kv_slot = (p.window > 0u) ? (slot_pos % p.k_cap) : slot_pos;

    if (kind < p.num_q_heads) {
        // Q head: vectorized 4-wide RMSNorm (F32 w) -> conditional RoPE -> BF16 [T, num_q_heads, 128]
        const uint h = kind;
        const device bfloat* src = q_in + ulong(t) * ulong(p.q_row_stride) + ulong(h) * 128ul + ulong(lane) * 4ul;
        float4 v = glimmer_load_bf4_f32(src);

        const float ss = metal::simd_sum(
            metal::fma(v.x, v.x, metal::fma(v.y, v.y, metal::fma(v.z, v.z, v.w * v.w))));
        const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
        const float4 w = float4(*reinterpret_cast<const device packed_float4*>(q_norm + lane * 4u));
        v = (v * inv) * w;

        if (p.rope_mode != 0u) {
            glimmer_apply_rope_128_vec4(v, float(pos), p.neg_log2_step, p.rope_mode, lane);
        }

        device bfloat* dst = q_out + (ulong(t) * ulong(p.num_q_heads) + ulong(h)) * 128ul + ulong(lane) * 4ul;
        glimmer_store_bf4_f32(dst, v);
    } else if (kind < p.num_q_heads + p.num_kv_heads) {
        // K head: vectorized 4-wide RMSNorm (F32 w) -> conditional RoPE -> 4x32-dim Q8_0 write
        const uint kv_h = kind - p.num_q_heads;
        const device bfloat* src = k_in + ulong(t) * ulong(p.k_row_stride) + ulong(kv_h) * 128ul + ulong(lane) * 4ul;
        float4 v = glimmer_load_bf4_f32(src);

        const float ss = metal::simd_sum(
            metal::fma(v.x, v.x, metal::fma(v.y, v.y, metal::fma(v.z, v.z, v.w * v.w))));
        const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
        const float4 w = float4(*reinterpret_cast<const device packed_float4*>(k_norm + lane * 4u));
        v = (v * inv) * w;

        if (p.rope_mode != 0u) {
            glimmer_apply_rope_128_vec4(v, float(pos), p.neg_log2_step, p.rope_mode, lane);
        }

        // 4 groups of 32 dims = 8 consecutive lanes per group!
        float amax = metal::max(metal::max(metal::fabs(v.x), metal::fabs(v.y)),
                                metal::max(metal::fabs(v.z), metal::fabs(v.w)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(4)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(2)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        const half sc   = half(metal::clamp(amax * (1.0f / 127.0f), 0.0f, 65504.0f));
        const float isc = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
        const float4 qf = metal::clamp(metal::rint(v * isc), -127.0f, 127.0f);
        const char4 q4  = char4(int(qf.x), int(qf.y), int(qf.z), int(qf.w));

        const ulong tok_slot = ulong(kv_h) * ulong(p.k_cap) + ulong(kv_slot);
        *reinterpret_cast<device char4*>(k_q + tok_slot * 128ul + ulong(lane) * 4ul) = q4;
        if ((lane & 7u) == 0u) {
            k_s[tok_slot * 4ul + ulong(lane >> 3)] = sc;
        }
    } else {
        // V head: vectorized 4-wide 4x32-dim Q8_0 write
        const uint kv_h = kind - (p.num_q_heads + p.num_kv_heads);
        const device bfloat* src = v_in + ulong(t) * ulong(p.v_row_stride) + ulong(kv_h) * 128ul + ulong(lane) * 4ul;
        const float4 v = glimmer_load_bf4_f32(src);

        float amax = metal::max(metal::max(metal::fabs(v.x), metal::fabs(v.y)),
                                metal::max(metal::fabs(v.z), metal::fabs(v.w)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(4)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(2)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        const half sc   = half(metal::clamp(amax * (1.0f / 127.0f), 0.0f, 65504.0f));
        const float isc = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
        const float4 qf = metal::clamp(metal::rint(v * isc), -127.0f, 127.0f);
        const char4 q4  = char4(int(qf.x), int(qf.y), int(qf.z), int(qf.w));

        const ulong tok_slot = ulong(kv_h) * ulong(p.k_cap) + ulong(kv_slot);
        *reinterpret_cast<device char4*>(v_q + tok_slot * 128ul + ulong(lane) * 4ul) = q4;
        if ((lane & 7u) == 0u) {
            v_s[tok_slot * 4ul + ulong(lane >> 3)] = sc;
        }
    }
}

// =============================================================================
// 3a. glimmer_kv_write_k8v4:
//     Mixed K8V4 KV Write: Q8_0 Keys (128 B int8 + 4 FP16 scales = 136 B/head/tok)
//     + Group-32 Symmetric Signed 4-Bit Values (-7..+7, 2 nibbles/byte = 64 B +
//     4 FP16 scales = 72 B/head/tok -> 208 B total, 2.46x < BF16, 23.5% < Q8!).
// =============================================================================
// Grid:  threadgroups = (num_q_heads + 2 * num_kv_heads, T, 1)
//        threadsPerThreadgroup = (32, 1, 1)

[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_kv_write_k8v4(
    const device bfloat* q_in          [[buffer(0)]], // [T, q_row_stride]
    const device bfloat* k_in          [[buffer(1)]], // [T, k_row_stride]
    const device bfloat* v_in          [[buffer(2)]], // [T, v_row_stride]
    const device float*  q_norm        [[buffer(3)]], // [128] F32
    const device float*  k_norm        [[buffer(4)]], // [128] F32
    device bfloat*       q_out         [[buffer(5)]], // [T, num_q_heads, 128] (may alias q_in)
    device char*         k_q           [[buffer(6)]], // [num_kv_heads, k_cap, 128] int8
    device half*         k_s           [[buffer(7)]], // [num_kv_heads, k_cap, 4]   fp16
    device uchar*        v_q           [[buffer(8)]], // [num_kv_heads, k_cap, 64]  packed signed int4
    device half*         v_s           [[buffer(9)]], // [num_kv_heads, k_cap, 4]   fp16
    constant GlimmerQkRopeKvParams& p  [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint kind = tgid.x;
    const uint t    = tgid.y;
    const uint total_heads = p.num_q_heads + 2u * p.num_kv_heads;
    if (kind >= total_heads || t >= p.T) {
        return;
    }

    const uint slot_pos = p.pos0 + t;
    const uint pos = (p.is_tree != 0u) ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, t)) : slot_pos;
    const uint kv_slot = (p.window > 0u) ? (slot_pos % p.k_cap) : slot_pos;

    if (kind < p.num_q_heads) {
        // Q head: identical to Q8 kernel
        const uint h = kind;
        const device bfloat* src = q_in + ulong(t) * ulong(p.q_row_stride) + ulong(h) * 128ul + ulong(lane) * 4ul;
        float4 v = glimmer_load_bf4_f32(src);

        const float ss = metal::simd_sum(
            metal::fma(v.x, v.x, metal::fma(v.y, v.y, metal::fma(v.z, v.z, v.w * v.w))));
        const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
        const float4 w = float4(*reinterpret_cast<const device packed_float4*>(q_norm + lane * 4u));
        v = (v * inv) * w;

        if (p.rope_mode != 0u) {
            glimmer_apply_rope_128_vec4(v, float(pos), p.neg_log2_step, p.rope_mode, lane);
        }

        device bfloat* dst = q_out + (ulong(t) * ulong(p.num_q_heads) + ulong(h)) * 128ul + ulong(lane) * 4ul;
        glimmer_store_bf4_f32(dst, v);
    } else if (kind < p.num_q_heads + p.num_kv_heads) {
        // K head: identical to Q8_0 (zero key-dot quantization loss!)
        const uint kv_h = kind - p.num_q_heads;
        const device bfloat* src = k_in + ulong(t) * ulong(p.k_row_stride) + ulong(kv_h) * 128ul + ulong(lane) * 4ul;
        float4 v = glimmer_load_bf4_f32(src);

        const float ss = metal::simd_sum(
            metal::fma(v.x, v.x, metal::fma(v.y, v.y, metal::fma(v.z, v.z, v.w * v.w))));
        const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
        const float4 w = float4(*reinterpret_cast<const device packed_float4*>(k_norm + lane * 4u));
        v = (v * inv) * w;

        if (p.rope_mode != 0u) {
            glimmer_apply_rope_128_vec4(v, float(pos), p.neg_log2_step, p.rope_mode, lane);
        }

        float amax = metal::max(metal::max(metal::fabs(v.x), metal::fabs(v.y)),
                                metal::max(metal::fabs(v.z), metal::fabs(v.w)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(4)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(2)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        const half sc   = half(metal::clamp(amax * (1.0f / 127.0f), 0.0f, 65504.0f));
        const float isc = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
        const float4 qf = metal::clamp(metal::rint(v * isc), -127.0f, 127.0f);
        const char4 q4  = char4(int(qf.x), int(qf.y), int(qf.z), int(qf.w));

        const ulong tok_slot = ulong(kv_h) * ulong(p.k_cap) + ulong(kv_slot);
        *reinterpret_cast<device char4*>(k_q + tok_slot * 128ul + ulong(lane) * 4ul) = q4;
        if ((lane & 7u) == 0u) {
            k_s[tok_slot * 4ul + ulong(lane >> 3)] = sc;
        }
    } else {
        // V head: group-32 symmetric signed 4-bit (-7..+7), two nibbles per byte -> 64 B + 4 FP16 scales
        const uint kv_h = kind - (p.num_q_heads + p.num_kv_heads);
        const device bfloat* src = v_in + ulong(t) * ulong(p.v_row_stride) + ulong(kv_h) * 128ul + ulong(lane) * 4ul;
        const float4 v = glimmer_load_bf4_f32(src);

        float amax = metal::max(metal::max(metal::fabs(v.x), metal::fabs(v.y)),
                                metal::max(metal::fabs(v.z), metal::fabs(v.w)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(4)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(2)));
        amax = metal::max(amax, metal::simd_shuffle_xor(amax, ushort(1)));
        const half sc   = half(metal::clamp(amax * (1.0f / 7.0f), 0.0f, 65504.0f));
        const float isc = (float(sc) > 0.0f) ? (1.0f / float(sc)) : 0.0f;
        const float4 qf = metal::clamp(metal::rint(v * isc), -7.0f, 7.0f);
        const uint q0   = uint(int(qf.x)) & 0x0Fu;
        const uint q1   = uint(int(qf.y)) & 0x0Fu;
        const uint q2   = uint(int(qf.z)) & 0x0Fu;
        const uint q3   = uint(int(qf.w)) & 0x0Fu;
        const uchar2 p2 = uchar2(uchar(q0 | (q1 << 4u)), uchar(q2 | (q3 << 4u)));

        const ulong tok_slot = ulong(kv_h) * ulong(p.k_cap) + ulong(kv_slot);
        *reinterpret_cast<device uchar2*>(v_q + tok_slot * 64ul + ulong(lane) * 2ul) = p2;
        if ((lane & 7u) == 0u) {
            v_s[tok_slot * 4ul + ulong(lane >> 3)] = sc;
        }
    }
}

// =============================================================================
// 3b. glimmer_qk_norm_rope_kv_write_tq4:
//     Fused QK-RMSNorm (F32 weights) + Conditional NORM/NeoX RoPE + Block-H64
//     4-bit FWHT-TurboQuant KV Write (2 blocks x 64 dims -> 64 B codes + 2 FP16
//     scales per token per KV head: exact 2.0x KV memory reduction vs Q8_0!).
// =============================================================================
// Grid:  threadgroups = (num_q_heads + 2 * num_kv_heads, T, 1)
//        threadsPerThreadgroup = (32, 1, 1)

[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_qk_norm_rope_kv_write_tq4(
    const device bfloat* q_in          [[buffer(0)]], // [T, q_row_stride]
    const device bfloat* k_in          [[buffer(1)]], // [T, k_row_stride]
    const device bfloat* v_in          [[buffer(2)]], // [T, v_row_stride]
    const device float*  q_norm        [[buffer(3)]], // [128] F32
    const device float*  k_norm        [[buffer(4)]], // [128] F32
    device bfloat*       q_out         [[buffer(5)]], // [T, num_q_heads, 128] (may alias q_in)
    device uchar*        k_codes       [[buffer(6)]], // [num_kv_heads, k_cap, 64] packed 4-bit
    device half*         k_scales      [[buffer(7)]], // [num_kv_heads, k_cap, 2]  fp16
    device uchar*        v_codes       [[buffer(8)]], // [num_kv_heads, k_cap, 64] packed 4-bit
    device half*         v_scales      [[buffer(9)]], // [num_kv_heads, k_cap, 2]  fp16
    constant GlimmerQkRopeKvParams& p  [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint kind = tgid.x;
    const uint t    = tgid.y;
    const uint total_heads = p.num_q_heads + 2u * p.num_kv_heads;
    if (kind >= total_heads || t >= p.T) {
        return;
    }

    const uint slot_pos = p.pos0 + t;
    const uint pos = (p.is_tree != 0u) ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, t)) : slot_pos;
    const uint kv_slot = (p.window > 0u) ? (slot_pos % p.k_cap) : slot_pos;

    if (kind < p.num_q_heads) {
        // Q head: identical to Q8 kernel (BF16 unrotated; rotated once in TQ4 attention)
        const uint h = kind;
        const device bfloat* src = q_in + ulong(t) * ulong(p.q_row_stride) + ulong(h) * 128ul + ulong(lane) * 4ul;
        float4 v = glimmer_load_bf4_f32(src);

        const float ss = metal::simd_sum(
            metal::fma(v.x, v.x, metal::fma(v.y, v.y, metal::fma(v.z, v.z, v.w * v.w))));
        const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
        const float4 w = float4(*reinterpret_cast<const device packed_float4*>(q_norm + lane * 4u));
        v = (v * inv) * w;

        if (p.rope_mode != 0u) {
            glimmer_apply_rope_128_vec4(v, float(pos), p.neg_log2_step, p.rope_mode, lane);
        }

        device bfloat* dst = q_out + (ulong(t) * ulong(p.num_q_heads) + ulong(h)) * 128ul + ulong(lane) * 4ul;
        glimmer_store_bf4_f32(dst, v);
    } else if (kind < p.num_q_heads + p.num_kv_heads) {
        // K head: block-64 pair layout -> RMSNorm -> zero-shuffle RoPE -> WHT-64 + TQ4 pack
        const uint kv_h = kind - p.num_q_heads;
        const device bfloat* src = k_in + ulong(t) * ulong(p.k_row_stride) + ulong(kv_h) * 128ul;
        const uint g0 = lane * 2u;
        const uint g1 = 64u + g0;
        float a0 = float(src[g0]);
        float b0 = float(src[g0 + 1u]);
        float a1 = float(src[g1]);
        float b1 = float(src[g1 + 1u]);

        const float ss = metal::simd_sum(
            metal::fma(a0, a0, metal::fma(b0, b0, metal::fma(a1, a1, b1 * b1))));
        const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
        a0 = (a0 * inv) * k_norm[g0];
        b0 = (b0 * inv) * k_norm[g0 + 1u];
        a1 = (a1 * inv) * k_norm[g1];
        b1 = (b1 * inv) * k_norm[g1 + 1u];

        if (p.rope_mode != 0u) {
            glimmer_apply_rope_128_blk64(a0, b0, a1, b1, float(pos), p.neg_log2_step, p.rope_mode, lane);
        }

        const ulong tok_slot = ulong(kv_h) * ulong(p.k_cap) + ulong(kv_slot);

        // Block 0 (dims 0..63)
        {
            const float b_ss = metal::simd_sum(a0 * a0 + b0 * b0);
            const half s_f16 = half(metal::clamp(metal::sqrt(b_ss * (1.0f / 64.0f)) + 1e-8f, 0.0f, 65504.0f));
            const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);
            float ra = a0 * inv_s * glimmer_tq4_sign(g0);
            float rb = b0 * inv_s * glimmer_tq4_sign(g0 + 1u);
            glimmer_fwht_64_scaled(ra, rb, lane);
            const uchar c0 = glimmer_tq4_quantize_scalar(ra);
            const uchar c1 = glimmer_tq4_quantize_scalar(rb);
            k_codes[tok_slot * 64ul + ulong(lane)] = uchar(c0 | (c1 << 4));
            if (lane == 0u) {
                k_scales[tok_slot * 2ul + 0ul] = s_f16;
            }
        }
        // Block 1 (dims 64..127)
        {
            const float b_ss = metal::simd_sum(a1 * a1 + b1 * b1);
            const half s_f16 = half(metal::clamp(metal::sqrt(b_ss * (1.0f / 64.0f)) + 1e-8f, 0.0f, 65504.0f));
            const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);
            float ra = a1 * inv_s * glimmer_tq4_sign(g1);
            float rb = b1 * inv_s * glimmer_tq4_sign(g1 + 1u);
            glimmer_fwht_64_scaled(ra, rb, lane);
            const uchar c0 = glimmer_tq4_quantize_scalar(ra);
            const uchar c1 = glimmer_tq4_quantize_scalar(rb);
            k_codes[tok_slot * 64ul + 32ul + ulong(lane)] = uchar(c0 | (c1 << 4));
            if (lane == 0u) {
                k_scales[tok_slot * 2ul + 1ul] = s_f16;
            }
        }
    } else {
        // V head: block-64 pair layout -> WHT-64 + TQ4 pack
        const uint kv_h = kind - (p.num_q_heads + p.num_kv_heads);
        const device bfloat* src = v_in + ulong(t) * ulong(p.v_row_stride) + ulong(kv_h) * 128ul;
        const uint g0 = lane * 2u;
        const uint g1 = 64u + g0;
        const float a0 = float(src[g0]);
        const float b0 = float(src[g0 + 1u]);
        const float a1 = float(src[g1]);
        const float b1 = float(src[g1 + 1u]);

        const ulong tok_slot = ulong(kv_h) * ulong(p.k_cap) + ulong(kv_slot);

        // Block 0 (dims 0..63)
        {
            const float b_ss = metal::simd_sum(a0 * a0 + b0 * b0);
            const half s_f16 = half(metal::clamp(metal::sqrt(b_ss * (1.0f / 64.0f)) + 1e-8f, 0.0f, 65504.0f));
            const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);
            float ra = a0 * inv_s * glimmer_tq4_sign(g0);
            float rb = b0 * inv_s * glimmer_tq4_sign(g0 + 1u);
            glimmer_fwht_64_scaled(ra, rb, lane);
            const uchar c0 = glimmer_tq4_quantize_scalar(ra);
            const uchar c1 = glimmer_tq4_quantize_scalar(rb);
            v_codes[tok_slot * 64ul + ulong(lane)] = uchar(c0 | (c1 << 4));
            if (lane == 0u) {
                v_scales[tok_slot * 2ul + 0ul] = s_f16;
            }
        }
        // Block 1 (dims 64..127)
        {
            const float b_ss = metal::simd_sum(a1 * a1 + b1 * b1);
            const half s_f16 = half(metal::clamp(metal::sqrt(b_ss * (1.0f / 64.0f)) + 1e-8f, 0.0f, 65504.0f));
            const float inv_s = 1.0f / metal::max(float(s_f16), 1e-6f);
            float ra = a1 * inv_s * glimmer_tq4_sign(g1);
            float rb = b1 * inv_s * glimmer_tq4_sign(g1 + 1u);
            glimmer_fwht_64_scaled(ra, rb, lane);
            const uchar c0 = glimmer_tq4_quantize_scalar(ra);
            const uchar c1 = glimmer_tq4_quantize_scalar(rb);
            v_codes[tok_slot * 64ul + 32ul + ulong(lane)] = uchar(c0 | (c1 << 4));
            if (lane == 0u) {
                v_scales[tok_slot * 2ul + 1ul] = s_f16;
            }
        }
    }
}

// =============================================================================
// 4. glimmer_gqa_attn_gated_p1 + glimmer_gqa_attn_gated_p2:
//    Hardware simdgroup_half8x8 MMA Online-Softmax FlashAttention GQA 32Q / 2KV
//    (16:1 GQA!) over Q8_0 KV Cache + Split-K + Fused sigmoid(gate) * attn_out!
//    - 11.4 KB TG SRAM, BK=16, 128 threads (4 SGs: 2 Q-tiles x 2 D-halves)
//    - Works for T=1, T=2..16 (decode/verify w/ split-K) AND T>16 (prefill w/ splits=1)
//    - Supports circular sliding window (window=2048) AND global causal (window=0)
// =============================================================================
// Pass 1 Grid: threadgroups = (1, num_kv_heads, T * splits), threads = (32, 4, 1)
// Pass 2 Grid: threadgroups = (1, num_q_heads, T),           threads = (32, 1, 1) (only when splits > 1)

struct GlimmerGqaAttnParams {
    uint  T;            // number of query tokens
    uint  pos0;         // absolute sequence position of query 0
    uint  k_cap;        // KV cache capacity per head (local: >= window + max_batch; global: max_seq)
    uint  window;       // 2048 for circular local layers (wraps % k_cap), 0 for linear global layers
    uint  num_q_heads;  // 32 (must equal num_kv_heads * 16)
    uint  num_kv_heads; // 2
    uint  splits;       // 1 (direct output to out_direct) or >1 (write part_o/m/l -> run p2)
    uint  has_gate;     // 1 -> multiply output by sigmoid(gate[t, h, d]); 0 -> ungated
    float scale;        // 1.0f / sqrt(128.0f) = 0.0883883476f
    uint  is_tree;      // 0 = linear causal, 1 = speculative tree verify (T <= 16)
    uint  pad1;
    uint  pad2;
    uint4 tree_depths;      // 16 packed u8 tree depths (for exact sliding window start)
    uint  tree_anc_mask[8]; // 16 packed u16 ancestor masks (bit j == 1 iff node j is ancestor of q_idx, incl. self)
};

// =============================================================================
// Strided V-Load Unroll Helpers (`KarpelesLab/oxinfer` 9f31034c, `GLIMMER_V_UNROLL=8|16`)
//   - V_UNROLL == 0: baseline loop (unchanged)
//   - V_UNROLL == 8: `#pragma unroll 8` strided 16-step V-tile accumulation
//   - V_UNROLL == 16: `#pragma unroll 16` strided 16-step V-tile accumulation
// =============================================================================

template <uint V_UNROLL>
static inline void glimmer_pv_accum_bk16(
    thread simdgroup_float8x8 o_mat[8],
    const threadgroup half*   kv_s,
    simdgroup_half8x8         p0,
    simdgroup_half8x8         p1,
    ulong                     rs_mask,
    const threadgroup float*  diag_m,
    uint                      sg_q,
    uint                      sg_d)
{
    constexpr uint D_PAD = 136u;
    if (rs_mask != 0ul) {
        simdgroup_float8x8 a_diag;
        simdgroup_load(a_diag, diag_m + sg_q * 64u, 8ul);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, a_diag, o_mat[c]);
            simdgroup_half8x8 v0_m, v1_m;
            simdgroup_load(v0_m, kv_s + sg_d * 64u + uint(c) * 8u, ulong(D_PAD));
            simdgroup_load(v1_m, kv_s + 8u * D_PAD + sg_d * 64u + uint(c) * 8u, ulong(D_PAD));
            simdgroup_multiply_accumulate(scaled, p0, v0_m, scaled);
            simdgroup_multiply_accumulate(scaled, p1, v1_m, scaled);
            o_mat[c] = scaled;
        }
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_half8x8 v0_m, v1_m;
            simdgroup_load(v0_m, kv_s + sg_d * 64u + uint(c) * 8u, ulong(D_PAD));
            simdgroup_load(v1_m, kv_s + 8u * D_PAD + sg_d * 64u + uint(c) * 8u, ulong(D_PAD));
            simdgroup_multiply_accumulate(o_mat[c], p0, v0_m, o_mat[c]);
            simdgroup_multiply_accumulate(o_mat[c], p1, v1_m, o_mat[c]);
        }
    }
}

template <>
inline void glimmer_pv_accum_bk16<8u>(
    thread simdgroup_float8x8 o_mat[8],
    const threadgroup half*   kv_s,
    simdgroup_half8x8         p0,
    simdgroup_half8x8         p1,
    ulong                     rs_mask,
    const threadgroup float*  diag_m,
    uint                      sg_q,
    uint                      sg_d)
{
    constexpr uint D_PAD = 136u;
    if (rs_mask != 0ul) {
        simdgroup_float8x8 a_diag;
        simdgroup_load(a_diag, diag_m + sg_q * 64u, 8ul);
        #pragma unroll 8
        for (uint c = 0u; c < 8u; ++c) {
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, a_diag, o_mat[c]);
            o_mat[c] = scaled;
        }
    }
    #pragma unroll 8
    for (uint k = 0u; k < 16u; ++k) {
        const uint c = k & 7u;
        const uint t_row = (k >> 3) * 8u;
        simdgroup_half8x8 v_m;
        simdgroup_load(v_m, kv_s + t_row * D_PAD + sg_d * 64u + c * 8u, ulong(D_PAD));
        simdgroup_multiply_accumulate(o_mat[c], (k < 8u) ? p0 : p1, v_m, o_mat[c]);
    }
}

template <>
inline void glimmer_pv_accum_bk16<16u>(
    thread simdgroup_float8x8 o_mat[8],
    const threadgroup half*   kv_s,
    simdgroup_half8x8         p0,
    simdgroup_half8x8         p1,
    ulong                     rs_mask,
    const threadgroup float*  diag_m,
    uint                      sg_q,
    uint                      sg_d)
{
    constexpr uint D_PAD = 136u;
    if (rs_mask != 0ul) {
        simdgroup_float8x8 a_diag;
        simdgroup_load(a_diag, diag_m + sg_q * 64u, 8ul);
        #pragma unroll 8
        for (uint c = 0u; c < 8u; ++c) {
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, a_diag, o_mat[c]);
            o_mat[c] = scaled;
        }
    }
    #pragma unroll 16
    for (uint k = 0u; k < 16u; ++k) {
        const uint c = k & 7u;
        const uint t_row = (k >> 3) * 8u;
        simdgroup_half8x8 v_m;
        simdgroup_load(v_m, kv_s + t_row * D_PAD + sg_d * 64u + c * 8u, ulong(D_PAD));
        simdgroup_multiply_accumulate(o_mat[c], (k < 8u) ? p0 : p1, v_m, o_mat[c]);
    }
}

template <uint V_UNROLL>
static inline void glimmer_pv_accum_bk32(
    thread simdgroup_float8x8 o_mat[8],
    const threadgroup half*   kv_s,
    simdgroup_half8x8         p0,
    simdgroup_half8x8         p1,
    simdgroup_half8x8         p2,
    simdgroup_half8x8         p3,
    ulong                     rs_mask,
    const threadgroup float*  diag_m,
    uint                      sg_q,
    uint                      sg_d)
{
    constexpr uint D_PAD = 136u;
    if (rs_mask != 0ul) {
        simdgroup_float8x8 a_diag;
        simdgroup_load(a_diag, diag_m + sg_q * 64u, 8ul);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint col_off = sg_d * 64u + uint(c) * 8u;
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, a_diag, o_mat[c]);
            simdgroup_half8x8 v0_m, v1_m, v2_m, v3_m;
            simdgroup_load(v0_m, kv_s +  0u * D_PAD + col_off, ulong(D_PAD));
            simdgroup_load(v1_m, kv_s +  8u * D_PAD + col_off, ulong(D_PAD));
            simdgroup_load(v2_m, kv_s + 16u * D_PAD + col_off, ulong(D_PAD));
            simdgroup_load(v3_m, kv_s + 24u * D_PAD + col_off, ulong(D_PAD));
            simdgroup_multiply_accumulate(scaled, p0, v0_m, scaled);
            simdgroup_multiply_accumulate(scaled, p1, v1_m, scaled);
            simdgroup_multiply_accumulate(scaled, p2, v2_m, scaled);
            simdgroup_multiply_accumulate(scaled, p3, v3_m, scaled);
            o_mat[c] = scaled;
        }
    } else {
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint col_off = sg_d * 64u + uint(c) * 8u;
            simdgroup_half8x8 v0_m, v1_m, v2_m, v3_m;
            simdgroup_load(v0_m, kv_s +  0u * D_PAD + col_off, ulong(D_PAD));
            simdgroup_load(v1_m, kv_s +  8u * D_PAD + col_off, ulong(D_PAD));
            simdgroup_load(v2_m, kv_s + 16u * D_PAD + col_off, ulong(D_PAD));
            simdgroup_load(v3_m, kv_s + 24u * D_PAD + col_off, ulong(D_PAD));
            simdgroup_multiply_accumulate(o_mat[c], p0, v0_m, o_mat[c]);
            simdgroup_multiply_accumulate(o_mat[c], p1, v1_m, o_mat[c]);
            simdgroup_multiply_accumulate(o_mat[c], p2, v2_m, o_mat[c]);
            simdgroup_multiply_accumulate(o_mat[c], p3, v3_m, o_mat[c]);
        }
    }
}

template <>
inline void glimmer_pv_accum_bk32<8u>(
    thread simdgroup_float8x8 o_mat[8],
    const threadgroup half*   kv_s,
    simdgroup_half8x8         p0,
    simdgroup_half8x8         p1,
    simdgroup_half8x8         p2,
    simdgroup_half8x8         p3,
    ulong                     rs_mask,
    const threadgroup float*  diag_m,
    uint                      sg_q,
    uint                      sg_d)
{
    constexpr uint D_PAD = 136u;
    if (rs_mask != 0ul) {
        simdgroup_float8x8 a_diag;
        simdgroup_load(a_diag, diag_m + sg_q * 64u, 8ul);
        #pragma unroll 8
        for (uint c = 0u; c < 8u; ++c) {
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, a_diag, o_mat[c]);
            o_mat[c] = scaled;
        }
    }
    #pragma unroll 8
    for (uint k = 0u; k < 16u; ++k) {
        const uint c = k & 7u;
        const uint col_off = sg_d * 64u + c * 8u;
        const uint base_row = (k >> 3) * 16u;
        simdgroup_half8x8 va_m, vb_m;
        simdgroup_load(va_m, kv_s + (base_row + 0u) * D_PAD + col_off, ulong(D_PAD));
        simdgroup_load(vb_m, kv_s + (base_row + 8u) * D_PAD + col_off, ulong(D_PAD));
        simdgroup_multiply_accumulate(o_mat[c], (k < 8u) ? p0 : p2, va_m, o_mat[c]);
        simdgroup_multiply_accumulate(o_mat[c], (k < 8u) ? p1 : p3, vb_m, o_mat[c]);
    }
}

template <>
inline void glimmer_pv_accum_bk32<16u>(
    thread simdgroup_float8x8 o_mat[8],
    const threadgroup half*   kv_s,
    simdgroup_half8x8         p0,
    simdgroup_half8x8         p1,
    simdgroup_half8x8         p2,
    simdgroup_half8x8         p3,
    ulong                     rs_mask,
    const threadgroup float*  diag_m,
    uint                      sg_q,
    uint                      sg_d)
{
    constexpr uint D_PAD = 136u;
    if (rs_mask != 0ul) {
        simdgroup_float8x8 a_diag;
        simdgroup_load(a_diag, diag_m + sg_q * 64u, 8ul);
        #pragma unroll 8
        for (uint c = 0u; c < 8u; ++c) {
            simdgroup_float8x8 scaled;
            simdgroup_multiply(scaled, a_diag, o_mat[c]);
            o_mat[c] = scaled;
        }
    }
    #pragma unroll 16
    for (uint k = 0u; k < 16u; ++k) {
        const uint c = k & 7u;
        const uint col_off = sg_d * 64u + c * 8u;
        const uint base_row = (k >> 3) * 16u;
        simdgroup_half8x8 va_m, vb_m;
        simdgroup_load(va_m, kv_s + (base_row + 0u) * D_PAD + col_off, ulong(D_PAD));
        simdgroup_load(vb_m, kv_s + (base_row + 8u) * D_PAD + col_off, ulong(D_PAD));
        simdgroup_multiply_accumulate(o_mat[c], (k < 8u) ? p0 : p2, va_m, o_mat[c]);
        simdgroup_multiply_accumulate(o_mat[c], (k < 8u) ? p1 : p3, vb_m, o_mat[c]);
    }
}

template <uint V_UNROLL>
static inline void glimmer_gqa_attn_gated_p1_impl(
    const device bfloat* q,
    const device char*   k_q,
    const device half*   k_s,
    const device char*   v_q,
    const device half*   v_s,
    const device bfloat* gate,
    device bfloat*       out_direct,
    device float*        part_o,
    device float*        part_m,
    device float*        part_l,
    constant GlimmerGqaAttnParams& p,
    threadgroup half*    kv_s,
    threadgroup float*   s_sg,
    threadgroup half*    p_s,
    threadgroup float*   diag_m,
    threadgroup half*    s_qs,
    threadgroup uchar*   row_rs,
    threadgroup float*   out_s,
    threadgroup float*   row_m,
    threadgroup float*   row_l,
    uint3 tgid,
    uint  sg,
    uint  lane)
{
    constexpr uint GQA   = 16u;
    constexpr uint D     = 128u;
    constexpr uint D_PAD = 136u; // +8 halfs eliminates 8-way TG SRAM bank conflicts!
    constexpr uint BK    = 16u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

    const uint kv_h      = tgid.y;
    const uint q_sp      = tgid.z;
    const uint q_idx_raw = q_sp / p.splits;
    const uint sp        = q_sp % p.splits;
    if (kv_h >= p.num_kv_heads || q_idx_raw >= p.T) {
        return;
    }
    // Reverse causal Q-block launch order (TensorFold PR #10962):
    // start longest-KV causal rows first to eliminate tail-wave underutilization (0-ULP identical).
    const uint q_idx = (p.T > 1u && p.is_tree == 0u) ? (p.T - 1u - q_idx_raw) : q_idx_raw;

    const uint tid  = sg * 32u + lane;
    const uint sg_q = sg >> 1; // 0 -> Q rows 0..7, 1 -> Q rows 8..15
    const uint sg_d = sg & 1u; // 0 -> dims 0..63,  1 -> dims 64..127

    const bool use_sqs = (p.pad1 & 1u) == 0u;

    diag_m[tid] = 0.0f;
    if (tid < GQA) {
        row_m[tid] = -3.402823466e+38f;
        row_l[tid] = 0.0f;
        row_rs[tid] = 0u;
    }

    // Cooperatively load all 16 Q heads for (q_idx, kv_h) into kv_s[16, D_PAD]
    const ulong q_group_base = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(kv_h) * ulong(GQA)) * ulong(D);
    {
        const uint q_row = tid >> 3; // 0..15
        const uint q_ch  = tid & 7u; // 0..7 (16 elems each)
        const device bfloat* qsrc = q + q_group_base + ulong(q_row) * ulong(D) + ulong(q_ch) * 16ul;
        threadgroup half4* qdst4 = reinterpret_cast<threadgroup half4*>(kv_s + q_row * D_PAD + q_ch * 16u);
        qdst4[0] = glimmer_load_bf4_h4(qsrc + 0u);
        qdst4[1] = glimmer_load_bf4_h4(qsrc + 4u);
        qdst4[2] = glimmer_load_bf4_h4(qsrc + 8u);
        qdst4[3] = glimmer_load_bf4_h4(qsrc + 12u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8  q_mat[8];
    simdgroup_float8x8 o_mat[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_load(q_mat[c], kv_s + (sg_q * 8u) * D_PAD + sg_d * 64u + uint(c) * 8u, ulong(D_PAD));
        o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_eff_pos = (p.is_tree != 0u)
        ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, q_idx))
        : (p.pos0 + q_idx);
    const uint j_start = (p.window > 0u && q_eff_pos >= p.window) ? (q_eff_pos + 1u - p.window) : 0u;
    const uint j_end   = p.pos0 + q_idx + 1u;
    const uint q_anc_mask = (p.is_tree != 0u)
        ? ((p.tree_anc_mask[q_idx >> 1] >> ((q_idx & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;
    // Wave-aligned BK=16 balanced split-K partitioning (zero unaligned cross-tile splits!)
    const uint n_keys      = j_end - j_start;
    const uint n_tiles     = (n_keys + BK - 1u) / BK;
    const uint base_tiles  = n_tiles / p.splits;
    const uint extra_tiles = n_tiles % p.splits;
    const uint t_lo        = sp * base_tiles + metal::min(sp, extra_tiles);
    const uint t_hi        = t_lo + base_tiles + ((sp < extra_tiles) ? 1u : 0u);
    const uint k_lo        = j_start + metal::min(t_lo * BK, n_keys);
    const uint k_hi        = j_start + metal::min(t_hi * BK, n_keys);

    const device char* kq_head = k_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half* ks_head = k_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;
    const device char* vq_head = v_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half* vs_head = v_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;

    // Precompute cooperative Q8 unpack coordinates (128 threads = 16 toks x 8 chunks of 16 dims)
    const uint u_tok = tid >> 3; // 0..15
    const uint u_ch  = tid & 7u; // 0..7
    const uint u_grp = u_ch >> 1; // 0..3 (32-dim scale group)
    threadgroup half4* u_dst4 = reinterpret_cast<threadgroup half4*>(kv_s + u_tok * D_PAD + u_ch * 16u);

    // Precompute softmax coordinates (128 threads = 8 rows x 16 cols per pass, 2 passes)
    const uint sm_rl = tid >> 4; // 0..7
    const uint sm_t  = tid & 15u; // 0..15
    const float scale_log2 = p.scale * LOG2E;
    const bool circular = (p.window > 0u);
    uint u_slot_cur = circular ? ((k_lo + u_tok) % p.k_cap) : (k_lo + u_tok);

    for (uint k0 = k_lo; k0 < k_hi; k0 += BK) {
        const uint n_valid = metal::min(BK, k_hi - k0);
        const bool u_valid = (u_tok < n_valid);
        const uint u_slot  = u_slot_cur;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperative Q8 K unpack: 1x 128-bit load + 4x half4 scale muls (32-bit uint intra-head offset)
        if (use_sqs) {
            if (u_valid && u_ch < 4u) {
                s_qs[u_tok * 4u + u_ch] = ks_head[u_slot * 4u + u_ch];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (u_valid) {
            const half4 sk4 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(ks_head[u_slot * 4u + u_grp]);
            const uint4 qv  = *reinterpret_cast<const device uint4*>(
                kq_head + u_slot * D + u_ch * 16u);
            u_dst4[0] = half4(as_type<char4>(qv.x)) * sk4;
            u_dst4[1] = half4(as_type<char4>(qv.y)) * sk4;
            u_dst4[2] = half4(as_type<char4>(qv.z)) * sk4;
            u_dst4[3] = half4(as_type<char4>(qv.w)) * sk4;
        } else {
            u_dst4[0] = half4(0.0h);
            u_dst4[1] = half4(0.0h);
            u_dst4[2] = half4(0.0h);
            u_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q @ K^T via hardware simdgroup_half8x8 -> FP32 accumulate
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_half8x8 k0_m, k1_m;
            simdgroup_load(k0_m, kv_s + sg_d * 64u + uint(c) * 8u, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k1_m, kv_s + 8u * D_PAD + sg_d * 64u + uint(c) * 8u, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[c], k0_m, s0);
            simdgroup_multiply_accumulate(s1, q_mat[c], k1_m, s1);
        }
        simdgroup_store(s0, s_sg + sg * 128u, ulong(BK));
        simdgroup_store(s1, s_sg + sg * 128u + 8u, ulong(BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online base-2 softmax in FP32 with lazy running-max guard (skips exp2 & l rescale when tmax <= old_m)
        bool sm_valid = (sm_t < n_valid);
        if (sm_valid && p.is_tree != 0u) {
            const uint k_abs = k0 + sm_t;
            if (k_abs >= p.pos0) {
                const uint node_j = k_abs - p.pos0;
                sm_valid = ((q_anc_mask >> node_j) & 1u) != 0u;
            }
        }
        #pragma unroll
        for (uint rq = 0u; rq < 2u; ++rq) {
            const uint r = rq * 8u + sm_rl;
            const uint idx = sm_rl * BK + sm_t;
            const float sc = sm_valid
                ? ((s_sg[(rq * 2u) * 128u + idx] + s_sg[(rq * 2u + 1u) * 128u + idx]) * scale_log2)
                : -3.402823466e+38f;

            float tmax = sc;
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(8)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(4)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));

            const float old_l = row_l[r];
            const float old_m = row_m[r];
            const bool first  = (old_l == 0.0f);
            const bool grew   = !first && (tmax > old_m);
            const float new_m = (first || grew) ? tmax : old_m;
            const float pv    = sm_valid ? metal::exp2(sc - new_m) : 0.0f;
            const half  ph    = half(pv);

            float tsum = float(ph);
            tsum += metal::simd_shuffle_xor(tsum, ushort(8));
            tsum += metal::simd_shuffle_xor(tsum, ushort(4));
            tsum += metal::simd_shuffle_xor(tsum, ushort(2));
            tsum += metal::simd_shuffle_xor(tsum, ushort(1));

            p_s[r * BK + sm_t] = ph;
            if (sm_t == 0u) {
                if (first) {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + sm_rl * 8u + sm_rl] = 0.0f;
                    row_m[r] = new_m;
                    row_l[r] = tsum;
                } else if (grew) {
                    const float alpha = metal::exp2(old_m - new_m);
                    row_rs[r] = uchar(1u);
                    diag_m[rq * 64u + sm_rl * 8u + sm_rl] = alpha;
                    row_m[r] = new_m;
                    row_l[r] = old_l * alpha + tsum;
                } else {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + sm_rl * 8u + sm_rl] = 1.0f;
                    row_l[r] = old_l + tsum;
                }
            }
        }

        // Cooperative Q8 V unpack into kv_s[16, D_PAD] (32-bit uint intra-head offset)
        if (use_sqs) {
            if (u_valid && u_ch < 4u) {
                s_qs[u_tok * 4u + u_ch] = vs_head[u_slot * 4u + u_ch];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (u_valid) {
            const half4 sv4 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(vs_head[u_slot * 4u + u_grp]);
            const uint4 qv  = *reinterpret_cast<const device uint4*>(
                vq_head + u_slot * D + u_ch * 16u);
            u_dst4[0] = half4(as_type<char4>(qv.x)) * sv4;
            u_dst4[1] = half4(as_type<char4>(qv.y)) * sv4;
            u_dst4[2] = half4(as_type<char4>(qv.z)) * sv4;
            u_dst4[3] = half4(as_type<char4>(qv.w)) * sv4;
        } else {
            u_dst4[0] = half4(0.0h);
            u_dst4[1] = half4(0.0h);
            u_dst4[2] = half4(0.0h);
            u_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = alpha * O + P @ V
        simdgroup_half8x8 p0, p1;
        simdgroup_load(p0, p_s + sg_q * 128u, ulong(BK));
        simdgroup_load(p1, p_s + sg_q * 128u + 8u, ulong(BK));

        const ulong rs_mask = reinterpret_cast<const threadgroup ulong*>(row_rs)[sg_q];
        glimmer_pv_accum_bk16<V_UNROLL>(o_mat, kv_s, p0, p1, rs_mask, diag_m, sg_q, sg_d);

        u_slot_cur += BK;
        if (circular && u_slot_cur >= p.k_cap) {
            u_slot_cur -= p.k_cap;
        }
    }

    // Store o_mat[8] to out_s[16, 128] (aliases smem after loop completes)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_store(o_mat[c], out_s + (sg_q * 8u) * D + sg_d * 64u + uint(c) * 8u, ulong(D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.splits == 1u) {
        for (uint r = 0u; r < GQA; ++r) {
            const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
            const uint q_h = kv_h * GQA + r;
            const ulong out_base = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h)) * ulong(D);
            float val = out_s[r * D + tid] * inv_l;
            if (p.has_gate != 0u) {
                val *= glimmer_sigmoid_f32(float(gate[out_base + ulong(tid)]));
            }
            out_direct[out_base + ulong(tid)] = bfloat(val);
        }
    } else {
        for (uint r = 0u; r < GQA; ++r) {
            const uint q_h = kv_h * GQA + r;
            const ulong slot = (ulong(q_h) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
            part_o[slot * ulong(D) + ulong(tid)] = out_s[r * D + tid];
        }
        if (tid < GQA) {
            const uint q_h = kv_h * GQA + tid;
            const ulong slot = (ulong(q_h) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
            part_m[slot] = (row_l[tid] > 0.0f) ? (row_m[tid] * LN2) : -3.402823466e+38f;
            part_l[slot] = row_l[tid];
        }
    }
}

#define DEFINE_GLIMMER_GQA_P1_KERNEL(NAME, VU) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME( \
    const device bfloat* q          [[buffer(0)]], \
    const device char*   k_q        [[buffer(1)]], \
    const device half*   k_s        [[buffer(2)]], \
    const device char*   v_q        [[buffer(3)]], \
    const device half*   v_s        [[buffer(4)]], \
    const device bfloat* gate       [[buffer(5)]], \
    device bfloat*       out_direct [[buffer(6)]], \
    device float*        part_o     [[buffer(7)]], \
    device float*        part_m     [[buffer(8)]], \
    device float*        part_l     [[buffer(9)]], \
    constant GlimmerGqaAttnParams& p [[buffer(10)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    alignas(16) threadgroup union { \
        struct { \
            alignas(16) half  kv_s[16 * 136]; \
            alignas(16) float s_sg[4 * 8 * 16]; \
            alignas(16) half  p_s[16 * 16]; \
            alignas(16) float diag_m[2 * 64]; \
            alignas(16) half  s_qs[16 * 4]; \
            alignas(8)  uchar row_rs[16]; \
        } loop; \
        alignas(16) float out_s[16 * 128]; \
    } smem; \
    threadgroup float row_m[16]; \
    threadgroup float row_l[16]; \
    glimmer_gqa_attn_gated_p1_impl<VU>( \
        q, k_q, k_s, v_q, v_s, gate, out_direct, part_o, part_m, part_l, p, \
        smem.loop.kv_s, smem.loop.s_sg, smem.loop.p_s, smem.loop.diag_m, \
        smem.loop.s_qs, smem.loop.row_rs, smem.out_s, row_m, row_l, \
        tgid, sg, lane); \
}

DEFINE_GLIMMER_GQA_P1_KERNEL(glimmer_gqa_attn_gated_p1,      0u)
DEFINE_GLIMMER_GQA_P1_KERNEL(glimmer_gqa_attn_gated_p1_vu8,  8u)
DEFINE_GLIMMER_GQA_P1_KERNEL(glimmer_gqa_attn_gated_p1_vu16, 16u)
#undef DEFINE_GLIMMER_GQA_P1_KERNEL

[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_gqa_attn_gated_p2(
    const device float*  part_o [[buffer(0)]], // [num_q_heads, T, splits, 128]
    const device float*  part_m [[buffer(1)]], // [num_q_heads, T, splits]
    const device float*  part_l [[buffer(2)]], // [num_q_heads, T, splits]
    const device bfloat* gate   [[buffer(3)]], // [T, num_q_heads, 128] (unused if has_gate == 0)
    device bfloat*       out    [[buffer(4)]], // [T, num_q_heads, 128]
    constant GlimmerGqaAttnParams& p [[buffer(5)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint D = 128u;
    const uint q_h   = tgid.y;
    const uint q_idx = tgid.z;
    if (q_h >= p.num_q_heads || q_idx >= p.T) {
        return;
    }

    const ulong base = (ulong(q_h) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits);
    float g_max = 0.0f;
    bool  found = false;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        if (part_l[base + ulong(sp)] > 0.0f) {
            const float mv = part_m[base + ulong(sp)];
            if (!found || mv > g_max) {
                g_max = mv;
                found = true;
            }
        }
    }

    float  g_l = 0.0f;
    float4 go  = float4(0.0f);
    if (found) {
        for (uint sp = 0u; sp < p.splits; ++sp) {
            const float lv = part_l[base + ulong(sp)];
            if (lv <= 0.0f) {
                continue;
            }
            const float w = metal::precise::exp(part_m[base + ulong(sp)] - g_max);
            g_l += w * lv;
            const device float* po = part_o + (base + ulong(sp)) * ulong(D) + ulong(lane) * 4ul;
            go = metal::fma(float4(w), float4(po[0], po[1], po[2], po[3]), go);
        }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    float4 ov = go * inv_l;

    const ulong out_base = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h)) * ulong(D) + ulong(lane) * 4ul;
    if (p.has_gate != 0u) {
        const float4 gv = glimmer_load_bf4_f32(gate + out_base);
        ov.x *= glimmer_sigmoid_f32(gv.x);
        ov.y *= glimmer_sigmoid_f32(gv.y);
        ov.z *= glimmer_sigmoid_f32(gv.z);
        ov.w *= glimmer_sigmoid_f32(gv.w);
    }
    glimmer_store_bf4_f32(out + out_base, ov);
}

// =============================================================================
// 4a2. glimmer_gqa_attn_gated_r2_p1:
//      Multi-Row (R=2) KV-Sharing GQA=16 Split-K FlashAttention (`TensorFold` b17a0e4084)
//      Pairs 2 query rows x 16 Q heads (= 32 Q rows = 4 SGs x 8 Q rows/SG, full D=128)
//      over ONE shared 4.25 KiB KV tile (`BK = 8`, simultaneous K[8,136] + V[8,136]),
//      halving KV DRAM bandwidth during DFlash-2 tree verification (`T >= 2`) and
//      prefill!
//      - Only 2 `threadgroup_barrier`s per KV tile (ZERO barrier for softmax or epilogue!)
//      - 8.25 KiB TG SRAM (3 TGs/core on Apple7 M1-M5), 48 live Q+O regs/thread (0 spills)
//      - Handles splits == 1 (direct gated BF16 output) AND splits > 1 (reuses existing
//        `glimmer_gqa_attn_gated_p2` with 0-ULP exact parity!)
//      - Exact per-row sliding window + causal + speculative tree ancestor masks!
// =============================================================================
// Grid: threadgroups = (1, num_kv_heads, ceil(T/2) * splits), threads = (32, 4, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_gqa_attn_gated_r2_p1(
    const device bfloat* q          [[buffer(0)]], // [T, num_q_heads, 128]
    const device char*   k_q        [[buffer(1)]], // [num_kv_heads, k_cap, 128]
    const device half*   k_s        [[buffer(2)]], // [num_kv_heads, k_cap, 4]
    const device char*   v_q        [[buffer(3)]], // [num_kv_heads, k_cap, 128]
    const device half*   v_s        [[buffer(4)]], // [num_kv_heads, k_cap, 4]
    const device bfloat* gate       [[buffer(5)]], // [T, num_q_heads, 128] (unused if has_gate == 0)
    device bfloat*       out_direct [[buffer(6)]], // [T, num_q_heads, 128] (when splits == 1)
    device float*        part_o     [[buffer(7)]], // [num_q_heads, T, splits, 128] (when splits > 1)
    device float*        part_m     [[buffer(8)]], // [num_q_heads, T, splits]
    device float*        part_l     [[buffer(9)]], // [num_q_heads, T, splits]
    constant GlimmerGqaAttnParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3: (row = sg>>1, q_half = sg&1)
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint GQA    = 16u;
    constexpr uint D      = 128u;
    constexpr uint D_PAD  = 136u;
    constexpr uint BK     = 8u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

    const uint kv_h       = tgid.y;
    const uint q_pairs    = (p.T + 1u) >> 1;
    const uint q_sp       = tgid.z;
    const uint pair_raw   = q_sp / p.splits;
    const uint sp         = q_sp % p.splits;
    if (kv_h >= p.num_kv_heads || pair_raw >= q_pairs) {
        return;
    }
    const uint pair_idx = (q_pairs > 1u && p.is_tree == 0u) ? (q_pairs - 1u - pair_raw) : pair_raw;
    const uint q_idx0   = pair_idx * 2u;
    const uint q_idx1   = q_idx0 + 1u;
    const bool has_r1   = (q_idx1 < p.T);

    const uint tid     = sg * 32u + lane;
    const uint sg_row  = sg >> 1; // 0 -> q_idx0, 1 -> q_idx1
    const uint sg_q    = sg & 1u; // 0 -> Q heads 0..7, 1 -> Q heads 8..15
    const uint my_q_idx   = (sg_row == 0u) ? q_idx0 : q_idx1;
    const bool row_active = (sg_row == 0u) || has_r1;

    // 8.25 KiB TG SRAM (3 TGs/core on Apple7):
    //   loop: k_s[8*136] (2176 B) + v_s[8*136] (2176 B) = 4,352 B KV tile
    //       + s_sg[4*64] (1024 B) + p_s[4*64] (512 B) + diag_m[4*64] (1024 B) = 6,912 B
    //   epilogue: out_s[4*8*64] = 8,192 B (private 2 KiB per SG, zero cross-SG barriers!)
    alignas(16) threadgroup union {
        struct {
            alignas(16) half  kv_buf[16 * D_PAD]; // 4,352 B (Q staging, then K[0..7] + V[8..15])
            alignas(16) float s_sg[4 * 64];       // 1,024 B (private 8x8 S tile per SG)
            alignas(16) half  p_s[4 * 64];        //   512 B (private 8x8 P tile per SG)
            alignas(16) float diag_m[4 * 64];     // 1,024 B (private 8x8 diag alpha per SG)
            alignas(16) half  s_qs[2 * BK * 4];   //   128 B (`ember-engine` 65b6ec48 TG SRAM scale offload)
        } loop;
        alignas(16) float out_s[4 * 8 * 64];      // 8,192 B (private 8x64 half-D epilogue per SG)
    } smem;
    threadgroup half*  kv_buf = smem.loop.kv_buf;
    threadgroup half*  k_s_tg = kv_buf;
    threadgroup half*  v_s_tg = kv_buf + BK * D_PAD;
    threadgroup float* s_sg   = smem.loop.s_sg;
    threadgroup half*  p_s    = smem.loop.p_s;
    threadgroup float* diag_m = smem.loop.diag_m;
    threadgroup half*  s_qs   = smem.loop.s_qs;
    threadgroup float row_m[32];
    threadgroup float row_l[32];
    const bool use_sqs = (p.pad1 & 1u) == 0u;

    diag_m[tid]        = 0.0f;
    diag_m[tid + 128u] = 0.0f;
    if (tid < 32u) {
        row_m[tid] = -3.402823466e+38f;
        row_l[tid] = 0.0f;
    }

    // Stage 1: cooperatively load all 16 Q heads of q_idx0 into kv_buf[0..15, D_PAD]
    simdgroup_half8x8  q_mat[16];
    simdgroup_float8x8 o_mat[16];
    {
        const uint q_r  = tid >> 3;
        const uint q_ch = tid & 7u;
        const ulong q0_base = (ulong(q_idx0) * ulong(p.num_q_heads) + ulong(kv_h) * ulong(GQA)) * ulong(D);
        const device bfloat* qsrc = q + q0_base + ulong(q_r) * ulong(D) + ulong(q_ch) * 16ul;
        threadgroup half4* qdst4 = reinterpret_cast<threadgroup half4*>(kv_buf + q_r * D_PAD + q_ch * 16u);
        qdst4[0] = glimmer_load_bf4_h4(qsrc + 0u);
        qdst4[1] = glimmer_load_bf4_h4(qsrc + 4u);
        qdst4[2] = glimmer_load_bf4_h4(qsrc + 8u);
        qdst4[3] = glimmer_load_bf4_h4(qsrc + 12u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_row == 0u) {
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            simdgroup_load(q_mat[c], kv_buf + (sg_q * 8u) * D_PAD + uint(c) * 8u, ulong(D_PAD));
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: cooperatively load all 16 Q heads of q_idx1 (if active) into kv_buf[0..15, D_PAD]
    if (has_r1) {
        const uint q_r  = tid >> 3;
        const uint q_ch = tid & 7u;
        const ulong q1_base = (ulong(q_idx1) * ulong(p.num_q_heads) + ulong(kv_h) * ulong(GQA)) * ulong(D);
        const device bfloat* qsrc = q + q1_base + ulong(q_r) * ulong(D) + ulong(q_ch) * 16ul;
        threadgroup half4* qdst4 = reinterpret_cast<threadgroup half4*>(kv_buf + q_r * D_PAD + q_ch * 16u);
        qdst4[0] = glimmer_load_bf4_h4(qsrc + 0u);
        qdst4[1] = glimmer_load_bf4_h4(qsrc + 4u);
        qdst4[2] = glimmer_load_bf4_h4(qsrc + 8u);
        qdst4[3] = glimmer_load_bf4_h4(qsrc + 12u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg_row == 1u && has_r1) {
        #pragma unroll
        for (int c = 0; c < 16; ++c) {
            simdgroup_load(q_mat[c], kv_buf + (sg_q * 8u) * D_PAD + uint(c) * 8u, ulong(D_PAD));
        }
    }
    #pragma unroll
    for (int c = 0; c < 16; ++c) {
        o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    // Exact per-row key bounds + union Split-K bounds across (q_idx0, q_idx1)
    const uint q_eff0 = (p.is_tree != 0u)
        ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, q_idx0))
        : (p.pos0 + q_idx0);
    const uint j_start0 = (p.window > 0u && q_eff0 >= p.window) ? (q_eff0 + 1u - p.window) : 0u;
    const uint j_end0   = p.pos0 + q_idx0 + 1u;

    uint j_start1 = j_start0;
    uint j_end1   = j_end0;
    if (has_r1) {
        const uint q_eff1 = (p.is_tree != 0u)
            ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, q_idx1))
            : (p.pos0 + q_idx1);
        j_start1 = (p.window > 0u && q_eff1 >= p.window) ? (q_eff1 + 1u - p.window) : 0u;
        j_end1   = p.pos0 + q_idx1 + 1u;
    }

    const uint my_j_start = (sg_row == 0u) ? j_start0 : j_start1;
    const uint my_j_end   = (sg_row == 0u) ? j_end0   : j_end1;
    const uint my_anc_mask = (p.is_tree != 0u && row_active)
        ? ((p.tree_anc_mask[my_q_idx >> 1] >> ((my_q_idx & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;

    const uint u_j_start   = metal::min(j_start0, j_start1);
    const uint u_j_end     = metal::max(j_end0, j_end1);
    const uint n_keys      = u_j_end - u_j_start;
    const uint n_tiles     = (n_keys + BK - 1u) / BK;
    const uint base_tiles  = n_tiles / p.splits;
    const uint extra_tiles = n_tiles % p.splits;
    const uint t_lo        = sp * base_tiles + metal::min(sp, extra_tiles);
    const uint t_hi        = t_lo + base_tiles + ((sp < extra_tiles) ? 1u : 0u);
    const uint k_lo        = u_j_start + metal::min(t_lo * BK, n_keys);
    const uint k_hi        = u_j_start + metal::min(t_hi * BK, n_keys);

    const device char* kq_head = k_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half* ks_head = k_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;
    const device char* vq_head = v_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half* vs_head = v_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;

    // Warp-specialized simultaneous K+V cooperative unpack (sg 0..1 -> K, sg 2..3 -> V):
    // 64 threads = 8 tokens x 8 chunks of 16 dims = 128 B/token coalesced uint4 loads!
    const bool load_v = (sg >= 2u);
    const uint l_tid  = tid & 63u;
    const uint u_tok  = l_tid >> 3; // 0..7
    const uint u_ch   = l_tid & 7u; // 0..7
    const uint u_grp  = u_ch >> 1;  // 0..3
    const device char* src_q = load_v ? vq_head : kq_head;
    const device half* src_s = load_v ? vs_head : ks_head;
    threadgroup half4* u_dst4 = reinterpret_cast<threadgroup half4*>(
        (load_v ? v_s_tg : k_s_tg) + u_tok * D_PAD + u_ch * 16u);

    // Intra-SG 8x8 softmax lane mapping: 32 lanes = 4 rows x 8 keys per pass (2 passes = 8 rows)
    const uint sm_r4 = lane >> 3; // 0..3
    const uint sm_t  = lane & 7u; // 0..7
    const float scale_log2 = p.scale * LOG2E;
    const bool circular = (p.window > 0u);
    uint u_slot_cur = circular ? ((k_lo + u_tok) % p.k_cap) : (k_lo + u_tok);

    for (uint k0 = k_lo; k0 < k_hi; k0 += BK) {
        const uint n_valid = metal::min(BK, k_hi - k0);
        const bool u_valid = (u_tok < n_valid);
        const uint u_slot  = u_slot_cur;

        // Barrier 1: wait for previous iteration's PV MMA reads of v_s_tg before overwriting K+V
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint qs_base = (load_v ? (BK * 4u) : 0u) + u_tok * 4u;
        if (use_sqs) {
            if (u_valid && u_ch < 4u) {
                s_qs[qs_base + u_ch] = src_s[u_slot * 4u + u_ch];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (u_valid) {
            const half4 s4 = use_sqs
                ? half4(s_qs[qs_base + u_grp])
                : half4(src_s[u_slot * 4u + u_grp]);
            const uint4 qv = *reinterpret_cast<const device uint4*>(
                src_q + u_slot * D + u_ch * 16u);
            u_dst4[0] = half4(as_type<char4>(qv.x)) * s4;
            u_dst4[1] = half4(as_type<char4>(qv.y)) * s4;
            u_dst4[2] = half4(as_type<char4>(qv.z)) * s4;
            u_dst4[3] = half4(as_type<char4>(qv.w)) * s4;
        } else {
            u_dst4[0] = half4(0.0h);
            u_dst4[1] = half4(0.0h);
            u_dst4[2] = half4(0.0h);
            u_dst4[3] = half4(0.0h);
        }

        // Barrier 2: BOTH K[8, 128] and V[8, 128] are now ready in TG SRAM!
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (row_active) {
            // S = Q_sg[8, 128] @ K[8, 128]^T -> single 8x8 FP32 MMA tile, zero cross-SG sum!
            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int c = 0; c < 16; ++c) {
                simdgroup_half8x8 k_m;
                simdgroup_load(k_m, k_s_tg + uint(c) * 8u, ulong(D_PAD), ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, q_mat[c], k_m, s0);
            }
            threadgroup float* my_s    = s_sg   + sg * 64u;
            threadgroup half*  my_p    = p_s    + sg * 64u;
            threadgroup float* my_diag = diag_m + sg * 64u;
            simdgroup_store(s0, my_s, ulong(BK));
            simdgroup_barrier(mem_flags::mem_threadgroup);

            const uint k_abs = k0 + sm_t;
            bool sm_valid = (sm_t < n_valid) && (k_abs >= my_j_start) && (k_abs < my_j_end);
            if (sm_valid && p.is_tree != 0u && k_abs >= p.pos0) {
                sm_valid = ((my_anc_mask >> (k_abs - p.pos0)) & 1u) != 0u;
            }
            uint any_v = sm_valid ? 1u : 0u;
            any_v |= metal::simd_shuffle_xor(any_v, ushort(4));
            any_v |= metal::simd_shuffle_xor(any_v, ushort(2));
            any_v |= metal::simd_shuffle_xor(any_v, ushort(1));

            bool sg_grew = false;
            #pragma unroll
            for (uint pass = 0u; pass < 2u; ++pass) {
                const uint rl = pass * 4u + sm_r4; // 0..7
                const uint r  = sg * 8u + rl;      // 0..31
                if (any_v == 0u) {
                    my_p[rl * BK + sm_t] = half(0.0h);
                    if (sm_t == 0u) {
                        my_diag[rl * 8u + rl] = 1.0f;
                    }
                } else {
                    const float sc = sm_valid
                        ? (my_s[rl * BK + sm_t] * scale_log2)
                        : -3.402823466e+38f;

                    float tmax = sc;
                    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(4)));
                    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
                    tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));

                    const float old_l = row_l[r];
                    const float old_m = row_m[r];
                    const bool first  = (old_l == 0.0f);
                    const bool grew   = !first && (tmax > old_m);
                    const float new_m = (first || grew) ? tmax : old_m;
                    const half  ph    = half(sm_valid ? metal::exp2(sc - new_m) : 0.0f);

                    float tsum = float(ph);
                    tsum += metal::simd_shuffle_xor(tsum, ushort(4));
                    tsum += metal::simd_shuffle_xor(tsum, ushort(2));
                    tsum += metal::simd_shuffle_xor(tsum, ushort(1));

                    my_p[rl * BK + sm_t] = ph;
                    if (sm_t == 0u) {
                        if (first) {
                            my_diag[rl * 8u + rl] = 0.0f;
                            row_m[r] = new_m;
                            row_l[r] = tsum;
                        } else if (grew) {
                            const float alpha = metal::exp2(old_m - new_m);
                            my_diag[rl * 8u + rl] = alpha;
                            row_m[r] = new_m;
                            row_l[r] = old_l * alpha + tsum;
                            sg_grew = true;
                        } else {
                            my_diag[rl * 8u + rl] = 1.0f;
                            row_l[r] = old_l + tsum;
                        }
                    }
                }
            }

            const bool any_grew = metal::simd_any(sg_grew);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            if (any_v != 0u) {
                simdgroup_half8x8 p0;
                simdgroup_load(p0, my_p, ulong(BK));
                if (any_grew) {
                    simdgroup_float8x8 a_diag;
                    simdgroup_load(a_diag, my_diag, 8ul);
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        simdgroup_float8x8 scaled;
                        simdgroup_multiply(scaled, a_diag, o_mat[c]);
                        simdgroup_half8x8 v_m;
                        simdgroup_load(v_m, v_s_tg + uint(c) * 8u, ulong(D_PAD));
                        simdgroup_multiply_accumulate(scaled, p0, v_m, scaled);
                        o_mat[c] = scaled;
                    }
                } else {
                    #pragma unroll
                    for (int c = 0; c < 16; ++c) {
                        simdgroup_half8x8 v_m;
                        simdgroup_load(v_m, v_s_tg + uint(c) * 8u, ulong(D_PAD));
                        simdgroup_multiply_accumulate(o_mat[c], p0, v_m, o_mat[c]);
                    }
                }
            }
        }

        u_slot_cur += BK;
        if (circular && u_slot_cur >= p.k_cap) {
            u_slot_cur -= p.k_cap;
        }
    }

    // Single TG barrier before aliasing smem.out_s[4 * 8 * 64] (private 2 KiB per SG!)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!row_active) {
        return;
    }

    threadgroup float* my_out = smem.out_s + sg * (8u * 64u);
    const uint lr_off = lane >> 4;  // 0..1
    const uint lc4    = lane & 15u; // 0..15 (x4 floats = 64 dims)

    #pragma unroll
    for (uint hd = 0u; hd < 2u; ++hd) {
        const uint d_off = hd * 64u;
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_store(o_mat[hd * 8u + uint(c)], my_out + uint(c) * 8u, 64ul);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint rb = 0u; rb < 8u; rb += 2u) {
            const uint lr    = rb + lr_off;
            const uint r_abs = sg * 8u + lr;
            const uint q_h   = kv_h * GQA + sg_q * 8u + lr;
            float4 ov = *reinterpret_cast<const threadgroup float4*>(my_out + lr * 64u + lc4 * 4u);
            if (p.splits == 1u) {
                const float inv_l = (row_l[r_abs] > 0.0f) ? (1.0f / row_l[r_abs]) : 0.0f;
                ov *= inv_l;
                const ulong out_base =
                    (ulong(my_q_idx) * ulong(p.num_q_heads) + ulong(q_h)) * ulong(D)
                    + ulong(d_off + lc4 * 4u);
                if (p.has_gate != 0u) {
                    const float4 gv = glimmer_load_bf4_f32(gate + out_base);
                    ov.x *= glimmer_sigmoid_f32(gv.x);
                    ov.y *= glimmer_sigmoid_f32(gv.y);
                    ov.z *= glimmer_sigmoid_f32(gv.z);
                    ov.w *= glimmer_sigmoid_f32(gv.w);
                }
                glimmer_store_bf4_f32(out_direct + out_base, ov);
            } else {
                const ulong slot =
                    (ulong(q_h) * ulong(p.T) + ulong(my_q_idx)) * ulong(p.splits) + ulong(sp);
                *reinterpret_cast<device float4*>(
                    part_o + slot * ulong(D) + ulong(d_off + lc4 * 4u)) = ov;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.splits > 1u && lane < 8u) {
        const uint r_abs = sg * 8u + lane;
        const uint q_h   = kv_h * GQA + sg_q * 8u + lane;
        const ulong slot =
            (ulong(q_h) * ulong(p.T) + ulong(my_q_idx)) * ulong(p.splits) + ulong(sp);
        part_m[slot] = (row_l[r_abs] > 0.0f) ? (row_m[r_abs] * LN2) : -3.402823466e+38f;
        part_l[slot] = row_l[r_abs];
    }
}

// =============================================================================
// 4b. glimmer_gqa_attn_gated_1pass:
//     Dedicated 1-Pass Branchless BK=32 (4x8-Token Unrolled) Hardware MMA GQA
//     32Q/2KV FlashAttention + Fused OutGate for SWA (<= 2048) & Global (<= 4096)
//     decode/verify (`T = 1..16`).
//     - Processes 32 KV tokens (4x 8-token MMA tiles) per branchless full-tile
//       iteration -> 2x fewer barriers, 2x fewer softmax/rescale passes, zero
//       per-token validity/tree branches in the main causal prefix!
//     - Clean tail pass for `rem < 32` and optional tree suffix.
//     - 14.0 KB TG SRAM (aliases epilogue out_s), 128 threads (4 SGs).
// =============================================================================
// Grid: threadgroups = (1, num_kv_heads, T), threads = (32, 4, 1)

template <uint V_UNROLL>
static inline void glimmer_gqa_attn_gated_1pass_impl(
    const device bfloat* q,
    const device char*   k_q,
    const device half*   k_s,
    const device char*   v_q,
    const device half*   v_s,
    const device bfloat* gate,
    device bfloat*       out,
    constant GlimmerGqaAttnParams& p,
    threadgroup half*    kv_s,
    threadgroup float*   s_sg,
    threadgroup half*    p_s,
    threadgroup float*   diag_m,
    threadgroup half*    s_qs,
    threadgroup uchar*   row_rs,
    threadgroup float*   out_s,
    threadgroup float*   row_m,
    threadgroup float*   row_l,
    uint3 tgid,
    uint  sg,
    uint  lane)
{
    constexpr uint GQA   = 16u;
    constexpr uint D     = 128u;
    constexpr uint D_PAD = 136u;
    constexpr uint BK    = 32u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint kv_h      = tgid.y;
    const uint q_idx_raw = tgid.z;
    if (kv_h >= p.num_kv_heads || q_idx_raw >= p.T) {
        return;
    }
    // Reverse causal Q-block launch order (TensorFold PR #10962): 0-ULP identical.
    const uint q_idx = (p.T > 1u && p.is_tree == 0u) ? (p.T - 1u - q_idx_raw) : q_idx_raw;

    const uint tid  = sg * 32u + lane;
    const uint sg_q = sg >> 1; // 0 -> Q rows 0..7, 1 -> Q rows 8..15
    const uint sg_d = sg & 1u; // 0 -> dims 0..63,  1 -> dims 64..127

    const bool use_sqs = (p.pad1 & 1u) == 0u;

    diag_m[tid] = 0.0f;
    if (tid < GQA) {
        row_m[tid]  = -3.402823466e+38f;
        row_l[tid]  = 0.0f;
        row_rs[tid] = 0u;
    }

    // Cooperatively load all 16 Q heads for (q_idx, kv_h) into kv_s[0..15, D_PAD]
    const ulong q_group_base = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(kv_h) * ulong(GQA)) * ulong(D);
    {
        const uint q_row = tid >> 3; // 0..15
        const uint q_ch  = tid & 7u; // 0..7 (16 elems each)
        const device bfloat* qsrc = q + q_group_base + ulong(q_row) * ulong(D) + ulong(q_ch) * 16ul;
        threadgroup half4* qdst4 = reinterpret_cast<threadgroup half4*>(kv_s + q_row * D_PAD + q_ch * 16u);
        qdst4[0] = glimmer_load_bf4_h4(qsrc + 0u);
        qdst4[1] = glimmer_load_bf4_h4(qsrc + 4u);
        qdst4[2] = glimmer_load_bf4_h4(qsrc + 8u);
        qdst4[3] = glimmer_load_bf4_h4(qsrc + 12u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8  q_mat[8];
    simdgroup_float8x8 o_mat[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_load(q_mat[c], kv_s + (sg_q * 8u) * D_PAD + sg_d * 64u + uint(c) * 8u, ulong(D_PAD));
        o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_eff_pos = (p.is_tree != 0u)
        ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, q_idx))
        : (p.pos0 + q_idx);
    const uint k_lo = (p.window > 0u && q_eff_pos >= p.window) ? (q_eff_pos + 1u - p.window) : 0u;
    const uint k_hi = p.pos0 + q_idx + 1u;
    const uint main_end = (p.is_tree != 0u) ? metal::clamp(p.pos0, k_lo, k_hi) : k_hi;
    const uint q_anc_mask = (p.is_tree != 0u)
        ? ((p.tree_anc_mask[q_idx >> 1] >> ((q_idx & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;

    const device char* kq_head = k_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half* ks_head = k_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;
    const device char* vq_head = v_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half* vs_head = v_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;

    const uint u_tok = tid >> 3;  // 0..15 (loads tok u_tok and u_tok + 16)
    const uint u_ch  = tid & 7u;  // 0..7
    const uint u_grp = u_ch >> 1; // 0..3
    threadgroup half4* u_dst4_0 = reinterpret_cast<threadgroup half4*>(kv_s + u_tok * D_PAD + u_ch * 16u);
    threadgroup half4* u_dst4_1 = reinterpret_cast<threadgroup half4*>(kv_s + (u_tok + 16u) * D_PAD + u_ch * 16u);

    const float scale_log2 = p.scale * LOG2E;
    const bool circular = (p.window > 0u);
    uint k0 = k_lo;
    uint u_slot0_cur = circular ? ((k_lo + u_tok) % p.k_cap) : (k_lo + u_tok);
    uint u_slot1_cur = circular ? ((k_lo + u_tok + 16u) % p.k_cap) : (k_lo + u_tok + 16u);

    // 1. Branchless full BK=32 (4x 8-token MMA tiles) causal prefix loop
    for (; k0 + BK <= main_end; k0 += BK) {
        const uint s0_slot = u_slot0_cur;
        const uint s1_slot = u_slot1_cur;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperative Q8 K unpack for 32 tokens (2x 128-bit loads/thread, 32-bit uint intra-head offset)
        {
            if (use_sqs) {
                if (u_ch < 4u) {
                    s_qs[u_tok * 4u + u_ch] = ks_head[s0_slot * 4u + u_ch];
                } else {
                    s_qs[(u_tok + 16u) * 4u + (u_ch - 4u)] = ks_head[s1_slot * 4u + (u_ch - 4u)];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const half4 sk0 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(ks_head[s0_slot * 4u + u_grp]);
            const uint4 qv0 = *reinterpret_cast<const device uint4*>(
                kq_head + s0_slot * D + u_ch * 16u);
            u_dst4_0[0] = half4(as_type<char4>(qv0.x)) * sk0;
            u_dst4_0[1] = half4(as_type<char4>(qv0.y)) * sk0;
            u_dst4_0[2] = half4(as_type<char4>(qv0.z)) * sk0;
            u_dst4_0[3] = half4(as_type<char4>(qv0.w)) * sk0;

            const half4 sk1 = use_sqs
                ? half4(s_qs[(u_tok + 16u) * 4u + u_grp])
                : half4(ks_head[s1_slot * 4u + u_grp]);
            const uint4 qv1 = *reinterpret_cast<const device uint4*>(
                kq_head + s1_slot * D + u_ch * 16u);
            u_dst4_1[0] = half4(as_type<char4>(qv1.x)) * sk1;
            u_dst4_1[1] = half4(as_type<char4>(qv1.y)) * sk1;
            u_dst4_1[2] = half4(as_type<char4>(qv1.z)) * sk1;
            u_dst4_1[3] = half4(as_type<char4>(qv1.w)) * sk1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q @ K^T across 4x 8-token MMA tiles (32 tokens)
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint col_off = sg_d * 64u + uint(c) * 8u;
            simdgroup_half8x8 k0_m, k1_m, k2_m, k3_m;
            simdgroup_load(k0_m, kv_s +  0u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k1_m, kv_s +  8u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k2_m, kv_s + 16u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k3_m, kv_s + 24u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[c], k0_m, s0);
            simdgroup_multiply_accumulate(s1, q_mat[c], k1_m, s1);
            simdgroup_multiply_accumulate(s2, q_mat[c], k2_m, s2);
            simdgroup_multiply_accumulate(s3, q_mat[c], k3_m, s3);
        }
        simdgroup_store(s0, s_sg + sg * 256u +  0u, ulong(BK));
        simdgroup_store(s1, s_sg + sg * 256u +  8u, ulong(BK));
        simdgroup_store(s2, s_sg + sg * 256u + 16u, ulong(BK));
        simdgroup_store(s3, s_sg + sg * 256u + 24u, ulong(BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Branchless online base-2 softmax with lazy running-max guard (skips exp2 & l rescale when tmax <= old_m)
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r = sg * 4u + rr;
            const uint rq = r >> 3;
            const uint rl = r & 7u;
            const uint idx = rl * BK + lane;
            const float sc = (s_sg[(rq * 2u) * 256u + idx] + s_sg[(rq * 2u + 1u) * 256u + idx]) * scale_log2;
            const float tmax = metal::simd_max(sc);

            const float old_l = row_l[r];
            const float old_m = row_m[r];
            const bool first  = (old_l == 0.0f);
            const bool grew   = !first && (tmax > old_m);
            const float new_m = (first || grew) ? tmax : old_m;
            const half  ph    = half(metal::exp2(sc - new_m));
            const float tsum  = metal::simd_sum(float(ph));

            p_s[r * BK + lane] = ph;
            if (lane == 0u) {
                if (first) {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + rl * 8u + rl] = 0.0f;
                    row_m[r] = new_m;
                    row_l[r] = tsum;
                } else if (grew) {
                    const float alpha = metal::exp2(old_m - new_m);
                    row_rs[r] = uchar(1u);
                    diag_m[rq * 64u + rl * 8u + rl] = alpha;
                    row_m[r] = new_m;
                    row_l[r] = old_l * alpha + tsum;
                } else {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + rl * 8u + rl] = 1.0f;
                    row_l[r] = old_l + tsum;
                }
            }
        }

        // Cooperative Q8 V unpack for 32 tokens (32-bit uint intra-head offset)
        {
            if (use_sqs) {
                if (u_ch < 4u) {
                    s_qs[u_tok * 4u + u_ch] = vs_head[s0_slot * 4u + u_ch];
                } else {
                    s_qs[(u_tok + 16u) * 4u + (u_ch - 4u)] = vs_head[s1_slot * 4u + (u_ch - 4u)];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const half4 sv0 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(vs_head[s0_slot * 4u + u_grp]);
            const uint4 qv0 = *reinterpret_cast<const device uint4*>(
                vq_head + s0_slot * D + u_ch * 16u);
            u_dst4_0[0] = half4(as_type<char4>(qv0.x)) * sv0;
            u_dst4_0[1] = half4(as_type<char4>(qv0.y)) * sv0;
            u_dst4_0[2] = half4(as_type<char4>(qv0.z)) * sv0;
            u_dst4_0[3] = half4(as_type<char4>(qv0.w)) * sv0;

            const half4 sv1 = use_sqs
                ? half4(s_qs[(u_tok + 16u) * 4u + u_grp])
                : half4(vs_head[s1_slot * 4u + u_grp]);
            const uint4 qv1 = *reinterpret_cast<const device uint4*>(
                vq_head + s1_slot * D + u_ch * 16u);
            u_dst4_1[0] = half4(as_type<char4>(qv1.x)) * sv1;
            u_dst4_1[1] = half4(as_type<char4>(qv1.y)) * sv1;
            u_dst4_1[2] = half4(as_type<char4>(qv1.z)) * sv1;
            u_dst4_1[3] = half4(as_type<char4>(qv1.w)) * sv1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = alpha * O + P @ V across 4x 8-token MMA tiles
        simdgroup_half8x8 p0, p1, p2, p3;
        simdgroup_load(p0, p_s + sg_q * 256u +  0u, ulong(BK));
        simdgroup_load(p1, p_s + sg_q * 256u +  8u, ulong(BK));
        simdgroup_load(p2, p_s + sg_q * 256u + 16u, ulong(BK));
        simdgroup_load(p3, p_s + sg_q * 256u + 24u, ulong(BK));

        const ulong rs_mask = reinterpret_cast<const threadgroup ulong*>(row_rs)[sg_q];
        glimmer_pv_accum_bk32<V_UNROLL>(o_mat, kv_s, p0, p1, p2, p3, rs_mask, diag_m, sg_q, sg_d);

        u_slot0_cur += BK;
        if (circular && u_slot0_cur >= p.k_cap) {
            u_slot0_cur -= p.k_cap;
        }
        u_slot1_cur += BK;
        if (circular && u_slot1_cur >= p.k_cap) {
            u_slot1_cur -= p.k_cap;
        }
    }

    // 2. Clean tail pass for remainder [k0, k_hi) (covers rem < 32 and optional tree suffix)
    for (; k0 < k_hi; k0 += BK) {
        const uint n_valid = metal::min(BK, k_hi - k0);
        const bool u0_valid = (u_tok < n_valid);
        const bool u1_valid = ((u_tok + 16u) < n_valid);
        const uint s0_slot = circular ? ((k0 + u_tok) % p.k_cap) : (k0 + u_tok);
        const uint s1_slot = circular ? ((k0 + u_tok + 16u) % p.k_cap) : (k0 + u_tok + 16u);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (use_sqs) {
            if (u_ch < 4u) {
                if (u0_valid) {
                    s_qs[u_tok * 4u + u_ch] = ks_head[s0_slot * 4u + u_ch];
                }
            } else {
                if (u1_valid) {
                    s_qs[(u_tok + 16u) * 4u + (u_ch - 4u)] = ks_head[s1_slot * 4u + (u_ch - 4u)];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (u0_valid) {
            const half4 sk0 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(ks_head[s0_slot * 4u + u_grp]);
            const uint4 qv0 = *reinterpret_cast<const device uint4*>(
                kq_head + s0_slot * D + u_ch * 16u);
            u_dst4_0[0] = half4(as_type<char4>(qv0.x)) * sk0;
            u_dst4_0[1] = half4(as_type<char4>(qv0.y)) * sk0;
            u_dst4_0[2] = half4(as_type<char4>(qv0.z)) * sk0;
            u_dst4_0[3] = half4(as_type<char4>(qv0.w)) * sk0;
        } else {
            u_dst4_0[0] = half4(0.0h);
            u_dst4_0[1] = half4(0.0h);
            u_dst4_0[2] = half4(0.0h);
            u_dst4_0[3] = half4(0.0h);
        }
        if (u1_valid) {
            const half4 sk1 = use_sqs
                ? half4(s_qs[(u_tok + 16u) * 4u + u_grp])
                : half4(ks_head[s1_slot * 4u + u_grp]);
            const uint4 qv1 = *reinterpret_cast<const device uint4*>(
                kq_head + s1_slot * D + u_ch * 16u);
            u_dst4_1[0] = half4(as_type<char4>(qv1.x)) * sk1;
            u_dst4_1[1] = half4(as_type<char4>(qv1.y)) * sk1;
            u_dst4_1[2] = half4(as_type<char4>(qv1.z)) * sk1;
            u_dst4_1[3] = half4(as_type<char4>(qv1.w)) * sk1;
        } else {
            u_dst4_1[0] = half4(0.0h);
            u_dst4_1[1] = half4(0.0h);
            u_dst4_1[2] = half4(0.0h);
            u_dst4_1[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint col_off = sg_d * 64u + uint(c) * 8u;
            simdgroup_half8x8 k0_m, k1_m, k2_m, k3_m;
            simdgroup_load(k0_m, kv_s +  0u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k1_m, kv_s +  8u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k2_m, kv_s + 16u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k3_m, kv_s + 24u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[c], k0_m, s0);
            simdgroup_multiply_accumulate(s1, q_mat[c], k1_m, s1);
            simdgroup_multiply_accumulate(s2, q_mat[c], k2_m, s2);
            simdgroup_multiply_accumulate(s3, q_mat[c], k3_m, s3);
        }
        simdgroup_store(s0, s_sg + sg * 256u +  0u, ulong(BK));
        simdgroup_store(s1, s_sg + sg * 256u +  8u, ulong(BK));
        simdgroup_store(s2, s_sg + sg * 256u + 16u, ulong(BK));
        simdgroup_store(s3, s_sg + sg * 256u + 24u, ulong(BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool sm_valid = (lane < n_valid);
        if (sm_valid && p.is_tree != 0u) {
            const uint k_abs = k0 + lane;
            if (k_abs >= p.pos0) {
                const uint node_j = k_abs - p.pos0;
                sm_valid = ((q_anc_mask >> node_j) & 1u) != 0u;
            }
        }
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r = sg * 4u + rr;
            const uint rq = r >> 3;
            const uint rl = r & 7u;
            const uint idx = rl * BK + lane;
            const float sc = sm_valid
                ? ((s_sg[(rq * 2u) * 256u + idx] + s_sg[(rq * 2u + 1u) * 256u + idx]) * scale_log2)
                : -3.402823466e+38f;
            const float tmax = metal::simd_max(sc);

            const float old_l = row_l[r];
            const float old_m = row_m[r];
            const bool first  = (old_l == 0.0f);
            const bool grew   = !first && (tmax > old_m);
            const float new_m = (first || grew) ? tmax : old_m;
            const float pv    = sm_valid ? metal::exp2(sc - new_m) : 0.0f;
            const half  ph    = half(pv);
            const float tsum  = metal::simd_sum(float(ph));

            p_s[r * BK + lane] = ph;
            if (lane == 0u) {
                if (first) {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + rl * 8u + rl] = 0.0f;
                    row_m[r] = new_m;
                    row_l[r] = tsum;
                } else if (grew) {
                    const float alpha = metal::exp2(old_m - new_m);
                    row_rs[r] = uchar(1u);
                    diag_m[rq * 64u + rl * 8u + rl] = alpha;
                    row_m[r] = new_m;
                    row_l[r] = old_l * alpha + tsum;
                } else {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + rl * 8u + rl] = 1.0f;
                    row_l[r] = old_l + tsum;
                }
            }
        }

        if (use_sqs) {
            if (u_ch < 4u) {
                if (u0_valid) {
                    s_qs[u_tok * 4u + u_ch] = vs_head[s0_slot * 4u + u_ch];
                }
            } else {
                if (u1_valid) {
                    s_qs[(u_tok + 16u) * 4u + (u_ch - 4u)] = vs_head[s1_slot * 4u + (u_ch - 4u)];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (u0_valid) {
            const half4 sv0 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(vs_head[s0_slot * 4u + u_grp]);
            const uint4 qv0 = *reinterpret_cast<const device uint4*>(
                vq_head + s0_slot * D + u_ch * 16u);
            u_dst4_0[0] = half4(as_type<char4>(qv0.x)) * sv0;
            u_dst4_0[1] = half4(as_type<char4>(qv0.y)) * sv0;
            u_dst4_0[2] = half4(as_type<char4>(qv0.z)) * sv0;
            u_dst4_0[3] = half4(as_type<char4>(qv0.w)) * sv0;
        } else {
            u_dst4_0[0] = half4(0.0h);
            u_dst4_0[1] = half4(0.0h);
            u_dst4_0[2] = half4(0.0h);
            u_dst4_0[3] = half4(0.0h);
        }
        if (u1_valid) {
            const half4 sv1 = use_sqs
                ? half4(s_qs[(u_tok + 16u) * 4u + u_grp])
                : half4(vs_head[s1_slot * 4u + u_grp]);
            const uint4 qv1 = *reinterpret_cast<const device uint4*>(
                vq_head + s1_slot * D + u_ch * 16u);
            u_dst4_1[0] = half4(as_type<char4>(qv1.x)) * sv1;
            u_dst4_1[1] = half4(as_type<char4>(qv1.y)) * sv1;
            u_dst4_1[2] = half4(as_type<char4>(qv1.z)) * sv1;
            u_dst4_1[3] = half4(as_type<char4>(qv1.w)) * sv1;
        } else {
            u_dst4_1[0] = half4(0.0h);
            u_dst4_1[1] = half4(0.0h);
            u_dst4_1[2] = half4(0.0h);
            u_dst4_1[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1, p2, p3;
        simdgroup_load(p0, p_s + sg_q * 256u +  0u, ulong(BK));
        simdgroup_load(p1, p_s + sg_q * 256u +  8u, ulong(BK));
        simdgroup_load(p2, p_s + sg_q * 256u + 16u, ulong(BK));
        simdgroup_load(p3, p_s + sg_q * 256u + 24u, ulong(BK));

        const ulong rs_mask = reinterpret_cast<const threadgroup ulong*>(row_rs)[sg_q];
        glimmer_pv_accum_bk32<V_UNROLL>(o_mat, kv_s, p0, p1, p2, p3, rs_mask, diag_m, sg_q, sg_d);
    }

    // Store o_mat[8] to out_s[16, 128] (aliases smem after loop completes)
    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_store(o_mat[c], out_s + (sg_q * 8u) * D + sg_d * 64u + uint(c) * 8u, ulong(D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Vectorized 4-wide epilogue: normalize by inv_l, apply sigmoid(gate), store BF16 directly
    #pragma unroll
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint r = sg + rr * 4u;
        const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
        const uint q_h = kv_h * GQA + r;
        const ulong out_base =
            (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h)) * ulong(D) + ulong(lane) * 4ul;
        const threadgroup float* os = out_s + r * D + lane * 4u;
        float4 ov = float4(os[0], os[1], os[2], os[3]) * inv_l;
        if (p.has_gate != 0u) {
            const float4 gv = glimmer_load_bf4_f32(gate + out_base);
            ov.x *= glimmer_sigmoid_f32(gv.x);
            ov.y *= glimmer_sigmoid_f32(gv.y);
            ov.z *= glimmer_sigmoid_f32(gv.z);
            ov.w *= glimmer_sigmoid_f32(gv.w);
        }
        glimmer_store_bf4_f32(out + out_base, ov);
    }
}

#define DEFINE_GLIMMER_GQA_1PASS_KERNEL(NAME, VU) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME( \
    const device bfloat* q          [[buffer(0)]], \
    const device char*   k_q        [[buffer(1)]], \
    const device half*   k_s        [[buffer(2)]], \
    const device char*   v_q        [[buffer(3)]], \
    const device half*   v_s        [[buffer(4)]], \
    const device bfloat* gate       [[buffer(5)]], \
    device bfloat*       out        [[buffer(6)]], \
    constant GlimmerGqaAttnParams& p [[buffer(7)]], \
    uint3 tgid [[threadgroup_position_in_grid]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    alignas(16) threadgroup union { \
        struct { \
            alignas(16) half  kv_s[32 * 136]; \
            alignas(16) float s_sg[4 * 8 * 32]; \
            alignas(16) half  p_s[16 * 32]; \
            alignas(16) float diag_m[2 * 64]; \
            alignas(16) half  s_qs[32 * 4]; \
            alignas(8)  uchar row_rs[16]; \
        } loop; \
        alignas(16) float out_s[16 * 128]; \
    } smem; \
    threadgroup float row_m[16]; \
    threadgroup float row_l[16]; \
    glimmer_gqa_attn_gated_1pass_impl<VU>( \
        q, k_q, k_s, v_q, v_s, gate, out, p, \
        smem.loop.kv_s, smem.loop.s_sg, smem.loop.p_s, smem.loop.diag_m, \
        smem.loop.s_qs, smem.loop.row_rs, smem.out_s, row_m, row_l, \
        tgid, sg, lane); \
}

DEFINE_GLIMMER_GQA_1PASS_KERNEL(glimmer_gqa_attn_gated_1pass,      0u)
DEFINE_GLIMMER_GQA_1PASS_KERNEL(glimmer_gqa_attn_gated_1pass_vu8,  8u)
DEFINE_GLIMMER_GQA_1PASS_KERNEL(glimmer_gqa_attn_gated_1pass_vu16, 16u)
#undef DEFINE_GLIMMER_GQA_1PASS_KERNEL

// =============================================================================
// 4b2. glimmer_gqa_swa_ring4_direct_l1:
//      Apple9+ (M3/M4/M5, arch_gen >= 15) Direct-L1 4-Q-Head SWA Ring Attention
//      (AtomicBot-ai/atomic-engine PR #27) for Q8_0 KV Cache + Fused OutGate.
//      - 4 Q-head groups per KV head (Grid = (4, num_kv_heads, T), TG = (32, 4, 1)):
//        4x higher TG concurrency at T=1..16 with ZERO K/V TG staging and ZERO
//        threadgroup_barriers inside the KV loop!
//      - 4 simdgroups cooperatively split the KV ring 4-ways, streaming Q8_0 K & V
//        directly from L1 into FP32 registers (1 coalesced 128 B cache line/token)
//        reused across all 4 Q heads (4-token unrolled online softmax), followed by
//        a single epilogue barrier + 4-SG log-sum-exp merge (8.3 KB TG SRAM).
//      - Strictly runtime-gated to arch_gen >= 15 in Rust (M1/M2 stay on 1pass MMA).
// =============================================================================
// Grid: threadgroups = (4, num_kv_heads, T), threads = (32, 4, 1)

static inline void glimmer_swa_ring4_accum1(
    const device char* kq_head,
    const device half* ks_head,
    const device char* vq_head,
    const device half* vs_head,
    uint slot,
    uint lane4,
    uint grp,
    float4 q0, float4 q1, float4 q2, float4 q3,
    thread float4& o0, thread float4& o1, thread float4& o2, thread float4& o3,
    thread float& m0, thread float& l0,
    thread float& m1, thread float& l1,
    thread float& m2, thread float& l2,
    thread float& m3, thread float& l3)
{
    constexpr uint D = 128u;
    const float sk = float(ks_head[slot * 4u + grp]);
    const char4 kq = *reinterpret_cast<const device char4*>(kq_head + slot * D + lane4);
    const float4 kf = float4(kq) * sk;

    const float s0 = metal::simd_sum(metal::dot(q0, kf));
    const float s1 = metal::simd_sum(metal::dot(q1, kf));
    const float s2 = metal::simd_sum(metal::dot(q2, kf));
    const float s3 = metal::simd_sum(metal::dot(q3, kf));

    const float sv = float(vs_head[slot * 4u + grp]);
    const char4 vq = *reinterpret_cast<const device char4*>(vq_head + slot * D + lane4);
    const float4 vf = float4(vq) * sv;

    if (l0 == 0.0f) {
        m0 = s0;
        o0 = vf;
        l0 = 1.0f;
    } else if (s0 > m0) {
        const float a = metal::exp2(m0 - s0);
        o0 = metal::fma(o0, a, vf);
        l0 = l0 * a + 1.0f;
        m0 = s0;
    } else {
        const float pv = metal::exp2(s0 - m0);
        o0 = metal::fma(vf, pv, o0);
        l0 += pv;
    }

    if (l1 == 0.0f) {
        m1 = s1;
        o1 = vf;
        l1 = 1.0f;
    } else if (s1 > m1) {
        const float a = metal::exp2(m1 - s1);
        o1 = metal::fma(o1, a, vf);
        l1 = l1 * a + 1.0f;
        m1 = s1;
    } else {
        const float pv = metal::exp2(s1 - m1);
        o1 = metal::fma(vf, pv, o1);
        l1 += pv;
    }

    if (l2 == 0.0f) {
        m2 = s2;
        o2 = vf;
        l2 = 1.0f;
    } else if (s2 > m2) {
        const float a = metal::exp2(m2 - s2);
        o2 = metal::fma(o2, a, vf);
        l2 = l2 * a + 1.0f;
        m2 = s2;
    } else {
        const float pv = metal::exp2(s2 - m2);
        o2 = metal::fma(vf, pv, o2);
        l2 += pv;
    }

    if (l3 == 0.0f) {
        m3 = s3;
        o3 = vf;
        l3 = 1.0f;
    } else if (s3 > m3) {
        const float a = metal::exp2(m3 - s3);
        o3 = metal::fma(o3, a, vf);
        l3 = l3 * a + 1.0f;
        m3 = s3;
    } else {
        const float pv = metal::exp2(s3 - m3);
        o3 = metal::fma(vf, pv, o3);
        l3 += pv;
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_gqa_swa_ring4_direct_l1(
    const device bfloat* q          [[buffer(0)]], // [T, num_q_heads, 128]
    const device char*   k_q        [[buffer(1)]], // [num_kv_heads, k_cap, 128]
    const device half*   k_s        [[buffer(2)]], // [num_kv_heads, k_cap, 4]
    const device char*   v_q        [[buffer(3)]], // [num_kv_heads, k_cap, 128]
    const device half*   v_s        [[buffer(4)]], // [num_kv_heads, k_cap, 4]
    const device bfloat* gate       [[buffer(5)]], // [T, num_q_heads, 128] (unused if has_gate == 0)
    device bfloat*       out        [[buffer(6)]], // [T, num_q_heads, 128]
    constant GlimmerGqaAttnParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3 (KV split, then 1 Q head/SG in epilogue)
    uint  lane [[thread_index_in_simdgroup]])      // 0..31 (4 dims/lane = 128 dims)
{
    constexpr uint GQA   = 16u;
    constexpr uint D     = 128u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint q_grp     = tgid.x; // 0..3 (4 Q heads per TG)
    const uint kv_h      = tgid.y;
    const uint q_idx_raw = tgid.z;
    const uint q_h_base  = kv_h * GQA + q_grp * 4u;
    if (kv_h >= p.num_kv_heads || q_idx_raw >= p.T || (q_h_base + 3u) >= p.num_q_heads) {
        return;
    }
    const uint q_idx = (p.T > 1u && p.is_tree == 0u) ? (p.T - 1u - q_idx_raw) : q_idx_raw;

    const float scale_log2 = p.scale * LOG2E;
    const ulong q_row_base = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h_base)) * ulong(D) + ulong(lane) * 4ul;
    const float4 q0 = glimmer_load_bf4_f32(q + q_row_base + 0ul * ulong(D)) * scale_log2;
    const float4 q1 = glimmer_load_bf4_f32(q + q_row_base + 1ul * ulong(D)) * scale_log2;
    const float4 q2 = glimmer_load_bf4_f32(q + q_row_base + 2ul * ulong(D)) * scale_log2;
    const float4 q3 = glimmer_load_bf4_f32(q + q_row_base + 3ul * ulong(D)) * scale_log2;

    float4 o0 = float4(0.0f), o1 = float4(0.0f), o2 = float4(0.0f), o3 = float4(0.0f);
    float m0 = -3.402823466e+38f, l0 = 0.0f;
    float m1 = -3.402823466e+38f, l1 = 0.0f;
    float m2 = -3.402823466e+38f, l2 = 0.0f;
    float m3 = -3.402823466e+38f, l3 = 0.0f;

    const uint q_eff_pos = (p.is_tree != 0u)
        ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, q_idx))
        : (p.pos0 + q_idx);
    const uint k_lo = (p.window > 0u && q_eff_pos >= p.window) ? (q_eff_pos + 1u - p.window) : 0u;
    const uint k_hi = p.pos0 + q_idx + 1u;
    const uint q_anc_mask = (p.is_tree != 0u)
        ? ((p.tree_anc_mask[q_idx >> 1] >> ((q_idx & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;

    // 4-token aligned balanced intra-TG Split-K across the 4 simdgroups (zero loop barriers!)
    const uint n_keys  = k_hi - k_lo;
    const uint n_blk4  = (n_keys + 3u) >> 2;
    const uint base_b  = n_blk4 >> 2;
    const uint extra_b = n_blk4 & 3u;
    const uint b_lo    = sg * base_b + metal::min(sg, extra_b);
    const uint b_hi    = b_lo + base_b + ((sg < extra_b) ? 1u : 0u);
    const uint sg_lo   = k_lo + metal::min(b_lo * 4u, n_keys);
    const uint sg_hi   = k_lo + metal::min(b_hi * 4u, n_keys);
    const uint sg_main = (p.is_tree != 0u) ? metal::clamp(p.pos0, sg_lo, sg_hi) : sg_hi;

    const device char* kq_head = k_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half* ks_head = k_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;
    const device char* vq_head = v_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half* vs_head = v_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;

    const uint grp   = lane >> 3; // 0..3 (32-dim Q8_0 scale group)
    const uint lane4 = lane * 4u;
    const bool circular = (p.window > 0u);

    // 1. Branchless 4-token unrolled Direct-L1 causal ring loop (32-bit uint KV offsets + lazy running-max)
    uint k0 = sg_lo;
    uint slot_cur = circular ? (sg_lo % p.k_cap) : sg_lo;
    for (; k0 + 4u <= sg_main; k0 += 4u) {
        uint s0 = slot_cur;
        uint s1 = slot_cur + 1u;
        uint s2 = slot_cur + 2u;
        uint s3 = slot_cur + 3u;
        if (circular && s3 >= p.k_cap) {
            s1 = (s1 >= p.k_cap) ? (s1 - p.k_cap) : s1;
            s2 = (s2 >= p.k_cap) ? (s2 - p.k_cap) : s2;
            s3 = (s3 >= p.k_cap) ? (s3 - p.k_cap) : s3;
        }

        const float4 kf0 = float4(*reinterpret_cast<const device char4*>(kq_head + s0 * D + lane4))
            * float(ks_head[s0 * 4u + grp]);
        const float4 kf1 = float4(*reinterpret_cast<const device char4*>(kq_head + s1 * D + lane4))
            * float(ks_head[s1 * 4u + grp]);
        const float4 kf2 = float4(*reinterpret_cast<const device char4*>(kq_head + s2 * D + lane4))
            * float(ks_head[s2 * 4u + grp]);
        const float4 kf3 = float4(*reinterpret_cast<const device char4*>(kq_head + s3 * D + lane4))
            * float(ks_head[s3 * 4u + grp]);

        const float s0_0 = metal::simd_sum(metal::dot(q0, kf0));
        const float s0_1 = metal::simd_sum(metal::dot(q0, kf1));
        const float s0_2 = metal::simd_sum(metal::dot(q0, kf2));
        const float s0_3 = metal::simd_sum(metal::dot(q0, kf3));

        const float s1_0 = metal::simd_sum(metal::dot(q1, kf0));
        const float s1_1 = metal::simd_sum(metal::dot(q1, kf1));
        const float s1_2 = metal::simd_sum(metal::dot(q1, kf2));
        const float s1_3 = metal::simd_sum(metal::dot(q1, kf3));

        const float s2_0 = metal::simd_sum(metal::dot(q2, kf0));
        const float s2_1 = metal::simd_sum(metal::dot(q2, kf1));
        const float s2_2 = metal::simd_sum(metal::dot(q2, kf2));
        const float s2_3 = metal::simd_sum(metal::dot(q2, kf3));

        const float s3_0 = metal::simd_sum(metal::dot(q3, kf0));
        const float s3_1 = metal::simd_sum(metal::dot(q3, kf1));
        const float s3_2 = metal::simd_sum(metal::dot(q3, kf2));
        const float s3_3 = metal::simd_sum(metal::dot(q3, kf3));

        // 4-token block online-softmax with lazy running-max (skips exp2 + o/l rescaling when tmax <= m)
        float4 p0, p1, p2, p3;
        {
            const float tmax = metal::max(metal::max(s0_0, s0_1), metal::max(s0_2, s0_3));
            if (l0 == 0.0f) {
                m0 = tmax;
                p0 = float4(metal::exp2(s0_0 - tmax), metal::exp2(s0_1 - tmax), metal::exp2(s0_2 - tmax), metal::exp2(s0_3 - tmax));
                l0 = (p0.x + p0.y) + (p0.z + p0.w);
            } else if (tmax > m0) {
                const float a = metal::exp2(m0 - tmax);
                m0 = tmax;
                p0 = float4(metal::exp2(s0_0 - tmax), metal::exp2(s0_1 - tmax), metal::exp2(s0_2 - tmax), metal::exp2(s0_3 - tmax));
                o0 *= a;
                l0 = l0 * a + ((p0.x + p0.y) + (p0.z + p0.w));
            } else {
                p0 = float4(metal::exp2(s0_0 - m0), metal::exp2(s0_1 - m0), metal::exp2(s0_2 - m0), metal::exp2(s0_3 - m0));
                l0 += (p0.x + p0.y) + (p0.z + p0.w);
            }
        }
        {
            const float tmax = metal::max(metal::max(s1_0, s1_1), metal::max(s1_2, s1_3));
            if (l1 == 0.0f) {
                m1 = tmax;
                p1 = float4(metal::exp2(s1_0 - tmax), metal::exp2(s1_1 - tmax), metal::exp2(s1_2 - tmax), metal::exp2(s1_3 - tmax));
                l1 = (p1.x + p1.y) + (p1.z + p1.w);
            } else if (tmax > m1) {
                const float a = metal::exp2(m1 - tmax);
                m1 = tmax;
                p1 = float4(metal::exp2(s1_0 - tmax), metal::exp2(s1_1 - tmax), metal::exp2(s1_2 - tmax), metal::exp2(s1_3 - tmax));
                o1 *= a;
                l1 = l1 * a + ((p1.x + p1.y) + (p1.z + p1.w));
            } else {
                p1 = float4(metal::exp2(s1_0 - m1), metal::exp2(s1_1 - m1), metal::exp2(s1_2 - m1), metal::exp2(s1_3 - m1));
                l1 += (p1.x + p1.y) + (p1.z + p1.w);
            }
        }
        {
            const float tmax = metal::max(metal::max(s2_0, s2_1), metal::max(s2_2, s2_3));
            if (l2 == 0.0f) {
                m2 = tmax;
                p2 = float4(metal::exp2(s2_0 - tmax), metal::exp2(s2_1 - tmax), metal::exp2(s2_2 - tmax), metal::exp2(s2_3 - tmax));
                l2 = (p2.x + p2.y) + (p2.z + p2.w);
            } else if (tmax > m2) {
                const float a = metal::exp2(m2 - tmax);
                m2 = tmax;
                p2 = float4(metal::exp2(s2_0 - tmax), metal::exp2(s2_1 - tmax), metal::exp2(s2_2 - tmax), metal::exp2(s2_3 - tmax));
                o2 *= a;
                l2 = l2 * a + ((p2.x + p2.y) + (p2.z + p2.w));
            } else {
                p2 = float4(metal::exp2(s2_0 - m2), metal::exp2(s2_1 - m2), metal::exp2(s2_2 - m2), metal::exp2(s2_3 - m2));
                l2 += (p2.x + p2.y) + (p2.z + p2.w);
            }
        }
        {
            const float tmax = metal::max(metal::max(s3_0, s3_1), metal::max(s3_2, s3_3));
            if (l3 == 0.0f) {
                m3 = tmax;
                p3 = float4(metal::exp2(s3_0 - tmax), metal::exp2(s3_1 - tmax), metal::exp2(s3_2 - tmax), metal::exp2(s3_3 - tmax));
                l3 = (p3.x + p3.y) + (p3.z + p3.w);
            } else if (tmax > m3) {
                const float a = metal::exp2(m3 - tmax);
                m3 = tmax;
                p3 = float4(metal::exp2(s3_0 - tmax), metal::exp2(s3_1 - tmax), metal::exp2(s3_2 - tmax), metal::exp2(s3_3 - tmax));
                o3 *= a;
                l3 = l3 * a + ((p3.x + p3.y) + (p3.z + p3.w));
            } else {
                p3 = float4(metal::exp2(s3_0 - m3), metal::exp2(s3_1 - m3), metal::exp2(s3_2 - m3), metal::exp2(s3_3 - m3));
                l3 += (p3.x + p3.y) + (p3.z + p3.w);
            }
        }

        // Direct-L1 Q8_0 V loads reused across all 4 Q heads in registers (32-bit uint KV offsets)
        {
            const float4 vf0 = float4(*reinterpret_cast<const device char4*>(vq_head + s0 * D + lane4))
                * float(vs_head[s0 * 4u + grp]);
            o0 = metal::fma(vf0, p0.x, o0);
            o1 = metal::fma(vf0, p1.x, o1);
            o2 = metal::fma(vf0, p2.x, o2);
            o3 = metal::fma(vf0, p3.x, o3);
        }
        {
            const float4 vf1 = float4(*reinterpret_cast<const device char4*>(vq_head + s1 * D + lane4))
                * float(vs_head[s1 * 4u + grp]);
            o0 = metal::fma(vf1, p0.y, o0);
            o1 = metal::fma(vf1, p1.y, o1);
            o2 = metal::fma(vf1, p2.y, o2);
            o3 = metal::fma(vf1, p3.y, o3);
        }
        {
            const float4 vf2 = float4(*reinterpret_cast<const device char4*>(vq_head + s2 * D + lane4))
                * float(vs_head[s2 * 4u + grp]);
            o0 = metal::fma(vf2, p0.z, o0);
            o1 = metal::fma(vf2, p1.z, o1);
            o2 = metal::fma(vf2, p2.z, o2);
            o3 = metal::fma(vf2, p3.z, o3);
        }
        {
            const float4 vf3 = float4(*reinterpret_cast<const device char4*>(vq_head + s3 * D + lane4))
                * float(vs_head[s3 * 4u + grp]);
            o0 = metal::fma(vf3, p0.w, o0);
            o1 = metal::fma(vf3, p1.w, o1);
            o2 = metal::fma(vf3, p2.w, o2);
            o3 = metal::fma(vf3, p3.w, o3);
        }

        slot_cur += 4u;
        if (circular && slot_cur >= p.k_cap) {
            slot_cur -= p.k_cap;
        }
    }

    // 2. Remainder < 4 tokens in causal prefix
    for (; k0 < sg_main; ++k0) {
        const uint slot = circular ? (k0 % p.k_cap) : k0;
        glimmer_swa_ring4_accum1(
            kq_head, ks_head, vq_head, vs_head, slot, lane4, grp,
            q0, q1, q2, q3, o0, o1, o2, o3, m0, l0, m1, l1, m2, l2, m3, l3);
    }

    // 3. Optional speculative tree suffix [sg_main, sg_hi)
    if (p.is_tree != 0u && sg_main < sg_hi) {
        for (uint k = sg_main; k < sg_hi; ++k) {
            const uint node_j = k - p.pos0;
            if (((q_anc_mask >> node_j) & 1u) == 0u) {
                continue;
            }
            const uint slot = circular ? (k % p.k_cap) : k;
            glimmer_swa_ring4_accum1(
                kq_head, ks_head, vq_head, vs_head, slot, lane4, grp,
                q0, q1, q2, q3, o0, o1, o2, o3, m0, l0, m1, l1, m2, l2, m3, l3);
        }
    }

    // 4. Single epilogue barrier + 4-SG log-sum-exp merge (each SG finalizes 1 of the 4 Q heads)
    alignas(16) threadgroup float merge_o[4][4][D]; // 8,192 B
    threadgroup float merge_m[4][4];                //    64 B
    threadgroup float merge_l[4][4];                //    64 B

    *reinterpret_cast<threadgroup float4*>(&merge_o[sg][0][lane * 4u]) = o0;
    *reinterpret_cast<threadgroup float4*>(&merge_o[sg][1][lane * 4u]) = o1;
    *reinterpret_cast<threadgroup float4*>(&merge_o[sg][2][lane * 4u]) = o2;
    *reinterpret_cast<threadgroup float4*>(&merge_o[sg][3][lane * 4u]) = o3;
    if (lane == 0u) {
        merge_m[sg][0] = m0; merge_l[sg][0] = l0;
        merge_m[sg][1] = m1; merge_l[sg][1] = l1;
        merge_m[sg][2] = m2; merge_l[sg][2] = l2;
        merge_m[sg][3] = m3; merge_l[sg][3] = l3;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float m_max = -3.402823466e+38f;
    bool any_valid = false;
    #pragma unroll
    for (uint s = 0u; s < 4u; ++s) {
        if (merge_l[s][sg] > 0.0f) {
            m_max = any_valid ? metal::max(m_max, merge_m[s][sg]) : merge_m[s][sg];
            any_valid = true;
        }
    }
    float l_tot = 0.0f;
    float4 o_tot = float4(0.0f);
    if (any_valid) {
        #pragma unroll
        for (uint s = 0u; s < 4u; ++s) {
            const float ls = merge_l[s][sg];
            if (ls > 0.0f) {
                const float ws = metal::exp2(merge_m[s][sg] - m_max);
                l_tot = metal::fma(ls, ws, l_tot);
                const float4 os = *reinterpret_cast<const threadgroup float4*>(&merge_o[s][sg][lane * 4u]);
                o_tot = metal::fma(os, ws, o_tot);
            }
        }
    }
    const float inv_l = (l_tot > 0.0f) ? (1.0f / l_tot) : 0.0f;
    const uint q_h = q_h_base + sg;
    const ulong out_base =
        (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h)) * ulong(D) + ulong(lane) * 4ul;
    float4 ov = o_tot * inv_l;
    if (p.has_gate != 0u) {
        const float4 gv = glimmer_load_bf4_f32(gate + out_base);
        ov.x *= glimmer_sigmoid_f32(gv.x);
        ov.y *= glimmer_sigmoid_f32(gv.y);
        ov.z *= glimmer_sigmoid_f32(gv.z);
        ov.w *= glimmer_sigmoid_f32(gv.w);
    }
    glimmer_store_bf4_f32(out + out_base, ov);
}

// =============================================================================
// 4b3. glimmer_gqa_attn_gated_k8v4_1pass & glimmer_gqa_attn_gated_k8v4_p1:
//      Hardware MMA GQA 32Q/2KV FlashAttention for Mixed K8V4 KV Cache:
//      Q8_0 Keys (128 B + 4 FP16 scales) + Signed Int4 Values (64 B + 4 FP16 scales).
//      - Reuses existing `glimmer_gqa_attn_gated_p2` when `splits > 1`!
//      - 32-bit `uint` intra-head KV offset indexing + lazy running-max softmax.
// =============================================================================

static inline half4 glimmer_unpack_v4_lo4(uint w, half4 sv4) {
    return half4(
        half(int(w << 28u) >> 28),
        half(int(w << 24u) >> 28),
        half(int(w << 20u) >> 28),
        half(int(w << 16u) >> 28)) * sv4;
}

static inline half4 glimmer_unpack_v4_hi4(uint w, half4 sv4) {
    return half4(
        half(int(w << 12u) >> 28),
        half(int(w <<  8u) >> 28),
        half(int(w <<  4u) >> 28),
        half(int(w)        >> 28)) * sv4;
}

[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_gqa_attn_gated_k8v4_p1(
    const device bfloat* q          [[buffer(0)]], // [T, num_q_heads, 128]
    const device char*   k_q        [[buffer(1)]], // [num_kv_heads, k_cap, 128]
    const device half*   k_s        [[buffer(2)]], // [num_kv_heads, k_cap, 4]
    const device uchar*  v_q        [[buffer(3)]], // [num_kv_heads, k_cap, 64]
    const device half*   v_s        [[buffer(4)]], // [num_kv_heads, k_cap, 4]
    const device bfloat* gate       [[buffer(5)]], // [T, num_q_heads, 128]
    device bfloat*       out_direct [[buffer(6)]], // [T, num_q_heads, 128] (when splits == 1)
    device float*        part_o     [[buffer(7)]], // [num_q_heads, T, splits, 128] (when splits > 1)
    device float*        part_m     [[buffer(8)]], // [num_q_heads, T, splits]
    device float*        part_l     [[buffer(9)]], // [num_q_heads, T, splits]
    constant GlimmerGqaAttnParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint GQA   = 16u;
    constexpr uint D     = 128u;
    constexpr uint D_PAD = 136u;
    constexpr uint BK    = 16u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

    const uint kv_h      = tgid.y;
    const uint q_sp      = tgid.z;
    const uint q_idx_raw = q_sp / p.splits;
    const uint sp        = q_sp % p.splits;
    if (kv_h >= p.num_kv_heads || q_idx_raw >= p.T) {
        return;
    }
    const uint q_idx = (p.T > 1u && p.is_tree == 0u) ? (p.T - 1u - q_idx_raw) : q_idx_raw;

    const uint tid  = sg * 32u + lane;
    const uint sg_q = sg >> 1;
    const uint sg_d = sg & 1u;

    alignas(16) threadgroup union {
        struct {
            alignas(16) half  kv_s[16 * D_PAD];
            alignas(16) float s_sg[4 * 8 * BK];
            alignas(16) half  p_s[GQA * BK];
            alignas(16) float diag_m[2 * 64];
            alignas(16) half  s_qs[BK * 4];
            alignas(8)  uchar row_rs[GQA];
        } loop;
        alignas(16) float out_s[GQA * D];
    } smem;
    threadgroup half*  kv_s   = smem.loop.kv_s;
    threadgroup float* s_sg   = smem.loop.s_sg;
    threadgroup half*  p_s    = smem.loop.p_s;
    threadgroup float* diag_m = smem.loop.diag_m;
    threadgroup half*  s_qs   = smem.loop.s_qs;
    threadgroup uchar* row_rs = smem.loop.row_rs;
    threadgroup float* out_s  = smem.out_s;
    threadgroup float row_m[GQA];
    threadgroup float row_l[GQA];
    const bool use_sqs = (p.pad1 & 1u) == 0u;

    diag_m[tid] = 0.0f;
    if (tid < GQA) {
        row_m[tid]  = -3.402823466e+38f;
        row_l[tid]  = 0.0f;
        row_rs[tid] = 0u;
    }

    const ulong q_group_base = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(kv_h) * ulong(GQA)) * ulong(D);
    {
        const uint q_row = tid >> 3;
        const uint q_ch  = tid & 7u;
        const device bfloat* qsrc = q + q_group_base + ulong(q_row) * ulong(D) + ulong(q_ch) * 16ul;
        threadgroup half4* qdst4 = reinterpret_cast<threadgroup half4*>(kv_s + q_row * D_PAD + q_ch * 16u);
        qdst4[0] = glimmer_load_bf4_h4(qsrc + 0u);
        qdst4[1] = glimmer_load_bf4_h4(qsrc + 4u);
        qdst4[2] = glimmer_load_bf4_h4(qsrc + 8u);
        qdst4[3] = glimmer_load_bf4_h4(qsrc + 12u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8  q_mat[8];
    simdgroup_float8x8 o_mat[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_load(q_mat[c], kv_s + (sg_q * 8u) * D_PAD + sg_d * 64u + uint(c) * 8u, ulong(D_PAD));
        o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_eff_pos = (p.is_tree != 0u)
        ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, q_idx))
        : (p.pos0 + q_idx);
    const uint j_start = (p.window > 0u && q_eff_pos >= p.window) ? (q_eff_pos + 1u - p.window) : 0u;
    const uint j_end   = p.pos0 + q_idx + 1u;
    const uint q_anc_mask = (p.is_tree != 0u)
        ? ((p.tree_anc_mask[q_idx >> 1] >> ((q_idx & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;
    const uint n_keys      = j_end - j_start;
    const uint n_tiles     = (n_keys + BK - 1u) / BK;
    const uint base_tiles  = n_tiles / p.splits;
    const uint extra_tiles = n_tiles % p.splits;
    const uint t_lo        = sp * base_tiles + metal::min(sp, extra_tiles);
    const uint t_hi        = t_lo + base_tiles + ((sp < extra_tiles) ? 1u : 0u);
    const uint k_lo        = j_start + metal::min(t_lo * BK, n_keys);
    const uint k_hi        = j_start + metal::min(t_hi * BK, n_keys);

    const device char*  kq_head = k_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half*  ks_head = k_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;
    const device uchar* vq_head = v_q + ulong(kv_h) * ulong(p.k_cap) * 64ul;
    const device half*  vs_head = v_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;

    const uint u_tok = tid >> 3;
    const uint u_ch  = tid & 7u;
    const uint u_grp = u_ch >> 1;
    threadgroup half4* u_dst4 = reinterpret_cast<threadgroup half4*>(kv_s + u_tok * D_PAD + u_ch * 16u);

    const uint sm_rl = tid >> 4;
    const uint sm_t  = tid & 15u;
    const float scale_log2 = p.scale * LOG2E;
    const bool circular = (p.window > 0u);
    uint u_slot_cur = circular ? ((k_lo + u_tok) % p.k_cap) : (k_lo + u_tok);

    for (uint k0 = k_lo; k0 < k_hi; k0 += BK) {
        const uint n_valid = metal::min(BK, k_hi - k0);
        const bool u_valid = (u_tok < n_valid);
        const uint u_slot  = u_slot_cur;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperative Q8_0 K unpack (identical to Q8)
        if (use_sqs) {
            if (u_valid && u_ch < 4u) {
                s_qs[u_tok * 4u + u_ch] = ks_head[u_slot * 4u + u_ch];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (u_valid) {
            const half4 sk4 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(ks_head[u_slot * 4u + u_grp]);
            const uint4 qv  = *reinterpret_cast<const device uint4*>(
                kq_head + u_slot * D + u_ch * 16u);
            u_dst4[0] = half4(as_type<char4>(qv.x)) * sk4;
            u_dst4[1] = half4(as_type<char4>(qv.y)) * sk4;
            u_dst4[2] = half4(as_type<char4>(qv.z)) * sk4;
            u_dst4[3] = half4(as_type<char4>(qv.w)) * sk4;
        } else {
            u_dst4[0] = half4(0.0h);
            u_dst4[1] = half4(0.0h);
            u_dst4[2] = half4(0.0h);
            u_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_half8x8 k0_m, k1_m;
            simdgroup_load(k0_m, kv_s + sg_d * 64u + uint(c) * 8u, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k1_m, kv_s + 8u * D_PAD + sg_d * 64u + uint(c) * 8u, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[c], k0_m, s0);
            simdgroup_multiply_accumulate(s1, q_mat[c], k1_m, s1);
        }
        simdgroup_store(s0, s_sg + sg * 128u, ulong(BK));
        simdgroup_store(s1, s_sg + sg * 128u + 8u, ulong(BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool sm_valid = (sm_t < n_valid);
        if (sm_valid && p.is_tree != 0u) {
            const uint k_abs = k0 + sm_t;
            if (k_abs >= p.pos0) {
                const uint node_j = k_abs - p.pos0;
                sm_valid = ((q_anc_mask >> node_j) & 1u) != 0u;
            }
        }
        #pragma unroll
        for (uint rq = 0u; rq < 2u; ++rq) {
            const uint r = rq * 8u + sm_rl;
            const uint idx = sm_rl * BK + sm_t;
            const float sc = sm_valid
                ? ((s_sg[(rq * 2u) * 128u + idx] + s_sg[(rq * 2u + 1u) * 128u + idx]) * scale_log2)
                : -3.402823466e+38f;

            float tmax = sc;
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(8)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(4)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));

            const float old_l = row_l[r];
            const float old_m = row_m[r];
            const bool first  = (old_l == 0.0f);
            const bool grew   = !first && (tmax > old_m);
            const float new_m = (first || grew) ? tmax : old_m;
            const float pv    = sm_valid ? metal::exp2(sc - new_m) : 0.0f;
            const half  ph    = half(pv);

            float tsum = float(ph);
            tsum += metal::simd_shuffle_xor(tsum, ushort(8));
            tsum += metal::simd_shuffle_xor(tsum, ushort(4));
            tsum += metal::simd_shuffle_xor(tsum, ushort(2));
            tsum += metal::simd_shuffle_xor(tsum, ushort(1));

            p_s[r * BK + sm_t] = ph;
            if (sm_t == 0u) {
                if (first) {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + sm_rl * 8u + sm_rl] = 0.0f;
                    row_m[r] = new_m;
                    row_l[r] = tsum;
                } else if (grew) {
                    const float alpha = metal::exp2(old_m - new_m);
                    row_rs[r] = uchar(1u);
                    diag_m[rq * 64u + sm_rl * 8u + sm_rl] = alpha;
                    row_m[r] = new_m;
                    row_l[r] = old_l * alpha + tsum;
                } else {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + sm_rl * 8u + sm_rl] = 1.0f;
                    row_l[r] = old_l + tsum;
                }
            }
        }

        // Cooperative signed int4 V unpack into kv_s[16, D_PAD] (8 B = 16 nibbles/thread!)
        if (use_sqs) {
            if (u_valid && u_ch < 4u) {
                s_qs[u_tok * 4u + u_ch] = vs_head[u_slot * 4u + u_ch];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (u_valid) {
            const half4 sv4 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(vs_head[u_slot * 4u + u_grp]);
            const uint2 pv  = *reinterpret_cast<const device uint2*>(
                vq_head + u_slot * 64u + u_ch * 8u);
            u_dst4[0] = glimmer_unpack_v4_lo4(pv.x, sv4);
            u_dst4[1] = glimmer_unpack_v4_hi4(pv.x, sv4);
            u_dst4[2] = glimmer_unpack_v4_lo4(pv.y, sv4);
            u_dst4[3] = glimmer_unpack_v4_hi4(pv.y, sv4);
        } else {
            u_dst4[0] = half4(0.0h);
            u_dst4[1] = half4(0.0h);
            u_dst4[2] = half4(0.0h);
            u_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1;
        simdgroup_load(p0, p_s + sg_q * 128u, ulong(BK));
        simdgroup_load(p1, p_s + sg_q * 128u + 8u, ulong(BK));

        const ulong rs_mask = reinterpret_cast<const threadgroup ulong*>(row_rs)[sg_q];
        glimmer_pv_accum_bk16<0u>(o_mat, kv_s, p0, p1, rs_mask, diag_m, sg_q, sg_d);

        u_slot_cur += BK;
        if (circular && u_slot_cur >= p.k_cap) {
            u_slot_cur -= p.k_cap;
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_store(o_mat[c], out_s + (sg_q * 8u) * D + sg_d * 64u + uint(c) * 8u, ulong(D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.splits == 1u) {
        for (uint r = 0u; r < GQA; ++r) {
            const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
            const uint q_h = kv_h * GQA + r;
            const ulong out_base = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h)) * ulong(D);
            float val = out_s[r * D + tid] * inv_l;
            if (p.has_gate != 0u) {
                val *= glimmer_sigmoid_f32(float(gate[out_base + ulong(tid)]));
            }
            out_direct[out_base + ulong(tid)] = bfloat(val);
        }
    } else {
        for (uint r = 0u; r < GQA; ++r) {
            const uint q_h = kv_h * GQA + r;
            const ulong slot = (ulong(q_h) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
            part_o[slot * ulong(D) + ulong(tid)] = out_s[r * D + tid];
        }
        if (tid < GQA) {
            const uint q_h = kv_h * GQA + tid;
            const ulong slot = (ulong(q_h) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
            part_m[slot] = (row_l[tid] > 0.0f) ? (row_m[tid] * LN2) : -3.402823466e+38f;
            part_l[slot] = row_l[tid];
        }
    }
}

[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_gqa_attn_gated_k8v4_1pass(
    const device bfloat* q          [[buffer(0)]], // [T, num_q_heads, 128]
    const device char*   k_q        [[buffer(1)]], // [num_kv_heads, k_cap, 128]
    const device half*   k_s        [[buffer(2)]], // [num_kv_heads, k_cap, 4]
    const device uchar*  v_q        [[buffer(3)]], // [num_kv_heads, k_cap, 64]
    const device half*   v_s        [[buffer(4)]], // [num_kv_heads, k_cap, 4]
    const device bfloat* gate       [[buffer(5)]], // [T, num_q_heads, 128]
    device bfloat*       out        [[buffer(6)]], // [T, num_q_heads, 128]
    constant GlimmerGqaAttnParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint GQA   = 16u;
    constexpr uint D     = 128u;
    constexpr uint D_PAD = 136u;
    constexpr uint BK    = 32u;
    constexpr float LOG2E = 1.4426950408889634f;

    const uint kv_h      = tgid.y;
    const uint q_idx_raw = tgid.z;
    if (kv_h >= p.num_kv_heads || q_idx_raw >= p.T) {
        return;
    }
    const uint q_idx = (p.T > 1u && p.is_tree == 0u) ? (p.T - 1u - q_idx_raw) : q_idx_raw;

    const uint tid  = sg * 32u + lane;
    const uint sg_q = sg >> 1;
    const uint sg_d = sg & 1u;

    alignas(16) threadgroup union {
        struct {
            alignas(16) half  kv_s[BK * D_PAD];
            alignas(16) float s_sg[4 * 8 * BK];
            alignas(16) half  p_s[GQA * BK];
            alignas(16) float diag_m[2 * 64];
            alignas(16) half  s_qs[BK * 4];
            alignas(8)  uchar row_rs[GQA];
        } loop;
        alignas(16) float out_s[GQA * D];
    } smem;
    threadgroup half*  kv_s   = smem.loop.kv_s;
    threadgroup float* s_sg   = smem.loop.s_sg;
    threadgroup half*  p_s    = smem.loop.p_s;
    threadgroup float* diag_m = smem.loop.diag_m;
    threadgroup half*  s_qs   = smem.loop.s_qs;
    threadgroup uchar* row_rs = smem.loop.row_rs;
    threadgroup float* out_s  = smem.out_s;
    threadgroup float row_m[GQA];
    threadgroup float row_l[GQA];
    const bool use_sqs = (p.pad1 & 1u) == 0u;

    diag_m[tid] = 0.0f;
    if (tid < GQA) {
        row_m[tid]  = -3.402823466e+38f;
        row_l[tid]  = 0.0f;
        row_rs[tid] = 0u;
    }

    const ulong q_group_base = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(kv_h) * ulong(GQA)) * ulong(D);
    {
        const uint q_row = tid >> 3;
        const uint q_ch  = tid & 7u;
        const device bfloat* qsrc = q + q_group_base + ulong(q_row) * ulong(D) + ulong(q_ch) * 16ul;
        threadgroup half4* qdst4 = reinterpret_cast<threadgroup half4*>(kv_s + q_row * D_PAD + q_ch * 16u);
        qdst4[0] = glimmer_load_bf4_h4(qsrc + 0u);
        qdst4[1] = glimmer_load_bf4_h4(qsrc + 4u);
        qdst4[2] = glimmer_load_bf4_h4(qsrc + 8u);
        qdst4[3] = glimmer_load_bf4_h4(qsrc + 12u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8  q_mat[8];
    simdgroup_float8x8 o_mat[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_load(q_mat[c], kv_s + (sg_q * 8u) * D_PAD + sg_d * 64u + uint(c) * 8u, ulong(D_PAD));
        o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_eff_pos = (p.is_tree != 0u)
        ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, q_idx))
        : (p.pos0 + q_idx);
    const uint k_lo = (p.window > 0u && q_eff_pos >= p.window) ? (q_eff_pos + 1u - p.window) : 0u;
    const uint k_hi = p.pos0 + q_idx + 1u;
    const uint main_end = (p.is_tree != 0u) ? metal::clamp(p.pos0, k_lo, k_hi) : k_hi;
    const uint q_anc_mask = (p.is_tree != 0u)
        ? ((p.tree_anc_mask[q_idx >> 1] >> ((q_idx & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;

    const device char*  kq_head = k_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half*  ks_head = k_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;
    const device uchar* vq_head = v_q + ulong(kv_h) * ulong(p.k_cap) * 64ul;
    const device half*  vs_head = v_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;

    const uint u_tok = tid >> 3;
    const uint u_ch  = tid & 7u;
    const uint u_grp = u_ch >> 1;
    threadgroup half4* u_dst4_0 = reinterpret_cast<threadgroup half4*>(kv_s + u_tok * D_PAD + u_ch * 16u);
    threadgroup half4* u_dst4_1 = reinterpret_cast<threadgroup half4*>(kv_s + (u_tok + 16u) * D_PAD + u_ch * 16u);

    const float scale_log2 = p.scale * LOG2E;
    const bool circular = (p.window > 0u);
    uint k0 = k_lo;
    uint u_slot0_cur = circular ? ((k_lo + u_tok) % p.k_cap) : (k_lo + u_tok);
    uint u_slot1_cur = circular ? ((k_lo + u_tok + 16u) % p.k_cap) : (k_lo + u_tok + 16u);

    // 1. Branchless full BK=32 causal prefix loop
    for (; k0 + BK <= main_end; k0 += BK) {
        const uint s0_slot = u_slot0_cur;
        const uint s1_slot = u_slot1_cur;

        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperative Q8_0 K unpack for 32 tokens
        {
            if (use_sqs) {
                if (u_ch < 4u) {
                    s_qs[u_tok * 4u + u_ch] = ks_head[s0_slot * 4u + u_ch];
                } else {
                    s_qs[(u_tok + 16u) * 4u + (u_ch - 4u)] = ks_head[s1_slot * 4u + (u_ch - 4u)];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const half4 sk0 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(ks_head[s0_slot * 4u + u_grp]);
            const uint4 qv0 = *reinterpret_cast<const device uint4*>(
                kq_head + s0_slot * D + u_ch * 16u);
            u_dst4_0[0] = half4(as_type<char4>(qv0.x)) * sk0;
            u_dst4_0[1] = half4(as_type<char4>(qv0.y)) * sk0;
            u_dst4_0[2] = half4(as_type<char4>(qv0.z)) * sk0;
            u_dst4_0[3] = half4(as_type<char4>(qv0.w)) * sk0;

            const half4 sk1 = use_sqs
                ? half4(s_qs[(u_tok + 16u) * 4u + u_grp])
                : half4(ks_head[s1_slot * 4u + u_grp]);
            const uint4 qv1 = *reinterpret_cast<const device uint4*>(
                kq_head + s1_slot * D + u_ch * 16u);
            u_dst4_1[0] = half4(as_type<char4>(qv1.x)) * sk1;
            u_dst4_1[1] = half4(as_type<char4>(qv1.y)) * sk1;
            u_dst4_1[2] = half4(as_type<char4>(qv1.z)) * sk1;
            u_dst4_1[3] = half4(as_type<char4>(qv1.w)) * sk1;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint col_off = sg_d * 64u + uint(c) * 8u;
            simdgroup_half8x8 k0_m, k1_m, k2_m, k3_m;
            simdgroup_load(k0_m, kv_s +  0u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k1_m, kv_s +  8u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k2_m, kv_s + 16u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k3_m, kv_s + 24u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[c], k0_m, s0);
            simdgroup_multiply_accumulate(s1, q_mat[c], k1_m, s1);
            simdgroup_multiply_accumulate(s2, q_mat[c], k2_m, s2);
            simdgroup_multiply_accumulate(s3, q_mat[c], k3_m, s3);
        }
        simdgroup_store(s0, s_sg + sg * 256u +  0u, ulong(BK));
        simdgroup_store(s1, s_sg + sg * 256u +  8u, ulong(BK));
        simdgroup_store(s2, s_sg + sg * 256u + 16u, ulong(BK));
        simdgroup_store(s3, s_sg + sg * 256u + 24u, ulong(BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r = sg * 4u + rr;
            const uint rq = r >> 3;
            const uint rl = r & 7u;
            const uint idx = rl * BK + lane;
            const float sc = (s_sg[(rq * 2u) * 256u + idx] + s_sg[(rq * 2u + 1u) * 256u + idx]) * scale_log2;
            const float tmax = metal::simd_max(sc);

            const float old_l = row_l[r];
            const float old_m = row_m[r];
            const bool first  = (old_l == 0.0f);
            const bool grew   = !first && (tmax > old_m);
            const float new_m = (first || grew) ? tmax : old_m;
            const half  ph    = half(metal::exp2(sc - new_m));
            const float tsum  = metal::simd_sum(float(ph));

            p_s[r * BK + lane] = ph;
            if (lane == 0u) {
                if (first) {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + rl * 8u + rl] = 0.0f;
                    row_m[r] = new_m;
                    row_l[r] = tsum;
                } else if (grew) {
                    const float alpha = metal::exp2(old_m - new_m);
                    row_rs[r] = uchar(1u);
                    diag_m[rq * 64u + rl * 8u + rl] = alpha;
                    row_m[r] = new_m;
                    row_l[r] = old_l * alpha + tsum;
                } else {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + rl * 8u + rl] = 1.0f;
                    row_l[r] = old_l + tsum;
                }
            }
        }

        // Cooperative signed int4 V unpack for 32 tokens
        {
            if (use_sqs) {
                if (u_ch < 4u) {
                    s_qs[u_tok * 4u + u_ch] = vs_head[s0_slot * 4u + u_ch];
                } else {
                    s_qs[(u_tok + 16u) * 4u + (u_ch - 4u)] = vs_head[s1_slot * 4u + (u_ch - 4u)];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            const half4 sv0 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(vs_head[s0_slot * 4u + u_grp]);
            const uint2 pv0 = *reinterpret_cast<const device uint2*>(
                vq_head + s0_slot * 64u + u_ch * 8u);
            u_dst4_0[0] = glimmer_unpack_v4_lo4(pv0.x, sv0);
            u_dst4_0[1] = glimmer_unpack_v4_hi4(pv0.x, sv0);
            u_dst4_0[2] = glimmer_unpack_v4_lo4(pv0.y, sv0);
            u_dst4_0[3] = glimmer_unpack_v4_hi4(pv0.y, sv0);

            const half4 sv1 = use_sqs
                ? half4(s_qs[(u_tok + 16u) * 4u + u_grp])
                : half4(vs_head[s1_slot * 4u + u_grp]);
            const uint2 pv1 = *reinterpret_cast<const device uint2*>(
                vq_head + s1_slot * 64u + u_ch * 8u);
            u_dst4_1[0] = glimmer_unpack_v4_lo4(pv1.x, sv1);
            u_dst4_1[1] = glimmer_unpack_v4_hi4(pv1.x, sv1);
            u_dst4_1[2] = glimmer_unpack_v4_lo4(pv1.y, sv1);
            u_dst4_1[3] = glimmer_unpack_v4_hi4(pv1.y, sv1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1, p2, p3;
        simdgroup_load(p0, p_s + sg_q * 256u +  0u, ulong(BK));
        simdgroup_load(p1, p_s + sg_q * 256u +  8u, ulong(BK));
        simdgroup_load(p2, p_s + sg_q * 256u + 16u, ulong(BK));
        simdgroup_load(p3, p_s + sg_q * 256u + 24u, ulong(BK));

        const ulong rs_mask = reinterpret_cast<const threadgroup ulong*>(row_rs)[sg_q];
        glimmer_pv_accum_bk32<0u>(o_mat, kv_s, p0, p1, p2, p3, rs_mask, diag_m, sg_q, sg_d);

        u_slot0_cur += BK;
        if (circular && u_slot0_cur >= p.k_cap) {
            u_slot0_cur -= p.k_cap;
        }
        u_slot1_cur += BK;
        if (circular && u_slot1_cur >= p.k_cap) {
            u_slot1_cur -= p.k_cap;
        }
    }

    // 2. Clean tail pass for remainder [k0, k_hi)
    for (; k0 < k_hi; k0 += BK) {
        const uint n_valid = metal::min(BK, k_hi - k0);
        const bool u0_valid = (u_tok < n_valid);
        const bool u1_valid = ((u_tok + 16u) < n_valid);
        const uint s0_slot = circular ? ((k0 + u_tok) % p.k_cap) : (k0 + u_tok);
        const uint s1_slot = circular ? ((k0 + u_tok + 16u) % p.k_cap) : (k0 + u_tok + 16u);

        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (use_sqs) {
            if (u_ch < 4u) {
                if (u0_valid) {
                    s_qs[u_tok * 4u + u_ch] = ks_head[s0_slot * 4u + u_ch];
                }
            } else {
                if (u1_valid) {
                    s_qs[(u_tok + 16u) * 4u + (u_ch - 4u)] = ks_head[s1_slot * 4u + (u_ch - 4u)];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (u0_valid) {
            const half4 sk0 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(ks_head[s0_slot * 4u + u_grp]);
            const uint4 qv0 = *reinterpret_cast<const device uint4*>(
                kq_head + s0_slot * D + u_ch * 16u);
            u_dst4_0[0] = half4(as_type<char4>(qv0.x)) * sk0;
            u_dst4_0[1] = half4(as_type<char4>(qv0.y)) * sk0;
            u_dst4_0[2] = half4(as_type<char4>(qv0.z)) * sk0;
            u_dst4_0[3] = half4(as_type<char4>(qv0.w)) * sk0;
        } else {
            u_dst4_0[0] = half4(0.0h);
            u_dst4_0[1] = half4(0.0h);
            u_dst4_0[2] = half4(0.0h);
            u_dst4_0[3] = half4(0.0h);
        }
        if (u1_valid) {
            const half4 sk1 = use_sqs
                ? half4(s_qs[(u_tok + 16u) * 4u + u_grp])
                : half4(ks_head[s1_slot * 4u + u_grp]);
            const uint4 qv1 = *reinterpret_cast<const device uint4*>(
                kq_head + s1_slot * D + u_ch * 16u);
            u_dst4_1[0] = half4(as_type<char4>(qv1.x)) * sk1;
            u_dst4_1[1] = half4(as_type<char4>(qv1.y)) * sk1;
            u_dst4_1[2] = half4(as_type<char4>(qv1.z)) * sk1;
            u_dst4_1[3] = half4(as_type<char4>(qv1.w)) * sk1;
        } else {
            u_dst4_1[0] = half4(0.0h);
            u_dst4_1[1] = half4(0.0h);
            u_dst4_1[2] = half4(0.0h);
            u_dst4_1[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            const uint col_off = sg_d * 64u + uint(c) * 8u;
            simdgroup_half8x8 k0_m, k1_m, k2_m, k3_m;
            simdgroup_load(k0_m, kv_s +  0u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k1_m, kv_s +  8u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k2_m, kv_s + 16u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_load(k3_m, kv_s + 24u * D_PAD + col_off, ulong(D_PAD), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[c], k0_m, s0);
            simdgroup_multiply_accumulate(s1, q_mat[c], k1_m, s1);
            simdgroup_multiply_accumulate(s2, q_mat[c], k2_m, s2);
            simdgroup_multiply_accumulate(s3, q_mat[c], k3_m, s3);
        }
        simdgroup_store(s0, s_sg + sg * 256u +  0u, ulong(BK));
        simdgroup_store(s1, s_sg + sg * 256u +  8u, ulong(BK));
        simdgroup_store(s2, s_sg + sg * 256u + 16u, ulong(BK));
        simdgroup_store(s3, s_sg + sg * 256u + 24u, ulong(BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool sm_valid = (lane < n_valid);
        if (sm_valid && p.is_tree != 0u) {
            const uint k_abs = k0 + lane;
            if (k_abs >= p.pos0) {
                const uint node_j = k_abs - p.pos0;
                sm_valid = ((q_anc_mask >> node_j) & 1u) != 0u;
            }
        }
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r = sg * 4u + rr;
            const uint rq = r >> 3;
            const uint rl = r & 7u;
            const uint idx = rl * BK + lane;
            const float sc = sm_valid
                ? ((s_sg[(rq * 2u) * 256u + idx] + s_sg[(rq * 2u + 1u) * 256u + idx]) * scale_log2)
                : -3.402823466e+38f;
            const float tmax = metal::simd_max(sc);

            const float old_l = row_l[r];
            const float old_m = row_m[r];
            const bool first  = (old_l == 0.0f);
            const bool grew   = !first && (tmax > old_m);
            const float new_m = (first || grew) ? tmax : old_m;
            const float pv    = sm_valid ? metal::exp2(sc - new_m) : 0.0f;
            const half  ph    = half(pv);
            const float tsum  = metal::simd_sum(float(ph));

            p_s[r * BK + lane] = ph;
            if (lane == 0u) {
                if (first) {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + rl * 8u + rl] = 0.0f;
                    row_m[r] = new_m;
                    row_l[r] = tsum;
                } else if (grew) {
                    const float alpha = metal::exp2(old_m - new_m);
                    row_rs[r] = uchar(1u);
                    diag_m[rq * 64u + rl * 8u + rl] = alpha;
                    row_m[r] = new_m;
                    row_l[r] = old_l * alpha + tsum;
                } else {
                    row_rs[r] = uchar(0u);
                    diag_m[rq * 64u + rl * 8u + rl] = 1.0f;
                    row_l[r] = old_l + tsum;
                }
            }
        }

        if (use_sqs) {
            if (u_ch < 4u) {
                if (u0_valid) {
                    s_qs[u_tok * 4u + u_ch] = vs_head[s0_slot * 4u + u_ch];
                }
            } else {
                if (u1_valid) {
                    s_qs[(u_tok + 16u) * 4u + (u_ch - 4u)] = vs_head[s1_slot * 4u + (u_ch - 4u)];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        if (u0_valid) {
            const half4 sv0 = use_sqs
                ? half4(s_qs[u_tok * 4u + u_grp])
                : half4(vs_head[s0_slot * 4u + u_grp]);
            const uint2 pv0 = *reinterpret_cast<const device uint2*>(
                vq_head + s0_slot * 64u + u_ch * 8u);
            u_dst4_0[0] = glimmer_unpack_v4_lo4(pv0.x, sv0);
            u_dst4_0[1] = glimmer_unpack_v4_hi4(pv0.x, sv0);
            u_dst4_0[2] = glimmer_unpack_v4_lo4(pv0.y, sv0);
            u_dst4_0[3] = glimmer_unpack_v4_hi4(pv0.y, sv0);
        } else {
            u_dst4_0[0] = half4(0.0h);
            u_dst4_0[1] = half4(0.0h);
            u_dst4_0[2] = half4(0.0h);
            u_dst4_0[3] = half4(0.0h);
        }
        if (u1_valid) {
            const half4 sv1 = use_sqs
                ? half4(s_qs[(u_tok + 16u) * 4u + u_grp])
                : half4(vs_head[s1_slot * 4u + u_grp]);
            const uint2 pv1 = *reinterpret_cast<const device uint2*>(
                vq_head + s1_slot * 64u + u_ch * 8u);
            u_dst4_1[0] = glimmer_unpack_v4_lo4(pv1.x, sv1);
            u_dst4_1[1] = glimmer_unpack_v4_hi4(pv1.x, sv1);
            u_dst4_1[2] = glimmer_unpack_v4_lo4(pv1.y, sv1);
            u_dst4_1[3] = glimmer_unpack_v4_hi4(pv1.y, sv1);
        } else {
            u_dst4_1[0] = half4(0.0h);
            u_dst4_1[1] = half4(0.0h);
            u_dst4_1[2] = half4(0.0h);
            u_dst4_1[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1, p2, p3;
        simdgroup_load(p0, p_s + sg_q * 256u +  0u, ulong(BK));
        simdgroup_load(p1, p_s + sg_q * 256u +  8u, ulong(BK));
        simdgroup_load(p2, p_s + sg_q * 256u + 16u, ulong(BK));
        simdgroup_load(p3, p_s + sg_q * 256u + 24u, ulong(BK));

        const ulong rs_mask = reinterpret_cast<const threadgroup ulong*>(row_rs)[sg_q];
        if (rs_mask != 0ul) {
            simdgroup_float8x8 a_diag;
            simdgroup_load(a_diag, diag_m + sg_q * 64u, 8ul);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint col_off = sg_d * 64u + uint(c) * 8u;
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, a_diag, o_mat[c]);
                simdgroup_half8x8 v0_m, v1_m, v2_m, v3_m;
                simdgroup_load(v0_m, kv_s +  0u * D_PAD + col_off, ulong(D_PAD));
                simdgroup_load(v1_m, kv_s +  8u * D_PAD + col_off, ulong(D_PAD));
                simdgroup_load(v2_m, kv_s + 16u * D_PAD + col_off, ulong(D_PAD));
                simdgroup_load(v3_m, kv_s + 24u * D_PAD + col_off, ulong(D_PAD));
                simdgroup_multiply_accumulate(scaled, p0, v0_m, scaled);
                simdgroup_multiply_accumulate(scaled, p1, v1_m, scaled);
                simdgroup_multiply_accumulate(scaled, p2, v2_m, scaled);
                simdgroup_multiply_accumulate(scaled, p3, v3_m, scaled);
                o_mat[c] = scaled;
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                const uint col_off = sg_d * 64u + uint(c) * 8u;
                simdgroup_half8x8 v0_m, v1_m, v2_m, v3_m;
                simdgroup_load(v0_m, kv_s +  0u * D_PAD + col_off, ulong(D_PAD));
                simdgroup_load(v1_m, kv_s +  8u * D_PAD + col_off, ulong(D_PAD));
                simdgroup_load(v2_m, kv_s + 16u * D_PAD + col_off, ulong(D_PAD));
                simdgroup_load(v3_m, kv_s + 24u * D_PAD + col_off, ulong(D_PAD));
                simdgroup_multiply_accumulate(o_mat[c], p0, v0_m, o_mat[c]);
                simdgroup_multiply_accumulate(o_mat[c], p1, v1_m, o_mat[c]);
                simdgroup_multiply_accumulate(o_mat[c], p2, v2_m, o_mat[c]);
                simdgroup_multiply_accumulate(o_mat[c], p3, v3_m, o_mat[c]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_store(o_mat[c], out_s + (sg_q * 8u) * D + sg_d * 64u + uint(c) * 8u, ulong(D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint rr = 0u; rr < 4u; ++rr) {
        const uint r = sg + rr * 4u;
        const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
        const uint q_h = kv_h * GQA + r;
        const ulong out_base =
            (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h)) * ulong(D) + ulong(lane) * 4ul;
        const threadgroup float* os = out_s + r * D + lane * 4u;
        float4 ov = float4(os[0], os[1], os[2], os[3]) * inv_l;
        if (p.has_gate != 0u) {
            const float4 gv = glimmer_load_bf4_f32(gate + out_base);
            ov.x *= glimmer_sigmoid_f32(gv.x);
            ov.y *= glimmer_sigmoid_f32(gv.y);
            ov.z *= glimmer_sigmoid_f32(gv.z);
            ov.w *= glimmer_sigmoid_f32(gv.w);
        }
        glimmer_store_bf4_f32(out + out_base, ov);
    }
}

// =============================================================================
// 4c. glimmer_gqa_attn_gated_tq4_1pass & glimmer_gqa_attn_gated_tq4_p1:
//     Block-H64 4-Bit FWHT-TurboQuant GQA 32Q/2KV FlashAttention + OutGate!
//     - 256 threads (8 SGs x 2 Q heads/SG = 16 Q heads/KV head)
//     - 4.25 KB TG SRAM for 32-token coalesced TQ4 K+V staging (1 uint4/thread!)
//     - Rotates Q ONCE by Rademacher signs + orthonormal H_64
//     - 4-token unrolled branchless 4-bit Lloyd-Max centroid dot products +
//       online base-2 softmax + V accumulation directly in rotated domain
//     - Clean tail loop (`rem < 4`) + uniform zero-divergence tree suffix
//     - Inverse WHT-64 + sign flip before OutGate (1pass / splits==1) or before
//       writing `part_o` (p1 splits>1), reusing existing `glimmer_gqa_attn_gated_p2`!
// =============================================================================

static inline void glimmer_tq4_accum4_2h(
    const threadgroup uchar* kc,
    const threadgroup half*  ks,
    const threadgroup uchar* vc,
    const threadgroup half*  vs,
    uint t,
    uint lane,
    float scale_log2,
    const thread float qa0[2],
    const thread float qb0[2],
    const thread float qa1[2],
    const thread float qb1[2],
    thread float acca0[2],
    thread float accb0[2],
    thread float acca1[2],
    thread float accb1[2],
    thread float& m0,
    thread float& l0,
    thread float& m1,
    thread float& l1)
{
    float d0_0 = 0.0f, d0_1 = 0.0f, d0_2 = 0.0f, d0_3 = 0.0f;
    float d1_0 = 0.0f, d1_1 = 0.0f, d1_2 = 0.0f, d1_3 = 0.0f;

    #pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
        const uint k_off = b * 32u + lane;
        const uchar bk0 = kc[(t + 0u) * 64u + k_off];
        const uchar bk1 = kc[(t + 1u) * 64u + k_off];
        const uchar bk2 = kc[(t + 2u) * 64u + k_off];
        const uchar bk3 = kc[(t + 3u) * 64u + k_off];
        const float sk0 = float(ks[(t + 0u) * 2u + b]);
        const float sk1 = float(ks[(t + 1u) * 2u + b]);
        const float sk2 = float(ks[(t + 2u) * 2u + b]);
        const float sk3 = float(ks[(t + 3u) * 2u + b]);

        const float k0a = kTq4Centroids[bk0 & 0x0Fu] * sk0;
        const float k0b = kTq4Centroids[bk0 >> 4]    * sk0;
        const float k1a = kTq4Centroids[bk1 & 0x0Fu] * sk1;
        const float k1b = kTq4Centroids[bk1 >> 4]    * sk1;
        const float k2a = kTq4Centroids[bk2 & 0x0Fu] * sk2;
        const float k2b = kTq4Centroids[bk2 >> 4]    * sk2;
        const float k3a = kTq4Centroids[bk3 & 0x0Fu] * sk3;
        const float k3b = kTq4Centroids[bk3 >> 4]    * sk3;

        d0_0 = metal::fma(qa0[b], k0a, metal::fma(qb0[b], k0b, d0_0));
        d0_1 = metal::fma(qa0[b], k1a, metal::fma(qb0[b], k1b, d0_1));
        d0_2 = metal::fma(qa0[b], k2a, metal::fma(qb0[b], k2b, d0_2));
        d0_3 = metal::fma(qa0[b], k3a, metal::fma(qb0[b], k3b, d0_3));

        d1_0 = metal::fma(qa1[b], k0a, metal::fma(qb1[b], k0b, d1_0));
        d1_1 = metal::fma(qa1[b], k1a, metal::fma(qb1[b], k1b, d1_1));
        d1_2 = metal::fma(qa1[b], k2a, metal::fma(qb1[b], k2b, d1_2));
        d1_3 = metal::fma(qa1[b], k3a, metal::fma(qb1[b], k3b, d1_3));
    }

    const float s0_0 = metal::simd_sum(d0_0) * scale_log2;
    const float s0_1 = metal::simd_sum(d0_1) * scale_log2;
    const float s0_2 = metal::simd_sum(d0_2) * scale_log2;
    const float s0_3 = metal::simd_sum(d0_3) * scale_log2;
    const float nm0  = metal::max(m0, metal::max(metal::max(s0_0, s0_1), metal::max(s0_2, s0_3)));
    const float a0   = metal::exp2(m0 - nm0);
    const float p0_0 = metal::exp2(s0_0 - nm0);
    const float p0_1 = metal::exp2(s0_1 - nm0);
    const float p0_2 = metal::exp2(s0_2 - nm0);
    const float p0_3 = metal::exp2(s0_3 - nm0);
    l0 = metal::fma(l0, a0, (p0_0 + p0_1) + (p0_2 + p0_3));
    m0 = nm0;

    const float s1_0 = metal::simd_sum(d1_0) * scale_log2;
    const float s1_1 = metal::simd_sum(d1_1) * scale_log2;
    const float s1_2 = metal::simd_sum(d1_2) * scale_log2;
    const float s1_3 = metal::simd_sum(d1_3) * scale_log2;
    const float nm1  = metal::max(m1, metal::max(metal::max(s1_0, s1_1), metal::max(s1_2, s1_3)));
    const float a1   = metal::exp2(m1 - nm1);
    const float p1_0 = metal::exp2(s1_0 - nm1);
    const float p1_1 = metal::exp2(s1_1 - nm1);
    const float p1_2 = metal::exp2(s1_2 - nm1);
    const float p1_3 = metal::exp2(s1_3 - nm1);
    l1 = metal::fma(l1, a1, (p1_0 + p1_1) + (p1_2 + p1_3));
    m1 = nm1;

    #pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
        const uint v_off = b * 32u + lane;
        const uchar bv0 = vc[(t + 0u) * 64u + v_off];
        const uchar bv1 = vc[(t + 1u) * 64u + v_off];
        const uchar bv2 = vc[(t + 2u) * 64u + v_off];
        const uchar bv3 = vc[(t + 3u) * 64u + v_off];
        const float sv0 = float(vs[(t + 0u) * 2u + b]);
        const float sv1 = float(vs[(t + 1u) * 2u + b]);
        const float sv2 = float(vs[(t + 2u) * 2u + b]);
        const float sv3 = float(vs[(t + 3u) * 2u + b]);

        const float v0a = kTq4Centroids[bv0 & 0x0Fu] * sv0;
        const float v0b = kTq4Centroids[bv0 >> 4]    * sv0;
        const float v1a = kTq4Centroids[bv1 & 0x0Fu] * sv1;
        const float v1b = kTq4Centroids[bv1 >> 4]    * sv1;
        const float v2a = kTq4Centroids[bv2 & 0x0Fu] * sv2;
        const float v2b = kTq4Centroids[bv2 >> 4]    * sv2;
        const float v3a = kTq4Centroids[bv3 & 0x0Fu] * sv3;
        const float v3b = kTq4Centroids[bv3 >> 4]    * sv3;

        float va0 = p0_0 * v0a;
        va0 = metal::fma(p0_1, v1a, va0);
        va0 = metal::fma(p0_2, v2a, va0);
        va0 = metal::fma(p0_3, v3a, va0);
        float vb0 = p0_0 * v0b;
        vb0 = metal::fma(p0_1, v1b, vb0);
        vb0 = metal::fma(p0_2, v2b, vb0);
        vb0 = metal::fma(p0_3, v3b, vb0);
        acca0[b] = metal::fma(acca0[b], a0, va0);
        accb0[b] = metal::fma(accb0[b], a0, vb0);

        float va1 = p1_0 * v0a;
        va1 = metal::fma(p1_1, v1a, va1);
        va1 = metal::fma(p1_2, v2a, va1);
        va1 = metal::fma(p1_3, v3a, va1);
        float vb1 = p1_0 * v0b;
        vb1 = metal::fma(p1_1, v1b, vb1);
        vb1 = metal::fma(p1_2, v2b, vb1);
        vb1 = metal::fma(p1_3, v3b, vb1);
        acca1[b] = metal::fma(acca1[b], a1, va1);
        accb1[b] = metal::fma(accb1[b], a1, vb1);
    }
}

static inline void glimmer_tq4_accum1_2h(
    const threadgroup uchar* kc,
    const threadgroup half*  ks,
    const threadgroup uchar* vc,
    const threadgroup half*  vs,
    uint t,
    uint lane,
    float scale_log2,
    const thread float qa0[2],
    const thread float qb0[2],
    const thread float qa1[2],
    const thread float qb1[2],
    thread float acca0[2],
    thread float accb0[2],
    thread float acca1[2],
    thread float accb1[2],
    thread float& m0,
    thread float& l0,
    thread float& m1,
    thread float& l1)
{
    float d0 = 0.0f;
    float d1 = 0.0f;
    #pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
        const uchar bk = kc[t * 64u + b * 32u + lane];
        const float sk = float(ks[t * 2u + b]);
        const float ka = kTq4Centroids[bk & 0x0Fu] * sk;
        const float kb = kTq4Centroids[bk >> 4]    * sk;
        d0 = metal::fma(qa0[b], ka, metal::fma(qb0[b], kb, d0));
        d1 = metal::fma(qa1[b], ka, metal::fma(qb1[b], kb, d1));
    }
    const float s0  = metal::simd_sum(d0) * scale_log2;
    const float nm0 = metal::max(m0, s0);
    const float a0  = metal::exp2(m0 - nm0);
    const float p0  = metal::exp2(s0 - nm0);
    l0 = metal::fma(l0, a0, p0);
    m0 = nm0;

    const float s1  = metal::simd_sum(d1) * scale_log2;
    const float nm1 = metal::max(m1, s1);
    const float a1  = metal::exp2(m1 - nm1);
    const float p1  = metal::exp2(s1 - nm1);
    l1 = metal::fma(l1, a1, p1);
    m1 = nm1;

    #pragma unroll
    for (uint b = 0u; b < 2u; ++b) {
        const uchar bv = vc[t * 64u + b * 32u + lane];
        const float sv = float(vs[t * 2u + b]);
        const float va = kTq4Centroids[bv & 0x0Fu] * sv;
        const float vb = kTq4Centroids[bv >> 4]    * sv;
        acca0[b] = metal::fma(acca0[b], a0, p0 * va);
        accb0[b] = metal::fma(accb0[b], a0, p0 * vb);
        acca1[b] = metal::fma(acca1[b], a1, p1 * va);
        accb1[b] = metal::fma(accb1[b], a1, p1 * vb);
    }
}

// Grid: threadgroups = (1, num_kv_heads, T), threads = (32, 8, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_gqa_attn_gated_tq4_1pass(
    const device bfloat* q          [[buffer(0)]], // [T, num_q_heads, 128]
    const device uchar*  k_codes    [[buffer(1)]], // [num_kv_heads, k_cap, 64]
    const device half*   k_scales   [[buffer(2)]], // [num_kv_heads, k_cap, 2]
    const device uchar*  v_codes    [[buffer(3)]], // [num_kv_heads, k_cap, 64]
    const device half*   v_scales   [[buffer(4)]], // [num_kv_heads, k_cap, 2]
    const device bfloat* gate       [[buffer(5)]], // [T, num_q_heads, 128] (unused if has_gate == 0)
    device bfloat*       out        [[buffer(6)]], // [T, num_q_heads, 128]
    constant GlimmerGqaAttnParams& p [[buffer(7)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7 (2 Q heads each = 16 Q heads)
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint GQA        = 16u;
    constexpr uint D          = 128u;
    constexpr uint NB         = 2u;
    constexpr uint C_TOK      = 64u;
    constexpr uint STAGE_TOKS = 32u;
    constexpr uint U4_PER_TOK = 4u; // 64 / 16
    constexpr float LOG2E     = 1.4426950408889634f;

    const uint kv_h      = tgid.y;
    const uint q_idx_raw = tgid.z;
    if (kv_h >= p.num_kv_heads || q_idx_raw >= p.T) {
        return;
    }
    // Reverse causal Q-block launch order (TensorFold PR #10962): 0-ULP identical.
    const uint q_idx = (p.T > 1u && p.is_tree == 0u) ? (p.T - 1u - q_idx_raw) : q_idx_raw;

    const uint tid = sg * 32u + lane;
    const uint q_h0 = kv_h * GQA + sg * 2u;
    const uint q_h1 = q_h0 + 1u;

    // 4.25 KB TG SRAM for 32-token coalesced TQ4 K+V staging
    threadgroup uint4 kc_u4[STAGE_TOKS * U4_PER_TOK]; // 2,048 B
    threadgroup uint4 vc_u4[STAGE_TOKS * U4_PER_TOK]; // 2,048 B
    threadgroup half  ks[STAGE_TOKS * NB];            //   128 B
    threadgroup half  vs[STAGE_TOKS * NB];            //   128 B
    threadgroup uchar* kc = reinterpret_cast<threadgroup uchar*>(kc_u4);
    threadgroup uchar* vc = reinterpret_cast<threadgroup uchar*>(vc_u4);

    // Load & rotate 2 Q heads ONCE via Rademacher signs + orthonormal H_64
    const device bfloat* qp0 = q + (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h0)) * ulong(D);
    const device bfloat* qp1 = q + (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h1)) * ulong(D);
    float qa0[NB], qb0[NB], qa1[NB], qb1[NB];
    float acca0[NB], accb0[NB], acca1[NB], accb1[NB];
    #pragma unroll
    for (uint b = 0u; b < NB; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        const float sg0 = glimmer_tq4_sign(g0);
        const float sg1 = glimmer_tq4_sign(g0 + 1u);
        qa0[b] = float(qp0[g0])      * sg0;
        qb0[b] = float(qp0[g0 + 1u]) * sg1;
        glimmer_fwht_64_scaled(qa0[b], qb0[b], lane);
        qa1[b] = float(qp1[g0])      * sg0;
        qb1[b] = float(qp1[g0 + 1u]) * sg1;
        glimmer_fwht_64_scaled(qa1[b], qb1[b], lane);
        acca0[b] = 0.0f; accb0[b] = 0.0f;
        acca1[b] = 0.0f; accb1[b] = 0.0f;
    }
    float m0 = -1.0e20f, l0 = 0.0f;
    float m1 = -1.0e20f, l1 = 0.0f;

    const uint q_eff_pos = (p.is_tree != 0u)
        ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, q_idx))
        : (p.pos0 + q_idx);
    const uint k_lo = (p.window > 0u && q_eff_pos >= p.window) ? (q_eff_pos + 1u - p.window) : 0u;
    const uint k_hi = p.pos0 + q_idx + 1u;
    const uint main_end = (p.is_tree != 0u) ? metal::clamp(p.pos0, k_lo, k_hi) : k_hi;
    const uint q_anc_mask = (p.is_tree != 0u)
        ? ((p.tree_anc_mask[q_idx >> 1] >> ((q_idx & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;

    const device uchar* kc_head = k_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK);
    const device half*  ks_head = k_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB);
    const device uchar* vc_head = v_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK);
    const device half*  vs_head = v_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB);

    const float scale_log2 = p.scale * LOG2E;
    const bool circular = (p.window > 0u);
    const bool is_v_loader = (tid >= 128u);
    const uint l_idx = is_v_loader ? (tid - 128u) : tid; // 0..127 (32 toks x 4 uint4)
    const uint l_tok = l_idx >> 2; // 0..31
    const uint l_w4  = l_idx & 3u; // 0..3

    // 1. Branchless causal prefix [k_lo, main_end) in 32-token staged tiles
    uint k0 = k_lo;
    uint slot_base = circular ? (k_lo % p.k_cap) : k_lo;
    for (; k0 + STAGE_TOKS <= main_end; k0 += STAGE_TOKS) {
        uint s_pos = slot_base + l_tok;
        if (circular && s_pos >= p.k_cap) {
            s_pos -= p.k_cap;
        }
        const uint u_slot = s_pos;
        if (!is_v_loader) {
            kc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                kc_head + u_slot * C_TOK + l_w4 * 16u);
            if (l_w4 < NB) {
                ks[l_tok * NB + l_w4] = ks_head[u_slot * NB + l_w4];
            }
        } else {
            vc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                vc_head + u_slot * C_TOK + l_w4 * 16u);
            if (l_w4 < NB) {
                vs[l_tok * NB + l_w4] = vs_head[u_slot * NB + l_w4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < STAGE_TOKS; t += 4u) {
            glimmer_tq4_accum4_2h(
                kc, ks, vc, vs, t, lane, scale_log2,
                qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                m0, l0, m1, l1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        slot_base += STAGE_TOKS;
        if (circular && slot_base >= p.k_cap) {
            slot_base -= p.k_cap;
        }
    }

    // 2. Partial causal remainder [k0, main_end): 4-token branchless blocks + clean tail (rem < 4)
    const uint rem = main_end - k0;
    if (rem > 0u) {
        if (l_tok < rem) {
            const uint abs_pos = k0 + l_tok;
            const ulong u_slot = ulong(circular ? (abs_pos % p.k_cap) : abs_pos);
            if (!is_v_loader) {
                kc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                    kc_head + u_slot * ulong(C_TOK) + ulong(l_w4) * 16ul);
                if (l_w4 < NB) {
                    ks[l_tok * NB + l_w4] = ks_head[u_slot * ulong(NB) + ulong(l_w4)];
                }
            } else {
                vc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                    vc_head + u_slot * ulong(C_TOK) + ulong(l_w4) * 16ul);
                if (l_w4 < NB) {
                    vs[l_tok * NB + l_w4] = vs_head[u_slot * ulong(NB) + ulong(l_w4)];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint t = 0u;
        for (; t + 4u <= rem; t += 4u) {
            glimmer_tq4_accum4_2h(
                kc, ks, vc, vs, t, lane, scale_log2,
                qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                m0, l0, m1, l1);
        }
        for (; t < rem; ++t) {
            glimmer_tq4_accum1_2h(
                kc, ks, vc, vs, t, lane, scale_log2,
                qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                m0, l0, m1, l1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // 3. Optional speculative tree suffix [main_end, k_hi) (<= 16 tokens, uniform ancestor check)
    if (p.is_tree != 0u && main_end < k_hi) {
        const uint n_tree = k_hi - main_end;
        if (l_tok < n_tree) {
            const uint abs_pos = main_end + l_tok;
            const ulong u_slot = ulong(circular ? (abs_pos % p.k_cap) : abs_pos);
            if (!is_v_loader) {
                kc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                    kc_head + u_slot * ulong(C_TOK) + ulong(l_w4) * 16ul);
                if (l_w4 < NB) {
                    ks[l_tok * NB + l_w4] = ks_head[u_slot * ulong(NB) + ulong(l_w4)];
                }
            } else {
                vc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                    vc_head + u_slot * ulong(C_TOK) + ulong(l_w4) * 16ul);
                if (l_w4 < NB) {
                    vs[l_tok * NB + l_w4] = vs_head[u_slot * ulong(NB) + ulong(l_w4)];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < n_tree; ++t) {
            const uint node_j = (main_end + t) - p.pos0;
            if (((q_anc_mask >> node_j) & 1u) == 0u) {
                continue;
            }
            glimmer_tq4_accum1_2h(
                kc, ks, vc, vs, t, lane, scale_log2,
                qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                m0, l0, m1, l1);
        }
    }

    // Epilogue: normalize, inverse WHT-64 + Rademacher sign flip, apply OutGate, store BF16
    const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
    const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
    const ulong out_base0 = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h0)) * ulong(D);
    const ulong out_base1 = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h1)) * ulong(D);
    #pragma unroll
    for (uint b = 0u; b < NB; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        const float sg0 = glimmer_tq4_sign(g0);
        const float sg1 = glimmer_tq4_sign(g0 + 1u);

        float a0 = acca0[b] * inv_l0;
        float b0 = accb0[b] * inv_l0;
        glimmer_fwht_64_scaled(a0, b0, lane);
        float oa0 = a0 * sg0;
        float ob0 = b0 * sg1;
        if (p.has_gate != 0u) {
            oa0 *= glimmer_sigmoid_f32(float(gate[out_base0 + ulong(g0)]));
            ob0 *= glimmer_sigmoid_f32(float(gate[out_base0 + ulong(g0 + 1u)]));
        }
        out[out_base0 + ulong(g0)]      = bfloat(oa0);
        out[out_base0 + ulong(g0 + 1u)] = bfloat(ob0);

        float a1 = acca1[b] * inv_l1;
        float b1 = accb1[b] * inv_l1;
        glimmer_fwht_64_scaled(a1, b1, lane);
        float oa1 = a1 * sg0;
        float ob1 = b1 * sg1;
        if (p.has_gate != 0u) {
            oa1 *= glimmer_sigmoid_f32(float(gate[out_base1 + ulong(g0)]));
            ob1 *= glimmer_sigmoid_f32(float(gate[out_base1 + ulong(g0 + 1u)]));
        }
        out[out_base1 + ulong(g0)]      = bfloat(oa1);
        out[out_base1 + ulong(g0 + 1u)] = bfloat(ob1);
    }
}

// Pass 1 Grid: threadgroups = (1, num_kv_heads, T * splits), threads = (32, 8, 1)
// Reuses existing `glimmer_gqa_attn_gated_p2` when `splits > 1` by applying inverse
// WHT-64 + sign flip to `part_o` before storing and storing `part_m` in natural log!
[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_gqa_attn_gated_tq4_p1(
    const device bfloat* q          [[buffer(0)]], // [T, num_q_heads, 128]
    const device uchar*  k_codes    [[buffer(1)]], // [num_kv_heads, k_cap, 64]
    const device half*   k_scales   [[buffer(2)]], // [num_kv_heads, k_cap, 2]
    const device uchar*  v_codes    [[buffer(3)]], // [num_kv_heads, k_cap, 64]
    const device half*   v_scales   [[buffer(4)]], // [num_kv_heads, k_cap, 2]
    const device bfloat* gate       [[buffer(5)]], // [T, num_q_heads, 128] (unused if has_gate == 0)
    device bfloat*       out_direct [[buffer(6)]], // [T, num_q_heads, 128] (when splits == 1)
    device float*        part_o     [[buffer(7)]], // [num_q_heads, T, splits, 128] (when splits > 1)
    device float*        part_m     [[buffer(8)]], // [num_q_heads, T, splits]
    device float*        part_l     [[buffer(9)]], // [num_q_heads, T, splits]
    constant GlimmerGqaAttnParams& p [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint GQA        = 16u;
    constexpr uint D          = 128u;
    constexpr uint NB         = 2u;
    constexpr uint C_TOK      = 64u;
    constexpr uint STAGE_TOKS = 32u;
    constexpr uint U4_PER_TOK = 4u;
    constexpr float LOG2E     = 1.4426950408889634f;
    constexpr float LN2       = 0.6931471805599453f;

    const uint kv_h      = tgid.y;
    const uint q_sp      = tgid.z;
    const uint q_idx_raw = q_sp / p.splits;
    const uint sp        = q_sp % p.splits;
    if (kv_h >= p.num_kv_heads || q_idx_raw >= p.T) {
        return;
    }
    // Reverse causal Q-block launch order (TensorFold PR #10962): 0-ULP identical.
    const uint q_idx = (p.T > 1u && p.is_tree == 0u) ? (p.T - 1u - q_idx_raw) : q_idx_raw;

    const uint tid = sg * 32u + lane;
    const uint q_h0 = kv_h * GQA + sg * 2u;
    const uint q_h1 = q_h0 + 1u;

    threadgroup uint4 kc_u4[STAGE_TOKS * U4_PER_TOK];
    threadgroup uint4 vc_u4[STAGE_TOKS * U4_PER_TOK];
    threadgroup half  ks[STAGE_TOKS * NB];
    threadgroup half  vs[STAGE_TOKS * NB];
    threadgroup uchar* kc = reinterpret_cast<threadgroup uchar*>(kc_u4);
    threadgroup uchar* vc = reinterpret_cast<threadgroup uchar*>(vc_u4);

    const device bfloat* qp0 = q + (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h0)) * ulong(D);
    const device bfloat* qp1 = q + (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h1)) * ulong(D);
    float qa0[NB], qb0[NB], qa1[NB], qb1[NB];
    float acca0[NB], accb0[NB], acca1[NB], accb1[NB];
    #pragma unroll
    for (uint b = 0u; b < NB; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        const float sg0 = glimmer_tq4_sign(g0);
        const float sg1 = glimmer_tq4_sign(g0 + 1u);
        qa0[b] = float(qp0[g0])      * sg0;
        qb0[b] = float(qp0[g0 + 1u]) * sg1;
        glimmer_fwht_64_scaled(qa0[b], qb0[b], lane);
        qa1[b] = float(qp1[g0])      * sg0;
        qb1[b] = float(qp1[g0 + 1u]) * sg1;
        glimmer_fwht_64_scaled(qa1[b], qb1[b], lane);
        acca0[b] = 0.0f; accb0[b] = 0.0f;
        acca1[b] = 0.0f; accb1[b] = 0.0f;
    }
    float m0 = -1.0e20f, l0 = 0.0f;
    float m1 = -1.0e20f, l1 = 0.0f;

    const uint q_eff_pos = (p.is_tree != 0u)
        ? (p.pos0 + glimmer_unpack_u8_16(p.tree_depths, q_idx))
        : (p.pos0 + q_idx);
    const uint j_start = (p.window > 0u && q_eff_pos >= p.window) ? (q_eff_pos + 1u - p.window) : 0u;
    const uint j_end   = p.pos0 + q_idx + 1u;
    const uint q_anc_mask = (p.is_tree != 0u)
        ? ((p.tree_anc_mask[q_idx >> 1] >> ((q_idx & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;

    // 4-token aligned balanced Split-K partitioning
    const uint n_keys  = j_end - j_start;
    const uint n_blk4  = (n_keys + 3u) / 4u;
    const uint base_b  = n_blk4 / p.splits;
    const uint extra_b = n_blk4 % p.splits;
    const uint b_lo    = sp * base_b + metal::min(sp, extra_b);
    const uint b_hi    = b_lo + base_b + ((sp < extra_b) ? 1u : 0u);
    const uint k_lo    = j_start + metal::min(b_lo * 4u, n_keys);
    const uint k_hi    = j_start + metal::min(b_hi * 4u, n_keys);
    const uint main_end = (p.is_tree != 0u) ? metal::clamp(p.pos0, k_lo, k_hi) : k_hi;

    const device uchar* kc_head = k_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK);
    const device half*  ks_head = k_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB);
    const device uchar* vc_head = v_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK);
    const device half*  vs_head = v_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB);

    const float scale_log2 = p.scale * LOG2E;
    const bool circular = (p.window > 0u);
    const bool is_v_loader = (tid >= 128u);
    const uint l_idx = is_v_loader ? (tid - 128u) : tid;
    const uint l_tok = l_idx >> 2;
    const uint l_w4  = l_idx & 3u;

    uint k0 = k_lo;
    uint slot_base = circular ? (k_lo % p.k_cap) : k_lo;
    for (; k0 + STAGE_TOKS <= main_end; k0 += STAGE_TOKS) {
        uint s_pos = slot_base + l_tok;
        if (circular && s_pos >= p.k_cap) {
            s_pos -= p.k_cap;
        }
        const uint u_slot = s_pos;
        if (!is_v_loader) {
            kc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                kc_head + u_slot * C_TOK + l_w4 * 16u);
            if (l_w4 < NB) {
                ks[l_tok * NB + l_w4] = ks_head[u_slot * NB + l_w4];
            }
        } else {
            vc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                vc_head + u_slot * C_TOK + l_w4 * 16u);
            if (l_w4 < NB) {
                vs[l_tok * NB + l_w4] = vs_head[u_slot * NB + l_w4];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < STAGE_TOKS; t += 4u) {
            glimmer_tq4_accum4_2h(
                kc, ks, vc, vs, t, lane, scale_log2,
                qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                m0, l0, m1, l1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        slot_base += STAGE_TOKS;
        if (circular && slot_base >= p.k_cap) {
            slot_base -= p.k_cap;
        }
    }

    const uint rem = main_end - k0;
    if (rem > 0u) {
        if (l_tok < rem) {
            const uint abs_pos = k0 + l_tok;
            const ulong u_slot = ulong(circular ? (abs_pos % p.k_cap) : abs_pos);
            if (!is_v_loader) {
                kc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                    kc_head + u_slot * ulong(C_TOK) + ulong(l_w4) * 16ul);
                if (l_w4 < NB) {
                    ks[l_tok * NB + l_w4] = ks_head[u_slot * ulong(NB) + ulong(l_w4)];
                }
            } else {
                vc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                    vc_head + u_slot * ulong(C_TOK) + ulong(l_w4) * 16ul);
                if (l_w4 < NB) {
                    vs[l_tok * NB + l_w4] = vs_head[u_slot * ulong(NB) + ulong(l_w4)];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        uint t = 0u;
        for (; t + 4u <= rem; t += 4u) {
            glimmer_tq4_accum4_2h(
                kc, ks, vc, vs, t, lane, scale_log2,
                qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                m0, l0, m1, l1);
        }
        for (; t < rem; ++t) {
            glimmer_tq4_accum1_2h(
                kc, ks, vc, vs, t, lane, scale_log2,
                qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                m0, l0, m1, l1);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.is_tree != 0u && main_end < k_hi) {
        const uint n_tree = k_hi - main_end;
        if (l_tok < n_tree) {
            const uint abs_pos = main_end + l_tok;
            const ulong u_slot = ulong(circular ? (abs_pos % p.k_cap) : abs_pos);
            if (!is_v_loader) {
                kc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                    kc_head + u_slot * ulong(C_TOK) + ulong(l_w4) * 16ul);
                if (l_w4 < NB) {
                    ks[l_tok * NB + l_w4] = ks_head[u_slot * ulong(NB) + ulong(l_w4)];
                }
            } else {
                vc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                    vc_head + u_slot * ulong(C_TOK) + ulong(l_w4) * 16ul);
                if (l_w4 < NB) {
                    vs[l_tok * NB + l_w4] = vs_head[u_slot * ulong(NB) + ulong(l_w4)];
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint t = 0u; t < n_tree; ++t) {
            const uint node_j = (main_end + t) - p.pos0;
            if (((q_anc_mask >> node_j) & 1u) == 0u) {
                continue;
            }
            glimmer_tq4_accum1_2h(
                kc, ks, vc, vs, t, lane, scale_log2,
                qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                m0, l0, m1, l1);
        }
    }

    if (p.splits == 1u) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const ulong out_base0 = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h0)) * ulong(D);
        const ulong out_base1 = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h1)) * ulong(D);
        #pragma unroll
        for (uint b = 0u; b < NB; ++b) {
            const uint g0 = b * 64u + lane * 2u;
            const float sg0 = glimmer_tq4_sign(g0);
            const float sg1 = glimmer_tq4_sign(g0 + 1u);

            float a0 = acca0[b] * inv_l0;
            float b0 = accb0[b] * inv_l0;
            glimmer_fwht_64_scaled(a0, b0, lane);
            float oa0 = a0 * sg0;
            float ob0 = b0 * sg1;
            if (p.has_gate != 0u) {
                oa0 *= glimmer_sigmoid_f32(float(gate[out_base0 + ulong(g0)]));
                ob0 *= glimmer_sigmoid_f32(float(gate[out_base0 + ulong(g0 + 1u)]));
            }
            out_direct[out_base0 + ulong(g0)]      = bfloat(oa0);
            out_direct[out_base0 + ulong(g0 + 1u)] = bfloat(ob0);

            float a1 = acca1[b] * inv_l1;
            float b1 = accb1[b] * inv_l1;
            glimmer_fwht_64_scaled(a1, b1, lane);
            float oa1 = a1 * sg0;
            float ob1 = b1 * sg1;
            if (p.has_gate != 0u) {
                oa1 *= glimmer_sigmoid_f32(float(gate[out_base1 + ulong(g0)]));
                ob1 *= glimmer_sigmoid_f32(float(gate[out_base1 + ulong(g0 + 1u)]));
            }
            out_direct[out_base1 + ulong(g0)]      = bfloat(oa1);
            out_direct[out_base1 + ulong(g0 + 1u)] = bfloat(ob1);
        }
    } else {
        // Rotate partial accumulators back to original domain by linearity of WHT-64 + signs,
        // enabling direct reuse of existing `glimmer_gqa_attn_gated_p2`!
        const ulong slot0 = (ulong(q_h0) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
        const ulong slot1 = (ulong(q_h1) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
        device float* po0 = part_o + slot0 * ulong(D);
        device float* po1 = part_o + slot1 * ulong(D);
        #pragma unroll
        for (uint b = 0u; b < NB; ++b) {
            const uint g0 = b * 64u + lane * 2u;
            const float sg0 = glimmer_tq4_sign(g0);
            const float sg1 = glimmer_tq4_sign(g0 + 1u);

            float a0 = acca0[b];
            float b0 = accb0[b];
            glimmer_fwht_64_scaled(a0, b0, lane);
            po0[g0]      = a0 * sg0;
            po0[g0 + 1u] = b0 * sg1;

            float a1 = acca1[b];
            float b1 = accb1[b];
            glimmer_fwht_64_scaled(a1, b1, lane);
            po1[g0]      = a1 * sg0;
            po1[g0 + 1u] = b1 * sg1;
        }
        if (lane == 0u) {
            part_m[slot0] = (l0 > 0.0f) ? (m0 * LN2) : -3.402823466e+38f;
            part_l[slot0] = l0;
            part_m[slot1] = (l1 > 0.0f) ? (m1 * LN2) : -3.402823466e+38f;
            part_l[slot1] = l1;
        }
    }
}

// =============================================================================
// 5. glimmer_swiglu: silu(gate) * up for [T, inter] BF16 (inter = 19968)
// =============================================================================
// Grid:  threadgroups = ((inter + 255) / 256, T, 1), threadsPerThreadgroup = (256, 1, 1)

struct GlimmerSwiGluParams {
    uint T;
    uint inter;       // 19968
    uint gate_stride; // element stride per token in gate (typically inter)
    uint up_stride;   // element stride per token in up   (typically inter)
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_swiglu(
    const device bfloat* gate        [[buffer(0)]], // [T, gate_stride]
    const device bfloat* up          [[buffer(1)]], // [T, up_stride]
    device bfloat*       out         [[buffer(2)]], // [T, inter] (may alias gate or up)
    constant GlimmerSwiGluParams& p  [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.inter || t >= p.T) {
        return;
    }
    const float g = float(gate[ulong(t) * ulong(p.gate_stride) + ulong(c)]);
    const float u = float(up[ulong(t) * ulong(p.up_stride) + ulong(c)]);
    out[ulong(t) * ulong(p.inter) + ulong(c)] = bfloat(glimmer_silu_f32(g) * u);
}

// =============================================================================
// 6. glimmer_argmax_p1 + glimmer_argmax_p2:
//    2-Stage GPU ArgMax over vocab = 202048 for B = 1..16
// =============================================================================
// Pass 1 Grid: threadgroups = (parts, B, 1), threads = (256, 1, 1)
//              where parts = (valid_vocab + 8191) / 8192 (25 for 202048)
// Pass 2 Grid: threadgroups = (B, 1, 1),     threads = (32, 1, 1)

struct GlimmerArgmaxParams {
    uint B;            // 1..16
    uint vocab_stride; // row stride in logits (e.g. 202048)
    uint valid_vocab;  // active scan length (e.g. 202048)
    uint parts;        // (valid_vocab + 8191) / 8192 (25 for 202048)
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_argmax_p1(
    const device float* logits       [[buffer(0)]], // [B, vocab_stride]
    device float*       part_val     [[buffer(1)]], // [B, parts]
    device uint*        part_idx     [[buffer(2)]], // [B, parts]
    constant GlimmerArgmaxParams& p  [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint part = tgid.x;
    const uint row  = tgid.y;
    if (part >= p.parts || row >= p.B) {
        return;
    }
    constexpr uint CHUNK = 8192u;
    const uint start = part * CHUNK;
    const uint stop  = metal::min(start + CHUNK, p.valid_vocab);
    const device float* rptr = logits + ulong(row) * ulong(p.vocab_stride);

    float best_v = -3.402823466e+38f;
    uint  best_i = 0xFFFFFFFFu;

    const bool aligned16 = ((reinterpret_cast<ulong>(rptr) & 15ul) == 0ul);
    const uint stop4 = stop & ~3u;
    if (aligned16 && (start & 3u) == 0u) {
        const device float4* r4 = reinterpret_cast<const device float4*>(rptr);
        for (uint i = start + tid * 4u; i < stop4; i += 1024u) {
            const float4 v = r4[i >> 2];
            if (glimmer_argmax_better(v.x, i + 0u, best_v, best_i)) { best_v = v.x; best_i = i + 0u; }
            if (glimmer_argmax_better(v.y, i + 1u, best_v, best_i)) { best_v = v.y; best_i = i + 1u; }
            if (glimmer_argmax_better(v.z, i + 2u, best_v, best_i)) { best_v = v.z; best_i = i + 2u; }
            if (glimmer_argmax_better(v.w, i + 3u, best_v, best_i)) { best_v = v.w; best_i = i + 3u; }
        }
        for (uint i = stop4 + tid; i < stop; i += 256u) {
            const float v = rptr[i];
            if (glimmer_argmax_better(v, i, best_v, best_i)) { best_v = v; best_i = i; }
        }
    } else {
        for (uint i = start + tid; i < stop; i += 256u) {
            const float v = rptr[i];
            if (glimmer_argmax_better(v, i, best_v, best_i)) { best_v = v; best_i = i; }
        }
    }

    #pragma unroll
    for (ushort s = 16; s >= 1; s >>= 1) {
        const float ov = metal::simd_shuffle_xor(best_v, s);
        const uint  oi = metal::simd_shuffle_xor(best_i, s);
        if (glimmer_argmax_better(ov, oi, best_v, best_i)) {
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
        float sv = (lane < 8u) ? tg_v[lane] : -3.402823466e+38f;
        uint  si = (lane < 8u) ? tg_i[lane] : 0xFFFFFFFFu;
        #pragma unroll
        for (ushort s = 4; s >= 1; s >>= 1) {
            const float ov = metal::simd_shuffle_xor(sv, s);
            const uint  oi = metal::simd_shuffle_xor(si, s);
            if (glimmer_argmax_better(ov, oi, sv, si)) {
                sv = ov;
                si = oi;
            }
        }
        if (lane == 0u) {
            const ulong out_off = ulong(row) * ulong(p.parts) + ulong(part);
            part_val[out_off] = sv;
            part_idx[out_off] = si;
        }
    }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_argmax_p2(
    const device float* part_val     [[buffer(0)]], // [B, parts]
    const device uint*  part_idx     [[buffer(1)]], // [B, parts]
    device uint*        out_ids      [[buffer(2)]], // [B]
    constant GlimmerArgmaxParams& p  [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.B) {
        return;
    }
    const ulong base = ulong(row) * ulong(p.parts);
    float best_v = -3.402823466e+38f;
    uint  best_i = 0xFFFFFFFFu;

    for (uint i = lane; i < p.parts; i += 32u) {
        const float v   = part_val[base + ulong(i)];
        const uint  idx = part_idx[base + ulong(i)];
        if (glimmer_argmax_better(v, idx, best_v, best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (ushort s = 16; s >= 1; s >>= 1) {
        const float ov = metal::simd_shuffle_xor(best_v, s);
        const uint  oi = metal::simd_shuffle_xor(best_i, s);
        if (glimmer_argmax_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        out_ids[row] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;
    }
}

// =============================================================================
// 7. glimmer_dflash_conv:
//    Dynamic Grouped Causal Conv for Muse Glimmer DFlash-2
//    (L=16, H=6656, k=2, GS=16, G=416, proj_dim=1664, F32 base_w, BF16 x/proj)
//    Supports side in {0, 1} and optional fused residual add!
// =============================================================================
// Grid:  threadgroups = ((H + 255) / 256, L, 1), threadsPerThreadgroup = (256, 1, 1)

struct GlimmerDFlashConvParams {
    uint L;            // block_len (16)
    uint H;            // 6656
    uint G;            // 416 (= H / GS)
    uint GS;           // 16
    uint taps;         // 2
    uint side;         // 0 (pre-sublayer) or 1 (post-sublayer)
    uint has_residual; // 1 -> add residual[pos, c]
    uint pad;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_dflash_conv(
    const device bfloat* x           [[buffer(0)]], // [L, H]
    const device bfloat* proj        [[buffer(1)]], // [L, 2 * taps * G] ([16, 1664])
    const device float*  base_w      [[buffer(2)]], // [taps, H] F32 (for this side)
    const device bfloat* residual    [[buffer(3)]], // [L, H] (unused if has_residual == 0)
    device bfloat*       out         [[buffer(4)]], // [L, H] (must not alias x when taps > 1)
    constant GlimmerDFlashConvParams& p [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c   = gid.x;
    const uint pos = gid.y;
    if (c >= p.H || pos >= p.L) {
        return;
    }
    const uint g = c / p.GS;
    float acc = 0.0f;
    for (uint j = 0u; j < p.taps; ++j) {
        if (pos >= j) {
            const ulong d_idx =
                (((ulong(pos) * 2ul + ulong(p.side)) * ulong(p.taps) + ulong(j)) * ulong(p.G) + ulong(g));
            const float coef = base_w[ulong(j) * ulong(p.H) + ulong(c)] + float(proj[d_idx]);
            acc = metal::fma(coef, float(x[ulong(pos - j) * ulong(p.H) + ulong(c)]), acc);
        }
    }
    if (p.has_residual != 0u) {
        acc += float(residual[ulong(pos) * ulong(p.H) + ulong(c)]);
    }
    out[ulong(pos) * ulong(p.H) + ulong(c)] = bfloat(acc);
}

// =============================================================================
// 7b. glimmer_dflash_conv_res_rmsnorm:
//     Fused DFlash-2 Draft Epilogue: conv(side=1) + residual add to hidden +
//     next RMSNorm (ffn_norm, next layer's attn_norm, or final output_norm).
//     1 TG (256 threads) per block row pos in 0..L-1, FP32 accumulation,
//     register-cached 128-bit uint4 fast path for H <= 8192 & GS % 8 == 0
//     (covers H=6656, GS=16!) -> 0-ULP bit-exact with unfused conv + rmsnorm,
//     eliminating 10 dispatches + 10 full barriers per draft round!
// =============================================================================
// Grid:  threadgroups = (L, 1, 1), threadsPerThreadgroup = (256, 1, 1)

struct GlimmerDFlashConvRmsNormParams {
    uint  L;            // block_len (16)
    uint  H;            // 6656
    uint  G;            // 416 (= H / GS)
    uint  GS;           // 16
    uint  taps;         // 2
    uint  side;         // 1 (post-sublayer)
    uint  has_residual; // 1 -> add hidden[pos, c]
    uint  has_weight;   // 1 -> multiply by F32 w_next[H]
    float eps;          // 1e-5f
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_dflash_conv_res_rmsnorm(
    const device bfloat* x           [[buffer(0)]], // [L, H] sublayer output (read-only)
    const device bfloat* proj        [[buffer(1)]], // [L, 2 * taps * G]
    const device float*  base_w      [[buffer(2)]], // [taps, H] F32 (side=1)
    device bfloat*       hidden      [[buffer(3)]], // [L, H] residual input & updated in-place
    const device float*  w_next      [[buffer(4)]], // [H] F32 next norm weight
    device bfloat*       x_norm      [[buffer(5)]], // [L, H] normalized output
    constant GlimmerDFlashConvRmsNormParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint pos = tg_id;
    if (pos >= p.L || p.H == 0u || p.GS == 0u) {
        return;
    }

    const ulong row_base = ulong(pos) * ulong(p.H);
    threadgroup float sg_ss[8];

    // Fast path: 128-bit uint4 (8 BF16/load) register-cached single-pass (covers H=6656, GS=16!)
    if ((p.H & 7u) == 0u && p.H <= 8192u && (p.GS & 7u) == 0u &&
        ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(hidden + row_base) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(x_norm + row_base) & 15ul) == 0ul)) {
        const uint n8  = p.H >> 3;
        const uint gs8 = p.GS >> 3;
        device uint4* h8 = reinterpret_cast<device uint4*>(hidden + row_base);
        device uint4* o8 = reinterpret_cast<device uint4*>(x_norm + row_base);

        uint4 cache[4];
        float ss = 0.0f;
        uint cnt = 0u;
        for (uint c8 = tid; c8 < n8; c8 += 256u) {
            const uint g = c8 / gs8;
            float4 acc0 = float4(0.0f);
            float4 acc1 = float4(0.0f);
            for (uint j = 0u; j < p.taps; ++j) {
                if (pos >= j) {
                    const ulong d_idx =
                        (((ulong(pos) * 2ul + ulong(p.side)) * ulong(p.taps) + ulong(j)) * ulong(p.G) + ulong(g));
                    const float pj = float(proj[d_idx]);
                    const device packed_float4* bw4 =
                        reinterpret_cast<const device packed_float4*>(base_w + ulong(j) * ulong(p.H));
                    const float4 coef0 = float4(bw4[c8 * 2u + 0u]) + pj;
                    const float4 coef1 = float4(bw4[c8 * 2u + 1u]) + pj;
                    const device uint4* xj8 =
                        reinterpret_cast<const device uint4*>(x + ulong(pos - j) * ulong(p.H));
                    const uint4 xu = xj8[c8];
                    acc0 = metal::fma(coef0, glimmer_bf4_u2_to_f4(xu.xy), acc0);
                    acc1 = metal::fma(coef1, glimmer_bf4_u2_to_f4(xu.zw), acc1);
                }
            }
            if (p.has_residual != 0u) {
                const uint4 hu = h8[c8];
                acc0 += glimmer_bf4_u2_to_f4(hu.xy);
                acc1 += glimmer_bf4_u2_to_f4(hu.zw);
            }
            const ushort4 b0 = ushort4(
                as_type<ushort>(bfloat(acc0.x)), as_type<ushort>(bfloat(acc0.y)),
                as_type<ushort>(bfloat(acc0.z)), as_type<ushort>(bfloat(acc0.w)));
            const ushort4 b1 = ushort4(
                as_type<ushort>(bfloat(acc1.x)), as_type<ushort>(bfloat(acc1.y)),
                as_type<ushort>(bfloat(acc1.z)), as_type<ushort>(bfloat(acc1.w)));
            const uint4 h_out = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
            h8[c8] = h_out;
            cache[cnt++] = h_out;

            const float4 v0 = glimmer_bf4_u2_to_f4(h_out.xy);
            const float4 v1 = glimmer_bf4_u2_to_f4(h_out.zw);
            ss = metal::fma(v0.x, v0.x, metal::fma(v0.y, v0.y, metal::fma(v0.z, v0.z, metal::fma(v0.w, v0.w, ss))));
            ss = metal::fma(v1.x, v1.x, metal::fma(v1.y, v1.y, metal::fma(v1.z, v1.z, metal::fma(v1.w, v1.w, ss))));
        }

        ss = metal::simd_sum(ss);
        if (lane == 0u) {
            sg_ss[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float tot_ss  = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
        const float inv_rms = metal::precise::rsqrt(tot_ss / float(p.H) + p.eps);

        const device packed_float4* w4 = reinterpret_cast<const device packed_float4*>(w_next);
        uint idx = 0u;
        for (uint c8 = tid; c8 < n8; c8 += 256u) {
            const uint4 h_out = cache[idx++];
            float4 r0 = glimmer_bf4_u2_to_f4(h_out.xy) * inv_rms;
            float4 r1 = glimmer_bf4_u2_to_f4(h_out.zw) * inv_rms;
            if (p.has_weight != 0u) {
                r0 *= float4(w4[c8 * 2u + 0u]);
                r1 *= float4(w4[c8 * 2u + 1u]);
            }
            const ushort4 b0 = ushort4(
                as_type<ushort>(bfloat(r0.x)), as_type<ushort>(bfloat(r0.y)),
                as_type<ushort>(bfloat(r0.z)), as_type<ushort>(bfloat(r0.w)));
            const ushort4 b1 = ushort4(
                as_type<ushort>(bfloat(r1.x)), as_type<ushort>(bfloat(r1.y)),
                as_type<ushort>(bfloat(r1.z)), as_type<ushort>(bfloat(r1.w)));
            o8[c8] = uint4(as_type<uint2>(b0), as_type<uint2>(b1));
        }
        return;
    }

    // General scalar fallback for arbitrary H, GS, taps, or unaligned pointers
    float ss = 0.0f;
    for (uint c = tid; c < p.H; c += 256u) {
        const uint g = c / p.GS;
        float acc = 0.0f;
        for (uint j = 0u; j < p.taps; ++j) {
            if (pos >= j) {
                const ulong d_idx =
                    (((ulong(pos) * 2ul + ulong(p.side)) * ulong(p.taps) + ulong(j)) * ulong(p.G) + ulong(g));
                const float coef = base_w[ulong(j) * ulong(p.H) + ulong(c)] + float(proj[d_idx]);
                acc = metal::fma(coef, float(x[ulong(pos - j) * ulong(p.H) + ulong(c)]), acc);
            }
        }
        if (p.has_residual != 0u) {
            acc += float(hidden[row_base + ulong(c)]);
        }
        const bfloat hb = bfloat(acc);
        hidden[row_base + ulong(c)] = hb;
        const float v = float(hb);
        ss = metal::fma(v, v, ss);
    }

    ss = metal::simd_sum(ss);
    if (lane == 0u) {
        sg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float tot_ss  = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
    const float inv_rms = metal::precise::rsqrt(tot_ss / float(p.H) + p.eps);

    for (uint c = tid; c < p.H; c += 256u) {
        float r = float(hidden[row_base + ulong(c)]) * inv_rms;
        if (p.has_weight != 0u) {
            r *= w_next[c];
        }
        x_norm[row_base + ulong(c)] = bfloat(r);
    }
}

// =============================================================================
// 8. glimmer_dflash_bf16_matmul + glimmer_dflash_bf16_matmul_mma:
//    [B, K] BF16 x [M, K]^T BF16 -> [B, M] BF16 (FP32 accumulation)
//    Optimized for conv_proj [1664, 6656] and selector_hidden [256, 6656] at B <= 16.
//
//    - glimmer_dflash_bf16_matmul (backwards-compatible grid):
//      Grid: threadgroups = ((M + 3) / 4, (B + 15) / 16, 1), threads = (32, 4, 1)
//      Uses hardware simdgroup_half8x8 MMA Split-K (BK=128) on aligned K%128==0 (~6.5x faster
//      in-place!), with exact scalar BF16->F32 fallback for arbitrary/unaligned K.
//
//    - glimmer_dflash_bf16_matmul_mma (RECOMMENDED — ~13.5x faster, ~123 GB/s on M1 Pro!):
//      Grid: threadgroups = ((M + 15) / 16, (B + 15) / 16, 1), threads = (128, 1, 1)
//      4-SG Split-N (2x8) x Split-K (2x32), BN=16, BK=64, 4.6 KB SRAM, software-pipelined
//      128-bit uint4 prefetch, handles arbitrary B>=1, M>=1, K>=1 safely!
// =============================================================================

struct GlimmerBf16MatmulParams {
    uint B; // batch size (e.g. 1..16)
    uint M; // output rows (e.g. 1664 or 256)
    uint K; // inner dim   (e.g. 6656)
    uint pad;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_dflash_bf16_matmul(
    const device bfloat* x           [[buffer(0)]], // [B, K]
    const device bfloat* w           [[buffer(1)]], // [M, K] row-major
    device bfloat*       out         [[buffer(2)]], // [B, M]
    constant GlimmerBf16MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint BM = 4u;
    constexpr uint BB = 16u;
    constexpr uint BK = 128u;

    const uint m0     = tgid.x * BM;
    const uint b_base = tgid.y * BB;
    if (m0 >= p.M || b_base >= p.B) {
        return;
    }
    const uint b_cnt = metal::min(BB, p.B - b_base);
    const uint tid   = sg * 32u + lane;

    // 6.5 KB TG SRAM: typed union aliases MMA tiles (sX, sW), epilogue c_all, and fallback a_s
    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[16 * 136];
            alignas(16) half sW[ 8 * 136];
        } tiles;
        alignas(16) float c_all[4 * 128];
        alignas(16) ushort2 a_s[16 * 64];
    } smem;
    threadgroup half* sX = smem.tiles.sX;
    threadgroup half* sW = smem.tiles.sW;

    // Hardware simdgroup_half8x8 MMA Split-K fast path for 16B-aligned K % 128 == 0 (covers K=6656!)
    if ((p.K & 127u) == 0u && p.K > 0u &&
        ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(w) & 15ul) == 0ul)) {
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
        const ulong k_u4 = ulong(p.K >> 3);

        const uint r8  = tid >> 4;  // 0..7
        const uint k16 = tid & 15u; // 0..15 (16 lanes x 16B = 256B = 128 BF16)

        const device uint4* x4_0 = x4 + ulong(b_base + metal::min(r8,      b_cnt - 1u)) * k_u4 + ulong(k16);
        const device uint4* x4_1 = x4 + ulong(b_base + metal::min(r8 + 8u, b_cnt - 1u)) * k_u4 + ulong(k16);
        const device uint4* w4_r = w4 + ulong(metal::min(m0 + (r8 & 3u), p.M - 1u)) * k_u4 + ulong(k16);

        threadgroup half4* sx0 = reinterpret_cast<threadgroup half4*>(sX + r8 * 136u + k16 * 8u);
        threadgroup half4* sx1 = reinterpret_cast<threadgroup half4*>(sX + (r8 + 8u) * 136u + k16 * 8u);
        threadgroup half4* swr = reinterpret_cast<threadgroup half4*>(sW + r8 * 136u + k16 * 8u);

        if (r8 >= 4u) {
            swr[0] = half4(0.0h);
            swr[1] = half4(0.0h);
        }

        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        const uint sg_k    = sg * 32u;
        const uint n_tiles = p.K >> 7;
        uint4 xv0 = x4_0[0];
        uint4 wv  = (r8 < 4u) ? w4_r[0] : uint4(0u);

        if (b_cnt <= 8u) {
            for (uint t = 0u; t < n_tiles; ++t) {
                sx0[0] = glimmer_bf4_u2_to_h4_fast(xv0.xy);
                sx0[1] = glimmer_bf4_u2_to_h4_fast(xv0.zw);
                if (r8 < 4u) {
                    swr[0] = glimmer_bf4_u2_to_h4_fast(wv.xy);
                    swr[1] = glimmer_bf4_u2_to_h4_fast(wv.zw);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (t + 1u < n_tiles) {
                    const uint noff = (t + 1u) * 16u;
                    xv0 = x4_0[noff];
                    if (r8 < 4u) {
                        wv = w4_r[noff];
                    }
                }

                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, B0;
                    simdgroup_load(A0, sX + 0u * 136u + sg_k + ks, 136ul);
                    simdgroup_load(B0, sW + sg_k + ks, 136ul, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C0, A0, B0, C0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            uint4 xv1 = x4_1[0];
            for (uint t = 0u; t < n_tiles; ++t) {
                sx0[0] = glimmer_bf4_u2_to_h4_fast(xv0.xy);
                sx0[1] = glimmer_bf4_u2_to_h4_fast(xv0.zw);
                sx1[0] = glimmer_bf4_u2_to_h4_fast(xv1.xy);
                sx1[1] = glimmer_bf4_u2_to_h4_fast(xv1.zw);
                if (r8 < 4u) {
                    swr[0] = glimmer_bf4_u2_to_h4_fast(wv.xy);
                    swr[1] = glimmer_bf4_u2_to_h4_fast(wv.zw);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (t + 1u < n_tiles) {
                    const uint noff = (t + 1u) * 16u;
                    xv0 = x4_0[noff];
                    xv1 = x4_1[noff];
                    if (r8 < 4u) {
                        wv = w4_r[noff];
                    }
                }

                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, A1, B0;
                    simdgroup_load(A0, sX + 0u * 136u + sg_k + ks, 136ul);
                    simdgroup_load(A1, sX + 8u * 136u + sg_k + ks, 136ul);
                    simdgroup_load(B0, sW + sg_k + ks, 136ul, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C0, A0, B0, C0);
                    simdgroup_multiply_accumulate(C1, A1, B0, C1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float* c_all = smem.c_all;
        threadgroup float* myC   = c_all + sg * 128u;
        simdgroup_store(C0, myC +  0u, 8ul);
        simdgroup_store(C1, myC + 64u, 8ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint lb  = lane >> 1;
            const uint lm0 = (lane & 1u) * 2u;
            if (lb < b_cnt) {
                for (uint d = 0u; d < 2u; ++d) {
                    const uint lm = lm0 + d;
                    if (m0 + lm < p.M) {
                        const uint idx = lb * 8u + lm;
                        const float sum = c_all[idx] + c_all[128u + idx] + c_all[256u + idx] + c_all[384u + idx];
                        out[ulong(b_base + lb) * ulong(p.M) + ulong(m0 + lm)] = bfloat(sum);
                    }
                }
            }
        }
        return;
    }

    // Exact scalar BF16->F32 fallback for non-multiple-of-128 K or unaligned pointers
    const uint m = m0 + sg;
    const bool m_valid = (m < p.M);
    threadgroup ushort2* a_s = smem.a_s;

    float acc[BB];
    #pragma unroll
    for (uint lb = 0u; lb < BB; ++lb) {
        acc[lb] = 0.0f;
    }

    const device bfloat* w_row = m_valid ? (w + ulong(m) * ulong(p.K)) : nullptr;

    for (uint k0 = 0u; k0 < p.K; k0 += BK) {
        const bool full_tile = (k0 + BK <= p.K);

        for (uint lb = sg; lb < b_cnt; lb += BM) {
            const device bfloat* a_src = x + ulong(b_base + lb) * ulong(p.K) + ulong(k0);
            threadgroup ushort2* a_dst = a_s + lb * 64u;
            if (full_tile) {
                a_dst[lane]       = ushort2(*reinterpret_cast<const device packed_ushort2*>(a_src + ulong(lane) * 2ul));
                a_dst[lane + 32u] = ushort2(*reinterpret_cast<const device packed_ushort2*>(a_src + ulong(lane + 32u) * 2ul));
            } else {
                const uint k_a0 = k0 + lane * 2u;
                const uint k_b0 = k0 + (lane + 32u) * 2u;
                const ushort xa0 = (k_a0 < p.K)      ? as_type<ushort>(a_src[lane * 2u])            : ushort(0u);
                const ushort xa1 = (k_a0 + 1u < p.K) ? as_type<ushort>(a_src[lane * 2u + 1u])       : ushort(0u);
                const ushort xb0 = (k_b0 < p.K)      ? as_type<ushort>(a_src[(lane + 32u) * 2u])    : ushort(0u);
                const ushort xb1 = (k_b0 + 1u < p.K) ? as_type<ushort>(a_src[(lane + 32u) * 2u + 1u]) : ushort(0u);
                a_dst[lane]       = ushort2(xa0, xa1);
                a_dst[lane + 32u] = ushort2(xb0, xb1);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (m_valid) {
            float w0, w1, w2, w3;
            if (full_tile) {
                const ushort2 wu0 = ushort2(*reinterpret_cast<const device packed_ushort2*>(w_row + ulong(k0) + ulong(lane) * 2ul));
                const ushort2 wu1 = ushort2(*reinterpret_cast<const device packed_ushort2*>(w_row + ulong(k0) + ulong(lane + 32u) * 2ul));
                w0 = float(as_type<bfloat>(wu0.x));
                w1 = float(as_type<bfloat>(wu0.y));
                w2 = float(as_type<bfloat>(wu1.x));
                w3 = float(as_type<bfloat>(wu1.y));
            } else {
                const uint k_a0 = k0 + lane * 2u;
                const uint k_b0 = k0 + (lane + 32u) * 2u;
                w0 = (k_a0 < p.K)      ? float(w_row[k_a0])      : 0.0f;
                w1 = (k_a0 + 1u < p.K) ? float(w_row[k_a0 + 1u]) : 0.0f;
                w2 = (k_b0 < p.K)      ? float(w_row[k_b0])      : 0.0f;
                w3 = (k_b0 + 1u < p.K) ? float(w_row[k_b0 + 1u]) : 0.0f;
            }

            for (uint lb = 0u; lb < b_cnt; ++lb) {
                const ushort2 au0 = a_s[lb * 64u + lane];
                const ushort2 au1 = a_s[lb * 64u + lane + 32u];
                float a = acc[lb];
                a = metal::fma(float(as_type<bfloat>(au0.x)), w0, a);
                a = metal::fma(float(as_type<bfloat>(au0.y)), w1, a);
                a = metal::fma(float(as_type<bfloat>(au1.x)), w2, a);
                a = metal::fma(float(as_type<bfloat>(au1.y)), w3, a);
                acc[lb] = a;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (m_valid) {
        for (uint lb = 0u; lb < b_cnt; ++lb) {
            const float sum = metal::simd_sum(acc[lb]);
            if (lane == 0u) {
                out[ulong(b_base + lb) * ulong(p.M) + ulong(m)] = bfloat(sum);
            }
        }
    }
}

// =============================================================================
// 8b. glimmer_dflash_bf16_matmul_mma:
//     High-Bandwidth Hardware simdgroup_half8x8 MMA BF16 Matmul (FP32 accumulators!)
//     4-SG (128 threads), BN=16 (2 N-halves x 8), BK=64 (2 K-halves x 32), 4.6 KB SRAM,
//     software-pipelined 128-bit uint4 prefetch (exact 128B Apple Silicon cache lines!).
//     Handles arbitrary B >= 1, M >= 1, K >= 1 (including non-multiples of 32/64!).
// =============================================================================
// Grid:  threadgroups = ((M + 15) / 16, (B + 15) / 16, 1), threadsPerThreadgroup = (128, 1, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_dflash_bf16_matmul_mma(
    const device bfloat* x           [[buffer(0)]], // [B, K]
    const device bfloat* w           [[buffer(1)]], // [M, K] row-major
    device bfloat*       out         [[buffer(2)]], // [B, M]
    constant GlimmerBf16MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    const uint r0 = tgid.x * 16u;
    const uint b0 = tgid.y * 16u;
    if (r0 >= p.M || b0 >= p.B || p.K == 0u) {
        return;
    }
    const uint nb = metal::min(16u, p.B - b0);

    // 4,608 B TG SRAM (6 TGs/core, maxTG = 1024 on M1 Pro!); union aliases input tiles & epilogue c_all
    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[16 * 72];
            alignas(16) half sW[16 * 72];
        } tiles;
        alignas(16) float c_all[4 * 128]; // 2,048 B (disjoint epilogue staging)
    } smem;
    threadgroup half* sX = smem.tiles.sX;
    threadgroup half* sW = smem.tiles.sW;

    const uint r16  = tid >> 3; // 0..15 (row within 16-row tile)
    const uint k8   = tid & 7u; // 0..7  (8 lanes x 8 BF16 = 64 K = exact 128B cache line!)
    const uint sg_n = (sg & 1u) * 8u;
    const uint sg_k = (sg >> 1) * 32u;

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const bool aligned_fast =
        ((p.K & 63u) == 0u) &&
        ((reinterpret_cast<ulong>(x) & 15ul) == 0ul) &&
        ((reinterpret_cast<ulong>(w) & 15ul) == 0ul);

    if (aligned_fast) {
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
        const ulong k_u4 = ulong(p.K >> 3);

        const device uint4* x4_r = x4 + ulong(b0 + metal::min(r16, nb - 1u)) * k_u4 + ulong(k8);
        const device uint4* w4_r = w4 + ulong(metal::min(r0 + r16, p.M - 1u)) * k_u4 + ulong(k8);
        threadgroup half4* sx_r  = reinterpret_cast<threadgroup half4*>(sX + r16 * 72u + k8 * 8u);
        threadgroup half4* sw_r  = reinterpret_cast<threadgroup half4*>(sW + r16 * 72u + k8 * 8u);

        const uint n_tiles = p.K >> 6;
        uint4 xv = x4_r[0];
        uint4 wv = w4_r[0];

        if (nb <= 8u) {
            for (uint t = 0u; t < n_tiles; ++t) {
                sx_r[0] = glimmer_bf4_u2_to_h4_fast(xv.xy);
                sx_r[1] = glimmer_bf4_u2_to_h4_fast(xv.zw);
                sw_r[0] = glimmer_bf4_u2_to_h4_fast(wv.xy);
                sw_r[1] = glimmer_bf4_u2_to_h4_fast(wv.zw);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (t + 1u < n_tiles) {
                    const uint noff = (t + 1u) * 8u;
                    xv = x4_r[noff];
                    wv = w4_r[noff];
                }

                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, B0;
                    simdgroup_load(A0, sX + 0u * 72u + sg_k + ks, 72ul);
                    simdgroup_load(B0, sW + sg_n * 72u + sg_k + ks, 72ul, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C0, A0, B0, C0);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        } else {
            for (uint t = 0u; t < n_tiles; ++t) {
                sx_r[0] = glimmer_bf4_u2_to_h4_fast(xv.xy);
                sx_r[1] = glimmer_bf4_u2_to_h4_fast(xv.zw);
                sw_r[0] = glimmer_bf4_u2_to_h4_fast(wv.xy);
                sw_r[1] = glimmer_bf4_u2_to_h4_fast(wv.zw);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (t + 1u < n_tiles) {
                    const uint noff = (t + 1u) * 8u;
                    xv = x4_r[noff];
                    wv = w4_r[noff];
                }

                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, A1, B0;
                    simdgroup_load(A0, sX + 0u * 72u + sg_k + ks, 72ul);
                    simdgroup_load(A1, sX + 8u * 72u + sg_k + ks, 72ul);
                    simdgroup_load(B0, sW + sg_n * 72u + sg_k + ks, 72ul, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C0, A0, B0, C0);
                    simdgroup_multiply_accumulate(C1, A1, B0, C1);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        // General path: handles arbitrary non-multiple-of-64 K and any pointer alignment
        const device bfloat* x_row = x + ulong(b0 + metal::min(r16, nb - 1u)) * ulong(p.K);
        const device bfloat* w_row = w + ulong(metal::min(r0 + r16, p.M - 1u)) * ulong(p.K);
        threadgroup half* sx_dst = sX + r16 * 72u + k8 * 8u;
        threadgroup half* sw_dst = sW + r16 * 72u + k8 * 8u;

        for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
            const uint kb = k0 + k8 * 8u;
            if (kb + 8u <= p.K) {
                reinterpret_cast<threadgroup half4*>(sx_dst)[0] = glimmer_load_bf4_h4(x_row + kb + 0u);
                reinterpret_cast<threadgroup half4*>(sx_dst)[1] = glimmer_load_bf4_h4(x_row + kb + 4u);
                reinterpret_cast<threadgroup half4*>(sw_dst)[0] = glimmer_load_bf4_h4(w_row + kb + 0u);
                reinterpret_cast<threadgroup half4*>(sw_dst)[1] = glimmer_load_bf4_h4(w_row + kb + 4u);
            } else {
                #pragma unroll
                for (uint j = 0u; j < 8u; ++j) {
                    const uint kk = kb + j;
                    sx_dst[j] = (kk < p.K) ? glimmer_to_half_clamped(float(x_row[kk])) : half(0.0h);
                    sw_dst[j] = (kk < p.K) ? glimmer_to_half_clamped(float(w_row[kk])) : half(0.0h);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, B0;
                simdgroup_load(A0, sX + 0u * 72u + sg_k + ks, 72ul);
                simdgroup_load(B0, sW + sg_n * 72u + sg_k + ks, 72ul, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C0, A0, B0, C0);
                if (nb > 8u) {
                    simdgroup_half8x8 A1;
                    simdgroup_load(A1, sX + 8u * 72u + sg_k + ks, 72ul);
                    simdgroup_multiply_accumulate(C1, A1, B0, C1);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    // Reduce 2 K-halves (sg 0+2 -> cols r0..r0+7, sg 1+3 -> cols r0+8..r0+15) in aliased epilogue union
    threadgroup float* c_all = smem.c_all;
    threadgroup float* myC   = c_all + sg * 128u;
    simdgroup_store(C0, myC +  0u, 8ul);
    simdgroup_store(C1, myC + 64u, 8ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        const uint lr0 = lane >> 3;
        const uint lc  = lane & 7u;
        const uint col = r0 + sg * 8u + lc;
        if (col < p.M) {
            for (uint r = lr0; r < nb; r += 4u) {
                const uint idx = r * 8u + lc;
                const float sum = c_all[sg * 128u + idx] + c_all[(sg + 2u) * 128u + idx];
                out[ulong(b0 + r) * ulong(p.M) + ulong(col)] = bfloat(sum);
            }
        }
    }
}

// =============================================================================
// 8c. glimmer_dflash_bf16_matmul_mma_direct_l1:
//     M3+ (Apple9+ Dynamic Caching) Direct-L1 Zero-K-Barrier BF16 MMA Matmul!
//     Loads simdgroup_bfloat8x8 tiles directly from device L1/L2 memory with
//     ZERO threadgroup input staging and ZERO threadgroup_barrier inside K-loop.
//     Only 2,048 B TG SRAM for final K-split epilogue reduction.
//     Preconditions (enforced by runtime arch_gen >= 15 dispatcher):
//       M % 16 == 0, K % 64 == 0, B % 8 == 0, M <= 4096.
// =============================================================================
// Grid:  threadgroups = ((M + 15) / 16, (B + 15) / 16, 1), threadsPerThreadgroup = (128, 1, 1)

[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_dflash_bf16_matmul_mma_direct_l1(
    const device bfloat* x           [[buffer(0)]], // [B, K]
    const device bfloat* w           [[buffer(1)]], // [M, K] row-major
    device bfloat*       out         [[buffer(2)]], // [B, M]
    constant GlimmerBf16MatmulParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    const uint r0 = tgid.x * 16u;
    const uint b0 = tgid.y * 16u;
    if (r0 >= p.M || b0 >= p.B || p.K == 0u) {
        return;
    }
    const uint nb = metal::min(16u, p.B - b0);
    const uint sg_n = (sg & 1u) * 8u;
    const uint sg_k = (sg >> 1) * 32u;
    const ulong K = ulong(p.K);

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    const device bfloat* x_b0 = x + ulong(b0) * K;
    const device bfloat* w_r  = w + ulong(r0 + sg_n) * K;

    if (nb <= 8u) {
        for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
            const uint kb = k0 + sg_k;
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_bfloat8x8 A0, B0;
                simdgroup_load(A0, x_b0 + (kb + ks), K);
                simdgroup_load(B0, w_r  + (kb + ks), K, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C0, A0, B0, C0);
            }
        }
    } else {
        const device bfloat* x_b1 = x + ulong(b0 + 8u) * K;
        for (uint k0 = 0u; k0 < p.K; k0 += 64u) {
            const uint kb = k0 + sg_k;
            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_bfloat8x8 A0, A1, B0;
                simdgroup_load(A0, x_b0 + (kb + ks), K);
                simdgroup_load(A1, x_b1 + (kb + ks), K);
                simdgroup_load(B0, w_r  + (kb + ks), K, ulong2(0, 0), true);
                simdgroup_multiply_accumulate(C0, A0, B0, C0);
                simdgroup_multiply_accumulate(C1, A1, B0, C1);
            }
        }
    }

    // Single epilogue barrier to reduce K-halves (sg 0+2 and sg 1+3): 2,048 B TG SRAM total.
    alignas(16) threadgroup float c_all[4 * 128];
    threadgroup float* myC = c_all + sg * 128u;
    simdgroup_store(C0, myC +  0u, 8ul);
    simdgroup_store(C1, myC + 64u, 8ul);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 2u) {
        const uint lr0 = lane >> 3;
        const uint lc  = lane & 7u;
        const uint col = r0 + sg * 8u + lc;
        if (col < p.M) {
            for (uint r = lr0; r < nb; r += 4u) {
                const uint idx = r * 8u + lc;
                const float sum = c_all[sg * 128u + idx] + c_all[(sg + 2u) * 128u + idx];
                out[ulong(b0 + r) * ulong(p.M) + ulong(col)] = bfloat(sum);
            }
        }
    }
}

// =============================================================================
// 9. glimmer_dflash_qk_rope:
//    DFlash-2 QK-RMSNorm (F32 weights) + Configurable NORM/NeoX RoPE + Transpose
//    - mode == 0: Block QKV prep (32Q, 8K, 8V -> q_out[32,L,128], k_out[8,L,128], v_out[8,L,128])
//    - mode == 1: Context KV ring inject (8K, 8V -> ring_k/v[8,capacity,128] at (write_head+tok)%capacity)
// =============================================================================
// Grid (mode == 0): threadgroups = (1, 48, L), threads = (32, 1, 1)
// Grid (mode == 1): threadgroups = (1, 16, L), threads = (32, 1, 1)

struct GlimmerDFlashRopeParams {
    int   offset;        // absolute sequence position of token 0
    uint  L;             // token count (blk_len=16 in mode=0, ctx_new_len in mode=1)
    uint  capacity;      // ring capacity (2048) for mode=1
    uint  write_head;    // circular ring write head for mode=1
    uint  mode;          // 0 -> block QKV; 1 -> context KV ring inject
    uint  rope_is_neox;  // 0 -> NORM interleaved pairs (2i,2i+1); 1 -> NeoX split-half (i,i+64)
    uint  q_row_stride;  // element stride per token in q_in (e.g. 4096)
    uint  k_row_stride;  // element stride per token in k_in (e.g. 1024)
    uint  v_row_stride;  // element stride per token in v_in (e.g. 1024)
    float eps;           // 1e-5f
    float neg_log2_step; // -log2(500000.0) / 64.0f = -0.295805759f
    uint  pad;
};

[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_dflash_qk_rope(
    const device bfloat* q_in          [[buffer(0)]], // [L, q_row_stride] (unused in mode=1)
    const device bfloat* k_in          [[buffer(1)]], // [L, k_row_stride]
    const device bfloat* v_in          [[buffer(2)]], // [L, v_row_stride]
    const device float*  q_norm        [[buffer(3)]], // [128] F32 (unused in mode=1)
    const device float*  k_norm        [[buffer(4)]], // [128] F32
    device bfloat*       q_out         [[buffer(5)]], // [32, L, 128] (unused in mode=1)
    device bfloat*       k_out         [[buffer(6)]], // [8, L, 128] or ring_k [8, capacity, 128]
    device bfloat*       v_out         [[buffer(7)]], // [8, L, 128] or ring_v [8, capacity, 128]
    constant GlimmerDFlashRopeParams& p [[buffer(8)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint NQ  = 32u;
    constexpr uint NKV = 8u;

    const uint tg  = tgid.y;
    const uint tok = tgid.z;
    if (tok >= p.L) {
        return;
    }

    const uint rope_mode = (p.rope_is_neox != 0u) ? 2u : 1u;
    const float pos_f = float(p.offset + int(tok));

    if (p.mode == 0u) {
        // Block QKV mode: tg in 0..47 (0..31 = Q, 32..39 = K, 40..47 = V)
        if (tg >= NQ + 2u * NKV) {
            return;
        }
        if (tg < NQ) {
            const uint h = tg;
            const device bfloat* src = q_in + ulong(tok) * ulong(p.q_row_stride) + ulong(h) * 128ul;
            float v0 = float(src[lane]);
            float v1 = float(src[lane + 32u]);
            float v2 = float(src[lane + 64u]);
            float v3 = float(src[lane + 96u]);

            const float ss = metal::simd_sum(
                metal::fma(v0, v0, metal::fma(v1, v1, metal::fma(v2, v2, v3 * v3))));
            const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
            v0 = (v0 * inv) * q_norm[lane];
            v1 = (v1 * inv) * q_norm[lane + 32u];
            v2 = (v2 * inv) * q_norm[lane + 64u];
            v3 = (v3 * inv) * q_norm[lane + 96u];

            glimmer_apply_rope_128(v0, v1, v2, v3, pos_f, p.neg_log2_step, rope_mode, lane);

            device bfloat* dst = q_out + (ulong(h) * ulong(p.L) + ulong(tok)) * 128ul;
            dst[lane]       = bfloat(v0);
            dst[lane + 32u] = bfloat(v1);
            dst[lane + 64u] = bfloat(v2);
            dst[lane + 96u] = bfloat(v3);
        } else if (tg < NQ + NKV) {
            const uint h = tg - NQ;
            const device bfloat* src = k_in + ulong(tok) * ulong(p.k_row_stride) + ulong(h) * 128ul;
            float v0 = float(src[lane]);
            float v1 = float(src[lane + 32u]);
            float v2 = float(src[lane + 64u]);
            float v3 = float(src[lane + 96u]);

            const float ss = metal::simd_sum(
                metal::fma(v0, v0, metal::fma(v1, v1, metal::fma(v2, v2, v3 * v3))));
            const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
            v0 = (v0 * inv) * k_norm[lane];
            v1 = (v1 * inv) * k_norm[lane + 32u];
            v2 = (v2 * inv) * k_norm[lane + 64u];
            v3 = (v3 * inv) * k_norm[lane + 96u];

            glimmer_apply_rope_128(v0, v1, v2, v3, pos_f, p.neg_log2_step, rope_mode, lane);

            device bfloat* dst = k_out + (ulong(h) * ulong(p.L) + ulong(tok)) * 128ul;
            dst[lane]       = bfloat(v0);
            dst[lane + 32u] = bfloat(v1);
            dst[lane + 64u] = bfloat(v2);
            dst[lane + 96u] = bfloat(v3);
        } else {
            const uint h = tg - (NQ + NKV);
            const device bfloat* src = v_in + ulong(tok) * ulong(p.v_row_stride) + ulong(h) * 128ul;
            device bfloat* dst = v_out + (ulong(h) * ulong(p.L) + ulong(tok)) * 128ul;
            dst[lane]       = src[lane];
            dst[lane + 32u] = src[lane + 32u];
            dst[lane + 64u] = src[lane + 64u];
            dst[lane + 96u] = src[lane + 96u];
        }
    } else {
        // Context KV ring inject mode: tg in 0..15 (0..7 = K -> ring_k, 8..15 = V -> ring_v)
        if (tg >= 2u * NKV) {
            return;
        }
        const uint ring_pos = (p.write_head + tok) % p.capacity;
        if (tg < NKV) {
            const uint h = tg;
            const device bfloat* src = k_in + ulong(tok) * ulong(p.k_row_stride) + ulong(h) * 128ul;
            float v0 = float(src[lane]);
            float v1 = float(src[lane + 32u]);
            float v2 = float(src[lane + 64u]);
            float v3 = float(src[lane + 96u]);

            const float ss = metal::simd_sum(
                metal::fma(v0, v0, metal::fma(v1, v1, metal::fma(v2, v2, v3 * v3))));
            const float inv = metal::precise::rsqrt(ss * (1.0f / 128.0f) + p.eps);
            v0 = (v0 * inv) * k_norm[lane];
            v1 = (v1 * inv) * k_norm[lane + 32u];
            v2 = (v2 * inv) * k_norm[lane + 64u];
            v3 = (v3 * inv) * k_norm[lane + 96u];

            glimmer_apply_rope_128(v0, v1, v2, v3, pos_f, p.neg_log2_step, rope_mode, lane);

            device bfloat* dst = k_out + (ulong(h) * ulong(p.capacity) + ulong(ring_pos)) * 128ul;
            dst[lane]       = bfloat(v0);
            dst[lane + 32u] = bfloat(v1);
            dst[lane + 64u] = bfloat(v2);
            dst[lane + 96u] = bfloat(v3);
        } else {
            const uint h = tg - NKV;
            const device bfloat* src = v_in + ulong(tok) * ulong(p.v_row_stride) + ulong(h) * 128ul;
            device bfloat* dst = v_out + (ulong(h) * ulong(p.capacity) + ulong(ring_pos)) * 128ul;
            dst[lane]       = src[lane];
            dst[lane + 32u] = src[lane + 32u];
            dst[lane + 64u] = src[lane + 64u];
            dst[lane + 96u] = src[lane + 96u];
        }
    }
}

// =============================================================================
// 10. glimmer_dflash_ring_attn_p1 + glimmer_dflash_ring_attn_p2:
//     Hardware simdgroup_half8x8 MMA Circular-Ring GQA 32Q / 8KV (4:1) SDPA
//     (D=128, blk_len=16, ring_cap=2048, non-causal by default, 4 block tokens/TG!)
//     4 block tokens x 4 Q heads = 16 query rows per TG -> 4x fewer ring_k/v reads!
// =============================================================================
// Pass 1 Grid: threadgroups = (1, 8, ((blk_len + 3) / 4) * splits), threads = (32, 4, 1)
// Pass 2 Grid: threadgroups = (1, 32, blk_len),                     threads = (32, 1, 1)

struct GlimmerDFlashRingAttnParams {
    uint  ctx_len;    // active context tokens in ring [0..cap]
    uint  cap;        // ring capacity (2048)
    uint  ring_start; // circular start offset in ring (0 when linear or full ring)
    uint  blk_len;    // block length (16)
    uint  is_causal;  // 0 -> bidirectional over block; 1 -> causal over block
    uint  splits;     // 1 (short ctx) or 4/8 (long ctx)
    float scale;      // 1.0f / sqrt(128.0f) = 0.0883883476f
    uint  pad;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_dflash_ring_attn_p1(
    const device bfloat* q          [[buffer(0)]], // [32, blk_len, 128]
    const device bfloat* ring_k     [[buffer(1)]], // [8, cap, 128]
    const device bfloat* ring_v     [[buffer(2)]], // [8, cap, 128]
    const device bfloat* blk_k      [[buffer(3)]], // [8, blk_len, 128]
    const device bfloat* blk_v      [[buffer(4)]], // [8, blk_len, 128]
    device bfloat*       out_direct [[buffer(5)]], // [blk_len, 4096] (when splits == 1)
    device float*        part_o     [[buffer(6)]], // [32, blk_len, splits, 128] (when splits > 1)
    device float*        part_m     [[buffer(7)]], // [32, blk_len, splits]
    device float*        part_l     [[buffer(8)]], // [32, blk_len, splits]
    constant GlimmerDFlashRingAttnParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint H_Q  = 32u;
    constexpr uint H_KV = 8u;
    constexpr uint GQA  = 4u;
    constexpr uint QBLK = 4u;   // 4 block tokens x 4 Q heads = 16 query rows per TG
    constexpr uint ROWS = 16u;
    constexpr uint D    = 128u;
    constexpr uint BK   = 16u;

    const uint kv_h  = tgid.y;
    const uint qb_sp = tgid.z;
    const uint q_blk = qb_sp / p.splits;
    const uint sp    = qb_sp % p.splits;
    const uint q_t0  = q_blk * QBLK;
    if (kv_h >= H_KV || q_t0 >= p.blk_len) {
        return;
    }

    const uint tid  = sg * 32u + lane;
    const uint sg_q = sg >> 1; // 0 -> rows 0..7, 1 -> rows 8..15
    const uint sg_d = sg & 1u; // 0 -> dims 0..63, 1 -> dims 64..127

    // 8.3 KB TG SRAM (down from 11.4 KB -> 3 TGs/core on 32 KB TG SRAM!):
    // Loop-only scratch (kv_s + s_sg + p_s + diag_m = 7,168 B) aliases epilogue out_s (8,192 B).
    alignas(16) threadgroup union {
        struct {
            alignas(16) half  kv_s[16 * D];          // 4,096 B
            alignas(16) float s_sg[4 * 8 * BK];      // 2,048 B
            alignas(16) half  p_s[ROWS * BK];        //   512 B
            alignas(16) float diag_m[2 * 64];        //   512 B
        } loop;
        alignas(16) float out_s[ROWS * D];           // 8,192 B
    } smem;
    threadgroup half*  kv_s   = smem.loop.kv_s;
    threadgroup float* s_sg   = smem.loop.s_sg;
    threadgroup half*  p_s    = smem.loop.p_s;
    threadgroup float* diag_m = smem.loop.diag_m;
    threadgroup float* out_s  = smem.out_s;
    threadgroup float row_m[ROWS];                   //    64 B
    threadgroup float row_l[ROWS];                   //    64 B
    threadgroup atomic_uint need_rescale[2];         //     8 B

    diag_m[tid] = 0.0f;
    if (tid < ROWS) {
        row_m[tid] = -3.402823466e+38f;
        row_l[tid] = 0.0f;
    }

    // Cooperatively load up to 4 tokens x 4 Q heads = 16 query rows into kv_s[16, 128]
    {
        const uint r     = tid >> 3; // 0..15
        const uint q_ch  = tid & 7u; // 0..7 (16 elems each)
        const uint lt    = r >> 2;   // 0..3
        const uint q_idx = q_t0 + lt;
        const uint q_h   = kv_h * GQA + (r & 3u);
        threadgroup half4* qdst4 = reinterpret_cast<threadgroup half4*>(kv_s + r * D + q_ch * 16u);
        if (q_idx < p.blk_len) {
            const device bfloat* qsrc = q + (ulong(q_h) * ulong(p.blk_len) + ulong(q_idx)) * ulong(D) + ulong(q_ch) * 16ul;
            qdst4[0] = glimmer_load_bf4_h4(qsrc + 0u);
            qdst4[1] = glimmer_load_bf4_h4(qsrc + 4u);
            qdst4[2] = glimmer_load_bf4_h4(qsrc + 8u);
            qdst4[3] = glimmer_load_bf4_h4(qsrc + 12u);
        } else {
            qdst4[0] = half4(0.0h);
            qdst4[1] = half4(0.0h);
            qdst4[2] = half4(0.0h);
            qdst4[3] = half4(0.0h);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8  q_mat[8];
    simdgroup_float8x8 o_mat[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_load(q_mat[c], kv_s + (sg_q * 8u) * D + sg_d * 64u + uint(c) * 8u, ulong(D));
        o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const device bfloat* rk_head = ring_k + ulong(kv_h) * ulong(p.cap) * ulong(D);
    const device bfloat* rv_head = ring_v + ulong(kv_h) * ulong(p.cap) * ulong(D);
    const device bfloat* bk_head = blk_k  + ulong(kv_h) * ulong(p.blk_len) * ulong(D);
    const device bfloat* bv_head = blk_v  + ulong(kv_h) * ulong(p.blk_len) * ulong(D);

    const uint n_ctx_tiles  = (p.ctx_len + BK - 1u) / BK;
    const uint base_tiles   = n_ctx_tiles / p.splits;
    const uint extra_tiles  = n_ctx_tiles % p.splits;
    const uint t_lo         = sp * base_tiles + metal::min(sp, extra_tiles);
    const uint t_hi         = t_lo + base_tiles + ((sp < extra_tiles) ? 1u : 0u);
    const uint k_start      = metal::min(t_lo * BK, p.ctx_len);
    const uint k_end        = metal::min(t_hi * BK, p.ctx_len);
    const uint n_ring_tiles = (k_end > k_start) ? ((k_end - k_start + BK - 1u) / BK) : 0u;
    const uint n_blk_tiles  = (sp + 1u == p.splits) ? ((p.blk_len + BK - 1u) / BK) : 0u;
    const uint total_tiles  = n_ring_tiles + n_blk_tiles;

    const uint u_tok = tid >> 3;  // 0..15
    const uint u_ch  = tid & 7u;  // 0..7 (16 dims each)
    threadgroup half4* u_dst4 = reinterpret_cast<threadgroup half4*>(kv_s + u_tok * D + u_ch * 16u);

    const uint sm_rl = tid >> 4;  // 0..7
    const uint sm_t  = tid & 15u; // 0..15

    for (uint ti = 0u; ti < total_tiles; ++ti) {
        const bool is_blk = (ti >= n_ring_tiles);
        const uint t0 = is_blk ? ((ti - n_ring_tiles) * BK) : (k_start + ti * BK);
        const uint n_valid = is_blk
            ? metal::min(BK, p.blk_len - t0)
            : metal::min(BK, k_end - t0);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 2u) {
            atomic_store_explicit(&need_rescale[tid], 0u, memory_order_relaxed);
        }

        // Cooperative BF16 K load into kv_s[16, 128]
        const bool u_valid = (u_tok < n_valid);
        const uint u_pos   = is_blk
            ? (t0 + u_tok)
            : ((p.ring_start + t0 + u_tok) % p.cap);
        if (u_valid) {
            const device bfloat* ksrc = (is_blk ? bk_head : rk_head) + u_pos * D + u_ch * 16u;
            u_dst4[0] = glimmer_load_bf4_h4(ksrc + 0u);
            u_dst4[1] = glimmer_load_bf4_h4(ksrc + 4u);
            u_dst4[2] = glimmer_load_bf4_h4(ksrc + 8u);
            u_dst4[3] = glimmer_load_bf4_h4(ksrc + 12u);
        } else {
            u_dst4[0] = half4(0.0h);
            u_dst4[1] = half4(0.0h);
            u_dst4[2] = half4(0.0h);
            u_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // S = Q @ K^T
        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_half8x8 k0_m, k1_m;
            simdgroup_load(k0_m, kv_s + sg_d * 64u + uint(c) * 8u, ulong(D), ulong2(0, 0), true);
            simdgroup_load(k1_m, kv_s + 8u * D + sg_d * 64u + uint(c) * 8u, ulong(D), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[c], k0_m, s0);
            simdgroup_multiply_accumulate(s1, q_mat[c], k1_m, s1);
        }
        simdgroup_store(s0, s_sg + sg * 128u, ulong(BK));
        simdgroup_store(s1, s_sg + sg * 128u + 8u, ulong(BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online softmax across all 16 query rows (handles both bidirectional and causal block masks!)
        #pragma unroll
        for (uint rq = 0u; rq < 2u; ++rq) {
            const uint r     = rq * 8u + sm_rl;
            const uint q_idx = q_t0 + (r >> 2);
            const bool row_active = (q_idx < p.blk_len);
            const bool key_valid  = row_active && (sm_t < n_valid)
                && (!is_blk || (p.is_causal == 0u) || (t0 + sm_t <= q_idx));

            uint any_v = key_valid ? 1u : 0u;
            any_v |= metal::simd_shuffle_xor(any_v, ushort(8));
            any_v |= metal::simd_shuffle_xor(any_v, ushort(4));
            any_v |= metal::simd_shuffle_xor(any_v, ushort(2));
            any_v |= metal::simd_shuffle_xor(any_v, ushort(1));

            if (any_v == 0u) {
                p_s[r * BK + sm_t] = half(0.0h);
                if (sm_t == 0u) {
                    diag_m[rq * 64u + sm_rl * 8u + sm_rl] = 1.0f;
                }
            } else {
                const uint idx = sm_rl * BK + sm_t;
                const float sc = key_valid
                    ? ((s_sg[(rq * 2u) * 128u + idx] + s_sg[(rq * 2u + 1u) * 128u + idx]) * p.scale)
                    : -3.402823466e+38f;

                float tmax = sc;
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(8)));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(4)));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));

                const float old_l = row_l[r];
                const float old_m = row_m[r];
                const bool first  = (old_l == 0.0f);
                const float new_m = first ? tmax : metal::max(old_m, tmax);
                // Apple7/8 FP16 MMA FTZ prescale (1024.0f = 2^10 lifts subnormals into normal FP16;
                // matching tsum = float(ph) ensures the 1024x factor cancels identically in O / l!)
                constexpr float P_PRESCALE = 1024.0f;
                const float alpha = first ? 0.0f : metal::precise::exp(old_m - new_m);
                const float pv    = key_valid ? metal::precise::exp(sc - new_m) : 0.0f;
                const half  ph    = half(pv * P_PRESCALE);

                float tsum = float(ph);
                tsum += metal::simd_shuffle_xor(tsum, ushort(8));
                tsum += metal::simd_shuffle_xor(tsum, ushort(4));
                tsum += metal::simd_shuffle_xor(tsum, ushort(2));
                tsum += metal::simd_shuffle_xor(tsum, ushort(1));

                p_s[r * BK + sm_t] = ph;
                if (sm_t == 0u) {
                    if (!first && new_m > old_m) {
                        atomic_store_explicit(&need_rescale[rq], 1u, memory_order_relaxed);
                    }
                    diag_m[rq * 64u + sm_rl * 8u + sm_rl] = alpha;
                    row_m[r] = new_m;
                    row_l[r] = old_l * alpha + tsum;
                }
            }
        }

        // Cooperative BF16 V load into kv_s[16, 128]
        if (u_valid) {
            const device bfloat* vsrc = (is_blk ? bv_head : rv_head) + u_pos * D + u_ch * 16u;
            u_dst4[0] = glimmer_load_bf4_h4(vsrc + 0u);
            u_dst4[1] = glimmer_load_bf4_h4(vsrc + 4u);
            u_dst4[2] = glimmer_load_bf4_h4(vsrc + 8u);
            u_dst4[3] = glimmer_load_bf4_h4(vsrc + 12u);
        } else {
            u_dst4[0] = half4(0.0h);
            u_dst4[1] = half4(0.0h);
            u_dst4[2] = half4(0.0h);
            u_dst4[3] = half4(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // O = alpha * O + P @ V
        simdgroup_half8x8 p0, p1;
        simdgroup_load(p0, p_s + sg_q * 128u, ulong(BK));
        simdgroup_load(p1, p_s + sg_q * 128u + 8u, ulong(BK));

        if (atomic_load_explicit(&need_rescale[sg_q], memory_order_relaxed) != 0u) {
            simdgroup_float8x8 a_diag;
            simdgroup_load(a_diag, diag_m + sg_q * 64u, 8ul);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, a_diag, o_mat[c]);
                simdgroup_half8x8 v0_m, v1_m;
                simdgroup_load(v0_m, kv_s + sg_d * 64u + uint(c) * 8u, ulong(D));
                simdgroup_load(v1_m, kv_s + 8u * D + sg_d * 64u + uint(c) * 8u, ulong(D));
                simdgroup_multiply_accumulate(scaled, p0, v0_m, scaled);
                simdgroup_multiply_accumulate(scaled, p1, v1_m, scaled);
                o_mat[c] = scaled;
            }
        } else {
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                simdgroup_half8x8 v0_m, v1_m;
                simdgroup_load(v0_m, kv_s + sg_d * 64u + uint(c) * 8u, ulong(D));
                simdgroup_load(v1_m, kv_s + 8u * D + sg_d * 64u + uint(c) * 8u, ulong(D));
                simdgroup_multiply_accumulate(o_mat[c], p0, v0_m, o_mat[c]);
                simdgroup_multiply_accumulate(o_mat[c], p1, v1_m, o_mat[c]);
            }
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_store(o_mat[c], out_s + (sg_q * 8u) * D + sg_d * 64u + uint(c) * 8u, ulong(D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.splits == 1u) {
        for (uint r = 0u; r < ROWS; ++r) {
            const uint q_idx = q_t0 + (r >> 2);
            if (q_idx >= p.blk_len) {
                continue;
            }
            const uint q_h = kv_h * GQA + (r & 3u);
            const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
            const ulong out_base = (ulong(q_idx) * ulong(H_Q) + ulong(q_h)) * ulong(D);
            out_direct[out_base + ulong(tid)] = bfloat(out_s[r * D + tid] * inv_l);
        }
    } else {
        for (uint r = 0u; r < ROWS; ++r) {
            const uint q_idx = q_t0 + (r >> 2);
            if (q_idx >= p.blk_len) {
                continue;
            }
            const uint q_h = kv_h * GQA + (r & 3u);
            const ulong slot = (ulong(q_h) * ulong(p.blk_len) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
            part_o[slot * ulong(D) + ulong(tid)] = out_s[r * D + tid];
        }
        if (tid < ROWS) {
            const uint q_idx = q_t0 + (tid >> 2);
            if (q_idx < p.blk_len) {
                const uint q_h = kv_h * GQA + (tid & 3u);
                const ulong slot = (ulong(q_h) * ulong(p.blk_len) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
                part_m[slot] = row_m[tid];
                part_l[slot] = row_l[tid];
            }
        }
    }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_dflash_ring_attn_p2(
    const device float* part_o [[buffer(0)]], // [32, blk_len, splits, 128]
    const device float* part_m [[buffer(1)]], // [32, blk_len, splits]
    const device float* part_l [[buffer(2)]], // [32, blk_len, splits]
    device bfloat*      out    [[buffer(3)]], // [blk_len, 4096]
    constant GlimmerDFlashRingAttnParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint H_Q = 32u;
    constexpr uint D   = 128u;
    const uint q_h   = tgid.y;
    const uint q_idx = tgid.z;
    if (q_h >= H_Q || q_idx >= p.blk_len) {
        return;
    }

    const ulong base = (ulong(q_h) * ulong(p.blk_len) + ulong(q_idx)) * ulong(p.splits);
    float g_max = 0.0f;
    bool  found = false;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        if (part_l[base + ulong(sp)] > 0.0f) {
            const float mv = part_m[base + ulong(sp)];
            if (!found || mv > g_max) {
                g_max = mv;
                found = true;
            }
        }
    }

    float  g_l = 0.0f;
    float4 go  = float4(0.0f);
    if (found) {
        for (uint sp = 0u; sp < p.splits; ++sp) {
            const float lv = part_l[base + ulong(sp)];
            if (lv <= 0.0f) {
                continue;
            }
            const float w = metal::precise::exp(part_m[base + ulong(sp)] - g_max);
            g_l += w * lv;
            const device float* po = part_o + (base + ulong(sp)) * ulong(D) + ulong(lane) * 4ul;
            go = metal::fma(float4(w), float4(po[0], po[1], po[2], po[3]), go);
        }
    }

    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const float4 ov = go * inv_l;
    const ulong out_base = (ulong(q_idx) * ulong(H_Q) + ulong(q_h)) * ulong(D) + ulong(lane) * 4ul;
    glimmer_store_bf4_f32(out + out_base, ov);
}

// =============================================================================
// 11. glimmer_dflash_topk16_shortlist:
//     Exact Top-16 per Proposal Slot s in 0..S-1 (S=15 for block_size=16)
//     2-pass L2-cached cutoff scan (~106 us = 0.106 ms on full vocab 202,048, ~31x faster!)
//     with exact fallback for small V_short, unaligned rows, or >512 ties at cutoff.
//     Maps tile_ids[col >> 4] * 16 + (col & 15) + optional multiplier & softcap!
// =============================================================================
// Grid:  threadgroups = (S, 1, 1), threadsPerThreadgroup = (128, 1, 1) (4 SGs)

struct GlimmerDFlashTopk16Params {
    uint  S;                 // proposal slots (e.g. 15)
    uint  V_short;           // shortlist columns (M_active * 16, n_active_ids, or full vocab 202048)
    uint  map_tiles;         // 0 -> raw col; 1 -> tile_ids[col >> 4] * 16 + (col & 15); 2 -> active_ids[col]
    float output_multiplier; // 1.0f default (or 0.196116135f)
    float softcap;           // 0.0f disables softcap (or 20.0f)
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_dflash_topk16_shortlist(
    const device float* logits       [[buffer(0)]], // [S, V_short]
    const device uint*  tile_ids     [[buffer(1)]], // [M_active] (unused if map_tiles == 0)
    device uint*        cand_ids     [[buffer(2)]], // [S, 16] u32 (real vocab IDs)
    device float*       cand_logits  [[buffer(3)]], // [S, 16] f32 (scaled/softcapped logits)
    constant GlimmerDFlashTopk16Params& p [[buffer(4)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]], // 0..127
    uint sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint lane [[thread_index_in_simdgroup]])      // 0..31
{
    if (slot >= p.S) {
        return;
    }
    const device float* row = logits + ulong(slot) * ulong(p.V_short);

    threadgroup float tg_buf_v[512];
    threadgroup uint  tg_buf_i[512];
    threadgroup atomic_uint tg_cnt;
    threadgroup float tg_cutoff[1];
    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];
    threadgroup uint  tg_win_idx;

    const bool aligned16 = ((reinterpret_cast<ulong>(row) & 15ul) == 0ul);
    const uint v4_end    = p.V_short & ~3u;

    if (aligned16 && v4_end >= 2048u) {
        const device float4* r4 = reinterpret_cast<const device float4*>(row);

        // Pass 1: Pure branchless 4x float4 max scan across 128 threads (~115 GB/s on M1 Pro!)
        float4 vmax4 = float4(-3.402823466e+38f);
        uint col = tid * 4u;
        for (; col + 1536u < v4_end; col += 2048u) {
            const float4 r0 = r4[col >> 2];
            const float4 r1 = r4[(col +  512u) >> 2];
            const float4 r2 = r4[(col + 1024u) >> 2];
            const float4 r3 = r4[(col + 1536u) >> 2];
            const float4 v0 = metal::select(r0, float4(-3.402823466e+38f), (as_type<uint4>(r0) & 0x7F800000u) == 0x7F800000u);
            const float4 v1 = metal::select(r1, float4(-3.402823466e+38f), (as_type<uint4>(r1) & 0x7F800000u) == 0x7F800000u);
            const float4 v2 = metal::select(r2, float4(-3.402823466e+38f), (as_type<uint4>(r2) & 0x7F800000u) == 0x7F800000u);
            const float4 v3 = metal::select(r3, float4(-3.402823466e+38f), (as_type<uint4>(r3) & 0x7F800000u) == 0x7F800000u);
            vmax4 = metal::max(vmax4, metal::max(metal::max(v0, v1), metal::max(v2, v3)));
        }
        for (; col < v4_end; col += 512u) {
            const float4 r0 = r4[col >> 2];
            const float4 v0 = metal::select(r0, float4(-3.402823466e+38f), (as_type<uint4>(r0) & 0x7F800000u) == 0x7F800000u);
            vmax4 = metal::max(vmax4, v0);
        }
        float my_max = metal::max(metal::max(vmax4.x, vmax4.y), metal::max(vmax4.z, vmax4.w));
        for (uint rem = v4_end + tid; rem < p.V_short; rem += 128u) {
            float val = row[rem];
            if (!glimmer_is_finite_f32(val)) {
                val = -3.402823466e+38f;
            }
            my_max = metal::max(my_max, val);
        }

        // Exact lower bound: 16th-largest among the 128 thread maxima is guaranteed <= true global 16th-largest!
        tg_buf_v[tid] = my_max;
        if (tid == 0u) {
            atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            float vals[4] = { tg_buf_v[lane], tg_buf_v[lane + 32u], tg_buf_v[lane + 64u], tg_buf_v[lane + 96u] };
            float kth = -3.402823466e+38f;
            for (uint step = 0u; step < 16u; ++step) {
                const float lm = metal::max(metal::max(vals[0], vals[1]), metal::max(vals[2], vals[3]));
                const uint  lp = (vals[0] == lm) ? 0u : ((vals[1] == lm) ? 1u : ((vals[2] == lm) ? 2u : 3u));
                float gm = lm;
                uint  gl = lane;
                #pragma unroll
                for (ushort s = 16; s >= 1; s >>= 1) {
                    const float ov = metal::simd_shuffle_xor(gm, s);
                    const uint  ol = metal::simd_shuffle_xor(gl, s);
                    if (ov > gm || (ov == gm && ol < gl)) {
                        gm = ov;
                        gl = ol;
                    }
                }
                kth = gm;
                if (lane == gl) {
                    vals[lp] = -3.402823466e+38f;
                }
            }
            if (lane == 0u) {
                tg_cutoff[0] = kth;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float cutoff = tg_cutoff[0];

        // Pass 2: L2-cached filter collecting all elements >= cutoff (~17 elements out of 202,048!)
        col = tid * 4u;
        for (; col + 1536u < v4_end; col += 2048u) {
            const float4 r0 = r4[col >> 2];
            const float4 r1 = r4[(col +  512u) >> 2];
            const float4 r2 = r4[(col + 1024u) >> 2];
            const float4 r3 = r4[(col + 1536u) >> 2];
            const float4 mx = metal::max(metal::max(r0, r1), metal::max(r2, r3));
            if (metal::max(metal::max(mx.x, mx.y), metal::max(mx.z, mx.w)) < cutoff) {
                continue;
            }

            const float4 vs[4] = {
                metal::select(r0, float4(-3.402823466e+38f), (as_type<uint4>(r0) & 0x7F800000u) == 0x7F800000u),
                metal::select(r1, float4(-3.402823466e+38f), (as_type<uint4>(r1) & 0x7F800000u) == 0x7F800000u),
                metal::select(r2, float4(-3.402823466e+38f), (as_type<uint4>(r2) & 0x7F800000u) == 0x7F800000u),
                metal::select(r3, float4(-3.402823466e+38f), (as_type<uint4>(r3) & 0x7F800000u) == 0x7F800000u)
            };
            #pragma unroll
            for (uint q = 0u; q < 4u; ++q) {
                const float4 vq = vs[q];
                if (metal::max(metal::max(vq.x, vq.y), metal::max(vq.z, vq.w)) >= cutoff) {
                    const uint c = col + q * 512u;
                    if (vq.x >= cutoff) { const uint p0 = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed); if (p0 < 512u) { tg_buf_v[p0] = vq.x; tg_buf_i[p0] = c + 0u; } }
                    if (vq.y >= cutoff) { const uint p0 = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed); if (p0 < 512u) { tg_buf_v[p0] = vq.y; tg_buf_i[p0] = c + 1u; } }
                    if (vq.z >= cutoff) { const uint p0 = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed); if (p0 < 512u) { tg_buf_v[p0] = vq.z; tg_buf_i[p0] = c + 2u; } }
                    if (vq.w >= cutoff) { const uint p0 = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed); if (p0 < 512u) { tg_buf_v[p0] = vq.w; tg_buf_i[p0] = c + 3u; } }
                }
            }
        }
        for (; col < v4_end; col += 512u) {
            const float4 r0 = r4[col >> 2];
            if (metal::max(metal::max(r0.x, r0.y), metal::max(r0.z, r0.w)) < cutoff) {
                continue;
            }
            const float4 v0 = metal::select(r0, float4(-3.402823466e+38f), (as_type<uint4>(r0) & 0x7F800000u) == 0x7F800000u);
            if (v0.x >= cutoff) { const uint p0 = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed); if (p0 < 512u) { tg_buf_v[p0] = v0.x; tg_buf_i[p0] = col + 0u; } }
            if (v0.y >= cutoff) { const uint p0 = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed); if (p0 < 512u) { tg_buf_v[p0] = v0.y; tg_buf_i[p0] = col + 1u; } }
            if (v0.z >= cutoff) { const uint p0 = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed); if (p0 < 512u) { tg_buf_v[p0] = v0.z; tg_buf_i[p0] = col + 2u; } }
            if (v0.w >= cutoff) { const uint p0 = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed); if (p0 < 512u) { tg_buf_v[p0] = v0.w; tg_buf_i[p0] = col + 3u; } }
        }
        for (uint rem = v4_end + tid; rem < p.V_short; rem += 128u) {
            float val = row[rem];
            if (!glimmer_is_finite_f32(val)) {
                val = -3.402823466e+38f;
            }
            if (val >= cutoff) {
                const uint p0 = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);
                if (p0 < 512u) {
                    tg_buf_v[p0] = val;
                    tg_buf_i[p0] = rem;
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_cand = atomic_load_explicit(&tg_cnt, memory_order_relaxed);
        if (n_cand >= 16u && n_cand <= 128u) {
            // Single-SG register reduction for n_cand <= 128 (32 -> 1 barrier total after Pass 2!)
            if (sg == 0u) {
                float lv[4];
                uint  li[4];
                #pragma unroll
                for (uint q = 0u; q < 4u; ++q) {
                    const uint j = lane + q * 32u;
                    if (j < n_cand) {
                        lv[q] = tg_buf_v[j];
                        li[q] = tg_buf_i[j];
                    } else {
                        lv[q] = -3.402823466e+38f;
                        li[q] = 0xFFFFFFFFu;
                    }
                }
                for (uint out_k = 0u; out_k < 16u; ++out_k) {
                    float bv = lv[0];
                    uint  bi = li[0];
                    uint  bp = 0u;
                    #pragma unroll
                    for (uint q = 1u; q < 4u; ++q) {
                        if (glimmer_topk_better(lv[q], li[q], bv, bi)) {
                            bv = lv[q];
                            bi = li[q];
                            bp = q;
                        }
                    }
                    float wv = bv;
                    uint  wi = bi;
                    #pragma unroll
                    for (ushort s = 16; s >= 1; s >>= 1) {
                        const float ov = metal::simd_shuffle_xor(wv, s);
                        const uint  oi = metal::simd_shuffle_xor(wi, s);
                        if (glimmer_topk_better(ov, oi, wv, wi)) {
                            wv = ov;
                            wi = oi;
                        }
                    }
                    if (lane == 0u) {
                        float final_v = wv;
                        if (p.output_multiplier != 1.0f) {
                            final_v *= p.output_multiplier;
                        }
                        if (p.softcap > 0.0f) {
                            final_v = metal::precise::tanh(final_v / p.softcap) * p.softcap;
                        }
                        uint tok_id = (wi == 0xFFFFFFFFu) ? 0u : wi;
                        if (wi != 0xFFFFFFFFu) {
                            if (p.map_tiles == 1u) {
                                tok_id = tile_ids[wi >> 4] * 16u + (wi & 15u);
                            } else if (p.map_tiles == 2u) {
                                tok_id = tile_ids[wi];
                            }
                        }
                        const ulong dst = ulong(slot) * 16ul + ulong(out_k);
                        cand_ids[dst]    = tok_id;
                        cand_logits[dst] = final_v;
                    }
                    if (bi == wi && bi != 0xFFFFFFFFu) {
                        lv[bp] = -3.402823466e+38f;
                        li[bp] = 0xFFFFFFFFu;
                    }
                }
            }
            return;
        }
        if (n_cand >= 16u && n_cand <= 512u) {
            for (uint out_k = 0u; out_k < 16u; ++out_k) {
                float bv = -3.402823466e+38f;
                uint  bi = 0xFFFFFFFFu;
                uint  bp = 0u;
                for (uint j = tid; j < n_cand; j += 128u) {
                    const float cv = tg_buf_v[j];
                    const uint  ci = tg_buf_i[j];
                    if (glimmer_topk_better(cv, ci, bv, bi)) {
                        bv = cv;
                        bi = ci;
                        bp = j;
                    }
                }
                float wv = bv;
                uint  wi = bi;
                #pragma unroll
                for (ushort s = 16; s >= 1; s >>= 1) {
                    const float ov = metal::simd_shuffle_xor(wv, s);
                    const uint  oi = metal::simd_shuffle_xor(wi, s);
                    if (glimmer_topk_better(ov, oi, wv, wi)) {
                        wv = ov;
                        wi = oi;
                    }
                }
                if (lane == 0u) {
                    tg_v[sg] = wv;
                    tg_i[sg] = wi;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (tid == 0u) {
                    float gv = tg_v[0];
                    uint  gi = tg_i[0];
                    #pragma unroll
                    for (uint s = 1u; s < 4u; ++s) {
                        if (glimmer_topk_better(tg_v[s], tg_i[s], gv, gi)) {
                            gv = tg_v[s];
                            gi = tg_i[s];
                        }
                    }
                    tg_win_idx = gi;

                    float final_v = gv;
                    if (p.output_multiplier != 1.0f) {
                        final_v *= p.output_multiplier;
                    }
                    if (p.softcap > 0.0f) {
                        final_v = metal::precise::tanh(final_v / p.softcap) * p.softcap;
                    }
                    uint tok_id = (gi == 0xFFFFFFFFu) ? 0u : gi;
                    if (gi != 0xFFFFFFFFu) {
                        if (p.map_tiles == 1u) {
                            tok_id = tile_ids[gi >> 4] * 16u + (gi & 15u);
                        } else if (p.map_tiles == 2u) {
                            tok_id = tile_ids[gi];
                        }
                    }
                    const ulong dst = ulong(slot) * 16ul + ulong(out_k);
                    cand_ids[dst]    = tok_id;
                    cand_logits[dst] = final_v;
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (bi == tg_win_idx && bi != 0xFFFFFFFFu) {
                    tg_buf_v[bp] = -3.402823466e+38f;
                    tg_buf_i[bp] = 0xFFFFFFFFu;
                }
            }
            return;
        }
    }

    // Exact fallback for small V_short (< 2048), unaligned rows, or >512 ties at cutoff
    float tv[16];
    uint  ti[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) {
        tv[k] = -3.402823466e+38f;
        ti[k] = 0xFFFFFFFFu;
    }
    float min_v   = -3.402823466e+38f;
    uint  min_i   = 0xFFFFFFFFu;
    uint  min_pos = 0u;

    for (uint col = tid; col < p.V_short; col += 128u) {
        float val = row[col];
        if (!glimmer_is_finite_f32(val)) {
            val = -3.402823466e+38f;
        }
        if (!glimmer_topk_better(val, col, min_v, min_i)) {
            continue;
        }
        tv[min_pos] = val;
        ti[min_pos] = col;

        uint  wp = 0u;
        float wv = tv[0];
        uint  wi = ti[0];
        #pragma unroll
        for (uint k = 1u; k < 16u; ++k) {
            if (glimmer_topk_better(wv, wi, tv[k], ti[k])) {
                wv = tv[k];
                wi = ti[k];
                wp = k;
            }
        }
        min_v   = wv;
        min_i   = wi;
        min_pos = wp;
    }

    for (uint out_k = 0u; out_k < 16u; ++out_k) {
        float bv = -3.402823466e+38f;
        uint  bi = 0xFFFFFFFFu;
        uint  bp = 0u;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (glimmer_topk_better(tv[k], ti[k], bv, bi)) {
                bv = tv[k];
                bi = ti[k];
                bp = k;
            }
        }

        float wv = bv;
        uint  wi = bi;
        #pragma unroll
        for (ushort s = 16; s >= 1; s >>= 1) {
            const float ov = metal::simd_shuffle_xor(wv, s);
            const uint  oi = metal::simd_shuffle_xor(wi, s);
            if (glimmer_topk_better(ov, oi, wv, wi)) {
                wv = ov;
                wi = oi;
            }
        }
        if (lane == 0u) {
            tg_v[sg] = wv;
            tg_i[sg] = wi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = tg_v[0];
            uint  gi = tg_i[0];
            #pragma unroll
            for (uint s = 1u; s < 4u; ++s) {
                if (glimmer_topk_better(tg_v[s], tg_i[s], gv, gi)) {
                    gv = tg_v[s];
                    gi = tg_i[s];
                }
            }
            tg_win_idx = gi;

            float final_v = gv;
            if (p.output_multiplier != 1.0f) {
                final_v *= p.output_multiplier;
            }
            if (p.softcap > 0.0f) {
                final_v = metal::precise::tanh(final_v / p.softcap) * p.softcap;
            }
            uint tok_id = (gi == 0xFFFFFFFFu) ? 0u : gi;
            if (gi != 0xFFFFFFFFu) {
                if (p.map_tiles == 1u) {
                    tok_id = tile_ids[gi >> 4] * 16u + (gi & 15u);
                } else if (p.map_tiles == 2u) {
                    tok_id = tile_ids[gi];
                }
            }
            const ulong dst = ulong(slot) * 16ul + ulong(out_k);
            cand_ids[dst]    = tok_id;
            cand_logits[dst] = final_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (bi == tg_win_idx && bi != 0xFFFFFFFFu) {
            tv[bp] = -3.402823466e+38f;
            ti[bp] = 0xFFFFFFFFu;
        }
    }
}

// =============================================================================
// 11. glimmer_compact_kv_tree:
//     Compact winning speculative tree KV slots [pos0 + win_nodes[d]] -> [pos0 + d]
//     in ascending d order (win_nodes[d] >= d guarantees zero source clobber!).
// =============================================================================
// Grid:  threadgroups = (num_kv_heads, 1, 1), threadsPerThreadgroup = (32, 1, 1)

struct GlimmerCompactKvTreeParams {
    uint  pos0;
    uint  k_cap;
    uint  window;
    uint  num_kv_heads;
    uint  keep;
    uint  pad0;
    uint  pad1;
    uint  pad2;
    uint4 win_nodes; // 16 packed u8 winning tree node indices (strictly ascending, win_nodes[d] >= d)
};

[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_compact_kv_tree(
    device char*                          k_q [[buffer(0)]], // [num_kv_heads, k_cap, 128]
    device half*                          k_s [[buffer(1)]], // [num_kv_heads, k_cap, 4]
    device char*                          v_q [[buffer(2)]], // [num_kv_heads, k_cap, 128]
    device half*                          v_s [[buffer(3)]], // [num_kv_heads, k_cap, 4]
    constant GlimmerCompactKvTreeParams&  p   [[buffer(4)]],
    uint kv_h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (kv_h >= p.num_kv_heads) {
        return;
    }
    const bool circular = (p.window > 0u);
    const ulong head_q_base = ulong(kv_h) * ulong(p.k_cap) * 128ul;
    const ulong head_s_base = ulong(kv_h) * ulong(p.k_cap) * 4ul;

    for (uint d = 0u; d < p.keep; ++d) {
        const uint src_node = glimmer_unpack_u8_16(p.win_nodes, d);
        if (src_node == d) {
            continue;
        }
        const uint src_abs = p.pos0 + src_node;
        const uint dst_abs = p.pos0 + d;
        const ulong src_slot = ulong(circular ? (src_abs % p.k_cap) : src_abs);
        const ulong dst_slot = ulong(circular ? (dst_abs % p.k_cap) : dst_abs);

        const ulong sq_off = head_q_base + src_slot * 128ul + ulong(lane) * 4ul;
        const ulong dq_off = head_q_base + dst_slot * 128ul + ulong(lane) * 4ul;
        *reinterpret_cast<device char4*>(k_q + dq_off) = *reinterpret_cast<const device char4*>(k_q + sq_off);
        *reinterpret_cast<device char4*>(v_q + dq_off) = *reinterpret_cast<const device char4*>(v_q + sq_off);

        if (lane < 4u) {
            k_s[head_s_base + dst_slot * 4ul + ulong(lane)] = k_s[head_s_base + src_slot * 4ul + ulong(lane)];
            v_s[head_s_base + dst_slot * 4ul + ulong(lane)] = v_s[head_s_base + src_slot * 4ul + ulong(lane)];
        }
    }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_compact_kv_tree_tq4(
    device uchar*                         k_codes  [[buffer(0)]], // [num_kv_heads, k_cap, 64]
    device half*                          k_scales [[buffer(1)]], // [num_kv_heads, k_cap, 2]
    device uchar*                         v_codes  [[buffer(2)]], // [num_kv_heads, k_cap, 64]
    device half*                          v_scales [[buffer(3)]], // [num_kv_heads, k_cap, 2]
    constant GlimmerCompactKvTreeParams&  p        [[buffer(4)]],
    uint kv_h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (kv_h >= p.num_kv_heads) {
        return;
    }
    const bool circular = (p.window > 0u);
    const ulong head_q_base = ulong(kv_h) * ulong(p.k_cap) * 64ul;
    const ulong head_s_base = ulong(kv_h) * ulong(p.k_cap) * 2ul;

    for (uint d = 0u; d < p.keep; ++d) {
        const uint src_node = glimmer_unpack_u8_16(p.win_nodes, d);
        if (src_node == d) {
            continue;
        }
        const uint src_abs = p.pos0 + src_node;
        const uint dst_abs = p.pos0 + d;
        const ulong src_slot = ulong(circular ? (src_abs % p.k_cap) : src_abs);
        const ulong dst_slot = ulong(circular ? (dst_abs % p.k_cap) : dst_abs);

        const ulong sq_off = head_q_base + src_slot * 64ul + ulong(lane) * 2ul;
        const ulong dq_off = head_q_base + dst_slot * 64ul + ulong(lane) * 2ul;
        *reinterpret_cast<device uchar2*>(k_codes + dq_off) = *reinterpret_cast<const device uchar2*>(k_codes + sq_off);
        *reinterpret_cast<device uchar2*>(v_codes + dq_off) = *reinterpret_cast<const device uchar2*>(v_codes + sq_off);

        if (lane < 2u) {
            k_scales[head_s_base + dst_slot * 2ul + ulong(lane)] = k_scales[head_s_base + src_slot * 2ul + ulong(lane)];
            v_scales[head_s_base + dst_slot * 2ul + ulong(lane)] = v_scales[head_s_base + src_slot * 2ul + ulong(lane)];
        }
    }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_compact_kv_tree_k8v4(
    device char*                          k_q [[buffer(0)]], // [num_kv_heads, k_cap, 128]
    device half*                          k_s [[buffer(1)]], // [num_kv_heads, k_cap, 4]
    device uchar*                         v_q [[buffer(2)]], // [num_kv_heads, k_cap, 64]
    device half*                          v_s [[buffer(3)]], // [num_kv_heads, k_cap, 4]
    constant GlimmerCompactKvTreeParams&  p   [[buffer(4)]],
    uint kv_h [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (kv_h >= p.num_kv_heads) {
        return;
    }
    const bool circular = (p.window > 0u);
    const ulong head_kq_base = ulong(kv_h) * ulong(p.k_cap) * 128ul;
    const ulong head_vq_base = ulong(kv_h) * ulong(p.k_cap) * 64ul;
    const ulong head_s_base  = ulong(kv_h) * ulong(p.k_cap) * 4ul;

    for (uint d = 0u; d < p.keep; ++d) {
        const uint src_node = glimmer_unpack_u8_16(p.win_nodes, d);
        if (src_node == d) {
            continue;
        }
        const uint src_abs = p.pos0 + src_node;
        const uint dst_abs = p.pos0 + d;
        const ulong src_slot = ulong(circular ? (src_abs % p.k_cap) : src_abs);
        const ulong dst_slot = ulong(circular ? (dst_abs % p.k_cap) : dst_abs);

        const ulong skq_off = head_kq_base + src_slot * 128ul + ulong(lane) * 4ul;
        const ulong dkq_off = head_kq_base + dst_slot * 128ul + ulong(lane) * 4ul;
        *reinterpret_cast<device char4*>(k_q + dkq_off) = *reinterpret_cast<const device char4*>(k_q + skq_off);

        const ulong svq_off = head_vq_base + src_slot * 64ul + ulong(lane) * 2ul;
        const ulong dvq_off = head_vq_base + dst_slot * 64ul + ulong(lane) * 2ul;
        *reinterpret_cast<device uchar2*>(v_q + dvq_off) = *reinterpret_cast<const device uchar2*>(v_q + svq_off);

        if (lane < 4u) {
            k_s[head_s_base + dst_slot * 4ul + ulong(lane)] = k_s[head_s_base + src_slot * 4ul + ulong(lane)];
            v_s[head_s_base + dst_slot * 4ul + ulong(lane)] = v_s[head_s_base + src_slot * 4ul + ulong(lane)];
        }
    }
}

// =============================================================================
// 12. Row-Indexed Draft Vocabulary LM Head Shortlist Kernels (`vocab.bin`)
//     Projects ONLY `n_active` arbitrary token IDs (`row_ids[0..n_active]`, ~71K
//     rows vs 202,048 = 2.86x smaller draft lm_head!) using Apple7 hardware MMA
//     across Q4_K and all 9 GGML IQ/K-quant formats (`Q5_K`, `Q6_K`, `IQ4_XS`,
//     `IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ2_XS`, `IQ2_XXS`, `IQ1_M`).
// =============================================================================

struct GlimmerIndexedLmHeadParams {
    uint  B;           // batch / proposal slots (1..16)
    uint  N;           // input cols (multiple of 256, e.g. 6656)
    uint  n_active;    // padded active row count (multiple of 4; padding slots carry valid_vocab)
    uint  valid_vocab; // target vocab size (e.g. 202048; rows >= valid_vocab emit -INFINITY)
    float logit_scale; // applied when != 0.0f && != 1.0f
    float softcap;     // applied when > 0.0f
    uint  pad0;
    uint  pad1;
};

struct GlimmerIdxIqTables {
    uint2  iq2xxs_grid[256];  // offset     0, size 2048 B
    uint2  iq2xs_grid[512];   // offset  2048, size 4096 B
    uint2  iq2s_grid[1024];   // offset  6144, size 8192 B
    uint   iq3xxs_grid[256];  // offset 14336, size 1024 B
    uint   iq3s_grid[512];    // offset 15360, size 2048 B
    ushort iq1s_grid[2048];   // offset 17408, size 4096 B
};

constant half glimmer_idx_iq4nl_h[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

constant uint GLIMMER_IDX_FMT_Q5K    = 0u;
constant uint GLIMMER_IDX_FMT_IQ4XS  = 1u;
constant uint GLIMMER_IDX_FMT_IQ3S   = 2u;
constant uint GLIMMER_IDX_FMT_IQ3XXS = 3u;
constant uint GLIMMER_IDX_FMT_IQ2S   = 4u;
constant uint GLIMMER_IDX_FMT_IQ2XS  = 5u;
constant uint GLIMMER_IDX_FMT_IQ2XXS = 6u;
constant uint GLIMMER_IDX_FMT_IQ1M   = 7u;
constant uint GLIMMER_IDX_FMT_Q6K    = 8u;

static inline uint glimmer_idx_iq_block_bytes(uint fmt) {
    if (fmt == GLIMMER_IDX_FMT_Q5K)    return 176u;
    if (fmt == GLIMMER_IDX_FMT_IQ4XS)  return 136u;
    if (fmt == GLIMMER_IDX_FMT_IQ3S)   return 110u;
    if (fmt == GLIMMER_IDX_FMT_IQ3XXS) return  98u;
    if (fmt == GLIMMER_IDX_FMT_IQ2S)   return  82u;
    if (fmt == GLIMMER_IDX_FMT_IQ2XS)  return  74u;
    if (fmt == GLIMMER_IDX_FMT_IQ2XXS) return  66u;
    if (fmt == GLIMMER_IDX_FMT_IQ1M)   return  56u;
    return 210u; // GLIMMER_IDX_FMT_Q6K
}

static inline float glimmer_idx_apply_logit_post(float val, float logit_scale, float softcap) {
    if (logit_scale != 0.0f && logit_scale != 1.0f) {
        val *= logit_scale;
    }
    if (softcap > 0.0f) {
        val = softcap * metal::precise::tanh(metal::clamp(val / softcap, -20.0f, 20.0f));
    }
    return val;
}

static inline ushort glimmer_idx_ld_u16(const device uchar* p) {
    return *(reinterpret_cast<const device ushort*>(p));
}

static inline half glimmer_idx_ld_half(const device uchar* p) {
    return as_type<half>(glimmer_idx_ld_u16(p));
}

static inline ushort2 glimmer_idx_ld_u16x2(const device uchar* p) {
    return ushort2(*(reinterpret_cast<const device packed_ushort2*>(p)));
}

static inline uint glimmer_idx_ld_u32_unaligned(const device uchar* p) {
    const ushort2 v = glimmer_idx_ld_u16x2(p);
    return uint(v.x) | (uint(v.y) << 16u);
}

static inline uint glimmer_idx_parity_signs(uint s7) {
    return s7 | ((metal::popcount(s7) & 1u) << 7u);
}

static inline void glimmer_idx_store4_h4_col(half4 w, threadgroup half* dst, uint stride) {
    dst[0u * stride] = w.x;
    dst[1u * stride] = w.y;
    dst[2u * stride] = w.z;
    dst[3u * stride] = w.w;
}

static inline void glimmer_idx_dequant4_u32_signed_col(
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

static inline void glimmer_idx_dequant8_iq1_col(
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

static inline void glimmer_idx_q4k_unpack_hdr_chunk_h2(
    uint4 hdr, uint j,
    thread half2& sc_lo2, thread half2& dm_lo2,
    thread half2& sc_hi2, thread half2& dm_hi2)
{
    const half2 dm = as_type<half2>(hdr.x);
    const float d    = float(dm.x);
    const float dmin = float(dm.y);
    const uint s0 = hdr.y;
    const uint s1 = hdr.z;
    const uint s2 = hdr.w;
    const uint sc_w = (j >= 2u)
        ? ((s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2))
        : (s0 & 0x3F3F3F3Fu);
    const uint m_w  = (j >= 2u)
        ? (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2))
        : (s1 & 0x3F3F3F3Fu);
    const uint sh = (j & 1u) * 16u;
    sc_lo2 = half2(half(d     * float((sc_w >> sh) & 0xFFu)));
    dm_lo2 = half2(half(-dmin * float((m_w  >> sh) & 0xFFu)));
    sc_hi2 = half2(half(d     * float((sc_w >> (sh + 8u)) & 0xFFu)));
    dm_hi2 = half2(half(-dmin * float((m_w  >> (sh + 8u)) & 0xFFu)));
}

static inline void glimmer_idx_q4k_dequant_lo4_col(
    uint w, half2 sc2, half2 neg_dm2, threadgroup half* dst, uint stride)
{
    const half2 bias = half2(1024.0h);
    const half2 v02 = metal::fma(as_type<half2>(( w       & 0x000F000Fu) | 0x64006400u) - bias, sc2, neg_dm2);
    const half2 v13 = metal::fma(as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u) - bias, sc2, neg_dm2);
    dst[0u * stride] = v02.x;
    dst[1u * stride] = v13.x;
    dst[2u * stride] = v02.y;
    dst[3u * stride] = v13.y;
}

static inline void glimmer_idx_q4k_dequant_hi4_col(
    uint w, half2 sc2, half2 neg_dm2, threadgroup half* dst, uint stride)
{
    const half2 bias = half2(1024.0h);
    const half2 v02 = metal::fma(as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u) - bias, sc2, neg_dm2);
    const half2 v13 = metal::fma(as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u) - bias, sc2, neg_dm2);
    dst[0u * stride] = v02.x;
    dst[1u * stride] = v13.x;
    dst[2u * stride] = v02.y;
    dst[3u * stride] = v13.y;
}

// 12a. Q4_K Row-Indexed Draft LM Head: 1-SG MMA, 32 rows/TG
// Grid: ((n_active + 31) / 32, 1, 1), TG: (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_lm_head_indexed_q4k(
    const device bfloat*                x       [[buffer(0)]],
    const device uchar*                 w       [[buffer(1)]],
    const device uint*                  row_ids [[buffer(2)]],
    device float*                       out     [[buffer(3)]],
    constant GlimmerIndexedLmHeadParams& p      [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint out_rows = p.n_active;
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || out_rows == 0u || r0 >= out_rows) {
        return;
    }

    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[16 * 36]; // 1,152 B
            alignas(16) half sW[32 * 36]; // 2,304 B
        } tiles;
        alignas(16) float c_out[8 * 32];  // 1,024 B
    } smem;
    threadgroup half* sX = smem.tiles.sX;
    threadgroup half* sW = smem.tiles.sW;

    const uint  n_blocks   = p.N >> 8;
    const uint  n_chunks64 = p.N >> 6;
    const ulong row_u4     = ulong(n_blocks) * 9ul;
    const ulong x_row_u4   = ulong(p.N >> 3);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);

    const uint dst_r = r0 + lane;
    const uint src_r = (dst_r < out_rows) ? row_ids[dst_r] : p.valid_vocab;
    const bool valid_row = (dst_r < out_rows) && (src_r < p.valid_vocab);
    const uint w_row = metal::min(src_r, p.valid_vocab - 1u);
    const device uint4* w4_row = w4 + ulong(w_row) * row_u4;
    threadgroup half* sw_col = sW + lane;

    const uint xb = lane >> 2;
    const uint xk = lane & 3u;
    threadgroup half4* sx_lo = reinterpret_cast<threadgroup half4*>(sX + xb * 36u + xk * 8u);
    threadgroup half4* sx_hi = reinterpret_cast<threadgroup half4*>(sX + (8u + xb) * 36u + xk * 8u);

    if (B <= 8u) {
        const device uint4* x4_lo = x4 + ulong(metal::min(xb, B - 1u)) * x_row_u4 + ulong(xk);
        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint blk = ch >> 2;
            const uint j   = ch & 3u;
            const device uint4* bp = w4_row + blk * 9u;
            half2 scl, dml, sch, dmh;
            glimmer_idx_q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
            const uint4 q0 = bp[1u + j * 2u];
            const uint4 q1 = bp[2u + j * 2u];

            {
                const uint4 xv = x4_lo[ch * 8u];
                sx_lo[0] = glimmer_bf4_u2_to_h4_fast(xv.xy);
                sx_lo[1] = glimmer_bf4_u2_to_h4_fast(xv.zw);
            }
            glimmer_idx_q4k_dequant_lo4_col(q0.x, scl, dml, sw_col +  0u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q0.y, scl, dml, sw_col +  4u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q0.z, scl, dml, sw_col +  8u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q0.w, scl, dml, sw_col + 12u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q1.x, scl, dml, sw_col + 16u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q1.y, scl, dml, sw_col + 20u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q1.z, scl, dml, sw_col + 24u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q1.w, scl, dml, sw_col + 28u * 36u, 36u);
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

            {
                const uint4 xv = x4_lo[ch * 8u + 4u];
                sx_lo[0] = glimmer_bf4_u2_to_h4_fast(xv.xy);
                sx_lo[1] = glimmer_bf4_u2_to_h4_fast(xv.zw);
            }
            glimmer_idx_q4k_dequant_hi4_col(q0.x, sch, dmh, sw_col +  0u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q0.y, sch, dmh, sw_col +  4u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q0.z, sch, dmh, sw_col +  8u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q0.w, sch, dmh, sw_col + 12u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q1.x, sch, dmh, sw_col + 16u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q1.y, sch, dmh, sw_col + 20u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q1.z, sch, dmh, sw_col + 24u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q1.w, sch, dmh, sw_col + 28u * 36u, 36u);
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

        threadgroup float* myC = smem.c_out;
        simdgroup_store(C0, myC +  0u, 32ul);
        simdgroup_store(C1, myC +  8u, 32ul);
        simdgroup_store(C2, myC + 16u, 32ul);
        simdgroup_store(C3, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < B && dst_r < out_rows) {
                const float val = valid_row
                    ? glimmer_idx_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap)
                    : -INFINITY;
                out[ulong(r) * ulong(out_rows) + ulong(dst_r)] = val;
            }
        }
        return;
    }

    for (uint b0 = 0u; b0 < B; b0 += 16u) {
        const uint nb = metal::min(16u, B - b0);
        const device uint4* x4_lo = x4 + ulong(b0 + metal::min(xb, nb - 1u)) * x_row_u4 + ulong(xk);
        const device uint4* x4_hi = x4 + ulong(b0 + metal::min(8u + xb, nb - 1u)) * x_row_u4 + ulong(xk);
        simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint blk = ch >> 2;
            const uint j   = ch & 3u;
            const device uint4* bp = w4_row + blk * 9u;
            half2 scl, dml, sch, dmh;
            glimmer_idx_q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
            const uint4 q0 = bp[1u + j * 2u];
            const uint4 q1 = bp[2u + j * 2u];

            {
                const uint4 x0 = x4_lo[ch * 8u];
                const uint4 x1 = x4_hi[ch * 8u];
                sx_lo[0] = glimmer_bf4_u2_to_h4_fast(x0.xy);
                sx_lo[1] = glimmer_bf4_u2_to_h4_fast(x0.zw);
                sx_hi[0] = glimmer_bf4_u2_to_h4_fast(x1.xy);
                sx_hi[1] = glimmer_bf4_u2_to_h4_fast(x1.zw);
            }
            glimmer_idx_q4k_dequant_lo4_col(q0.x, scl, dml, sw_col +  0u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q0.y, scl, dml, sw_col +  4u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q0.z, scl, dml, sw_col +  8u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q0.w, scl, dml, sw_col + 12u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q1.x, scl, dml, sw_col + 16u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q1.y, scl, dml, sw_col + 20u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q1.z, scl, dml, sw_col + 24u * 36u, 36u);
            glimmer_idx_q4k_dequant_lo4_col(q1.w, scl, dml, sw_col + 28u * 36u, 36u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                simdgroup_multiply_accumulate(C00, A0, B0, C00);
                simdgroup_multiply_accumulate(C01, A0, B1, C01);
                simdgroup_multiply_accumulate(C10, A1, B0, C10);
                simdgroup_multiply_accumulate(C11, A1, B1, C11);
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul);
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul);
                simdgroup_multiply_accumulate(C02, A0, B0, C02);
                simdgroup_multiply_accumulate(C03, A0, B1, C03);
                simdgroup_multiply_accumulate(C12, A1, B0, C12);
                simdgroup_multiply_accumulate(C13, A1, B1, C13);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            {
                const uint4 x0 = x4_lo[ch * 8u + 4u];
                const uint4 x1 = x4_hi[ch * 8u + 4u];
                sx_lo[0] = glimmer_bf4_u2_to_h4_fast(x0.xy);
                sx_lo[1] = glimmer_bf4_u2_to_h4_fast(x0.zw);
                sx_hi[0] = glimmer_bf4_u2_to_h4_fast(x1.xy);
                sx_hi[1] = glimmer_bf4_u2_to_h4_fast(x1.zw);
            }
            glimmer_idx_q4k_dequant_hi4_col(q0.x, sch, dmh, sw_col +  0u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q0.y, sch, dmh, sw_col +  4u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q0.z, sch, dmh, sw_col +  8u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q0.w, sch, dmh, sw_col + 12u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q1.x, sch, dmh, sw_col + 16u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q1.y, sch, dmh, sw_col + 20u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q1.z, sch, dmh, sw_col + 24u * 36u, 36u);
            glimmer_idx_q4k_dequant_hi4_col(q1.w, sch, dmh, sw_col + 28u * 36u, 36u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                simdgroup_multiply_accumulate(C00, A0, B0, C00);
                simdgroup_multiply_accumulate(C01, A0, B1, C01);
                simdgroup_multiply_accumulate(C10, A1, B0, C10);
                simdgroup_multiply_accumulate(C11, A1, B1, C11);
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul);
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul);
                simdgroup_multiply_accumulate(C02, A0, B0, C02);
                simdgroup_multiply_accumulate(C03, A0, B1, C03);
                simdgroup_multiply_accumulate(C12, A1, B0, C12);
                simdgroup_multiply_accumulate(C13, A1, B1, C13);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = smem.c_out;
        simdgroup_store(C00, myC +  0u, 32ul);
        simdgroup_store(C01, myC +  8u, 32ul);
        simdgroup_store(C02, myC + 16u, 32ul);
        simdgroup_store(C03, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < nb && dst_r < out_rows) {
                const float val = valid_row
                    ? glimmer_idx_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap)
                    : -INFINITY;
                out[ulong(b0 + r) * ulong(out_rows) + ulong(dst_r)] = val;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C10, myC +  0u, 32ul);
        simdgroup_store(C11, myC +  8u, 32ul);
        simdgroup_store(C12, myC + 16u, 32ul);
        simdgroup_store(C13, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if ((8u + r) < nb && dst_r < out_rows) {
                const float val = valid_row
                    ? glimmer_idx_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap)
                    : -INFINITY;
                out[ulong(b0 + 8u + r) * ulong(out_rows) + ulong(dst_r)] = val;
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}


// 12b. GGML IQ / Q5_K / Q6_K Row-Indexed Draft LM Head: 4-SG MMA, 64 rows/TG, 0 B TG LUT
template <uint FMT>
static inline void glimmer_idx_dequant16_col_dev(
    const device uchar*               blk,
    uint                              sub_l,
    uint                              hlf,
    const device GlimmerIdxIqTables*  tbl,
    threadgroup half*                 dst,
    uint                              stride)
{
    if (FMT == GLIMMER_IDX_FMT_Q5K) {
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
        const half4 dl_h = half4(half(d * float(sc)));
        const half4 ml_h = half4(half(-dmin * float(mn)));
        const uint j = sub_l >> 1;
        const uint ql_sh = (sub_l & 1u) * 4u;
        const uint qh_sh = sub_l;
        const uint off = hlf * 16u;
        const device uint* qh4 = reinterpret_cast<const device uint*>(blk + 16u + off);
        const device uint* ql4 = reinterpret_cast<const device uint*>(blk + 48u + j * 32u + off);
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint q = ((ql4[g] >> ql_sh) & 0x0F0F0F0Fu)
                         | (((qh4[g] >> qh_sh) & 0x01010101u) << 4);
            glimmer_idx_store4_h4_col(metal::fma(half4(as_type<uchar4>(q)), dl_h, ml_h), dst + (g * 4u) * stride, stride);
        }
        return;
    }

    if (FMT == GLIMMER_IDX_FMT_IQ4XS) {
        const float d = float(glimmer_idx_ld_half(blk + 0u));
        const uint scales_h = uint(glimmer_idx_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu)
                      | (((scales_h >> (sub_l * 2u)) & 3u) << 4);
        const half dl = half(d * float(int(ls) - 32));
        const device uint* q4 = reinterpret_cast<const device uint*>(blk + 8u + sub_l * 16u);
        const uint sh = hlf * 4u;
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uchar4 qb = as_type<uchar4>((q4[g] >> sh) & 0x0F0F0F0Fu);
            const half4 w = half4(glimmer_idx_iq4nl_h[qb.x], glimmer_idx_iq4nl_h[qb.y],
                                  glimmer_idx_iq4nl_h[qb.z], glimmer_idx_iq4nl_h[qb.w]) * dl;
            glimmer_idx_store4_h4_col(w, dst + (g * 4u) * stride, stride);
        }
        return;
    }

    if (FMT == GLIMMER_IDX_FMT_IQ3S) {
        const float d = float(glimmer_idx_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[106u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu;
        const float db24 = (d * 16777216.0f) * float(1u + 2u * sc_nib);
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort2 qs = glimmer_idx_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const ushort sg = glimmer_idx_ld_u16(blk + 74u + sub_l * 4u + hlf * 2u);
        const uint g0 = tbl->iq3s_grid[(qs.x & 0xFFu) | ((qh_b & 1u) << 8)];
        const uint g1 = tbl->iq3s_grid[(qs.x >> 8)    | (((qh_b >> 1) & 1u) << 8)];
        const uint g2 = tbl->iq3s_grid[(qs.y & 0xFFu) | (((qh_b >> 2) & 1u) << 8)];
        const uint g3 = tbl->iq3s_grid[(qs.y >> 8)    | (((qh_b >> 3) & 1u) << 8)];
        const uint s0 = uint(sg & 0xFFu);
        const uint s1 = uint(sg >> 8);
        glimmer_idx_dequant4_u32_signed_col(g0, s0,      db24, dst +  0u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g1, s0 >> 4, db24, dst +  4u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g2, s1,      db24, dst +  8u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g3, s1 >> 4, db24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == GLIMMER_IDX_FMT_IQ3XXS) {
        const float d = float(glimmer_idx_ld_half(blk + 0u));
        const uint aux32 = glimmer_idx_ld_u32_unaligned(blk + 66u + sub_l * 4u);
        const float db24 = (d * 8388608.0f) * (0.5f + float(aux32 >> 28));
        const ushort2 qs = glimmer_idx_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const uint ash = hlf * 14u;
        const uint g0 = tbl->iq3xxs_grid[qs.x & 0xFFu];
        const uint g1 = tbl->iq3xxs_grid[qs.x >> 8];
        const uint g2 = tbl->iq3xxs_grid[qs.y & 0xFFu];
        const uint g3 = tbl->iq3xxs_grid[qs.y >> 8];
        const uint s0 = glimmer_idx_parity_signs((aux32 >> ash) & 127u);
        const uint s1 = glimmer_idx_parity_signs((aux32 >> (ash + 7u)) & 127u);
        glimmer_idx_dequant4_u32_signed_col(g0, s0,      db24, dst +  0u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g1, s0 >> 4, db24, dst +  4u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g2, s1,      db24, dst +  8u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g3, s1 >> 4, db24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == GLIMMER_IDX_FMT_IQ2S) {
        const float d = float(glimmer_idx_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[74u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl24 = (d * 4194304.0f) * (0.5f + float(sc_nib));
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort qs = glimmer_idx_ld_u16(blk + 2u + sub_l * 4u + hlf * 2u);
        const ushort sg = glimmer_idx_ld_u16(blk + 34u + sub_l * 4u + hlf * 2u);
        const uint2 g0 = tbl->iq2s_grid[(qs & 0xFFu) | ((qh_b & 3u) << 8)];
        const uint2 g1 = tbl->iq2s_grid[(qs >> 8)    | (((qh_b >> 2) & 3u) << 8)];
        const uint s0  = uint(sg & 0xFFu);
        const uint s1  = uint(sg >> 8);
        glimmer_idx_dequant4_u32_signed_col(g0.x, s0,      dl24, dst +  0u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g0.y, s0 >> 4, dl24, dst +  4u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g1.x, s1,      dl24, dst +  8u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g1.y, s1 >> 4, dl24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == GLIMMER_IDX_FMT_IQ2XS) {
        const float d = float(glimmer_idx_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[66u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl24 = (d * 4194304.0f) * (0.5f + float(sc_nib));
        const ushort2 qs = glimmer_idx_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const uint2 g0 = tbl->iq2xs_grid[qs.x & 511u];
        const uint2 g1 = tbl->iq2xs_grid[qs.y & 511u];
        const uint s0  = glimmer_idx_parity_signs(uint(qs.x) >> 9);
        const uint s1  = glimmer_idx_parity_signs(uint(qs.y) >> 9);
        glimmer_idx_dequant4_u32_signed_col(g0.x, s0,      dl24, dst +  0u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g0.y, s0 >> 4, dl24, dst +  4u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g1.x, s1,      dl24, dst +  8u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g1.y, s1 >> 4, dl24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == GLIMMER_IDX_FMT_IQ2XXS) {
        const float d = float(glimmer_idx_ld_half(blk + 0u));
        const device uchar* p8 = blk + 2u + sub_l * 8u;
        const uint aux1 = glimmer_idx_ld_u32_unaligned(p8 + 4u);
        const float db24 = (d * 4194304.0f) * (0.5f + float(aux1 >> 28));
        const ushort q2 = glimmer_idx_ld_u16(p8 + hlf * 2u);
        const uint ash = hlf * 14u;
        const uint2 g0 = tbl->iq2xxs_grid[q2 & 0xFFu];
        const uint2 g1 = tbl->iq2xxs_grid[q2 >> 8];
        const uint s0  = glimmer_idx_parity_signs((aux1 >> ash) & 127u);
        const uint s1  = glimmer_idx_parity_signs((aux1 >> (ash + 7u)) & 127u);
        glimmer_idx_dequant4_u32_signed_col(g0.x, s0,      db24, dst +  0u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g0.y, s0 >> 4, db24, dst +  4u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g1.x, s1,      db24, dst +  8u * stride, stride);
        glimmer_idx_dequant4_u32_signed_col(g1.y, s1 >> 4, db24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == GLIMMER_IDX_FMT_IQ1M) {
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
        const ushort qs2 = glimmer_idx_ld_u16(blk + sub_l * 4u + hlf * 2u);
        const uint qh    = uint(blk[32u + sub_l * 2u + hlf]);
        const uint idx0  = (uint(qs2) & 0xFFu) | ((qh << 8) & 0x700u);
        const uint idx1  = (uint(qs2) >> 8)    | ((qh << 4) & 0x700u);
        const ushort g0  = tbl->iq1s_grid[idx0];
        const ushort g1  = tbl->iq1s_grid[idx1];
        const float dm0  = ((qh & 0x08u) != 0u) ? -1.125f : -0.875f;
        const float dm1  = ((qh & 0x80u) != 0u) ? -1.125f : -0.875f;
        glimmer_idx_dequant8_iq1_col(g0, dl_24, dl_f * dm0, dst + 0u * stride, stride);
        glimmer_idx_dequant8_iq1_col(g1, dl_24, dl_f * dm1, dst + 8u * stride, stride);
        return;
    }

    // GLIMMER_IDX_FMT_Q6K (210 B)
    {
        const float d = float(glimmer_idx_ld_half(blk + 208u));
        const uint half_idx = sub_l >> 2;
        const uint quad     = sub_l & 3u;
        const uint off      = hlf * 16u;
        const device uchar* ql = blk + half_idx * 64u + (quad & 1u) * 32u + off;
        const device uchar* qh = blk + 128u + half_idx * 32u + off;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
        const uint ql_sh = (quad >> 1) * 4u;
        const uint qh_sh = quad * 2u;
        const half dl = half(d * float(sc[quad * 2u + hlf]));
        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint b0 = g * 4u;
            const uint q = ((glimmer_idx_ld_u32_unaligned(ql + b0) >> ql_sh) & 0x0F0F0F0Fu)
                         | (((glimmer_idx_ld_u32_unaligned(qh + b0) >> qh_sh) & 0x03030303u) << 4);
            const half4 w = (half4(as_type<uchar4>(q)) - half4(32.0h)) * dl;
            glimmer_idx_store4_h4_col(w, dst + b0 * stride, stride);
        }
    }
}

template <uint FMT>
static inline void glimmer_lm_head_indexed_iq_impl(
    const device bfloat*                x,
    const device uchar*                 w,
    const device uint*                  row_ids,
    device float*                       out,
    const device GlimmerIdxIqTables*    tbl,
    constant GlimmerIndexedLmHeadParams& p,
    threadgroup half*                   sX,
    threadgroup half*                   sW,
    threadgroup float*                  c_out,
    uint tg_id, uint tid, uint sg, uint lane)
{
    const uint out_rows = p.n_active;
    const uint B  = p.B;
    const uint r0 = tg_id * 64u;
    if (B == 0u || out_rows == 0u || r0 >= out_rows) {
        return;
    }

    const uint  n_blocks = p.N >> 8u;
    const uint  n_sub32  = p.N >> 5u;
    const uint  blk_u    = glimmer_idx_iq_block_bytes(FMT);
    const ulong row_b    = ulong(n_blocks) * ulong(blk_u);
    const ulong x_row_u4 = ulong(p.N >> 3u);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint w_loc   = tid >> 1u; // 0..63
    const uint w_hlf   = tid & 1u;  // 0..1
    const uint dst_w   = r0 + w_loc;
    const uint src_w   = (dst_w < out_rows) ? row_ids[dst_w] : p.valid_vocab;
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
    const uint src_out = (dst_out < out_rows) ? row_ids[dst_out] : p.valid_vocab;
    const bool valid_out = (dst_out < out_rows) && (src_out < p.valid_vocab);

    if (B <= 8u) {
        const bool load_x = (x_tok < 8u);
        const device uint4* x4_row = x4 + ulong(metal::min(x_tok, B - 1u)) * x_row_u4 + ulong(x_qtr);
        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            if (load_x) {
                const uint4 xv = x4_row[sub * 4u];
                sx_dst4[0] = glimmer_bf4_u2_to_h4_fast(xv.xy);
                sx_dst4[1] = glimmer_bf4_u2_to_h4_fast(xv.zw);
            }
            glimmer_idx_dequant16_col_dev<FMT>(w_row_ptr + (sub >> 3u) * blk_u, sub & 7u, w_hlf, tbl, sw_col, 72u);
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
                    ? glimmer_idx_apply_logit_post(myC[lr * 16u + lc], p.logit_scale, p.softcap)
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
                sx_dst4[0] = glimmer_bf4_u2_to_h4_fast(xv.xy);
                sx_dst4[1] = glimmer_bf4_u2_to_h4_fast(xv.zw);
            }
            glimmer_idx_dequant16_col_dev<FMT>(w_row_ptr + (sub >> 3u) * blk_u, sub & 7u, w_hlf, tbl, sw_col, 72u);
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
                    ? glimmer_idx_apply_logit_post(myC[lr * 16u + lc], p.logit_scale, p.softcap)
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
                        ? glimmer_idx_apply_logit_post(myC[lr * 16u + lc], p.logit_scale, p.softcap)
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

#define DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ(NAME, FMT)                                      \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void glimmer_lm_head_indexed_##NAME(                                               \
    const device bfloat*                 x       [[buffer(0)]],                           \
    const device uchar*                  w       [[buffer(1)]],                           \
    const device uint*                   row_ids [[buffer(2)]],                           \
    device float*                        out     [[buffer(3)]],                           \
    const device GlimmerIdxIqTables*     tbl     [[buffer(4)]],                           \
    constant GlimmerIndexedLmHeadParams& p       [[buffer(5)]],                           \
    uint tg_id [[threadgroup_position_in_grid]],                                          \
    uint tid   [[thread_position_in_threadgroup]],                                        \
    uint sg    [[simdgroup_index_in_threadgroup]],                                        \
    uint lane  [[thread_index_in_simdgroup]])                                             \
{                                                                                         \
    alignas(16) threadgroup union {                                                       \
        struct {                                                                          \
            alignas(16) half sX[16 * 36];                                                 \
            alignas(16) half sW[32 * 72];                                                 \
        } tiles;                                                                          \
        alignas(16) float c_out[4 * 128];                                                 \
    } smem;                                                                               \
    glimmer_lm_head_indexed_iq_impl<FMT>(x, w, row_ids, out, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, tid, sg, lane); \
}

DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ(q5k,    GLIMMER_IDX_FMT_Q5K)
DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ(iq4xs,  GLIMMER_IDX_FMT_IQ4XS)
DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ(iq3s,   GLIMMER_IDX_FMT_IQ3S)
DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ(iq3xxs, GLIMMER_IDX_FMT_IQ3XXS)
DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ(iq2s,   GLIMMER_IDX_FMT_IQ2S)
DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ(iq2xs,  GLIMMER_IDX_FMT_IQ2XS)
DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ(iq2xxs, GLIMMER_IDX_FMT_IQ2XXS)
DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ(iq1m,   GLIMMER_IDX_FMT_IQ1M)
DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ(q6k,    GLIMMER_IDX_FMT_Q6K)
#undef DEFINE_GLIMMER_LM_HEAD_INDEXED_IQ

// =============================================================================
// 13. ZeroLattice 4-Bit / 6-Bit Exact 0-ULP Cauchy-Schwarz Pruned Target LM Head
//     (`TensorFold` ed880c6901, `GLIMMER_CAUCHY_LM_HEAD=1`)
//     - Precomputes compact `[V, 8]` FP16 per-segment L2 upper bounds (rounded UP!)
//       once at model load (~3.23 MB for V=202,048).
//     - Phase 0 (`glimmer_cauchy_x_norms`): computes exact 8-segment L2 norms of x
//       with upward FP rounding margin + initializes `tau_atomic` to -FLT_MAX.
//     - Phase 1 (`glimmer_cauchy_lm_head_{q4k,q6k}_p1`): evaluates exact seed rows
//       `0..seed_rows` (e.g. 4096 hot tokens) and raises `tau_atomic` to best raw dot.
//     - Phase 2 (`glimmer_cauchy_lm_head_{q4k,q6k}_p2`):
//         (a) Zero-weight-read Cauchy pre-screen using L2-hot `seg_norms[r, 0..7]`
//             (prunes rows whose full upper bound < tau without touching output.weight!)
//         (b) Progressive mid-row early exit at 25%, 50%, 75% of superblocks!
//         (c) Exact full-precision dot product matching `q4k_lm_head_t1` / `iq_q6k_lm_head_t1`
//             for all surviving rows -> provably 0-ULP identical greedy argmax!
// =============================================================================

struct GlimmerCauchyLmHeadParams {
    uint  M;           // vocab size (e.g. 202048)
    uint  N;           // hidden dim (multiple of 256, e.g. 6656)
    uint  seed_rows;   // Phase 1 seed row count (e.g. 4096)
    uint  n_segs;      // 8 segments
    float logit_scale; // applied when != 0.0f && != 1.0f
    float softcap;     // applied when > 0.0f
    float safety_mult; // upward FP rounding safety multiplier (e.g. 1.001f)
    float safety_add;  // upward additive safety slack (e.g. 1e-4f)
};

static inline uint glimmer_float_to_ordered_uint(float f) {
    const uint u = as_type<uint>(f);
    const uint mask = uint(-int(u >> 31u)) | 0x80000000u;
    return u ^ mask;
}

static inline float glimmer_ordered_uint_to_float(uint o) {
    const uint mask = uint(-int((~o) >> 31u)) | 0x80000000u;
    return as_type<float>(o ^ mask);
}

static inline void glimmer_cauchy_q4k_unpack_hdr_f32(
    uint4 hdr, bool hi_half, uint sc_shift,
    thread float& d, thread float& dmin,
    thread float& sc_lo, thread float& sc_hi,
    thread float& m_lo,  thread float& m_hi)
{
    const half2 dm = as_type<half2>(hdr.x);
    d    = float(dm.x);
    dmin = float(dm.y);
    const uint s0 = hdr.y;
    const uint s1 = hdr.z;
    const uint s2 = hdr.w;
    const uint sc_w = hi_half
        ? ((s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2))
        : (s0 & 0x3F3F3F3Fu);
    const uint m_w  = hi_half
        ? (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2))
        : (s1 & 0x3F3F3F3Fu);
    sc_lo = 16777216.0f * float((sc_w >> sc_shift) & 0xFFu);
    sc_hi =  1048576.0f * float((sc_w >> (sc_shift + 8u)) & 0xFFu);
    m_lo  = float((m_w  >> sc_shift) & 0xFFu);
    m_hi  = float((m_w  >> (sc_shift + 8u)) & 0xFFu);
}

static inline void glimmer_cauchy_q4k_dot_u32_f32(
    uint qv, float4 xlo, float4 xhi,
    thread float& dlo, thread float& dhi)
{
    const uint  q_sh = qv >> 8;
    const half2 lo02 = as_type<half2>(qv   & 0x000F000Fu);
    const half2 hi02 = as_type<half2>(qv   & 0x00F000F0u);
    const half2 lo13 = as_type<half2>(q_sh & 0x000F000Fu);
    const half2 hi13 = as_type<half2>(q_sh & 0x00F000F0u);
    dlo = metal::fma(float(lo02.x), xlo.x, dlo);
    dlo = metal::fma(float(lo13.x), xlo.y, dlo);
    dlo = metal::fma(float(lo02.y), xlo.z, dlo);
    dlo = metal::fma(float(lo13.y), xlo.w, dlo);
    dhi = metal::fma(float(hi02.x), xhi.x, dhi);
    dhi = metal::fma(float(hi13.x), xhi.y, dhi);
    dhi = metal::fma(float(hi02.y), xhi.z, dhi);
    dhi = metal::fma(float(hi13.y), xhi.w, dhi);
}

static inline float glimmer_cauchy_q4k_block_dot(
    const device uint4* x4,
    const device uint4* w_row,
    uint b,
    uint x_lo_u4,
    uint q_u4_off,
    bool hi_half,
    uint sc_shift,
    float acc)
{
    const uint bu4 = b * 9u;
    const uint xb  = b * 32u + x_lo_u4;

    const uint4 xla = x4[xb + 0u], xlb = x4[xb + 1u];
    const uint4 xha = x4[xb + 4u], xhb = x4[xb + 5u];
    const float4 xl0 = glimmer_bf4_u2_to_f4(xla.xy), xl1 = glimmer_bf4_u2_to_f4(xla.zw);
    const float4 xl2 = glimmer_bf4_u2_to_f4(xlb.xy), xl3 = glimmer_bf4_u2_to_f4(xlb.zw);
    const float4 xh0 = glimmer_bf4_u2_to_f4(xha.xy), xh1 = glimmer_bf4_u2_to_f4(xha.zw);
    const float4 xh2 = glimmer_bf4_u2_to_f4(xhb.xy), xh3 = glimmer_bf4_u2_to_f4(xhb.zw);

    const float4 sl = (xl0 + xl1) + (xl2 + xl3);
    const float4 sh = (xh0 + xh1) + (xh2 + xh3);
    const float sum_xlo = (sl.x + sl.y) + (sl.z + sl.w);
    const float sum_xhi = (sh.x + sh.y) + (sh.z + sh.w);

    const uint4 h0 = w_row[bu4];
    const uint4 q0 = w_row[bu4 + q_u4_off];

    float d, dmin, sc_lo, sc_hi, m_lo, m_hi;
    glimmer_cauchy_q4k_unpack_hdr_f32(h0, hi_half, sc_shift, d, dmin, sc_lo, sc_hi, m_lo, m_hi);
    float dlo = 0.0f, dhi = 0.0f;
    glimmer_cauchy_q4k_dot_u32_f32(q0.x, xl0, xh0, dlo, dhi);
    glimmer_cauchy_q4k_dot_u32_f32(q0.y, xl1, xh1, dlo, dhi);
    glimmer_cauchy_q4k_dot_u32_f32(q0.z, xl2, xh2, dlo, dhi);
    glimmer_cauchy_q4k_dot_u32_f32(q0.w, xl3, xh3, dlo, dhi);
    return metal::fma(d, metal::fma(sc_lo, dlo, sc_hi * dhi),
                      metal::fma(-dmin, metal::fma(m_lo, sum_xlo, m_hi * sum_xhi), acc));
}

static inline float glimmer_cauchy_q6k_block_dot(
    const device uint4* x4,
    const device uchar* blk,
    uint b,
    uint l16)
{
    const uint xb  = b * 32u + l16 * 2u;
    const uint4 u0 = x4[xb + 0u];
    const uint4 u1 = x4[xb + 1u];
    const float4 x0 = glimmer_bf4_u2_to_f4(u0.xy);
    const float4 x1 = glimmer_bf4_u2_to_f4(u0.zw);
    const float4 x2 = glimmer_bf4_u2_to_f4(u1.xy);
    const float4 x3 = glimmer_bf4_u2_to_f4(u1.zw);
    const float4 s01 = x0 + x1;
    const float4 s23 = x2 + x3;
    const float sx = ((s01.x + s01.y) + (s01.z + s01.w)) + ((s23.x + s23.y) + (s23.z + s23.w));

    const uint ib32   = l16 >> 1u;
    const uint hi16   = l16 & 1u;
    const float d     = float(glimmer_idx_ld_half(blk + 208u));
    const uint half_i = ib32 >> 2u;
    const uint quad   = ib32 & 3u;
    const device uchar* ql = blk + half_i * 64u + ((quad & 1u) ? 32u : 0u) + hi16 * 16u;
    const device uchar* qh = blk + 128u + half_i * 32u + hi16 * 16u;
    const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_i * 8u);
    const float ds    = d * float(sc[hi16 + quad * 2u]);
    const uint ql_sh  = (quad >= 2u) ? 4u : 0u;
    const uint qh_sh  = quad * 2u;
    float dq = 0.0f;
    #define GLIMMER_CAUCHY_Q6K_SUB4(OFF, XV) { \
        const uint q = ((glimmer_idx_ld_u32_unaligned(ql + (OFF)) >> ql_sh) & 0x0F0F0F0Fu) \
                     | (((glimmer_idx_ld_u32_unaligned(qh + (OFF)) >> qh_sh) & 0x03030303u) << 4u); \
        const half2 w02 = as_type<half2>(q & 0x003F003Fu); \
        const half2 w13 = as_type<half2>((q >> 8u) & 0x003F003Fu); \
        dq = metal::fma(float(w02.x), (XV).x, dq); \
        dq = metal::fma(float(w13.x), (XV).y, dq); \
        dq = metal::fma(float(w02.y), (XV).z, dq); \
        dq = metal::fma(float(w13.y), (XV).w, dq); \
    }
    GLIMMER_CAUCHY_Q6K_SUB4( 0u, x0);
    GLIMMER_CAUCHY_Q6K_SUB4( 4u, x1);
    GLIMMER_CAUCHY_Q6K_SUB4( 8u, x2);
    GLIMMER_CAUCHY_Q6K_SUB4(12u, x3);
    #undef GLIMMER_CAUCHY_Q6K_SUB4
    return ds * metal::fma(16777216.0f, dq, -32.0f * sx);
}

// Phase 0: compute 8-segment L2 norms of x (with upward safety margin) + init tau_atomic.
// Grid: (1, 1, 1), TG: (256, 1, 1) (8 SGs = 1 SG per segment!)
[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_cauchy_x_norms(
    const device bfloat*                x           [[buffer(0)]],
    device float*                       x_seg_norms [[buffer(1)]], // [8]
    device uint*                        tau_atomic  [[buffer(2)]], // [1]
    constant GlimmerCauchyLmHeadParams& p           [[buffer(3)]],
    uint sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint lane [[thread_index_in_simdgroup]])      // 0..31
{
    const uint n_blocks = p.N >> 8u;
    const uint b_lo     = (sg * n_blocks) / 8u;
    const uint b_hi     = ((sg + 1u) * n_blocks) / 8u;
    const uint c_lo     = b_lo * 256u;
    const uint c_hi     = b_hi * 256u;

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    float ss = 0.0f;
    for (uint c8 = (c_lo >> 3u) + lane; c8 < (c_hi >> 3u); c8 += 32u) {
        const uint4 u = x4[c8];
        const float4 v0 = glimmer_bf4_u2_to_f4(u.xy);
        const float4 v1 = glimmer_bf4_u2_to_f4(u.zw);
        ss = metal::fma(v0.x, v0.x, metal::fma(v0.y, v0.y, metal::fma(v0.z, v0.z, metal::fma(v0.w, v0.w, ss))));
        ss = metal::fma(v1.x, v1.x, metal::fma(v1.y, v1.y, metal::fma(v1.z, v1.z, metal::fma(v1.w, v1.w, ss))));
    }
    ss = metal::simd_sum(ss);
    if (lane == 0u) {
        x_seg_norms[sg] = metal::sqrt(metal::max(ss, 0.0f)) * p.safety_mult;
        if (sg == 0u) {
            tau_atomic[0] = glimmer_float_to_ordered_uint(-3.402823466e+38f);
        }
    }
}

// Phase 1 (Q4_K): exact seed rows `0..seed_rows` -> write logits + update tau_atomic.
// Grid: ((min(seed_rows, M) + 7) / 8, 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void glimmer_cauchy_lm_head_q4k_p1(
    const device bfloat*                x          [[buffer(0)]],
    const device uchar*                 w          [[buffer(1)]],
    device float*                       logits     [[buffer(2)]],
    device atomic_uint*                 tau_atomic [[buffer(3)]],
    constant GlimmerCauchyLmHeadParams& p          [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row    = (tg_id * 2u + sg) * 4u + sub_id;
    const uint limit  = metal::min(p.seed_rows, p.M);
    if (row >= limit) {
        return;
    }

    const uint  n_blocks = p.N >> 8u;
    const ulong row_u4   = ulong(n_blocks) * 9ul;
    const device uint4* w_row = reinterpret_cast<const device uint4*>(w) + ulong(row) * row_u4;
    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);

    const uint j        = sub_l >> 1;
    const uint h        = sub_l & 1u;
    const bool hi_half  = (j >= 2u);
    const uint sc_shift = (j & 1u) * 16u;
    const uint q_u4_off = 1u + sub_l;
    const uint x_lo_u4  = j * 8u + h * 2u;

    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
        acc = glimmer_cauchy_q4k_block_dot(x4, w_row, b, x_lo_u4, q_u4_off, hi_half, sc_shift, acc);
    }
    acc += metal::simd_shuffle_xor(acc, ushort(1));
    acc += metal::simd_shuffle_xor(acc, ushort(2));
    acc += metal::simd_shuffle_xor(acc, ushort(4));

    if (sub_l == 0u) {
        logits[row] = glimmer_idx_apply_logit_post(acc, p.logit_scale, p.softcap);
        if (glimmer_is_finite_f32(acc)) {
            atomic_fetch_max_explicit(tau_atomic, glimmer_float_to_ordered_uint(acc), memory_order_relaxed);
        }
    }
}

// Phase 2 (Q4_K): zero-weight-read pre-screen + progressive 8-segment early-exit for `seed_rows..M`.
// Grid: (((M - seed_rows) + 7) / 8, 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void glimmer_cauchy_lm_head_q4k_p2(
    const device bfloat*                x           [[buffer(0)]],
    const device uchar*                 w           [[buffer(1)]],
    const device half*                  seg_norms   [[buffer(2)]], // [M, 8]
    const device float*                 x_seg_norms [[buffer(3)]], // [8]
    device atomic_uint*                 tau_atomic  [[buffer(4)]], // [1]
    device float*                       logits      [[buffer(5)]], // [M]
    constant GlimmerCauchyLmHeadParams& p           [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row    = p.seed_rows + (tg_id * 2u + sg) * 4u + sub_id;
    if (row >= p.M) {
        return;
    }

    // Step 0: Zero-weight-read Cauchy-Schwarz upper bound over all 8 segments (16 B read vs 3,744 B!)
    const float ub_s = float(seg_norms[ulong(row) * 8ul + ulong(sub_l)]) * x_seg_norms[sub_l];
    float ub_tot = ub_s;
    ub_tot += metal::simd_shuffle_xor(ub_tot, ushort(1));
    ub_tot += metal::simd_shuffle_xor(ub_tot, ushort(2));
    ub_tot += metal::simd_shuffle_xor(ub_tot, ushort(4));

    const ushort lead_lane = ushort(sub_id * 8u);
    float tau = metal::simd_shuffle(
        (sub_l == 0u)
            ? glimmer_ordered_uint_to_float(atomic_load_explicit(tau_atomic, memory_order_relaxed))
            : 0.0f,
        lead_lane);
    if (glimmer_is_finite_f32(ub_tot) && (ub_tot + p.safety_add) < tau) {
        if (sub_l == 0u) {
            logits[row] = -INFINITY;
        }
        return;
    }

    // Step 1: Progressive 8-segment Q4_K dot product with mid-row early-exit at seg 1, 3, 5!
    const uint  n_blocks = p.N >> 8u;
    const ulong row_u4   = ulong(n_blocks) * 9ul;
    const device uint4* w_row = reinterpret_cast<const device uint4*>(w) + ulong(row) * row_u4;
    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);

    const uint j        = sub_l >> 1;
    const uint h        = sub_l & 1u;
    const bool hi_half  = (j >= 2u);
    const uint sc_shift = (j & 1u) * 16u;
    const uint q_u4_off = 1u + sub_l;
    const uint x_lo_u4  = j * 8u + h * 2u;

    float acc = 0.0f;
    #pragma unroll
    for (uint seg = 0u; seg < 8u; ++seg) {
        const uint b_lo = (seg * n_blocks) / 8u;
        const uint b_hi = ((seg + 1u) * n_blocks) / 8u;
        for (uint b = b_lo; b < b_hi; ++b) {
            acc = glimmer_cauchy_q4k_block_dot(x4, w_row, b, x_lo_u4, q_u4_off, hi_half, sc_shift, acc);
        }
        if (seg == 1u || seg == 3u || seg == 5u) {
            float partial = acc;
            partial += metal::simd_shuffle_xor(partial, ushort(1));
            partial += metal::simd_shuffle_xor(partial, ushort(2));
            partial += metal::simd_shuffle_xor(partial, ushort(4));

            float rem_ub = (sub_l > seg) ? ub_s : 0.0f;
            rem_ub += metal::simd_shuffle_xor(rem_ub, ushort(1));
            rem_ub += metal::simd_shuffle_xor(rem_ub, ushort(2));
            rem_ub += metal::simd_shuffle_xor(rem_ub, ushort(4));

            tau = metal::simd_shuffle(
                (sub_l == 0u)
                    ? glimmer_ordered_uint_to_float(atomic_load_explicit(tau_atomic, memory_order_relaxed))
                    : 0.0f,
                lead_lane);
            if (glimmer_is_finite_f32(rem_ub) && (partial + rem_ub + p.safety_add) < tau) {
                if (sub_l == 0u) {
                    logits[row] = -INFINITY;
                }
                return;
            }
        }
    }

    // Step 2: Surviving row -> exact final dot + atomic raise of tau!
    acc += metal::simd_shuffle_xor(acc, ushort(1));
    acc += metal::simd_shuffle_xor(acc, ushort(2));
    acc += metal::simd_shuffle_xor(acc, ushort(4));
    if (sub_l == 0u) {
        logits[row] = glimmer_idx_apply_logit_post(acc, p.logit_scale, p.softcap);
        if (glimmer_is_finite_f32(acc) && acc > tau) {
            atomic_fetch_max_explicit(tau_atomic, glimmer_float_to_ordered_uint(acc), memory_order_relaxed);
        }
    }
}

// Phase 1 (Q6_K): exact seed rows `0..seed_rows` -> write logits + update tau_atomic.
// 16 lanes/row (half-warp) => 2 rows/SG x 2 SGs = 4 rows/TG, TG = 64.
// Grid: ((min(seed_rows, M) + 3) / 4, 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void glimmer_cauchy_lm_head_q6k_p1(
    const device bfloat*                x          [[buffer(0)]],
    const device uchar*                 w          [[buffer(1)]],
    device float*                       logits     [[buffer(2)]],
    device atomic_uint*                 tau_atomic [[buffer(3)]],
    constant GlimmerCauchyLmHeadParams& p          [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint row    = (tg_id * 2u + sg) * 2u + sub_id;
    const uint limit  = metal::min(p.seed_rows, p.M);
    if (row >= limit) {
        return;
    }

    const uint  n_blocks = p.N >> 8u;
    const ulong row_b    = ulong(n_blocks) * 210ul;
    const device uchar* w_row = w + ulong(row) * row_b;
    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);

    float acc = 0.0f;
    for (uint b = 0u; b < n_blocks; ++b) {
        acc += glimmer_cauchy_q6k_block_dot(x4, w_row + ulong(b) * 210ul, b, l16);
    }
    acc += metal::simd_shuffle_xor(acc, ushort(1));
    acc += metal::simd_shuffle_xor(acc, ushort(2));
    acc += metal::simd_shuffle_xor(acc, ushort(4));
    acc += metal::simd_shuffle_xor(acc, ushort(8));

    if (l16 == 0u) {
        logits[row] = glimmer_idx_apply_logit_post(acc, p.logit_scale, p.softcap);
        if (glimmer_is_finite_f32(acc)) {
            atomic_fetch_max_explicit(tau_atomic, glimmer_float_to_ordered_uint(acc), memory_order_relaxed);
        }
    }
}

// Phase 2 (Q6_K): zero-weight-read pre-screen + progressive 8-segment early-exit for `seed_rows..M`.
// Grid: (((M - seed_rows) + 3) / 4, 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void glimmer_cauchy_lm_head_q6k_p2(
    const device bfloat*                x           [[buffer(0)]],
    const device uchar*                 w           [[buffer(1)]],
    const device half*                  seg_norms   [[buffer(2)]], // [M, 8]
    const device float*                 x_seg_norms [[buffer(3)]], // [8]
    device atomic_uint*                 tau_atomic  [[buffer(4)]], // [1]
    device float*                       logits      [[buffer(5)]], // [M]
    constant GlimmerCauchyLmHeadParams& p           [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint row    = p.seed_rows + (tg_id * 2u + sg) * 2u + sub_id;
    if (row >= p.M) {
        return;
    }

    const float ub_s = (l16 < 8u)
        ? (float(seg_norms[ulong(row) * 8ul + ulong(l16)]) * x_seg_norms[l16])
        : 0.0f;
    float ub_tot = ub_s;
    ub_tot += metal::simd_shuffle_xor(ub_tot, ushort(1));
    ub_tot += metal::simd_shuffle_xor(ub_tot, ushort(2));
    ub_tot += metal::simd_shuffle_xor(ub_tot, ushort(4));
    ub_tot += metal::simd_shuffle_xor(ub_tot, ushort(8));

    const ushort lead_lane = ushort(sub_id * 16u);
    float tau = metal::simd_shuffle(
        (l16 == 0u)
            ? glimmer_ordered_uint_to_float(atomic_load_explicit(tau_atomic, memory_order_relaxed))
            : 0.0f,
        lead_lane);
    if (glimmer_is_finite_f32(ub_tot) && (ub_tot + p.safety_add) < tau) {
        if (l16 == 0u) {
            logits[row] = -INFINITY;
        }
        return;
    }

    const uint  n_blocks = p.N >> 8u;
    const ulong row_b    = ulong(n_blocks) * 210ul;
    const device uchar* w_row = w + ulong(row) * row_b;
    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);

    float acc = 0.0f;
    #pragma unroll
    for (uint seg = 0u; seg < 8u; ++seg) {
        const uint b_lo = (seg * n_blocks) / 8u;
        const uint b_hi = ((seg + 1u) * n_blocks) / 8u;
        for (uint b = b_lo; b < b_hi; ++b) {
            acc += glimmer_cauchy_q6k_block_dot(x4, w_row + ulong(b) * 210ul, b, l16);
        }
        if (seg == 1u || seg == 3u || seg == 5u) {
            float partial = acc;
            partial += metal::simd_shuffle_xor(partial, ushort(1));
            partial += metal::simd_shuffle_xor(partial, ushort(2));
            partial += metal::simd_shuffle_xor(partial, ushort(4));
            partial += metal::simd_shuffle_xor(partial, ushort(8));

            float rem_ub = (l16 < 8u && l16 > seg) ? ub_s : 0.0f;
            rem_ub += metal::simd_shuffle_xor(rem_ub, ushort(1));
            rem_ub += metal::simd_shuffle_xor(rem_ub, ushort(2));
            rem_ub += metal::simd_shuffle_xor(rem_ub, ushort(4));
            rem_ub += metal::simd_shuffle_xor(rem_ub, ushort(8));

            tau = metal::simd_shuffle(
                (l16 == 0u)
                    ? glimmer_ordered_uint_to_float(atomic_load_explicit(tau_atomic, memory_order_relaxed))
                    : 0.0f,
                lead_lane);
            if (glimmer_is_finite_f32(rem_ub) && (partial + rem_ub + p.safety_add) < tau) {
                if (l16 == 0u) {
                    logits[row] = -INFINITY;
                }
                return;
            }
        }
    }

    acc += metal::simd_shuffle_xor(acc, ushort(1));
    acc += metal::simd_shuffle_xor(acc, ushort(2));
    acc += metal::simd_shuffle_xor(acc, ushort(4));
    acc += metal::simd_shuffle_xor(acc, ushort(8));
    if (l16 == 0u) {
        logits[row] = glimmer_idx_apply_logit_post(acc, p.logit_scale, p.softcap);
        if (glimmer_is_finite_f32(acc) && acc > tau) {
            atomic_fetch_max_explicit(tau_atomic, glimmer_float_to_ordered_uint(acc), memory_order_relaxed);
        }
    }
}

// =============================================================================
// 14. Startup GPU-Quantized 2-Bit Gaussian Lloyd-Max Draft LM Head
//     (`Kryzern/ember-engine` 65b6ec48 `glimmer_lmq.cuh`, `GLIMMER_DRAFT_LMQ_BITS=2`)
//     - Centroids: `{-107, -32, +32, +107}` scaled by `1/128` -> `{-0.8359375h, -0.25h, +0.25h, +0.8359375h}`
//       per 32-weight group (10 bytes / 32 weights = 2.5 bpw, ~1/4 of Q8 BW, 0 disk bytes, 0 OOV!).
//     - Quantizers (`TG=256`, 8 SGs = 1 superblock of 256 weights):
//         * `glimmer_lmq2_quantize_q4k`: direct Q4_K -> 2-bit Lloyd-Max (~0.10-0.15s for 202K x 6656!)
//         * `glimmer_lmq2_quantize_iq`:  all 9 GGML IQ / Q5_K / Q6_K formats -> 2-bit Lloyd-Max
//         * `glimmer_lmq2_quantize_f32`: FP32 -> 2-bit Lloyd-Max (reference & unit tests)
//     - Draft LM Head MMA kernel (`glimmer_lmq2_lm_head_batch`, 1-SG, TG=32, BN=32, BK=32):
//       zero `threadgroup_barrier`, zero LUT reads, zero per-weight multiplies (2 branchless `select`s).
// =============================================================================

struct GlimmerLmq2Params {
    uint  M;           // vocab rows (e.g. 202048)
    uint  N;           // hidden dim (multiple of 256, e.g. 6656)
    uint  B;           // batch / draft slots (1..16)
    uint  fmt;         // GLIMMER_IDX_FMT_* (0..8) for `glimmer_lmq2_quantize_iq`
    float logit_scale; // applied when != 0.0f && != 1.0f
    float softcap;     // applied when > 0.0f
    uint  pad0;
    uint  pad1;
};

static inline half glimmer_lmq2_decode1(uint c, half s_out, half s_in) {
    // c = 0 -> -s_out, c = 1 -> -s_in, c = 2 -> +s_in, c = 3 -> +s_out
    const half mag = metal::select(s_out, s_in, ((c ^ (c >> 1u)) & 1u) != 0u);
    return metal::select(-mag, mag, (c & 2u) != 0u);
}

static inline void glimmer_lmq2_unpack16_col(
    uint qc_word, half s_out, half s_in, threadgroup half* dst, uint stride)
{
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        dst[i * stride] = glimmer_lmq2_decode1((qc_word >> (i * 2u)) & 3u, s_out, s_in);
    }
}

// Quantize 32 FP32 weights (1 per SG lane) into 2-bit Gaussian Lloyd-Max `{-107, -32, +32, +107}`.
static inline void glimmer_lmq2_quantize_sg32(
    float w,
    uint lane,
    device uint2* q_codes,
    device half*  scales,
    ulong         g_idx)
{
    // Exact RMS & Lloyd-Max threshold tau = 0.9815988 * sigma for N(0, sigma^2)
    const float ss    = metal::simd_sum(w * w);
    const float sigma = metal::sqrt(ss * 0.03125f);
    const float tau   = sigma * 0.9815988f;

    uint  c;
    float q;
    if (w < -tau) {
        c = 0u;
        q = -107.0f;
    } else if (w < 0.0f) {
        c = 1u;
        q = -32.0f;
    } else if (w < tau) {
        c = 2u;
        q = 32.0f;
    } else {
        c = 3u;
        q = 107.0f;
    }

    // Closed-form least-squares scale: s_opt = sum(w * q) / sum(q * q), stored * 128 in normal FP16.
    const float wq = metal::simd_sum(w * q);
    const float qq = metal::simd_sum(q * q);
    const float s_scaled = (qq > 0.0f) ? ((wq / qq) * 128.0f) : 0.0f;
    const half  scale_h  = half(metal::clamp(s_scaled, -65504.0f, 65504.0f));

    // Pack 32 x 2-bit codes LSB-first into uint2 (disjoint 2-bit fields -> simd_sum == bitwise OR)
    const uint lo_part = (lane < 16u)  ? (c << (lane * 2u))         : 0u;
    const uint hi_part = (lane >= 16u) ? (c << ((lane - 16u) * 2u)) : 0u;
    const uint w_lo    = metal::simd_sum(lo_part);
    const uint w_hi    = metal::simd_sum(hi_part);
    if (lane == 0u) {
        q_codes[g_idx] = uint2(w_lo, w_hi);
        scales[g_idx]  = scale_h;
    }
}

// Startup quantizer for Q4_K `output.weight` -> 2-bit Lloyd-Max.
// Grid: (M, N >> 8, 1), TG: (256, 1, 1) (8 SGs = 1 superblock of 256 weights).
[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_lmq2_quantize_q4k(
    const device uchar*        w_q4k   [[buffer(0)]],
    device uint2*              q_codes [[buffer(1)]], // [M, N / 32]
    device half*               scales  [[buffer(2)]], // [M, N / 32]
    constant GlimmerLmq2Params& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7 (32-weight group within superblock)
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    const uint row      = tgid.x;
    const uint blk      = tgid.y;
    const uint n_blocks = p.N >> 8u;
    if (row >= p.M || blk >= n_blocks) {
        return;
    }

    const ulong row_u4 = ulong(n_blocks) * 9ul;
    const device uint4* bp = reinterpret_cast<const device uint4*>(w_q4k)
        + ulong(row) * row_u4 + ulong(blk) * 9ul;
    const uint4 hdr = bp[0];
    const half2 dm  = as_type<half2>(hdr.x);
    const float d     =  float(dm.x);
    const float ndmin = -float(dm.y);

    const uint j     = sg >> 1u;  // 0..3 (64-weight chunk)
    const uint is_hi = sg & 1u;   // 0=lo nibble, 1=hi nibble
    const uint s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
    const uint sc_w = (j >= 2u)
        ? ((s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2u))
        : (s0 & 0x3F3F3F3Fu);
    const uint m_w  = (j >= 2u)
        ? (((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2u))
        : (s1 & 0x3F3F3F3Fu);
    const uint sh  = ((j & 1u) * 16u) + is_hi * 8u;
    const float sc = d     * float((sc_w >> sh) & 0xFFu);
    const float mn = ndmin * float((m_w  >> sh) & 0xFFu);

    const device uchar* qs = reinterpret_cast<const device uchar*>(bp + 1u) + j * 32u;
    const uint qb = uint(qs[lane]);
    const uint qn = (is_hi != 0u) ? (qb >> 4u) : (qb & 0xFu);
    const float w = metal::fma(sc, float(qn), mn);

    const ulong n_grp = ulong(p.N >> 5u);
    const ulong g_idx = ulong(row) * n_grp + ulong(blk * 8u + sg);
    glimmer_lmq2_quantize_sg32(w, lane, q_codes, scales, g_idx);
}

// Startup quantizer for all 9 GGML IQ / Q5_K / Q6_K `output.weight` formats -> 2-bit Lloyd-Max.
// Grid: (M, N >> 8, 1), TG: (256, 1, 1) (512 B TG SRAM staging for 256 weights).
[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_lmq2_quantize_iq(
    const device uchar*              w_iq    [[buffer(0)]],
    const device GlimmerIdxIqTables* tbl     [[buffer(1)]],
    device uint2*                    q_codes [[buffer(2)]], // [M, N / 32]
    device half*                     scales  [[buffer(3)]], // [M, N / 32]
    constant GlimmerLmq2Params&      p       [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row      = tgid.x;
    const uint blk      = tgid.y;
    const uint n_blocks = p.N >> 8u;
    if (row >= p.M || blk >= n_blocks) {
        return;
    }

    alignas(16) threadgroup half sb_w[256];
    if (tid < 16u) {
        const uint blk_u = glimmer_idx_iq_block_bytes(p.fmt);
        const device uchar* bp = w_iq + (ulong(row) * ulong(n_blocks) + ulong(blk)) * ulong(blk_u);
        const uint sub_l = tid >> 1u;
        const uint hlf   = tid & 1u;
        threadgroup half* dst = sb_w + tid * 16u;
        switch (p.fmt) {
            case GLIMMER_IDX_FMT_Q5K:    glimmer_idx_dequant16_col_dev<GLIMMER_IDX_FMT_Q5K>(bp, sub_l, hlf, tbl, dst, 1u); break;
            case GLIMMER_IDX_FMT_IQ4XS:  glimmer_idx_dequant16_col_dev<GLIMMER_IDX_FMT_IQ4XS>(bp, sub_l, hlf, tbl, dst, 1u); break;
            case GLIMMER_IDX_FMT_IQ3S:   glimmer_idx_dequant16_col_dev<GLIMMER_IDX_FMT_IQ3S>(bp, sub_l, hlf, tbl, dst, 1u); break;
            case GLIMMER_IDX_FMT_IQ3XXS: glimmer_idx_dequant16_col_dev<GLIMMER_IDX_FMT_IQ3XXS>(bp, sub_l, hlf, tbl, dst, 1u); break;
            case GLIMMER_IDX_FMT_IQ2S:   glimmer_idx_dequant16_col_dev<GLIMMER_IDX_FMT_IQ2S>(bp, sub_l, hlf, tbl, dst, 1u); break;
            case GLIMMER_IDX_FMT_IQ2XS:  glimmer_idx_dequant16_col_dev<GLIMMER_IDX_FMT_IQ2XS>(bp, sub_l, hlf, tbl, dst, 1u); break;
            case GLIMMER_IDX_FMT_IQ2XXS: glimmer_idx_dequant16_col_dev<GLIMMER_IDX_FMT_IQ2XXS>(bp, sub_l, hlf, tbl, dst, 1u); break;
            case GLIMMER_IDX_FMT_IQ1M:   glimmer_idx_dequant16_col_dev<GLIMMER_IDX_FMT_IQ1M>(bp, sub_l, hlf, tbl, dst, 1u); break;
            default:                     glimmer_idx_dequant16_col_dev<GLIMMER_IDX_FMT_Q6K>(bp, sub_l, hlf, tbl, dst, 1u); break;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float w = float(sb_w[sg * 32u + lane]);
    const ulong n_grp = ulong(p.N >> 5u);
    const ulong g_idx = ulong(row) * n_grp + ulong(blk * 8u + sg);
    glimmer_lmq2_quantize_sg32(w, lane, q_codes, scales, g_idx);
}

// Startup / test quantizer for FP32 weights -> 2-bit Lloyd-Max.
// Grid: (M, N >> 8, 1), TG: (256, 1, 1).
[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_lmq2_quantize_f32(
    const device float*        w_f32   [[buffer(0)]],
    device uint2*              q_codes [[buffer(1)]], // [M, N / 32]
    device half*               scales  [[buffer(2)]], // [M, N / 32]
    constant GlimmerLmq2Params& p      [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row      = tgid.x;
    const uint blk      = tgid.y;
    const uint n_blocks = p.N >> 8u;
    if (row >= p.M || blk >= n_blocks) {
        return;
    }

    const ulong col   = ulong(blk * 256u + sg * 32u + lane);
    const float w     = w_f32[ulong(row) * ulong(p.N) + col];
    const ulong n_grp = ulong(p.N >> 5u);
    const ulong g_idx = ulong(row) * n_grp + ulong(blk * 8u + sg);
    glimmer_lmq2_quantize_sg32(w, lane, q_codes, scales, g_idx);
}

// 2-Bit Lloyd-Max Draft LM Head Batch MMA -> FP32 Logits (1-SG, TG=32, BN=32, BK=32)
// Grid: ((M + 31) / 32, 1, 1), TG: (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_lmq2_lm_head_batch(
    const device bfloat*       x       [[buffer(0)]], // [B, N]
    const device uint2*        q_codes [[buffer(1)]], // [M, N / 32]
    const device half*         scales  [[buffer(2)]], // [M, N / 32]
    device float*              logits  [[buffer(3)]], // [B, M]
    constant GlimmerLmq2Params& p      [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[16 * 36]; // 1,152 B
            alignas(16) half sW[32 * 36]; // 2,304 B -> 3,456 B (9 TGs/core!)
        } tiles;
        alignas(16) float c_out[8 * 32];  // 1,024 B (disjoint epilogue staging)
    } smem;
    threadgroup half* sX = smem.tiles.sX;
    threadgroup half* sW = smem.tiles.sW;

    const uint  n_grp    = p.N >> 5u;
    const ulong x_row_u4 = ulong(p.N >> 3u);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint w_row = metal::min(r0 + lane, p.M - 1u);
    const device uint2* qc_row = q_codes + ulong(w_row) * ulong(n_grp);
    const device half*  sc_row = scales  + ulong(w_row) * ulong(n_grp);
    threadgroup half* sw_col = sW + lane;

    const uint xb = lane >> 2u; // 0..7
    const uint xk = lane & 3u;  // 0..3 (8 bfloats each = 32 K)
    threadgroup half4* sx_lo = reinterpret_cast<threadgroup half4*>(sX + xb * 36u + xk * 8u);
    threadgroup half4* sx_hi = reinterpret_cast<threadgroup half4*>(sX + (8u + xb) * 36u + xk * 8u);

    if (B <= 8u) {
        const device uint4* x4_lo = x4 + ulong(metal::min(xb, B - 1u)) * x_row_u4 + ulong(xk);
        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint g = 0u; g < n_grp; ++g) {
            const uint4 xv = x4_lo[g * 4u];
            sx_lo[0] = glimmer_bf4_u2_to_h4_fast(xv.xy);
            sx_lo[1] = glimmer_bf4_u2_to_h4_fast(xv.zw);

            const uint2 qc = qc_row[g];
            const half  sc = sc_row[g];
            const half  s_out = sc * 0.8359375h;
            const half  s_in  = sc * 0.25h;
            glimmer_lmq2_unpack16_col(qc.x, s_out, s_in, sw_col +  0u * 36u, 36u);
            glimmer_lmq2_unpack16_col(qc.y, s_out, s_in, sw_col + 16u * 36u, 36u);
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

        threadgroup float* myC = smem.c_out;
        simdgroup_store(C0, myC +  0u, 32ul);
        simdgroup_store(C1, myC +  8u, 32ul);
        simdgroup_store(C2, myC + 16u, 32ul);
        simdgroup_store(C3, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < B && (r0 + lane) < p.M) {
                logits[ulong(r) * ulong(p.M) + ulong(r0 + lane)] =
                    glimmer_idx_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap);
            }
        }
        return;
    }

    for (uint b0 = 0u; b0 < B; b0 += 16u) {
        const uint nb = metal::min(16u, B - b0);
        const device uint4* x4_lo = x4 + ulong(b0 + metal::min(xb, nb - 1u)) * x_row_u4 + ulong(xk);
        const device uint4* x4_hi = x4 + ulong(b0 + metal::min(8u + xb, nb - 1u)) * x_row_u4 + ulong(xk);
        simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint g = 0u; g < n_grp; ++g) {
            const uint4 x0 = x4_lo[g * 4u];
            const uint4 x1 = x4_hi[g * 4u];
            sx_lo[0] = glimmer_bf4_u2_to_h4_fast(x0.xy);
            sx_lo[1] = glimmer_bf4_u2_to_h4_fast(x0.zw);
            sx_hi[0] = glimmer_bf4_u2_to_h4_fast(x1.xy);
            sx_hi[1] = glimmer_bf4_u2_to_h4_fast(x1.zw);

            const uint2 qc = qc_row[g];
            const half  sc = sc_row[g];
            const half  s_out = sc * 0.8359375h;
            const half  s_in  = sc * 0.25h;
            glimmer_lmq2_unpack16_col(qc.x, s_out, s_in, sw_col +  0u * 36u, 36u);
            glimmer_lmq2_unpack16_col(qc.y, s_out, s_in, sw_col + 16u * 36u, 36u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                simdgroup_multiply_accumulate(C00, A0, B0, C00);
                simdgroup_multiply_accumulate(C01, A0, B1, C01);
                simdgroup_multiply_accumulate(C10, A1, B0, C10);
                simdgroup_multiply_accumulate(C11, A1, B1, C11);
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul);
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul);
                simdgroup_multiply_accumulate(C02, A0, B0, C02);
                simdgroup_multiply_accumulate(C03, A0, B1, C03);
                simdgroup_multiply_accumulate(C12, A1, B0, C12);
                simdgroup_multiply_accumulate(C13, A1, B1, C13);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = smem.c_out;
        simdgroup_store(C00, myC +  0u, 32ul);
        simdgroup_store(C01, myC +  8u, 32ul);
        simdgroup_store(C02, myC + 16u, 32ul);
        simdgroup_store(C03, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < nb && (r0 + lane) < p.M) {
                logits[ulong(b0 + r) * ulong(p.M) + ulong(r0 + lane)] =
                    glimmer_idx_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C10, myC +  0u, 32ul);
        simdgroup_store(C11, myC +  8u, 32ul);
        simdgroup_store(C12, myC + 16u, 32ul);
        simdgroup_store(C13, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if ((8u + r) < nb && (r0 + lane) < p.M) {
                logits[ulong(b0 + 8u + r) * ulong(p.M) + ulong(r0 + lane)] =
                    glimmer_idx_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap);
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 13. Training-Free GPU-Resident Block-Sparse Deep-Context Attention
//     (`cglab-public/warpgrid` 48c1a5fe05, PR #492, `GLIMMER_BLOCK_SPARSE=1`)
//     - BSA_BLOCK_SIZE = 64, BSA_TOP_K_BLOCKS = 32, BSA_SINK_BLOCKS = 2 (128),
//       BSA_LOCAL_BLOCKS = 16 (1,024); activates on global NoPE layers (`window == 0`)
//       when `pos > 3200` during decode & verify (`T <= 16`).
//     - 4 GPU kernels:
//       1) `glimmer_bsa_update_k_summary`: lazy `[max_blocks, n_kv, 128]` FP16 mean-K
//          centroids across Q8, K8V4, TQ4 (exact inverse WHT-64 once/block!), and FP16.
//       2) `glimmer_bsa_score_blocks`: GQA max-over-(T, Q-heads) `q . mean_k * scale`.
//       3) `glimmer_bsa_topk_blocks`: single-TG 256-thread 24-iter binary-search threshold
//          + deterministic strip compaction using ONLY 2 KB TG SRAM (`s_val[256] + s_cnt[256]`).
//       4) `glimmer_attn_global_bsa_splitk_part` (+ `_tq4`): sparse Split-K attention
//          iterating ONLY over `selected_blocks`, reusing `glimmer_gqa_attn_gated_p2` unchanged!
// =============================================================================

struct GlimmerBsaSummaryParams {
    uint blk_start;    // first 64-token block index to summarize
    uint n_blocks;     // number of consecutive 64-token blocks to summarize
    uint k_cap;        // KV cache capacity per head
    uint num_kv_heads; // 2
    uint kv_fmt;       // 0 = Q8/K8V4, 1 = TQ4, 2 = FP16
    uint pad0;
    uint pad1;
    uint pad2;
};

struct GlimmerBsaSelectParams {
    uint  T;                 // query tokens (1..16)
    uint  num_q_heads;       // 32
    uint  num_kv_heads;      // 2
    uint  n_blocks;          // total blocks covering [0 .. j_end)
    uint  sink_blocks;       // 2
    uint  top_k_blocks;      // 32
    uint  local_start_block; // n_blocks - local_blocks
    uint  score_stride;      // stride per kv_head in block_scores
    uint  sel_stride;        // stride per kv_head in selected_blocks (= total_sel)
    float scale;             // 1.0f / sqrt(128.0f)
    uint  score_mode;        // 0 = Centroid, 1 = Cumulant (default), 2 = Cauchy
    float lambda;            // 2nd-order cumulant weight (default 1.0f)
};

struct GlimmerBsaAttnParams {
    uint  T;
    uint  pos0;
    uint  k_cap;
    uint  num_q_heads;
    uint  num_kv_heads;
    uint  splits;
    uint  has_gate;
    uint  total_sel;     // number of selected blocks per kv_head
    uint  kv_fmt;        // 0 = Q8, 1 = K8V4
    uint  is_tree;       // 0 = linear, 1 = speculative tree verify
    float scale;
    uint  use_sqs;       // 1 = use s_qs TG SRAM scale offload
    uint4 tree_depths;
    uint  tree_anc_mask[8];
};

// 13a. glimmer_bsa_update_k_summary:
// Computes BOTH block mean `mu_B[d] = (1/64) * sum_j k_j[d]` AND diagonal variance
// `var_B[d] = max(0, (1/64) * sum_j k_j[d]^2 - mu_B[d]^2)` across Q8/K8V4, TQ4
// (unrotated via inverse WHT-64 + Rademacher sign per token so var is in true K space),
// and FP16 KV caches in a single 64-token pass!
// Grid:  threadgroups = (n_blocks, num_kv_heads, 1), threadsPerThreadgroup = (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_bsa_update_k_summary(
    const device uchar*              k_data        [[buffer(0)]], // Q8/K8V4 char[n_kv,k_cap,128], TQ4 uchar[n_kv,k_cap,64], or FP16 half[n_kv,k_cap,128]
    const device half*               k_s           [[buffer(1)]], // Q8/K8V4 half[n_kv,k_cap,4], TQ4 half[n_kv,k_cap,2], unused for FP16
    device half*                     bsa_blk_k     [[buffer(2)]], // [max_blocks, num_kv_heads, 128] FP16 mean
    device half*                     bsa_blk_k_var [[buffer(3)]], // [max_blocks, num_kv_heads, 128] FP16 diag var
    constant GlimmerBsaSummaryParams& p            [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint BLK_SZ = 64u;
    constexpr uint D      = 128u;
    constexpr float INV_N = 1.0f / 64.0f;

    const uint rel_blk = tgid.x;
    const uint kv_h    = tgid.y;
    if (rel_blk >= p.n_blocks || kv_h >= p.num_kv_heads) {
        return;
    }
    const uint blk = p.blk_start + rel_blk;
    const uint tok0 = blk * BLK_SZ;
    const ulong dst_base = (ulong(blk) * ulong(p.num_kv_heads) + ulong(kv_h)) * ulong(D);

    if (p.kv_fmt == 0u) {
        // Q8 / K8V4 keys: [num_kv_heads, k_cap, 128] int8 + [num_kv_heads, k_cap, 4] fp16
        const device char* kq_head = reinterpret_cast<const device char*>(k_data) + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
        const device half* ks_head = k_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;
        const uint grp = lane >> 3; // 0..3 (32-dim scale group)
        const uint d4  = lane * 4u;
        float4 sum    = float4(0.0f);
        float4 sum_sq = float4(0.0f);
        for (uint t = 0u; t < BLK_SZ; ++t) {
            const ulong tok = ulong(tok0 + t);
            const float sc  = float(ks_head[tok * 4ul + ulong(grp)]);
            const char4 q4  = *reinterpret_cast<const device char4*>(kq_head + tok * ulong(D) + ulong(d4));
            const float4 kf = float4(q4) * sc;
            sum += kf;
            sum_sq = metal::fma(kf, kf, sum_sq);
        }
        const float4 mean_f = sum * INV_N;
        const float4 var_f  = metal::max(float4(0.0f), metal::fma(-mean_f, mean_f, sum_sq * INV_N));
        *reinterpret_cast<device half4*>(bsa_blk_k + dst_base + ulong(d4)) = half4(
            glimmer_to_half_clamped(mean_f.x),
            glimmer_to_half_clamped(mean_f.y),
            glimmer_to_half_clamped(mean_f.z),
            glimmer_to_half_clamped(mean_f.w));
        *reinterpret_cast<device half4*>(bsa_blk_k_var + dst_base + ulong(d4)) = half4(
            glimmer_to_half_clamped(var_f.x),
            glimmer_to_half_clamped(var_f.y),
            glimmer_to_half_clamped(var_f.z),
            glimmer_to_half_clamped(var_f.w));
    } else if (p.kv_fmt == 1u) {
        // TQ4 keys: [num_kv_heads, k_cap, 64] uchar + [num_kv_heads, k_cap, 2] fp16.
        // Dequantize each token's 2x64 blocks via inverse WHT-64 + Rademacher sign flip
        // before squaring so diagonal variance is exact in true unrotated K space!
        const device uchar* kc_head = k_data + ulong(kv_h) * ulong(p.k_cap) * 64ul;
        const device half*  ks_head = k_s    + ulong(kv_h) * ulong(p.k_cap) * 2ul;
        const uint g0 = lane * 2u;
        const uint g1 = 64u + g0;
        const float sg00 = glimmer_tq4_sign(g0);
        const float sg01 = glimmer_tq4_sign(g0 + 1u);
        const float sg10 = glimmer_tq4_sign(g1);
        const float sg11 = glimmer_tq4_sign(g1 + 1u);
        float sa0 = 0.0f, sb0 = 0.0f, sa1 = 0.0f, sb1 = 0.0f;
        float qa0 = 0.0f, qb0 = 0.0f, qa1 = 0.0f, qb1 = 0.0f;
        for (uint t = 0u; t < BLK_SZ; ++t) {
            const ulong tok = ulong(tok0 + t);
            const uchar c0 = kc_head[tok * 64ul + ulong(lane)];
            const uchar c1 = kc_head[tok * 64ul + 32ul + ulong(lane)];
            const float s0 = float(ks_head[tok * 2ul + 0ul]);
            const float s1 = float(ks_head[tok * 2ul + 1ul]);
            float ka0 = kTq4Centroids[c0 & 0x0Fu] * s0;
            float kb0 = kTq4Centroids[c0 >> 4]    * s0;
            float ka1 = kTq4Centroids[c1 & 0x0Fu] * s1;
            float kb1 = kTq4Centroids[c1 >> 4]    * s1;
            glimmer_fwht_64_scaled(ka0, kb0, lane);
            glimmer_fwht_64_scaled(ka1, kb1, lane);
            ka0 *= sg00;
            kb0 *= sg01;
            ka1 *= sg10;
            kb1 *= sg11;
            sa0 += ka0;
            sb0 += kb0;
            sa1 += ka1;
            sb1 += kb1;
            qa0 = metal::fma(ka0, ka0, qa0);
            qb0 = metal::fma(kb0, kb0, qb0);
            qa1 = metal::fma(ka1, ka1, qa1);
            qb1 = metal::fma(kb1, kb1, qb1);
        }
        const float ma0 = sa0 * INV_N;
        const float mb0 = sb0 * INV_N;
        const float ma1 = sa1 * INV_N;
        const float mb1 = sb1 * INV_N;
        const float va0 = metal::max(0.0f, metal::fma(-ma0, ma0, qa0 * INV_N));
        const float vb0 = metal::max(0.0f, metal::fma(-mb0, mb0, qb0 * INV_N));
        const float va1 = metal::max(0.0f, metal::fma(-ma1, ma1, qa1 * INV_N));
        const float vb1 = metal::max(0.0f, metal::fma(-mb1, mb1, qb1 * INV_N));
        bsa_blk_k[dst_base + ulong(g0)]          = glimmer_to_half_clamped(ma0);
        bsa_blk_k[dst_base + ulong(g0 + 1u)]     = glimmer_to_half_clamped(mb0);
        bsa_blk_k[dst_base + ulong(g1)]          = glimmer_to_half_clamped(ma1);
        bsa_blk_k[dst_base + ulong(g1 + 1u)]     = glimmer_to_half_clamped(mb1);
        bsa_blk_k_var[dst_base + ulong(g0)]      = glimmer_to_half_clamped(va0);
        bsa_blk_k_var[dst_base + ulong(g0 + 1u)] = glimmer_to_half_clamped(vb0);
        bsa_blk_k_var[dst_base + ulong(g1)]      = glimmer_to_half_clamped(va1);
        bsa_blk_k_var[dst_base + ulong(g1 + 1u)] = glimmer_to_half_clamped(vb1);
    } else {
        // FP16 keys: [num_kv_heads, k_cap, 128] half
        const device half* kh_head = reinterpret_cast<const device half*>(k_data) + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
        const uint d4 = lane * 4u;
        float4 sum    = float4(0.0f);
        float4 sum_sq = float4(0.0f);
        for (uint t = 0u; t < BLK_SZ; ++t) {
            const ulong tok = ulong(tok0 + t);
            const float4 kf = float4(*reinterpret_cast<const device half4*>(kh_head + tok * ulong(D) + ulong(d4)));
            sum += kf;
            sum_sq = metal::fma(kf, kf, sum_sq);
        }
        const float4 mean_f = sum * INV_N;
        const float4 var_f  = metal::max(float4(0.0f), metal::fma(-mean_f, mean_f, sum_sq * INV_N));
        *reinterpret_cast<device half4*>(bsa_blk_k + dst_base + ulong(d4)) = half4(
            glimmer_to_half_clamped(mean_f.x),
            glimmer_to_half_clamped(mean_f.y),
            glimmer_to_half_clamped(mean_f.z),
            glimmer_to_half_clamped(mean_f.w));
        *reinterpret_cast<device half4*>(bsa_blk_k_var + dst_base + ulong(d4)) = half4(
            glimmer_to_half_clamped(var_f.x),
            glimmer_to_half_clamped(var_f.y),
            glimmer_to_half_clamped(var_f.z),
            glimmer_to_half_clamped(var_f.w));
    }
}

// 13b. glimmer_bsa_score_blocks:
// GQA max-over-(T, Q-heads) block scorer over `[sink_blocks .. local_start_block)`:
//   - score_mode == 0 (Centroid): `scale * (mu_B . q)`
//   - score_mode == 1 (Cumulant): `scale * (mu_B . q) + 0.5 * lambda * scale^2 * (var_B . q^2)`
//   - score_mode == 2 (Cauchy):   `scale * (mu_B . q) + scale * sqrt(sum(var_B)) * sqrt(sum(q^2))`
// Grid:  threadgroups = (n_middle, num_kv_heads, 1), threadsPerThreadgroup = (32, 4, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_bsa_score_blocks(
    const device bfloat*             q             [[buffer(0)]], // [T, num_q_heads, 128]
    const device half*               bsa_blk_k     [[buffer(1)]], // [max_blocks, num_kv_heads, 128] FP16 mean
    const device half*               bsa_blk_k_var [[buffer(2)]], // [max_blocks, num_kv_heads, 128] FP16 var
    device float*                    block_scores  [[buffer(3)]], // [num_kv_heads, score_stride]
    constant GlimmerBsaSelectParams& p             [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint GQA = 16u;
    constexpr uint D   = 128u;
    const uint n_middle = (p.local_start_block > p.sink_blocks) ? (p.local_start_block - p.sink_blocks) : 0u;
    const uint m_idx = tgid.x;
    const uint kv_h  = tgid.y;
    if (m_idx >= n_middle || kv_h >= p.num_kv_heads) {
        return;
    }

    const uint blk = p.sink_blocks + m_idx;
    const ulong k_off = (ulong(blk) * ulong(p.num_kv_heads) + ulong(kv_h)) * ulong(D) + ulong(lane) * 4ul;
    const float4 k4 = float4(*reinterpret_cast<const device half4*>(bsa_blk_k + k_off));
    const float4 v4 = (p.score_mode != 0u)
        ? float4(*reinterpret_cast<const device half4*>(bsa_blk_k_var + k_off))
        : float4(0.0f);
    const float cum_coeff = 0.5f * p.lambda * p.scale * p.scale;
    const float var_norm = (p.score_mode == 2u)
        ? metal::sqrt(metal::max(0.0f, metal::simd_sum((v4.x + v4.y) + (v4.z + v4.w))))
        : 0.0f;

    float sg_max = -3.402823466e+38f;
    for (uint t = 0u; t < p.T; ++t) {
        const ulong q_t_base = (ulong(t) * ulong(p.num_q_heads) + ulong(kv_h) * ulong(GQA)) * ulong(D);
        #pragma unroll
        for (uint rr = 0u; rr < 4u; ++rr) {
            const uint r = sg * 4u + rr;
            const float4 q4 = glimmer_load_bf4_f32(q + q_t_base + ulong(r) * ulong(D) + ulong(lane) * 4ul);
            const float dot_mu = metal::simd_sum(metal::dot(q4, k4));
            float score = p.scale * dot_mu;
            if (p.score_mode == 1u) {
                const float dot_var = metal::simd_sum(metal::dot(v4, q4 * q4));
                score = metal::fma(cum_coeff, dot_var, score);
            } else if (p.score_mode == 2u) {
                const float q_norm2 = metal::simd_sum(metal::dot(q4, q4));
                score = metal::fma(p.scale * var_norm, metal::sqrt(metal::max(0.0f, q_norm2)), score);
            }
            sg_max = metal::max(sg_max, score);
        }
    }

    threadgroup float s_max[4];
    if (lane == 0u) {
        s_max[sg] = sg_max;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u && lane == 0u) {
        const float best = metal::max(metal::max(s_max[0], s_max[1]), metal::max(s_max[2], s_max[3]));
        block_scores[ulong(kv_h) * ulong(p.score_stride) + ulong(m_idx)] = best;
    }
}

// 13c. glimmer_bsa_topk_blocks:
// Single-TG 256-thread 24-iteration binary-search threshold + deterministic strip compaction
// using ONLY 2 KB TG SRAM (`s_val[256] + s_cnt[256]`, Apple7-safe!), emitting strictly sorted
// `selected_blocks[kv_h, 0..total_sel]` (`sink + top_k + local`).
// Grid:  threadgroups = (1, num_kv_heads, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_bsa_topk_blocks(
    const device float*              block_scores    [[buffer(0)]], // [num_kv_heads, score_stride]
    device uint*                     selected_blocks [[buffer(1)]], // [num_kv_heads, sel_stride]
    constant GlimmerBsaSelectParams& p               [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint kv_h = tgid.y;
    if (kv_h >= p.num_kv_heads) {
        return;
    }

    // Strictly 2 KB TG SRAM (Apple7-safe!)
    threadgroup float s_val[256]; // 1,024 B
    threadgroup uint  s_cnt[256]; // 1,024 B

    const device float* scores = block_scores + ulong(kv_h) * ulong(p.score_stride);
    device uint* out_sel       = selected_blocks + ulong(kv_h) * ulong(p.sel_stride);

    const uint n_middle = (p.local_start_block > p.sink_blocks) ? (p.local_start_block - p.sink_blocks) : 0u;
    const uint k_sel    = metal::min(p.top_k_blocks, n_middle);
    const uint n_local  = (p.n_blocks > p.local_start_block) ? (p.n_blocks - p.local_start_block) : 0u;

    // Emit sink blocks [0 .. sink_blocks)
    for (uint i = tid; i < p.sink_blocks; i += 256u) {
        out_sel[i] = i;
    }
    // Emit local blocks [local_start_block .. n_blocks)
    for (uint i = tid; i < n_local; i += 256u) {
        out_sel[p.sink_blocks + k_sel + i] = p.local_start_block + i;
    }

    if (k_sel == 0u) {
        return;
    }
    if (k_sel >= n_middle) {
        for (uint i = tid; i < n_middle; i += 256u) {
            out_sel[p.sink_blocks + i] = p.sink_blocks + i;
        }
        return;
    }

    // Cache scores in 1 KB `s_val[256]` when `n_middle <= 256` (zero DRAM traffic for ctx <= 17.5K!)
    const bool cached = (n_middle <= 256u);
    float my_min =  3.402823466e+38f;
    float my_max = -3.402823466e+38f;
    if (cached) {
        float v = -3.402823466e+38f;
        if (tid < n_middle) {
            const float raw = scores[tid];
            v = glimmer_is_finite_f32(raw) ? raw : -3.402823466e+38f;
            my_min = v;
            my_max = v;
        }
        s_val[tid] = v;
    } else {
        for (uint i = tid; i < n_middle; i += 256u) {
            const float raw = scores[i];
            const float v = glimmer_is_finite_f32(raw) ? raw : -3.402823466e+38f;
            my_min = metal::min(my_min, v);
            my_max = metal::max(my_max, v);
        }
    }

    // Reduce global min & max via `s_cnt[0..15]` (preserves `s_val[256]`!)
    const float sg_min = metal::simd_min(my_min);
    const float sg_max = metal::simd_max(my_max);
    if (lane == 0u) {
        s_cnt[sg]      = as_type<uint>(sg_min);
        s_cnt[8u + sg] = as_type<uint>(sg_max);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float lo = as_type<float>(s_cnt[0]);
    float hi = as_type<float>(s_cnt[8]);
    #pragma unroll
    for (uint s = 1u; s < 8u; ++s) {
        lo = metal::min(lo, as_type<float>(s_cnt[s]));
        hi = metal::max(hi, as_type<float>(s_cnt[8u + s]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // 24-iteration binary search maintaining invariant:
    //   count(v >= lo) >= k_sel  AND  count(v > hi) < k_sel.
    for (uint iter = 0u; iter < 24u; ++iter) {
        const float mid = lo + 0.5f * (hi - lo);
        uint c = 0u;
        if (cached) {
            c = uint((tid < n_middle) && (s_val[tid] > mid));
        } else {
            for (uint i = tid; i < n_middle; i += 256u) {
                const float raw = scores[i];
                const float v = glimmer_is_finite_f32(raw) ? raw : -3.402823466e+38f;
                c += uint(v > mid);
            }
        }
        c = metal::simd_sum(c);
        if (lane == 0u) {
            s_cnt[sg] = c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tot = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            tot += s_cnt[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tot >= k_sel) {
            lo = mid;
        } else {
            hi = mid;
        }
    }

    // Count strictly-above-threshold elements `n_gt = count(v > hi)` (< k_sel)
    uint c_gt = 0u;
    if (cached) {
        c_gt = uint((tid < n_middle) && (s_val[tid] > hi));
    } else {
        for (uint i = tid; i < n_middle; i += 256u) {
            const float raw = scores[i];
            const float v = glimmer_is_finite_f32(raw) ? raw : -3.402823466e+38f;
            c_gt += uint(v > hi);
        }
    }
    c_gt = metal::simd_sum(c_gt);
    if (lane == 0u) {
        s_cnt[sg] = c_gt;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    uint n_gt = 0u;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        n_gt += s_cnt[s];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Deterministic ascending compaction in 256-element strips using `s_cnt[0..7]`
    uint out_cursor = p.sink_blocks;
    uint ties_left  = (k_sel > n_gt) ? (k_sel - n_gt) : 0u;

    for (uint base = 0u; base < n_middle; base += 256u) {
        const uint idx   = base + tid;
        const bool valid = (idx < n_middle);
        float v = -3.402823466e+38f;
        if (valid) {
            if (cached) {
                v = s_val[tid];
            } else {
                const float raw = scores[idx];
                v = glimmer_is_finite_f32(raw) ? raw : -3.402823466e+38f;
            }
        }
        const bool is_gt  = valid && (v > hi);
        const bool is_tie = valid && !is_gt && (v >= lo);

        // Exclusive prefix sum of `is_tie` across this 256-element strip
        const uint sg_tie_ex  = metal::simd_prefix_exclusive_sum(uint(is_tie));
        const uint sg_tie_tot = metal::simd_sum(uint(is_tie));
        if (lane == 0u) {
            s_cnt[sg] = sg_tie_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint tie_off = 0u;
        uint strip_ties = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (s < sg) {
                tie_off += s_cnt[s];
            }
            strip_ties += s_cnt[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tie_rank = tie_off + sg_tie_ex;
        const bool pick = is_gt || (is_tie && (tie_rank < ties_left));

        // Exclusive prefix sum of `pick` across this 256-element strip
        const uint sg_pk_ex  = metal::simd_prefix_exclusive_sum(uint(pick));
        const uint sg_pk_tot = metal::simd_sum(uint(pick));
        if (lane == 0u) {
            s_cnt[sg] = sg_pk_tot;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        uint pk_off = 0u;
        uint strip_picks = 0u;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) {
            if (s < sg) {
                pk_off += s_cnt[s];
            }
            strip_picks += s_cnt[s];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (pick) {
            out_sel[out_cursor + pk_off + sg_pk_ex] = p.sink_blocks + idx;
        }
        out_cursor += strip_picks;
        ties_left = (strip_ties < ties_left) ? (ties_left - strip_ties) : 0u;
    }
}

// 13d. glimmer_attn_global_bsa_splitk_part:
// Sparse Split-K attention kernel for global NoPE layers (`window == 0`), iterating ONLY
// over `selected_blocks[kv_h, sb_lo..sb_hi]` (supports Q8 `kv_fmt == 0` and K8V4 `kv_fmt == 1`).
// Reuses existing `glimmer_gqa_attn_gated_p2` UNCHANGED when `splits > 1`!
// Grid:  threadgroups = (1, num_kv_heads, T * splits), threadsPerThreadgroup = (32, 4, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_attn_global_bsa_splitk_part(
    const device bfloat*            q               [[buffer(0)]],  // [T, num_q_heads, 128]
    const device char*              k_q             [[buffer(1)]],  // [num_kv_heads, k_cap, 128]
    const device half*              k_s             [[buffer(2)]],  // [num_kv_heads, k_cap, 4]
    const device uchar*             v_q             [[buffer(3)]],  // Q8: char[n_kv,k_cap,128], K8V4: uchar[n_kv,k_cap,64]
    const device half*              v_s             [[buffer(4)]],  // [num_kv_heads, k_cap, 4]
    const device bfloat*            gate            [[buffer(5)]],  // [T, num_q_heads, 128]
    const device uint*              selected_blocks [[buffer(6)]],  // [num_kv_heads, total_sel]
    device bfloat*                  out_direct      [[buffer(7)]],  // [T, num_q_heads, 128] (when splits == 1)
    device float*                   part_o          [[buffer(8)]],  // [num_q_heads, T, splits, 128]
    device float*                   part_m          [[buffer(9)]],  // [num_q_heads, T, splits]
    device float*                   part_l          [[buffer(10)]], // [num_q_heads, T, splits]
    constant GlimmerBsaAttnParams&  p               [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint GQA    = 16u;
    constexpr uint D      = 128u;
    constexpr uint D_PAD  = 136u;
    constexpr uint BK     = 16u;
    constexpr uint BLK_SZ = 64u;
    constexpr float LOG2E = 1.4426950408889634f;
    constexpr float LN2   = 0.6931471805599453f;

    const uint kv_h  = tgid.y;
    const uint q_sp  = tgid.z;
    const uint q_idx = q_sp / p.splits;
    const uint sp    = q_sp % p.splits;
    if (kv_h >= p.num_kv_heads || q_idx >= p.T) {
        return;
    }

    const uint tid  = sg * 32u + lane;
    const uint sg_q = sg >> 1;
    const uint sg_d = sg & 1u;

    alignas(16) threadgroup union {
        struct {
            alignas(16) half  kv_s[16 * D_PAD];
            alignas(16) float s_sg[4 * 8 * BK];
            alignas(16) half  p_s[GQA * BK];
            alignas(16) float diag_m[2 * 64];
            alignas(16) half  s_qs[BK * 4];
            alignas(8)  uchar row_rs[GQA];
        } loop;
        alignas(16) float out_s[GQA * D];
    } smem;
    threadgroup half*  kv_s   = smem.loop.kv_s;
    threadgroup float* s_sg   = smem.loop.s_sg;
    threadgroup half*  p_s    = smem.loop.p_s;
    threadgroup float* diag_m = smem.loop.diag_m;
    threadgroup half*  s_qs   = smem.loop.s_qs;
    threadgroup uchar* row_rs = smem.loop.row_rs;
    threadgroup float* out_s  = smem.out_s;
    threadgroup float row_m[GQA];
    threadgroup float row_l[GQA];
    const bool use_sqs = (p.use_sqs != 0u);
    const bool is_k8v4 = (p.kv_fmt == 1u);

    diag_m[tid] = 0.0f;
    if (tid < GQA) {
        row_m[tid]  = -3.402823466e+38f;
        row_l[tid]  = 0.0f;
        row_rs[tid] = 0u;
    }

    // Load all 16 Q heads for (q_idx, kv_h) into kv_s[16, D_PAD]
    const ulong q_group_base = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(kv_h) * ulong(GQA)) * ulong(D);
    {
        const uint q_row = tid >> 3;
        const uint q_ch  = tid & 7u;
        const device bfloat* qsrc = q + q_group_base + ulong(q_row) * ulong(D) + ulong(q_ch) * 16ul;
        threadgroup half4* qdst4 = reinterpret_cast<threadgroup half4*>(kv_s + q_row * D_PAD + q_ch * 16u);
        qdst4[0] = glimmer_load_bf4_h4(qsrc + 0u);
        qdst4[1] = glimmer_load_bf4_h4(qsrc + 4u);
        qdst4[2] = glimmer_load_bf4_h4(qsrc + 8u);
        qdst4[3] = glimmer_load_bf4_h4(qsrc + 12u);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8  q_mat[8];
    simdgroup_float8x8 o_mat[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_load(q_mat[c], kv_s + (sg_q * 8u) * D_PAD + sg_d * 64u + uint(c) * 8u, ulong(D_PAD));
        o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint j_end = p.pos0 + q_idx + 1u;
    const uint q_anc_mask = (p.is_tree != 0u)
        ? ((p.tree_anc_mask[q_idx >> 1] >> ((q_idx & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;

    // Balanced Split-K partition over `selected_blocks[kv_h, 0..total_sel)`
    const uint base_b  = p.total_sel / p.splits;
    const uint extra_b = p.total_sel % p.splits;
    const uint sb_lo   = sp * base_b + metal::min(sp, extra_b);
    const uint sb_hi   = sb_lo + base_b + ((sp < extra_b) ? 1u : 0u);

    const device uint* sel_head = selected_blocks + ulong(kv_h) * ulong(p.total_sel);
    const device char* kq_head  = k_q + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half* ks_head  = k_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;
    const device char* vq8_head = reinterpret_cast<const device char*>(v_q) + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device uchar* vq4_head = v_q + ulong(kv_h) * ulong(p.k_cap) * 64ul;
    const device half* vs_head  = v_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;

    const uint u_tok = tid >> 3;
    const uint u_ch  = tid & 7u;
    const uint u_grp = u_ch >> 1;
    threadgroup half4* u_dst4 = reinterpret_cast<threadgroup half4*>(kv_s + u_tok * D_PAD + u_ch * 16u);

    const uint sm_rl = tid >> 4;
    const uint sm_t  = tid & 15u;
    const float scale_log2 = p.scale * LOG2E;

    for (uint bi = sb_lo; bi < sb_hi; ++bi) {
        const uint blk = sel_head[bi];
        const uint blk_start = blk * BLK_SZ;
        if (blk_start >= j_end) {
            continue;
        }
        const uint blk_end = metal::min(blk_start + BLK_SZ, j_end);

        for (uint k0 = blk_start; k0 < blk_end; k0 += BK) {
            const uint n_valid = metal::min(BK, blk_end - k0);
            const bool u_valid = (u_tok < n_valid);
            const uint u_slot  = k0 + u_tok;

            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (use_sqs) {
                if (u_valid && u_ch < 4u) {
                    s_qs[u_tok * 4u + u_ch] = ks_head[u_slot * 4u + u_ch];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (u_valid) {
                const half4 sk4 = use_sqs
                    ? half4(s_qs[u_tok * 4u + u_grp])
                    : half4(ks_head[u_slot * 4u + u_grp]);
                const uint4 qv = *reinterpret_cast<const device uint4*>(
                    kq_head + ulong(u_slot) * ulong(D) + ulong(u_ch) * 16ul);
                u_dst4[0] = half4(as_type<char4>(qv.x)) * sk4;
                u_dst4[1] = half4(as_type<char4>(qv.y)) * sk4;
                u_dst4[2] = half4(as_type<char4>(qv.z)) * sk4;
                u_dst4[3] = half4(as_type<char4>(qv.w)) * sk4;
            } else {
                u_dst4[0] = half4(0.0h);
                u_dst4[1] = half4(0.0h);
                u_dst4[2] = half4(0.0h);
                u_dst4[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                simdgroup_half8x8 k0_m, k1_m;
                simdgroup_load(k0_m, kv_s + sg_d * 64u + uint(c) * 8u, ulong(D_PAD), ulong2(0, 0), true);
                simdgroup_load(k1_m, kv_s + 8u * D_PAD + sg_d * 64u + uint(c) * 8u, ulong(D_PAD), ulong2(0, 0), true);
                simdgroup_multiply_accumulate(s0, q_mat[c], k0_m, s0);
                simdgroup_multiply_accumulate(s1, q_mat[c], k1_m, s1);
            }
            simdgroup_store(s0, s_sg + sg * 128u, ulong(BK));
            simdgroup_store(s1, s_sg + sg * 128u + 8u, ulong(BK));
            threadgroup_barrier(mem_flags::mem_threadgroup);

            bool sm_valid = (sm_t < n_valid);
            if (sm_valid && p.is_tree != 0u) {
                const uint k_abs = k0 + sm_t;
                if (k_abs >= p.pos0) {
                    const uint node_j = k_abs - p.pos0;
                    sm_valid = ((q_anc_mask >> node_j) & 1u) != 0u;
                }
            }
            #pragma unroll
            for (uint rq = 0u; rq < 2u; ++rq) {
                const uint r = rq * 8u + sm_rl;
                const uint idx = sm_rl * BK + sm_t;
                const float sc = sm_valid
                    ? ((s_sg[(rq * 2u) * 128u + idx] + s_sg[(rq * 2u + 1u) * 128u + idx]) * scale_log2)
                    : -3.402823466e+38f;

                float tmax = sc;
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(8)));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(4)));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
                tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));

                const float old_l = row_l[r];
                const float old_m = row_m[r];
                const bool first  = (old_l == 0.0f);
                const bool grew   = !first && (tmax > old_m);
                const float new_m = (first || grew) ? tmax : old_m;
                const float pv    = sm_valid ? metal::exp2(sc - new_m) : 0.0f;
                const half  ph    = half(pv);

                float tsum = float(ph);
                tsum += metal::simd_shuffle_xor(tsum, ushort(8));
                tsum += metal::simd_shuffle_xor(tsum, ushort(4));
                tsum += metal::simd_shuffle_xor(tsum, ushort(2));
                tsum += metal::simd_shuffle_xor(tsum, ushort(1));

                p_s[r * BK + sm_t] = ph;
                if (sm_t == 0u) {
                    if (first) {
                        row_rs[r] = uchar(0u);
                        diag_m[rq * 64u + sm_rl * 8u + sm_rl] = 0.0f;
                        row_m[r] = new_m;
                        row_l[r] = tsum;
                    } else if (grew) {
                        const float alpha = metal::exp2(old_m - new_m);
                        row_rs[r] = uchar(1u);
                        diag_m[rq * 64u + sm_rl * 8u + sm_rl] = alpha;
                        row_m[r] = new_m;
                        row_l[r] = old_l * alpha + tsum;
                    } else {
                        row_rs[r] = uchar(0u);
                        diag_m[rq * 64u + sm_rl * 8u + sm_rl] = 1.0f;
                        row_l[r] = old_l + tsum;
                    }
                }
            }

            if (use_sqs) {
                if (u_valid && u_ch < 4u) {
                    s_qs[u_tok * 4u + u_ch] = vs_head[u_slot * 4u + u_ch];
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
            if (u_valid) {
                const half4 sv4 = use_sqs
                    ? half4(s_qs[u_tok * 4u + u_grp])
                    : half4(vs_head[u_slot * 4u + u_grp]);
                if (is_k8v4) {
                    const uint2 pv = *reinterpret_cast<const device uint2*>(
                        vq4_head + ulong(u_slot) * 64ul + ulong(u_ch) * 8ul);
                    u_dst4[0] = glimmer_unpack_v4_lo4(pv.x, sv4);
                    u_dst4[1] = glimmer_unpack_v4_hi4(pv.x, sv4);
                    u_dst4[2] = glimmer_unpack_v4_lo4(pv.y, sv4);
                    u_dst4[3] = glimmer_unpack_v4_hi4(pv.y, sv4);
                } else {
                    const uint4 qv = *reinterpret_cast<const device uint4*>(
                        vq8_head + ulong(u_slot) * ulong(D) + ulong(u_ch) * 16ul);
                    u_dst4[0] = half4(as_type<char4>(qv.x)) * sv4;
                    u_dst4[1] = half4(as_type<char4>(qv.y)) * sv4;
                    u_dst4[2] = half4(as_type<char4>(qv.z)) * sv4;
                    u_dst4[3] = half4(as_type<char4>(qv.w)) * sv4;
                }
            } else {
                u_dst4[0] = half4(0.0h);
                u_dst4[1] = half4(0.0h);
                u_dst4[2] = half4(0.0h);
                u_dst4[3] = half4(0.0h);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            simdgroup_half8x8 p0, p1;
            simdgroup_load(p0, p_s + sg_q * 128u, ulong(BK));
            simdgroup_load(p1, p_s + sg_q * 128u + 8u, ulong(BK));
            const ulong rs_mask = reinterpret_cast<const threadgroup ulong*>(row_rs)[sg_q];
            glimmer_pv_accum_bk16<0u>(o_mat, kv_s, p0, p1, rs_mask, diag_m, sg_q, sg_d);
        }
    }

    threadgroup_barrier(mem_flags::mem_threadgroup);
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_store(o_mat[c], out_s + (sg_q * 8u) * D + sg_d * 64u + uint(c) * 8u, ulong(D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.splits == 1u) {
        for (uint r = 0u; r < GQA; ++r) {
            const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
            const uint q_h = kv_h * GQA + r;
            const ulong out_base = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h)) * ulong(D);
            float val = out_s[r * D + tid] * inv_l;
            if (p.has_gate != 0u) {
                val *= glimmer_sigmoid_f32(float(gate[out_base + ulong(tid)]));
            }
            out_direct[out_base + ulong(tid)] = bfloat(val);
        }
    } else {
        for (uint r = 0u; r < GQA; ++r) {
            const uint q_h = kv_h * GQA + r;
            const ulong slot = (ulong(q_h) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
            part_o[slot * ulong(D) + ulong(tid)] = out_s[r * D + tid];
        }
        if (tid < GQA) {
            const uint q_h = kv_h * GQA + tid;
            const ulong slot = (ulong(q_h) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
            part_m[slot] = (row_l[tid] > 0.0f) ? (row_m[tid] * LN2) : -3.402823466e+38f;
            part_l[slot] = row_l[tid];
        }
    }
}

// 13e. glimmer_attn_global_bsa_splitk_part_tq4:
// Sparse Split-K attention kernel for global NoPE layers with TQ4 KV cache.
// Reuses existing `glimmer_gqa_attn_gated_p2` UNCHANGED when `splits > 1`!
// Grid:  threadgroups = (1, num_kv_heads, T * splits), threadsPerThreadgroup = (32, 8, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_attn_global_bsa_splitk_part_tq4(
    const device bfloat*            q               [[buffer(0)]],  // [T, num_q_heads, 128]
    const device uchar*             k_codes         [[buffer(1)]],  // [num_kv_heads, k_cap, 64]
    const device half*              k_scales        [[buffer(2)]],  // [num_kv_heads, k_cap, 2]
    const device uchar*             v_codes         [[buffer(3)]],  // [num_kv_heads, k_cap, 64]
    const device half*              v_scales        [[buffer(4)]],  // [num_kv_heads, k_cap, 2]
    const device bfloat*            gate            [[buffer(5)]],  // [T, num_q_heads, 128]
    const device uint*              selected_blocks [[buffer(6)]],  // [num_kv_heads, total_sel]
    device bfloat*                  out_direct      [[buffer(7)]],  // [T, num_q_heads, 128]
    device float*                   part_o          [[buffer(8)]],  // [num_q_heads, T, splits, 128]
    device float*                   part_m          [[buffer(9)]],  // [num_q_heads, T, splits]
    device float*                   part_l          [[buffer(10)]], // [num_q_heads, T, splits]
    constant GlimmerBsaAttnParams&  p               [[buffer(11)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint GQA        = 16u;
    constexpr uint D          = 128u;
    constexpr uint NB         = 2u;
    constexpr uint C_TOK      = 64u;
    constexpr uint STAGE_TOKS = 32u;
    constexpr uint U4_PER_TOK = 4u;
    constexpr uint BLK_SZ     = 64u;
    constexpr float LOG2E     = 1.4426950408889634f;
    constexpr float LN2       = 0.6931471805599453f;

    const uint kv_h  = tgid.y;
    const uint q_sp  = tgid.z;
    const uint q_idx = q_sp / p.splits;
    const uint sp    = q_sp % p.splits;
    if (kv_h >= p.num_kv_heads || q_idx >= p.T) {
        return;
    }

    const uint tid = sg * 32u + lane;
    const uint q_h0 = kv_h * GQA + sg * 2u;
    const uint q_h1 = q_h0 + 1u;

    threadgroup uint4 kc_u4[STAGE_TOKS * U4_PER_TOK];
    threadgroup uint4 vc_u4[STAGE_TOKS * U4_PER_TOK];
    threadgroup half  ks[STAGE_TOKS * NB];
    threadgroup half  vs[STAGE_TOKS * NB];
    threadgroup uchar* kc = reinterpret_cast<threadgroup uchar*>(kc_u4);
    threadgroup uchar* vc = reinterpret_cast<threadgroup uchar*>(vc_u4);

    const device bfloat* qp0 = q + (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h0)) * ulong(D);
    const device bfloat* qp1 = q + (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h1)) * ulong(D);
    float qa0[NB], qb0[NB], qa1[NB], qb1[NB];
    float acca0[NB], accb0[NB], acca1[NB], accb1[NB];
    #pragma unroll
    for (uint b = 0u; b < NB; ++b) {
        const uint g0 = b * 64u + lane * 2u;
        const float sg0 = glimmer_tq4_sign(g0);
        const float sg1 = glimmer_tq4_sign(g0 + 1u);
        qa0[b] = float(qp0[g0])      * sg0;
        qb0[b] = float(qp0[g0 + 1u]) * sg1;
        glimmer_fwht_64_scaled(qa0[b], qb0[b], lane);
        qa1[b] = float(qp1[g0])      * sg0;
        qb1[b] = float(qp1[g0 + 1u]) * sg1;
        glimmer_fwht_64_scaled(qa1[b], qb1[b], lane);
        acca0[b] = 0.0f; accb0[b] = 0.0f;
        acca1[b] = 0.0f; accb1[b] = 0.0f;
    }
    float m0 = -1.0e20f, l0 = 0.0f;
    float m1 = -1.0e20f, l1 = 0.0f;

    const uint j_end = p.pos0 + q_idx + 1u;
    const uint q_anc_mask = (p.is_tree != 0u)
        ? ((p.tree_anc_mask[q_idx >> 1] >> ((q_idx & 1u) * 16u)) & 0xFFFFu)
        : 0xFFFFu;

    const uint base_b  = p.total_sel / p.splits;
    const uint extra_b = p.total_sel % p.splits;
    const uint sb_lo   = sp * base_b + metal::min(sp, extra_b);
    const uint sb_hi   = sb_lo + base_b + ((sp < extra_b) ? 1u : 0u);

    const device uint*  sel_head = selected_blocks + ulong(kv_h) * ulong(p.total_sel);
    const device uchar* kc_head  = k_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK);
    const device half*  ks_head  = k_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB);
    const device uchar* vc_head  = v_codes  + ulong(kv_h) * ulong(p.k_cap) * ulong(C_TOK);
    const device half*  vs_head  = v_scales + ulong(kv_h) * ulong(p.k_cap) * ulong(NB);

    const float scale_log2 = p.scale * LOG2E;
    const bool is_v_loader = (tid >= 128u);
    const uint l_idx = is_v_loader ? (tid - 128u) : tid;
    const uint l_tok = l_idx >> 2;
    const uint l_w4  = l_idx & 3u;

    for (uint bi = sb_lo; bi < sb_hi; ++bi) {
        const uint blk = sel_head[bi];
        const uint blk_start = blk * BLK_SZ;
        if (blk_start >= j_end) {
            continue;
        }
        const uint blk_end = metal::min(blk_start + BLK_SZ, j_end);

        for (uint k0 = blk_start; k0 < blk_end; k0 += STAGE_TOKS) {
            const uint n_valid = metal::min(STAGE_TOKS, blk_end - k0);
            if (l_tok < n_valid) {
                const ulong u_slot = ulong(k0 + l_tok);
                if (!is_v_loader) {
                    kc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                        kc_head + u_slot * ulong(C_TOK) + ulong(l_w4) * 16ul);
                    if (l_w4 < NB) {
                        ks[l_tok * NB + l_w4] = ks_head[u_slot * ulong(NB) + ulong(l_w4)];
                    }
                } else {
                    vc_u4[l_idx] = *reinterpret_cast<const device uint4*>(
                        vc_head + u_slot * ulong(C_TOK) + ulong(l_w4) * 16ul);
                    if (l_w4 < NB) {
                        vs[l_tok * NB + l_w4] = vs_head[u_slot * ulong(NB) + ulong(l_w4)];
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            const uint prefix_end = (p.is_tree != 0u) ? metal::clamp(p.pos0, k0, k0 + n_valid) : (k0 + n_valid);
            const uint n_prefix = prefix_end - k0;
            uint t = 0u;
            for (; t + 4u <= n_prefix; t += 4u) {
                glimmer_tq4_accum4_2h(
                    kc, ks, vc, vs, t, lane, scale_log2,
                    qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                    m0, l0, m1, l1);
            }
            for (; t < n_prefix; ++t) {
                glimmer_tq4_accum1_2h(
                    kc, ks, vc, vs, t, lane, scale_log2,
                    qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                    m0, l0, m1, l1);
            }
            for (; t < n_valid; ++t) {
                const uint node_j = (k0 + t) - p.pos0;
                if (((q_anc_mask >> node_j) & 1u) == 0u) {
                    continue;
                }
                glimmer_tq4_accum1_2h(
                    kc, ks, vc, vs, t, lane, scale_log2,
                    qa0, qb0, qa1, qb1, acca0, accb0, acca1, accb1,
                    m0, l0, m1, l1);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    if (p.splits == 1u) {
        const float inv_l0 = (l0 > 0.0f) ? (1.0f / l0) : 0.0f;
        const float inv_l1 = (l1 > 0.0f) ? (1.0f / l1) : 0.0f;
        const ulong out_base0 = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h0)) * ulong(D);
        const ulong out_base1 = (ulong(q_idx) * ulong(p.num_q_heads) + ulong(q_h1)) * ulong(D);
        #pragma unroll
        for (uint b = 0u; b < NB; ++b) {
            const uint g0 = b * 64u + lane * 2u;
            const float sg0 = glimmer_tq4_sign(g0);
            const float sg1 = glimmer_tq4_sign(g0 + 1u);

            float a0 = acca0[b] * inv_l0;
            float b0 = accb0[b] * inv_l0;
            glimmer_fwht_64_scaled(a0, b0, lane);
            float oa0 = a0 * sg0;
            float ob0 = b0 * sg1;
            if (p.has_gate != 0u) {
                oa0 *= glimmer_sigmoid_f32(float(gate[out_base0 + ulong(g0)]));
                ob0 *= glimmer_sigmoid_f32(float(gate[out_base0 + ulong(g0 + 1u)]));
            }
            out_direct[out_base0 + ulong(g0)]      = bfloat(oa0);
            out_direct[out_base0 + ulong(g0 + 1u)] = bfloat(ob0);

            float a1 = acca1[b] * inv_l1;
            float b1 = accb1[b] * inv_l1;
            glimmer_fwht_64_scaled(a1, b1, lane);
            float oa1 = a1 * sg0;
            float ob1 = b1 * sg1;
            if (p.has_gate != 0u) {
                oa1 *= glimmer_sigmoid_f32(float(gate[out_base1 + ulong(g0)]));
                ob1 *= glimmer_sigmoid_f32(float(gate[out_base1 + ulong(g0 + 1u)]));
            }
            out_direct[out_base1 + ulong(g0)]      = bfloat(oa1);
            out_direct[out_base1 + ulong(g0 + 1u)] = bfloat(ob1);
        }
    } else {
        const ulong slot0 = (ulong(q_h0) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
        const ulong slot1 = (ulong(q_h1) * ulong(p.T) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
        device float* po0 = part_o + slot0 * ulong(D);
        device float* po1 = part_o + slot1 * ulong(D);
        #pragma unroll
        for (uint b = 0u; b < NB; ++b) {
            const uint g0 = b * 64u + lane * 2u;
            const float sg0 = glimmer_tq4_sign(g0);
            const float sg1 = glimmer_tq4_sign(g0 + 1u);

            float a0 = acca0[b];
            float b0 = accb0[b];
            glimmer_fwht_64_scaled(a0, b0, lane);
            po0[g0]      = a0 * sg0;
            po0[g0 + 1u] = b0 * sg1;

            float a1 = acca1[b];
            float b1 = accb1[b];
            glimmer_fwht_64_scaled(a1, b1, lane);
            po1[g0]      = a1 * sg0;
            po1[g0 + 1u] = b1 * sg1;
        }
        if (lane == 0u) {
            part_m[slot0] = (l0 > 0.0f) ? (m0 * LN2) : -3.402823466e+38f;
            part_l[slot0] = l0;
            part_m[slot1] = (l1 > 0.0f) ? (m1 * LN2) : -3.402823466e+38f;
            part_l[slot1] = l1;
        }
    }
}

// =============================================================================
// 14. Pre-Speech Immune Gate (`jacksonjp0311-gif/phase-attn`, `GLIMMER_IMMUNE_GATE=1`)
//     Computes per-Q-head exact natural log-sum-exp over archive `[0 .. archive_end)`
//     and frontier `[archive_end .. seq_len)` on global NoPE layer 39 before Token 0,
//     writing `out_lse[0..num_q_heads)` (archive) and `out_lse[num_q_heads..2*num_q_heads)`
//     (frontier) so host computes `df = mean_h(LSE_archive[h]) - mean_h(LSE_frontier[h])`
//     with 0 extra syncs (reusing prefill's Token 0 wait) and 0% overhead when off!
// =============================================================================

struct GlimmerImmuneGateParams {
    uint  q_row;        // query row index in q_buf (typically T - 1)
    uint  seq_len;      // total valid keys [0 .. seq_len)
    uint  archive_end;  // boundary: archive = [0 .. archive_end), frontier = [archive_end .. seq_len)
    uint  k_cap;        // KV cache capacity per kv_head
    uint  num_q_heads;  // 32
    uint  num_kv_heads; // 2
    uint  kv_fmt;       // 0 = Q8/K8V4, 1 = TQ4, 2 = FP16
    float scale;        // 1.0f / sqrt(128.0f)
};

static inline void glimmer_lse_update(thread float& m, thread float& l, float s) {
    if (l == 0.0f) {
        m = s;
        l = 1.0f;
    } else if (s > m) {
        l = metal::fma(l, metal::precise::exp(m - s), 1.0f);
        m = s;
    } else {
        l += metal::precise::exp(s - m);
    }
}

// Grid:  threadgroups = (1, num_kv_heads, 1), threadsPerThreadgroup = (32, 8, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void glimmer_immune_gate_lse(
    const device bfloat*             q       [[buffer(0)]], // [T, num_q_heads, 128]
    const device uchar*              k_data  [[buffer(1)]], // Q8/K8V4 char, TQ4 uchar, or FP16 half
    const device half*               k_s     [[buffer(2)]], // Q8/K8V4 half[n_kv,k_cap,4], TQ4 half[n_kv,k_cap,2]
    device float*                    out_lse [[buffer(3)]], // [2, num_q_heads]: [0..n_q) archive, [n_q..2*n_q) frontier
    constant GlimmerImmuneGateParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint D  = 128u;
    constexpr uint BK = 8u;

    const uint kv_h = tgid.y;
    if (kv_h >= p.num_kv_heads || p.num_kv_heads == 0u) {
        return;
    }
    const uint gqa = p.num_q_heads / p.num_kv_heads;
    const uint r0 = sg * 2u;
    const uint r1 = r0 + 1u;
    const bool has_r0 = (r0 < gqa);
    const bool has_r1 = (r1 < gqa);

    const ulong q_row_base = (ulong(p.q_row) * ulong(p.num_q_heads) + ulong(kv_h) * ulong(gqa)) * ulong(D);

    float4 q0 = float4(0.0f);
    float4 q1 = float4(0.0f);
    if (p.kv_fmt == 1u) {
        // Pre-rotate Q into TQ4 block-64 WHT space ONCE so inner dot loop is identical to Q8/FP16!
        const uint g0 = lane * 2u;
        const uint g1 = 64u + g0;
        const float sg00 = glimmer_tq4_sign(g0);
        const float sg01 = glimmer_tq4_sign(g0 + 1u);
        const float sg10 = glimmer_tq4_sign(g1);
        const float sg11 = glimmer_tq4_sign(g1 + 1u);
        if (has_r0) {
            const ulong qb = q_row_base + ulong(r0) * ulong(D);
            float a0 = float(q[qb + ulong(g0)])      * sg00;
            float b0 = float(q[qb + ulong(g0 + 1u)]) * sg01;
            float a1 = float(q[qb + ulong(g1)])      * sg10;
            float b1 = float(q[qb + ulong(g1 + 1u)]) * sg11;
            glimmer_fwht_64_scaled(a0, b0, lane);
            glimmer_fwht_64_scaled(a1, b1, lane);
            q0 = float4(a0, b0, a1, b1);
        }
        if (has_r1) {
            const ulong qb = q_row_base + ulong(r1) * ulong(D);
            float a0 = float(q[qb + ulong(g0)])      * sg00;
            float b0 = float(q[qb + ulong(g0 + 1u)]) * sg01;
            float a1 = float(q[qb + ulong(g1)])      * sg10;
            float b1 = float(q[qb + ulong(g1 + 1u)]) * sg11;
            glimmer_fwht_64_scaled(a0, b0, lane);
            glimmer_fwht_64_scaled(a1, b1, lane);
            q1 = float4(a0, b0, a1, b1);
        }
    } else {
        if (has_r0) {
            q0 = glimmer_load_bf4_f32(q + q_row_base + ulong(r0) * ulong(D) + ulong(lane) * 4ul);
        }
        if (has_r1) {
            q1 = glimmer_load_bf4_f32(q + q_row_base + ulong(r1) * ulong(D) + ulong(lane) * 4ul);
        }
    }

    float m_arch0 = -3.402823466e+38f, l_arch0 = 0.0f;
    float m_arch1 = -3.402823466e+38f, l_arch1 = 0.0f;
    float m_fron0 = -3.402823466e+38f, l_fron0 = 0.0f;
    float m_fron1 = -3.402823466e+38f, l_fron1 = 0.0f;

    // 4 KB TG SRAM cooperative K tile: 8 simdgroups load 8 tokens x 128 FP32 dims in parallel
    alignas(16) threadgroup float s_k[BK * D];

    const device char*  kq_head = reinterpret_cast<const device char*>(k_data) + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const device half*  ks4_head = k_s + ulong(kv_h) * ulong(p.k_cap) * 4ul;
    const device uchar* kt_head = k_data + ulong(kv_h) * ulong(p.k_cap) * 64ul;
    const device half*  ks2_head = k_s + ulong(kv_h) * ulong(p.k_cap) * 2ul;
    const device half*  kh_head = reinterpret_cast<const device half*>(k_data) + ulong(kv_h) * ulong(p.k_cap) * ulong(D);
    const uint grp = lane >> 3;
    const uint d4  = lane * 4u;

    for (uint t0 = 0u; t0 < p.seq_len; t0 += BK) {
        const uint k_tok = t0 + sg;
        if (k_tok < p.seq_len) {
            float4 kf;
            if (p.kv_fmt == 0u) {
                const float sc = float(ks4_head[ulong(k_tok) * 4ul + ulong(grp)]);
                const char4 c4 = *reinterpret_cast<const device char4*>(kq_head + ulong(k_tok) * ulong(D) + ulong(d4));
                kf = float4(c4) * sc;
            } else if (p.kv_fmt == 1u) {
                const uchar c0 = kt_head[ulong(k_tok) * 64ul + ulong(lane)];
                const uchar c1 = kt_head[ulong(k_tok) * 64ul + 32ul + ulong(lane)];
                const float s0 = float(ks2_head[ulong(k_tok) * 2ul + 0ul]);
                const float s1 = float(ks2_head[ulong(k_tok) * 2ul + 1ul]);
                kf = float4(
                    kTq4Centroids[c0 & 0x0Fu] * s0,
                    kTq4Centroids[c0 >> 4]    * s0,
                    kTq4Centroids[c1 & 0x0Fu] * s1,
                    kTq4Centroids[c1 >> 4]    * s1);
            } else {
                kf = float4(*reinterpret_cast<const device half4*>(kh_head + ulong(k_tok) * ulong(D) + ulong(d4)));
            }
            *reinterpret_cast<threadgroup float4*>(s_k + sg * D + d4) = kf;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint n_valid = metal::min(BK, p.seq_len - t0);
        for (uint u = 0u; u < n_valid; ++u) {
            const float4 kv = *reinterpret_cast<const threadgroup float4*>(s_k + u * D + d4);
            const uint pos = t0 + u;
            const bool is_arch = (pos < p.archive_end);
            if (has_r0) {
                const float s0 = metal::simd_sum(metal::dot(q0, kv)) * p.scale;
                if (is_arch) {
                    glimmer_lse_update(m_arch0, l_arch0, s0);
                } else {
                    glimmer_lse_update(m_fron0, l_fron0, s0);
                }
            }
            if (has_r1) {
                const float s1 = metal::simd_sum(metal::dot(q1, kv)) * p.scale;
                if (is_arch) {
                    glimmer_lse_update(m_arch1, l_arch1, s1);
                } else {
                    glimmer_lse_update(m_fron1, l_fron1, s1);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (lane == 0u) {
        if (has_r0) {
            const uint h0 = kv_h * gqa + r0;
            out_lse[h0]                  = (l_arch0 > 0.0f) ? (m_arch0 + metal::precise::log(l_arch0)) : -3.402823466e+38f;
            out_lse[p.num_q_heads + h0]  = (l_fron0 > 0.0f) ? (m_fron0 + metal::precise::log(l_fron0)) : -3.402823466e+38f;
        }
        if (has_r1) {
            const uint h1 = kv_h * gqa + r1;
            out_lse[h1]                  = (l_arch1 > 0.0f) ? (m_arch1 + metal::precise::log(l_arch1)) : -3.402823466e+38f;
            out_lse[p.num_q_heads + h1]  = (l_fron1 > 0.0f) ? (m_fron1 + metal::precise::log(l_fron1)) : -3.402823466e+38f;
        }
    }
}

// =============================================================================
// 15. PhaseWeight H64+Stein (`GGML_TYPE_PHASE_Q3 = 44`, 26 B / 64 weights = 3.25 bpw)
//     (`jacksonjp0311-gif/phase-attn`, MIT / Apache-2.0):
//     - Block layout (26 bytes, 2-byte aligned):
//         bytes[0..2]:   half  d       (block scale)
//         bytes[2..18]:  uchar ql[16]  (64 x 2-bit low codes)
//         bytes[18..26]: uchar qh[8]   (64 x 1-bit high codes)
//         code[j] = ((ql[j>>2] >> ((j&3)<<1)) & 3) | (((qh[j>>3] >> (j&7)) & 1) << 2)
//         w[j] = d * kPhaseQ3Levels[code[j]]
//     - Kernels:
//       1) `glimmer_fwht_64_rows_bf16`: exact 1/8 Sylvester H64 across [T, K] BF16 (in-place safe!)
//       2) `glimmer_phase_q3_gemv_t1`: T=1 zero-barrier 2-SG GEMV (16 rows/TG, 0 TG SRAM)
//       3) `glimmer_phase_q3_gemv_smallb`: T=2..16 single-SG MMA GEMV (BN=32, BK=32, 3.45 KB SRAM)
//       4) `glimmer_phase_q3_gemm_prefill`: T>16 4-SG warp-specialized MMA GEMM (BM=64, BN=32, BK=32)
// =============================================================================

constant float kPhaseQ3Levels[8] = {
    -2.1519457f, -1.3439092f, -0.7560052f, -0.2450942f,
     0.2450942f,  0.7560052f,  1.3439092f,  2.1519457f
};

constant half kPhaseQ3LevelsH[8] = {
    half(-2.1519457f), half(-1.3439092f), half(-0.7560052f), half(-0.2450942f),
    half( 0.2450942f), half( 0.7560052f), half( 1.3439092f), half( 2.1519457f)
};

struct GlimmerFwht64Params {
    uint T;
    uint K;
    uint x_stride;
    uint y_stride;
};

struct GlimmerPhaseQ3Params {
    uint  M;           // output rows
    uint  N;           // input cols (must be a multiple of 64)
    uint  B;           // batch / tokens
    uint  out_f32;     // 0 = bfloat output, 1 = float output (lm_head)
    float logit_scale; // applied when out_f32 != 0 && logit_scale != 0 && != 1
    float softcap;     // applied when out_f32 != 0 && softcap > 0
    uint  y_stride;    // optional output row stride (0 -> M)
    uint  trim_prefill;// bit 0: partial prefill tile trimming
};

static inline float glimmer_phase_q3_post(float val, float logit_scale, float softcap) {
    if (logit_scale != 0.0f && logit_scale != 1.0f) {
        val *= logit_scale;
    }
    if (softcap > 0.0f) {
        val = softcap * metal::precise::tanh(metal::clamp(val / softcap, -20.0f, 20.0f));
    }
    return val;
}

// 15a. glimmer_fwht_64_rows_bf16:
// Exact 1/8 Sylvester Walsh-Hadamard transform (H64^2 = I, no sign flips) across every
// 64-element block of `[T, K]` BF16 rows. Safe for both in-place (`dst == src`) and out-of-place.
// Grid:  threadgroups = (K / 64, T, 1), threadsPerThreadgroup = (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_fwht_64_rows_bf16(
    const device bfloat*          src [[buffer(0)]],
    device bfloat*                dst [[buffer(1)]],
    constant GlimmerFwht64Params& p   [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint blk   = tgid.x;
    const uint tok   = tgid.y;
    const uint n_blk = p.K >> 6;
    if (blk >= n_blk || tok >= p.T) {
        return;
    }
    const ulong s_off = ulong(tok) * ulong(p.x_stride) + ulong(blk * 64u + lane * 2u);
    const ulong d_off = ulong(tok) * ulong(p.y_stride) + ulong(blk * 64u + lane * 2u);
    const ushort2 u = ushort2(*reinterpret_cast<const device packed_ushort2*>(src + s_off));
    float a = float(as_type<bfloat>(u.x));
    float b = float(as_type<bfloat>(u.y));
    glimmer_fwht_64_scaled(a, b, lane);
    *reinterpret_cast<device packed_ushort2*>(dst + d_off) = packed_ushort2(
        as_type<ushort>(bfloat(a)),
        as_type<ushort>(bfloat(b)));
}

// 15b. glimmer_phase_q3_gemv_t1:
// Zero-barrier, 0 TG SRAM B=1 PhaseQ3 GEMV (16 rows/TG: 2 SGs x 4 sub-warps x 2 rows).
// Each of the 8 lanes in a sub-warp decodes 8 weights per 64-weight PhaseQ3 block (100% coalesced).
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void glimmer_phase_q3_gemv_t1(
    const device bfloat*           x [[buffer(0)]],
    const device uchar*            w [[buffer(1)]],
    device bfloat*                 y [[buffer(2)]],
    constant GlimmerPhaseQ3Params& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3; // 0..3
    const uint sub_l  = lane & 7u; // 0..7 (8 lanes x 8 weights = 64-weight PhaseQ3 block)
    const uint row0   = ((tg_id * 2u + sg) * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint  n_blocks  = p.N >> 6;
    const ulong row_bytes = ulong(n_blocks) * 26ul;
    const device uchar* w0 = w + ulong(row0) * row_bytes;
    const device uchar* w1 = w + ulong(r1)   * row_bytes;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint blk = 0u; blk < n_blocks; ++blk) {
        const uint4 xv = x4[blk * 8u + sub_l];
        const float4 xa = glimmer_bf4_u2_to_f4(xv.xy);
        const float4 xb = glimmer_bf4_u2_to_f4(xv.zw);

        const device uchar* bp0 = w0 + ulong(blk) * 26ul;
        const float  d0   = float(*reinterpret_cast<const device half*>(bp0));
        const ushort ql0  = *reinterpret_cast<const device ushort*>(bp0 + 2u + sub_l * 2u);
        const uchar  qh0  = bp0[18u + sub_l];
        float dot0 = 0.0f;
        dot0 = metal::fma(kPhaseQ3Levels[( ql0        & 3u) | ((uint(qh0)       & 1u) << 2)], xa.x, dot0);
        dot0 = metal::fma(kPhaseQ3Levels[((ql0 >>  2) & 3u) | (((uint(qh0) >> 1) & 1u) << 2)], xa.y, dot0);
        dot0 = metal::fma(kPhaseQ3Levels[((ql0 >>  4) & 3u) | (((uint(qh0) >> 2) & 1u) << 2)], xa.z, dot0);
        dot0 = metal::fma(kPhaseQ3Levels[((ql0 >>  6) & 3u) | (((uint(qh0) >> 3) & 1u) << 2)], xa.w, dot0);
        dot0 = metal::fma(kPhaseQ3Levels[((ql0 >>  8) & 3u) | (((uint(qh0) >> 4) & 1u) << 2)], xb.x, dot0);
        dot0 = metal::fma(kPhaseQ3Levels[((ql0 >> 10) & 3u) | (((uint(qh0) >> 5) & 1u) << 2)], xb.y, dot0);
        dot0 = metal::fma(kPhaseQ3Levels[((ql0 >> 12) & 3u) | (((uint(qh0) >> 6) & 1u) << 2)], xb.z, dot0);
        dot0 = metal::fma(kPhaseQ3Levels[((ql0 >> 14) & 3u) | (((uint(qh0) >> 7) & 1u) << 2)], xb.w, dot0);
        acc0 = metal::fma(d0, dot0, acc0);

        const device uchar* bp1 = w1 + ulong(blk) * 26ul;
        const float  d1   = float(*reinterpret_cast<const device half*>(bp1));
        const ushort ql1  = *reinterpret_cast<const device ushort*>(bp1 + 2u + sub_l * 2u);
        const uchar  qh1  = bp1[18u + sub_l];
        float dot1 = 0.0f;
        dot1 = metal::fma(kPhaseQ3Levels[( ql1        & 3u) | ((uint(qh1)       & 1u) << 2)], xa.x, dot1);
        dot1 = metal::fma(kPhaseQ3Levels[((ql1 >>  2) & 3u) | (((uint(qh1) >> 1) & 1u) << 2)], xa.y, dot1);
        dot1 = metal::fma(kPhaseQ3Levels[((ql1 >>  4) & 3u) | (((uint(qh1) >> 2) & 1u) << 2)], xa.z, dot1);
        dot1 = metal::fma(kPhaseQ3Levels[((ql1 >>  6) & 3u) | (((uint(qh1) >> 3) & 1u) << 2)], xa.w, dot1);
        dot1 = metal::fma(kPhaseQ3Levels[((ql1 >>  8) & 3u) | (((uint(qh1) >> 4) & 1u) << 2)], xb.x, dot1);
        dot1 = metal::fma(kPhaseQ3Levels[((ql1 >> 10) & 3u) | (((uint(qh1) >> 5) & 1u) << 2)], xb.y, dot1);
        dot1 = metal::fma(kPhaseQ3Levels[((ql1 >> 12) & 3u) | (((uint(qh1) >> 6) & 1u) << 2)], xb.z, dot1);
        dot1 = metal::fma(kPhaseQ3Levels[((ql1 >> 14) & 3u) | (((uint(qh1) >> 7) & 1u) << 2)], xb.w, dot1);
        acc1 = metal::fma(d1, dot1, acc1);
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(4));

    if (sub_l == 0u) {
        if (p.out_f32 != 0u) {
            device float* yf = reinterpret_cast<device float*>(y);
            yf[row0] = glimmer_phase_q3_post(acc0, p.logit_scale, p.softcap);
            if (row0 + 1u < p.M) {
                yf[row0 + 1u] = glimmer_phase_q3_post(acc1, p.logit_scale, p.softcap);
            }
        } else {
            y[row0] = bfloat(acc0);
            if (row0 + 1u < p.M) {
                y[row0 + 1u] = bfloat(acc1);
            }
        }
    }
}

// 15c. glimmer_phase_q3_gemv_smallb:
// Single-SG (TG = 32, ZERO threadgroup_barrier -> simdgroup_barrier ONLY!) MMA GEMV for B <= 16.
// BN = 32 rows/TG, BK = 32, 3.45 KB TG SRAM.
// Grid:  threadgroups = ((M + 31) / 32, 1, 1), threadsPerThreadgroup = (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void glimmer_phase_q3_gemv_smallb(
    const device bfloat*           x [[buffer(0)]],
    const device uchar*            w [[buffer(1)]],
    device bfloat*                 y [[buffer(2)]],
    constant GlimmerPhaseQ3Params& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[16 * 36];
            alignas(16) half sW[32 * 36];
        } tiles;
        alignas(16) float c_out[8 * 32];
    } smem;

    threadgroup half*  sX    = smem.tiles.sX;
    threadgroup half*  sW    = smem.tiles.sW;
    threadgroup float* c_out = smem.c_out;

    const uint  n_blocks  = p.N >> 6;
    const ulong row_bytes = ulong(n_blocks) * 26ul;
    const ulong x_row_u4  = ulong(p.N >> 3);
    const uint  y_stride  = (p.y_stride != 0u) ? p.y_stride : p.M;

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const uint w_row = metal::min(r0 + lane, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row) * row_bytes;
    threadgroup half* sw_col = sW + lane;

    const uint xb = lane >> 2; // 0..7
    const uint xk = lane & 3u; // 0..3 (8 bfloats each = 32 K)
    threadgroup half4* sx_lo = reinterpret_cast<threadgroup half4*>(sX + xb * 36u + xk * 8u);
    threadgroup half4* sx_hi = reinterpret_cast<threadgroup half4*>(sX + (8u + xb) * 36u + xk * 8u);

    if (B <= 8u) {
        const device uint4* x4_lo = x4 + ulong(metal::min(xb, B - 1u)) * x_row_u4 + ulong(xk);
        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk = 0u; blk < n_blocks; ++blk) {
            const device uchar* bp = w_row_ptr + ulong(blk) * 26ul;
            const half dh = *reinterpret_cast<const device half*>(bp);
            #pragma unroll
            for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                const uint4 xv = x4_lo[(blk * 2u + half_idx) * 4u];
                sx_lo[0] = glimmer_bf4_u2_to_h4_fast(xv.xy);
                sx_lo[1] = glimmer_bf4_u2_to_h4_fast(xv.zw);

                const uint g0 = half_idx * 4u;
                #pragma unroll
                for (uint g = 0u; g < 4u; ++g) {
                    const ushort ql16 = *reinterpret_cast<const device ushort*>(bp + 2u + (g0 + g) * 2u);
                    const uchar  qh8  = bp[18u + g0 + g];
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) {
                        const uint code = ((uint(ql16) >> (k * 2u)) & 3u) | (((uint(qh8) >> k) & 1u) << 2);
                        sw_col[(g * 8u + k) * 36u] = dh * kPhaseQ3LevelsH[code];
                    }
                }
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
        }

        simdgroup_store(C0, c_out +  0u, 32ul);
        simdgroup_store(C1, c_out +  8u, 32ul);
        simdgroup_store(C2, c_out + 16u, 32ul);
        simdgroup_store(C3, c_out + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < B && (r0 + lane) < p.M) {
                const ulong idx = ulong(r) * ulong(y_stride) + ulong(r0 + lane);
                if (p.out_f32 != 0u) {
                    reinterpret_cast<device float*>(y)[idx] =
                        glimmer_phase_q3_post(c_out[r * 32u + lane], p.logit_scale, p.softcap);
                } else {
                    y[idx] = bfloat(c_out[r * 32u + lane]);
                }
            }
        }
        return;
    }

    for (uint b0 = 0u; b0 < B; b0 += 16u) {
        const uint nb = metal::min(16u, B - b0);
        const device uint4* x4_lo = x4 + ulong(b0 + metal::min(xb, nb - 1u)) * x_row_u4 + ulong(xk);
        const device uint4* x4_hi = x4 + ulong(b0 + metal::min(8u + xb, nb - 1u)) * x_row_u4 + ulong(xk);
        simdgroup_float8x8 C00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint blk = 0u; blk < n_blocks; ++blk) {
            const device uchar* bp = w_row_ptr + ulong(blk) * 26ul;
            const half dh = *reinterpret_cast<const device half*>(bp);
            #pragma unroll
            for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
                const uint4 x0 = x4_lo[(blk * 2u + half_idx) * 4u];
                const uint4 x1 = x4_hi[(blk * 2u + half_idx) * 4u];
                sx_lo[0] = glimmer_bf4_u2_to_h4_fast(x0.xy);
                sx_lo[1] = glimmer_bf4_u2_to_h4_fast(x0.zw);
                sx_hi[0] = glimmer_bf4_u2_to_h4_fast(x1.xy);
                sx_hi[1] = glimmer_bf4_u2_to_h4_fast(x1.zw);

                const uint g0 = half_idx * 4u;
                #pragma unroll
                for (uint g = 0u; g < 4u; ++g) {
                    const ushort ql16 = *reinterpret_cast<const device ushort*>(bp + 2u + (g0 + g) * 2u);
                    const uchar  qh8  = bp[18u + g0 + g];
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) {
                        const uint code = ((uint(ql16) >> (k * 2u)) & 3u) | (((uint(qh8) >> k) & 1u) << 2);
                        sw_col[(g * 8u + k) * 36u] = dh * kPhaseQ3LevelsH[code];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, A1, B0, B1;
                    simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                    simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                    simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                    simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                    simdgroup_multiply_accumulate(C00, A0, B0, C00);
                    simdgroup_multiply_accumulate(C01, A0, B1, C01);
                    simdgroup_multiply_accumulate(C10, A1, B0, C10);
                    simdgroup_multiply_accumulate(C11, A1, B1, C11);
                    simdgroup_load(B0, sW + ks * 36u + 16u, 36ul);
                    simdgroup_load(B1, sW + ks * 36u + 24u, 36ul);
                    simdgroup_multiply_accumulate(C02, A0, B0, C02);
                    simdgroup_multiply_accumulate(C03, A0, B1, C03);
                    simdgroup_multiply_accumulate(C12, A1, B0, C12);
                    simdgroup_multiply_accumulate(C13, A1, B1, C13);
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        simdgroup_store(C00, c_out +  0u, 32ul);
        simdgroup_store(C01, c_out +  8u, 32ul);
        simdgroup_store(C02, c_out + 16u, 32ul);
        simdgroup_store(C03, c_out + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < nb && (r0 + lane) < p.M) {
                const ulong idx = ulong(b0 + r) * ulong(y_stride) + ulong(r0 + lane);
                if (p.out_f32 != 0u) {
                    reinterpret_cast<device float*>(y)[idx] =
                        glimmer_phase_q3_post(c_out[r * 32u + lane], p.logit_scale, p.softcap);
                } else {
                    y[idx] = bfloat(c_out[r * 32u + lane]);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C10, c_out +  0u, 32ul);
        simdgroup_store(C11, c_out +  8u, 32ul);
        simdgroup_store(C12, c_out + 16u, 32ul);
        simdgroup_store(C13, c_out + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if ((8u + r) < nb && (r0 + lane) < p.M) {
                const ulong idx = ulong(b0 + 8u + r) * ulong(y_stride) + ulong(r0 + lane);
                if (p.out_f32 != 0u) {
                    reinterpret_cast<device float*>(y)[idx] =
                        glimmer_phase_q3_post(c_out[r * 32u + lane], p.logit_scale, p.softcap);
                } else {
                    y[idx] = bfloat(c_out[r * 32u + lane]);
                }
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// 15d. glimmer_phase_q3_gemm_prefill:
// 4-SG warp-specialized MMA Prefill GEMM (BM = 64, BN = 32, BK = 32, 6.9 KB TG SRAM).
// Grid:  threadgroups = ((M + 31) / 32, (B + 63) / 64, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void glimmer_phase_q3_gemm_prefill(
    const device bfloat*           x    [[buffer(0)]],
    const device uchar*            w    [[buffer(1)]],
    device bfloat*                 y    [[buffer(2)]],
    constant GlimmerPhaseQ3Params& p    [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    // 2D L2 panel swizzle (GROUP_N = 8 -> 256 weight rows/panel)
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

    alignas(16) threadgroup union {
        struct {
            alignas(16) half sX[64 * 36];
            alignas(16) half sW[32 * 36];
        } tiles;
        alignas(16) float c_out[4 * 128];
    } smem;

    threadgroup half*  sX    = smem.tiles.sX;
    threadgroup half*  sW    = smem.tiles.sW;
    threadgroup float* c_out = smem.c_out;

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint  n_blocks  = p.N >> 6;
    const ulong row_bytes = ulong(n_blocks) * 26ul;
    const ulong x_row_u4  = ulong(p.N >> 3);

    // sg 0..1 (tid  0..63): dequantize 32 weight rows x 32 K into sW[32 * 36]
    // sg 2..3 (tid 64..127): load 64 token rows x 32 K into sX[64 * 36]
    const uint w_loc     = (tid & 63u) >> 1;
    const uint w_hlf     = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row_idx) * row_bytes;
    threadgroup half* sw_col = sW + (w_hlf * 16u) * 36u + w_loc;

    const uint x_loc  = (tid & 63u) >> 1;
    const uint x_hlf  = tid & 1u;
    const uint x_row0 = metal::min(t0 + x_loc, p.B - 1u);
    const uint x_row1 = metal::min(t0 + x_loc + 32u, p.B - 1u);
    const device uint4* x4_row0 = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row0) * x_row_u4 + ulong(x_hlf * 2u);
    const device uint4* x4_row1 = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row1) * x_row_u4 + ulong(x_hlf * 2u);
    threadgroup half4* sx_dst4_0 = reinterpret_cast<threadgroup half4*>(sX + x_loc * 36u + x_hlf * 16u);
    threadgroup half4* sx_dst4_1 = reinterpret_cast<threadgroup half4*>(sX + (x_loc + 32u) * 36u + x_hlf * 16u);

    const uint sg_m      = sg >> 1;
    const uint sg_n      = sg & 1u;
    const uint x_sg_base = sg_m * 32u * 36u;
    const uint w_sg_col  = sg_n * 16u;

    const bool trim     = (p.trim_prefill & 1u) != 0u;
    const uint tg_rem   = metal::min(64u, p.B - t0);
    const uint sg_t0    = t0 + sg_m * 32u;
    const uint sg_rem   = (sg_t0 < p.B) ? metal::min(32u, p.B - sg_t0) : 0u;
    const uint n_m8     = trim ? ((sg_rem + 7u) >> 3) : 4u;
    const uint x_lim_lo = trim ? (((metal::min(32u, tg_rem) + 7u) >> 3) * 8u) : 32u;
    const uint x_lim_hi = trim ? ((tg_rem > 32u) ? (((tg_rem - 32u + 7u) >> 3) * 8u) : 0u) : 32u;

    for (uint blk = 0u; blk < n_blocks; ++blk) {
        const device uchar* bp = w_row_ptr + ulong(blk) * 26ul;
        const half dh = (tid < 64u) ? *reinterpret_cast<const device half*>(bp) : half(0.0h);

        #pragma unroll
        for (uint half_idx = 0u; half_idx < 2u; ++half_idx) {
            if (tid < 64u) {
                const uint g_base = half_idx * 4u + w_hlf * 2u;
                #pragma unroll
                for (uint gi = 0u; gi < 2u; ++gi) {
                    const ushort ql16 = *reinterpret_cast<const device ushort*>(bp + 2u + (g_base + gi) * 2u);
                    const uchar  qh8  = bp[18u + g_base + gi];
                    #pragma unroll
                    for (uint k = 0u; k < 8u; ++k) {
                        const uint code = ((uint(ql16) >> (k * 2u)) & 3u) | (((uint(qh8) >> k) & 1u) << 2);
                        sw_col[(gi * 8u + k) * 36u] = dh * kPhaseQ3LevelsH[code];
                    }
                }
            } else {
                const uint s_off = (blk * 2u + half_idx) * 4u;
                if (!trim || x_loc < x_lim_lo) {
                    const uint4 xv00 = x4_row0[s_off + 0u];
                    const uint4 xv01 = x4_row0[s_off + 1u];
                    sx_dst4_0[0] = glimmer_bf4_u2_to_h4_fast(xv00.xy);
                    sx_dst4_0[1] = glimmer_bf4_u2_to_h4_fast(xv00.zw);
                    sx_dst4_0[2] = glimmer_bf4_u2_to_h4_fast(xv01.xy);
                    sx_dst4_0[3] = glimmer_bf4_u2_to_h4_fast(xv01.zw);
                }
                if (x_lim_hi > 0u && (!trim || x_loc < x_lim_hi)) {
                    const uint4 xv10 = x4_row1[s_off + 0u];
                    const uint4 xv11 = x4_row1[s_off + 1u];
                    sx_dst4_1[0] = glimmer_bf4_u2_to_h4_fast(xv10.xy);
                    sx_dst4_1[1] = glimmer_bf4_u2_to_h4_fast(xv10.zw);
                    sx_dst4_1[2] = glimmer_bf4_u2_to_h4_fast(xv11.xy);
                    sx_dst4_1[3] = glimmer_bf4_u2_to_h4_fast(xv11.zw);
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
    }

    const uint y_stride = (p.y_stride != 0u) ? p.y_stride : p.M;
    threadgroup float* myC = c_out + sg * 128u;
    const uint cb = r0 + sg_n * 16u;
    for (uint bi = 0u; bi < n_m8; ++bi) {
        const uint t_base = sg_t0 + bi * 8u;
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
