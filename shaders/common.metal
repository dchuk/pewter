// =============================================================================
// common.metal — Shared Helpers & Utility Kernels for LoyalAI/Pack-of-Pups
// Target: Apple Silicon Metal 3.1 / 3.2 (G13 / M1 Pro and newer)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
using namespace metal;

#ifndef PUPS_COMMON_HELPERS_H
#define PUPS_COMMON_HELPERS_H

#ifndef M_LOG2E_F
#define M_LOG2E_F 1.4426950408889634f
#endif

// -----------------------------------------------------------------------------
// Numerically Stable Activation & Math Helpers
// -----------------------------------------------------------------------------

static inline float pups_sigmoid_f32(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

[[maybe_unused]] static inline float pups_silu_f32(float x) {
    return x * pups_sigmoid_f32(x);
}

[[maybe_unused]] static inline float pups_softplus_f32(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return metal::exp(x);
    }
    return metal::log(1.0f + metal::exp(x));
}

[[maybe_unused]] static inline half pups_to_half_clamped(float v) {
    return half(metal::clamp(v, -65504.0f, 65504.0f));
}

// -----------------------------------------------------------------------------
// In-Register 512-Dim Unscaled Sylvester FWHT (32 lanes x 16 floats/lane)
// Exact port from basis.py (0 B TG SRAM, 0 barriers)
// -----------------------------------------------------------------------------

#define PUPS_FWHT_SIMD_STEP(N, MASK) {                                       \
    const float _s = ((lane & uint(MASK)) != 0u) ? -1.0f : 1.0f;             \
    _Pragma("clang loop unroll(full)")                                       \
    for (uint _i = 0u; _i < (N); ++_i) {                                     \
        float _other = metal::simd_shuffle_xor(v[_i], ushort(MASK));         \
        v[_i] = metal::fma(_s, v[_i], _other);                               \
    }                                                                        \
}

[[maybe_unused]] static inline void fwht_512_unscaled(thread float v[16], uint lane) {
    #pragma unroll
    for (uint b = 0u; b < 16u; b += 2u) {
        float a = v[b], c = v[b + 1u];
        v[b] = a + c;
        v[b + 1u] = a - c;
    }
    #pragma unroll
    for (uint b = 0u; b < 16u; b += 4u) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            float a = v[b + j], c = v[b + j + 2u];
            v[b + j] = a + c;
            v[b + j + 2u] = a - c;
        }
    }
    #pragma unroll
    for (uint b = 0u; b < 16u; b += 8u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float a = v[b + j], c = v[b + j + 4u];
            v[b + j] = a + c;
            v[b + j + 4u] = a - c;
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        float a = v[j], c = v[j + 8u];
        v[j] = a + c;
        v[j + 8u] = a - c;
    }
    PUPS_FWHT_SIMD_STEP(16u, 1u);
    PUPS_FWHT_SIMD_STEP(16u, 2u);
    PUPS_FWHT_SIMD_STEP(16u, 4u);
    PUPS_FWHT_SIMD_STEP(16u, 8u);
    PUPS_FWHT_SIMD_STEP(16u, 16u);
}

#undef PUPS_FWHT_SIMD_STEP

// -----------------------------------------------------------------------------
// Block-H64 TurboQuant 4-bit KV Helpers (Exact Lloyd-Max Centroids + FWHT-64)
// Exact port from tq4.py
// -----------------------------------------------------------------------------

[[maybe_unused]] constant float kTq4Centroids[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

[[maybe_unused]] constant half kTq4CentroidsH[16] = {
    half(-2.7325896f), half(-2.0690172f), half(-1.6180464f), half(-1.2562312f),
    half(-0.9423405f), half(-0.6567591f), half(-0.3880483f), half(-0.1283950f),
    half( 0.1283950f), half( 0.3880483f), half( 0.6567591f), half( 0.9423405f),
    half( 1.2562312f), half( 1.6180464f), half( 2.0690172f), half( 2.7325896f)
};

[[maybe_unused]] static inline float tq4_sign(uint g) {
    uint h = g * 0x9E3779B9u + 0x7F4A7C15u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

[[maybe_unused]] static inline uchar tq4_quantize_scalar(float w) {
    const float a = metal::abs(w);
    const uint mag = uint(a >= 0.2582217f) + uint(a >= 0.5224037f) + uint(a >= 0.7995498f)
                   + uint(a >= 1.0992858f) + uint(a >= 1.4371388f) + uint(a >= 1.8435318f)
                   + uint(a >= 2.4008034f);
    return uchar((w >= 0.0f) ? (8u + mag) : (7u - mag));
}

// Orthonormal involutory 64-dim Walsh-Hadamard transform: H_64 = (1/8) * H_{2^6}.
[[maybe_unused]] static inline void fwht_64_scaled(thread float& a, thread float& b, uint lane) {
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

// Exact NaN-aware, lowest-index-wins argmax comparator.
static inline bool pups_is_nan_f32(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

static inline bool pups_argmax_better(float cur_v, uint cur_i, float best_v, uint best_i) {
    if (cur_i == 0xFFFFFFFFu) {
        return false;
    }
    if (best_i == 0xFFFFFFFFu) {
        return true;
    }
    const bool cur_nan = pups_is_nan_f32(cur_v);
    const bool best_nan = pups_is_nan_f32(best_v);
    if (cur_nan) {
        return (!best_nan) || (cur_i < best_i);
    }
    if (best_nan) {
        return false;
    }
    return (cur_v > best_v) || ((cur_v == best_v) && (cur_i < best_i));
}

#endif // PUPS_COMMON_HELPERS_H

// =============================================================================
// 1. Q8 Embedding Lookup + Optional Direct 4x HyperConnection Stream Tiling
// =============================================================================
// Grid:  threadgroups = ((D + 255) / 256, T, 1), threadsPerThreadgroup = (256, 1, 1)

struct EmbedQ8Params {
    uint T;
    uint D;          // 2048 (must be divisible by 128)
    uint tile4;      // 1 -> writes [T, 4, D] = [T, 8192]; 0 -> writes [T, D] (DFlash2)
    uint vocab_size; // 248320
};

kernel void embed_q8_tile4(
    const device uint*   tokens [[buffer(0)]],
    const device uchar*  emb_q  [[buffer(1)]],
    const device half*   emb_s  [[buffer(2)]],
    device bfloat*       out    [[buffer(3)]],
    constant EmbedQ8Params& p   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint t = gid.y;
    if (c >= p.D || t >= p.T) {
        return;
    }
    const uint tok = tokens[t];
    const uint safe_tok = (tok < p.vocab_size) ? tok : 0u;
    const uint n_groups = p.D >> 7;
    const uint g = c >> 7;
    const uchar qv = emb_q[ulong(safe_tok) * ulong(p.D) + ulong(c)];
    const float sc = float(emb_s[ulong(safe_tok) * ulong(n_groups) + ulong(g)]);
    const bfloat val = bfloat(float(int(qv) - 127) * sc);

    if (p.tile4 != 0u) {
        const ulong base = ulong(t) * ulong(p.D) * 4ul + ulong(c);
        out[base + 0ul * ulong(p.D)] = val;
        out[base + 1ul * ulong(p.D)] = val;
        out[base + 2ul * ulong(p.D)] = val;
        out[base + 3ul * ulong(p.D)] = val;
    } else {
        out[ulong(t) * ulong(p.D) + ulong(c)] = val;
    }
}

// =============================================================================
// 2. RMSNorm (Standard / Pre-Added Zero-Centered FP32 Weights & BF16 Weights)
// =============================================================================
// Supports both single-group [T, D] and grouped [T, num_groups * group_dim] (e.g., 4 x 2048).
// Grid:  threadgroups = (T * num_groups, 1, 1), threadsPerThreadgroup = (256, 1, 1)

struct RmsNormParams {
    uint  T;
    uint  group_dim;  // e.g. 2048
    uint  num_groups; // 1 for standard RMSNorm, 4 for 4-stream HC
    uint  share_w;    // 0 -> w[num_groups * group_dim], 1 -> w[group_dim] shared across groups
    float eps;        // 1e-6f
};

kernel void rmsnorm_f32w(
    const device bfloat* x   [[buffer(0)]],
    const device float*  w   [[buffer(1)]],
    device bfloat*       out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tg_id   [[threadgroup_position_in_grid]],
    uint tid     [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg      [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]])
{
    const uint total_rows = p.T * p.num_groups;
    if (tg_id >= total_rows) {
        return;
    }
    const uint g = tg_id % p.num_groups;
    const ulong x_base = ulong(tg_id) * ulong(p.group_dim);
    const ulong w_base = (p.share_w != 0u) ? 0ul : (ulong(g) * ulong(p.group_dim));

    threadgroup float sg_ss[8];

    // Single-pass register-resident fast path for H == 2048, tg_size == 256 (0-ULP bit-exact):
    // holds all 8 elements/thread in registers, eliminating the 2nd device-memory read pass.
    if (p.group_dim == 2048u && tg_size == 256u) {
        float vals[8];
        float ss = 0.0f;
        const device bfloat* xr = x + x_base;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float v = float(xr[tid + i * 256u]);
            vals[i] = v;
            ss = metal::fma(v, v, ss);
        }
        ss = metal::simd_sum(ss);

        if (lane == 0u) {
            sg_ss[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float tot_ss = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
            if (lane == 0u) {
                sg_ss[0] = metal::rsqrt(tot_ss / 2048.0f + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = sg_ss[0];
        const device float* wr = w + w_base;
        device bfloat* orow = out + x_base;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint c = tid + i * 256u;
            orow[c] = bfloat((vals[i] * inv_rms) * wr[c]);
        }
        return;
    }

    float ss = 0.0f;
    for (uint c = tid; c < p.group_dim; c += 256u) {
        const float v = float(x[x_base + ulong(c)]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);

    if (lane == 0u) {
        sg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float tot_ss = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
        if (lane == 0u) {
            sg_ss[0] = metal::rsqrt(tot_ss / float(p.group_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_ss[0];
    for (uint c = tid; c < p.group_dim; c += 256u) {
        const float v = float(x[x_base + ulong(c)]);
        out[x_base + ulong(c)] = bfloat((v * inv_rms) * w[w_base + ulong(c)]);
    }
}

kernel void rmsnorm_bf16w(
    const device bfloat* x   [[buffer(0)]],
    const device bfloat* w   [[buffer(1)]],
    device bfloat*       out [[buffer(2)]],
    constant RmsNormParams& p [[buffer(3)]],
    uint tg_id   [[threadgroup_position_in_grid]],
    uint tid     [[thread_position_in_threadgroup]],
    uint tg_size [[threads_per_threadgroup]],
    uint sg      [[simdgroup_index_in_threadgroup]],
    uint lane    [[thread_index_in_simdgroup]])
{
    const uint total_rows = p.T * p.num_groups;
    if (tg_id >= total_rows) {
        return;
    }
    const uint g = tg_id % p.num_groups;
    const ulong x_base = ulong(tg_id) * ulong(p.group_dim);
    const ulong w_base = (p.share_w != 0u) ? 0ul : (ulong(g) * ulong(p.group_dim));

    threadgroup float sg_ss[8];

    // Single-pass register-resident fast path for H == 2048, tg_size == 256 (0-ULP bit-exact).
    if (p.group_dim == 2048u && tg_size == 256u) {
        float vals[8];
        float ss = 0.0f;
        const device bfloat* xr = x + x_base;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float v = float(xr[tid + i * 256u]);
            vals[i] = v;
            ss = metal::fma(v, v, ss);
        }
        ss = metal::simd_sum(ss);

        if (lane == 0u) {
            sg_ss[sg] = ss;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const float tot_ss = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
            if (lane == 0u) {
                sg_ss[0] = metal::rsqrt(tot_ss / 2048.0f + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const float inv_rms = sg_ss[0];
        const device bfloat* wr = w + w_base;
        device bfloat* orow = out + x_base;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint c = tid + i * 256u;
            orow[c] = bfloat((vals[i] * inv_rms) * float(wr[c]));
        }
        return;
    }

    float ss = 0.0f;
    for (uint c = tid; c < p.group_dim; c += 256u) {
        const float v = float(x[x_base + ulong(c)]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);

    if (lane == 0u) {
        sg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float tot_ss = metal::simd_sum((lane < 8u) ? sg_ss[lane] : 0.0f);
        if (lane == 0u) {
            sg_ss[0] = metal::rsqrt(tot_ss / float(p.group_dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_rms = sg_ss[0];
    for (uint c = tid; c < p.group_dim; c += 256u) {
        const float v = float(x[x_base + ulong(c)]);
        out[x_base + ulong(c)] = bfloat((v * inv_rms) * float(w[w_base + ulong(c)]));
    }
}

// =============================================================================
// 3. Elementwise BF16 Vector Add (supports in-place dst == a or dst == b)
// =============================================================================
// Grid:  threadgroups = ((count + 255) / 256, 1, 1), threadsPerThreadgroup = (256, 1, 1)

struct VecAddParams {
    uint count;
};

kernel void vec_add_bf16(
    const device bfloat* a   [[buffer(0)]],
    const device bfloat* b   [[buffer(1)]],
    device bfloat*       dst [[buffer(2)]],
    constant VecAddParams& p [[buffer(3)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid >= p.count) {
        return;
    }
    dst[gid] = bfloat(float(a[gid]) + float(b[gid]));
}

// =============================================================================
// 4. Parallel Vocabulary ArgMax (Single-TG & 2-Stage Multi-TG)
// =============================================================================
// Single-TG: Grid threadgroups = (B, 1, 1), threadsPerThreadgroup = (256, 1, 1)
// 2-Stage:
//   Pass 1: Grid threadgroups = (parts, B, 1), threadsPerThreadgroup = (256, 1, 1)
//           where parts = (valid_vocab + 8191) / 8192 (e.g., 31 for valid_vocab=248077)
//   Pass 2: Grid threadgroups = (B, 1, 1), threadsPerThreadgroup = (32, 1, 1)

struct ArgmaxVocabParams {
    uint B;
    uint vocab_stride; // full row stride (e.g. 248320)
    uint valid_vocab;  // active scan length (e.g. 248077)
    uint parts;        // number of chunks for 2-stage pass (chunk = 8192)
};

kernel void argmax_vocab_f32(
    const device float* logits    [[buffer(0)]],
    device uint*        out_ids   [[buffer(1)]],
    constant ArgmaxVocabParams& p [[buffer(2)]],
    uint row  [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.B) {
        return;
    }
    const device float* rptr = logits + ulong(row) * ulong(p.vocab_stride);
    const uint n = p.valid_vocab;
    const uint n4 = n & ~3u;

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;

    const bool aligned16 = ((reinterpret_cast<ulong>(rptr) & 15ul) == 0ul);
    if (aligned16) {
        const device float4* r4 = reinterpret_cast<const device float4*>(rptr);
        for (uint i = tid * 4u; i < n4; i += 1024u) {
            const float4 v = r4[i >> 2];
            if (pups_argmax_better(v.x, i + 0u, best_v, best_i)) { best_v = v.x; best_i = i + 0u; }
            if (pups_argmax_better(v.y, i + 1u, best_v, best_i)) { best_v = v.y; best_i = i + 1u; }
            if (pups_argmax_better(v.z, i + 2u, best_v, best_i)) { best_v = v.z; best_i = i + 2u; }
            if (pups_argmax_better(v.w, i + 3u, best_v, best_i)) { best_v = v.w; best_i = i + 3u; }
        }
        for (uint i = n4 + tid; i < n; i += 256u) {
            const float v = rptr[i];
            if (pups_argmax_better(v, i, best_v, best_i)) { best_v = v; best_i = i; }
        }
    } else {
        for (uint i = tid; i < n; i += 256u) {
            const float v = rptr[i];
            if (pups_argmax_better(v, i, best_v, best_i)) { best_v = v; best_i = i; }
        }
    }

    // Warp reduction
    #pragma unroll
    for (ushort s = 16; s >= 1; s >>= 1) {
        const float ov = metal::simd_shuffle_xor(best_v, s);
        const uint  oi = metal::simd_shuffle_xor(best_i, s);
        if (pups_argmax_better(ov, oi, best_v, best_i)) {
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
            if (pups_argmax_better(ov, oi, sv, si)) {
                sv = ov;
                si = oi;
            }
        }
        if (lane == 0u) {
            out_ids[row] = (si == 0xFFFFFFFFu) ? 0u : si;
        }
    }
}

kernel void argmax_vocab_f32_p1(
    const device float* logits    [[buffer(0)]],
    device float*       part_val  [[buffer(1)]],
    device uint*        part_idx  [[buffer(2)]],
    constant ArgmaxVocabParams& p [[buffer(3)]],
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

    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;

    const bool aligned16 = ((reinterpret_cast<ulong>(rptr) & 15ul) == 0ul);
    const uint stop4 = stop & ~3u;
    if (aligned16 && (start & 3u) == 0u) {
        const device float4* r4 = reinterpret_cast<const device float4*>(rptr);
        for (uint i = start + tid * 4u; i < stop4; i += 1024u) {
            const float4 v = r4[i >> 2];
            if (pups_argmax_better(v.x, i + 0u, best_v, best_i)) { best_v = v.x; best_i = i + 0u; }
            if (pups_argmax_better(v.y, i + 1u, best_v, best_i)) { best_v = v.y; best_i = i + 1u; }
            if (pups_argmax_better(v.z, i + 2u, best_v, best_i)) { best_v = v.z; best_i = i + 2u; }
            if (pups_argmax_better(v.w, i + 3u, best_v, best_i)) { best_v = v.w; best_i = i + 3u; }
        }
        for (uint i = stop4 + tid; i < stop; i += 256u) {
            const float v = rptr[i];
            if (pups_argmax_better(v, i, best_v, best_i)) { best_v = v; best_i = i; }
        }
    } else {
        for (uint i = start + tid; i < stop; i += 256u) {
            const float v = rptr[i];
            if (pups_argmax_better(v, i, best_v, best_i)) { best_v = v; best_i = i; }
        }
    }

    #pragma unroll
    for (ushort s = 16; s >= 1; s >>= 1) {
        const float ov = metal::simd_shuffle_xor(best_v, s);
        const uint  oi = metal::simd_shuffle_xor(best_i, s);
        if (pups_argmax_better(ov, oi, best_v, best_i)) {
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
            if (pups_argmax_better(ov, oi, sv, si)) {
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

kernel void argmax_vocab_f32_p2(
    const device float* part_val  [[buffer(0)]],
    const device uint*  part_idx  [[buffer(1)]],
    device uint*        out_ids   [[buffer(2)]],
    constant ArgmaxVocabParams& p [[buffer(3)]],
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (row >= p.B) {
        return;
    }
    const ulong base = ulong(row) * ulong(p.parts);
    float best_v = -INFINITY;
    uint  best_i = 0xFFFFFFFFu;

    for (uint i = lane; i < p.parts; i += 32u) {
        const float v = part_val[base + ulong(i)];
        const uint  idx = part_idx[base + ulong(i)];
        if (pups_argmax_better(v, idx, best_v, best_i)) {
            best_v = v;
            best_i = idx;
        }
    }
    #pragma unroll
    for (ushort s = 16; s >= 1; s >>= 1) {
        const float ov = metal::simd_shuffle_xor(best_v, s);
        const uint  oi = metal::simd_shuffle_xor(best_i, s);
        if (pups_argmax_better(ov, oi, best_v, best_i)) {
            best_v = ov;
            best_i = oi;
        }
    }
    if (lane == 0u) {
        out_ids[row] = (best_i == 0xFFFFFFFFu) ? 0u : best_i;
    }
}

// =============================================================================
// 5. Zero-Barrier 1-Row/SG Small-N BF16 GEMV (Router / GDN ab / Shared Gate)
//    Zero barriers, 0 B TG SRAM, 128-bit coalesced uint4 loads (256 BF16/iter).
//    Layout matches `Bf16MatmulParams` (`tile_b` in 4th u32: 1 -> grid=(M, B),
//    4 -> grid=(M, ceil(B/4))). Saturates all GPU cores at T=2..16!
// =============================================================================
// Grid:  threadgroups = (M, (B + tile_b - 1) / tile_b, 1), threadsPerThreadgroup = (32, 1, 1)

struct Bf16SmallNGemvParams {
    uint M;      // output rows
    uint N;      // input cols
    uint B;      // batch / tokens
    uint tile_b; // 1 -> 1 token/SG (M<=64), 0 or 4 -> 4 tokens/SG (router/idx_qk)
};

static inline float4 pups_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

static inline float pups_bf4_dot_w4_u2(float4 w, uint2 u2, float acc) {
    acc = metal::fma(w.x, as_type<float>(u2.x << 16), acc);
    acc = metal::fma(w.y, as_type<float>(u2.x & 0xFFFF0000u), acc);
    acc = metal::fma(w.z, as_type<float>(u2.y << 16), acc);
    acc = metal::fma(w.w, as_type<float>(u2.y & 0xFFFF0000u), acc);
    return acc;
}

[[max_total_threads_per_threadgroup(32)]]
kernel void bf16_gemv_smalln_1sg(
    const device bfloat* x  [[buffer(0)]],
    const device bfloat* w  [[buffer(1)]],
    device bfloat*       y  [[buffer(2)]],
    constant Bf16SmallNGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row    = tgid.x;
    const uint B      = p.B;
    const uint tile_b = (p.tile_b == 1u) ? 1u : 4u;
    const uint b0     = tgid.y * tile_b;
    if (row >= p.M || b0 >= B) {
        return;
    }

    const uint nb = metal::min(tile_b, B - b0);
    const ulong ns = ulong(p.N);
    const ulong ys = ulong(p.M);
    const device bfloat* w_row = w + ulong(row) * ns;
    const device bfloat* xb    = x + ulong(b0) * ns;
    const uint n256 = p.N & ~255u;
    const bool aligned16 = ((p.N & 7u) == 0u)
        && (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(w)) & 15ul) == 0ul);

    if (nb == 1u) {
        float acc0 = 0.0f;
        if (aligned16) {
            const device uint4* w4 = reinterpret_cast<const device uint4*>(w_row);
            const device uint4* x4 = reinterpret_cast<const device uint4*>(xb);
            for (uint c0 = 0u; c0 < n256; c0 += 256u) {
                const uint idx = (c0 >> 3) + lane;
                const uint4 wv = w4[idx];
                const uint4 xv = x4[idx];
                acc0 = pups_bf4_dot_w4_u2(pups_bf4_to_f4(wv.xy), xv.xy, acc0);
                acc0 = pups_bf4_dot_w4_u2(pups_bf4_to_f4(wv.zw), xv.zw, acc0);
            }
            for (uint c = n256 + lane; c < p.N; c += 32u) {
                acc0 = metal::fma(float(w_row[c]), float(xb[c]), acc0);
            }
        } else {
            for (uint c = lane; c < p.N; c += 32u) {
                acc0 = metal::fma(float(w_row[c]), float(xb[c]), acc0);
            }
        }
        acc0 = metal::simd_sum(acc0);
        if (lane == 0u) {
            y[ulong(b0) * ys + ulong(row)] = bfloat(acc0);
        }
        return;
    }

    if (nb == 4u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (aligned16) {
            const device uint4* w4 = reinterpret_cast<const device uint4*>(w_row);
            const ulong x_u4_stride = ns >> 3;
            const device uint4* x4_0 = reinterpret_cast<const device uint4*>(xb);
            const device uint4* x4_1 = x4_0 + x_u4_stride;
            const device uint4* x4_2 = x4_1 + x_u4_stride;
            const device uint4* x4_3 = x4_2 + x_u4_stride;
            for (uint c0 = 0u; c0 < n256; c0 += 256u) {
                const uint idx = (c0 >> 3) + lane;
                const uint4 wv = w4[idx];
                const float4 wf0 = pups_bf4_to_f4(wv.xy);
                const float4 wf1 = pups_bf4_to_f4(wv.zw);
                const uint4 xv0 = x4_0[idx];
                const uint4 xv1 = x4_1[idx];
                const uint4 xv2 = x4_2[idx];
                const uint4 xv3 = x4_3[idx];
                acc0 = pups_bf4_dot_w4_u2(wf0, xv0.xy, acc0);
                acc0 = pups_bf4_dot_w4_u2(wf1, xv0.zw, acc0);
                acc1 = pups_bf4_dot_w4_u2(wf0, xv1.xy, acc1);
                acc1 = pups_bf4_dot_w4_u2(wf1, xv1.zw, acc1);
                acc2 = pups_bf4_dot_w4_u2(wf0, xv2.xy, acc2);
                acc2 = pups_bf4_dot_w4_u2(wf1, xv2.zw, acc2);
                acc3 = pups_bf4_dot_w4_u2(wf0, xv3.xy, acc3);
                acc3 = pups_bf4_dot_w4_u2(wf1, xv3.zw, acc3);
            }
            for (uint c = n256 + lane; c < p.N; c += 32u) {
                const float wv = float(w_row[c]);
                const device bfloat* xc = xb + ulong(c);
                acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
                acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
                acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
                acc3 = metal::fma(wv, float(xc[3ul * ns]), acc3);
            }
        } else {
            for (uint c = lane; c < p.N; c += 32u) {
                const float wv = float(w_row[c]);
                const device bfloat* xc = xb + ulong(c);
                acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
                acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
                acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
                acc3 = metal::fma(wv, float(xc[3ul * ns]), acc3);
            }
        }
        acc0 = metal::simd_sum(acc0);
        acc1 = metal::simd_sum(acc1);
        acc2 = metal::simd_sum(acc2);
        acc3 = metal::simd_sum(acc3);
        if (lane == 0u) {
            device bfloat* yd = y + ulong(b0) * ys + ulong(row);
            yd[0ul * ys] = bfloat(acc0);
            yd[1ul * ys] = bfloat(acc1);
            yd[2ul * ys] = bfloat(acc2);
            yd[3ul * ys] = bfloat(acc3);
        }
        return;
    }

    // nb == 2 or nb == 3
    const bool has_b2 = (nb > 2u);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (aligned16) {
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w_row);
        const ulong x_u4_stride = ns >> 3;
        const device uint4* x4_0 = reinterpret_cast<const device uint4*>(xb);
        const device uint4* x4_1 = x4_0 + x_u4_stride;
        const device uint4* x4_2 = x4_1 + x_u4_stride;
        for (uint c0 = 0u; c0 < n256; c0 += 256u) {
            const uint idx = (c0 >> 3) + lane;
            const uint4 wv = w4[idx];
            const float4 wf0 = pups_bf4_to_f4(wv.xy);
            const float4 wf1 = pups_bf4_to_f4(wv.zw);
            const uint4 xv0 = x4_0[idx];
            const uint4 xv1 = x4_1[idx];
            acc0 = pups_bf4_dot_w4_u2(wf0, xv0.xy, acc0);
            acc0 = pups_bf4_dot_w4_u2(wf1, xv0.zw, acc0);
            acc1 = pups_bf4_dot_w4_u2(wf0, xv1.xy, acc1);
            acc1 = pups_bf4_dot_w4_u2(wf1, xv1.zw, acc1);
            if (has_b2) {
                const uint4 xv2 = x4_2[idx];
                acc2 = pups_bf4_dot_w4_u2(wf0, xv2.xy, acc2);
                acc2 = pups_bf4_dot_w4_u2(wf1, xv2.zw, acc2);
            }
        }
        for (uint c = n256 + lane; c < p.N; c += 32u) {
            const float wv = float(w_row[c]);
            const device bfloat* xc = xb + ulong(c);
            acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
            acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
            if (has_b2) acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
        }
    } else {
        for (uint c = lane; c < p.N; c += 32u) {
            const float wv = float(w_row[c]);
            const device bfloat* xc = xb + ulong(c);
            acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
            acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
            if (has_b2) acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
        }
    }
    acc0 = metal::simd_sum(acc0);
    acc1 = metal::simd_sum(acc1);
    if (has_b2) acc2 = metal::simd_sum(acc2);
    if (lane == 0u) {
        device bfloat* yd = y + ulong(b0) * ys + ulong(row);
        yd[0ul * ys] = bfloat(acc0);
        yd[1ul * ys] = bfloat(acc1);
        if (has_b2) yd[2ul * ys] = bfloat(acc2);
    }
}

[[max_total_threads_per_threadgroup(32)]]
kernel void bf16_gemv_smalln_1sg_f32(
    const device bfloat* x  [[buffer(0)]],
    const device bfloat* w  [[buffer(1)]],
    device float*        y  [[buffer(2)]],
    constant Bf16SmallNGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row    = tgid.x;
    const uint B      = p.B;
    const uint tile_b = (p.tile_b == 1u) ? 1u : 4u;
    const uint b0     = tgid.y * tile_b;
    if (row >= p.M || b0 >= B) {
        return;
    }

    const uint nb = metal::min(tile_b, B - b0);
    const ulong ns = ulong(p.N);
    const ulong ys = ulong(p.M);
    const device bfloat* w_row = w + ulong(row) * ns;
    const device bfloat* xb    = x + ulong(b0) * ns;
    const uint n256 = p.N & ~255u;
    const bool aligned16 = ((p.N & 7u) == 0u)
        && (((reinterpret_cast<ulong>(x) | reinterpret_cast<ulong>(w)) & 15ul) == 0ul);

    if (nb == 1u) {
        float acc0 = 0.0f;
        if (aligned16) {
            const device uint4* w4 = reinterpret_cast<const device uint4*>(w_row);
            const device uint4* x4 = reinterpret_cast<const device uint4*>(xb);
            for (uint c0 = 0u; c0 < n256; c0 += 256u) {
                const uint idx = (c0 >> 3) + lane;
                const uint4 wv = w4[idx];
                const uint4 xv = x4[idx];
                acc0 = pups_bf4_dot_w4_u2(pups_bf4_to_f4(wv.xy), xv.xy, acc0);
                acc0 = pups_bf4_dot_w4_u2(pups_bf4_to_f4(wv.zw), xv.zw, acc0);
            }
            for (uint c = n256 + lane; c < p.N; c += 32u) {
                acc0 = metal::fma(float(w_row[c]), float(xb[c]), acc0);
            }
        } else {
            for (uint c = lane; c < p.N; c += 32u) {
                acc0 = metal::fma(float(w_row[c]), float(xb[c]), acc0);
            }
        }
        acc0 = metal::simd_sum(acc0);
        if (lane == 0u) {
            y[ulong(b0) * ys + ulong(row)] = acc0;
        }
        return;
    }

    if (nb == 4u) {
        float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
        if (aligned16) {
            const device uint4* w4 = reinterpret_cast<const device uint4*>(w_row);
            const ulong x_u4_stride = ns >> 3;
            const device uint4* x4_0 = reinterpret_cast<const device uint4*>(xb);
            const device uint4* x4_1 = x4_0 + x_u4_stride;
            const device uint4* x4_2 = x4_1 + x_u4_stride;
            const device uint4* x4_3 = x4_2 + x_u4_stride;
            for (uint c0 = 0u; c0 < n256; c0 += 256u) {
                const uint idx = (c0 >> 3) + lane;
                const uint4 wv = w4[idx];
                const float4 wf0 = pups_bf4_to_f4(wv.xy);
                const float4 wf1 = pups_bf4_to_f4(wv.zw);
                const uint4 xv0 = x4_0[idx];
                const uint4 xv1 = x4_1[idx];
                const uint4 xv2 = x4_2[idx];
                const uint4 xv3 = x4_3[idx];
                acc0 = pups_bf4_dot_w4_u2(wf0, xv0.xy, acc0);
                acc0 = pups_bf4_dot_w4_u2(wf1, xv0.zw, acc0);
                acc1 = pups_bf4_dot_w4_u2(wf0, xv1.xy, acc1);
                acc1 = pups_bf4_dot_w4_u2(wf1, xv1.zw, acc1);
                acc2 = pups_bf4_dot_w4_u2(wf0, xv2.xy, acc2);
                acc2 = pups_bf4_dot_w4_u2(wf1, xv2.zw, acc2);
                acc3 = pups_bf4_dot_w4_u2(wf0, xv3.xy, acc3);
                acc3 = pups_bf4_dot_w4_u2(wf1, xv3.zw, acc3);
            }
            for (uint c = n256 + lane; c < p.N; c += 32u) {
                const float wv = float(w_row[c]);
                const device bfloat* xc = xb + ulong(c);
                acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
                acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
                acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
                acc3 = metal::fma(wv, float(xc[3ul * ns]), acc3);
            }
        } else {
            for (uint c = lane; c < p.N; c += 32u) {
                const float wv = float(w_row[c]);
                const device bfloat* xc = xb + ulong(c);
                acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
                acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
                acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
                acc3 = metal::fma(wv, float(xc[3ul * ns]), acc3);
            }
        }
        acc0 = metal::simd_sum(acc0);
        acc1 = metal::simd_sum(acc1);
        acc2 = metal::simd_sum(acc2);
        acc3 = metal::simd_sum(acc3);
        if (lane == 0u) {
            device float* yd = y + ulong(b0) * ys + ulong(row);
            yd[0ul * ys] = acc0;
            yd[1ul * ys] = acc1;
            yd[2ul * ys] = acc2;
            yd[3ul * ys] = acc3;
        }
        return;
    }

    // nb == 2 or nb == 3
    const bool has_b2 = (nb > 2u);
    float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f;
    if (aligned16) {
        const device uint4* w4 = reinterpret_cast<const device uint4*>(w_row);
        const ulong x_u4_stride = ns >> 3;
        const device uint4* x4_0 = reinterpret_cast<const device uint4*>(xb);
        const device uint4* x4_1 = x4_0 + x_u4_stride;
        const device uint4* x4_2 = x4_1 + x_u4_stride;
        for (uint c0 = 0u; c0 < n256; c0 += 256u) {
            const uint idx = (c0 >> 3) + lane;
            const uint4 wv = w4[idx];
            const float4 wf0 = pups_bf4_to_f4(wv.xy);
            const float4 wf1 = pups_bf4_to_f4(wv.zw);
            const uint4 xv0 = x4_0[idx];
            const uint4 xv1 = x4_1[idx];
            acc0 = pups_bf4_dot_w4_u2(wf0, xv0.xy, acc0);
            acc0 = pups_bf4_dot_w4_u2(wf1, xv0.zw, acc0);
            acc1 = pups_bf4_dot_w4_u2(wf0, xv1.xy, acc1);
            acc1 = pups_bf4_dot_w4_u2(wf1, xv1.zw, acc1);
            if (has_b2) {
                const uint4 xv2 = x4_2[idx];
                acc2 = pups_bf4_dot_w4_u2(wf0, xv2.xy, acc2);
                acc2 = pups_bf4_dot_w4_u2(wf1, xv2.zw, acc2);
            }
        }
        for (uint c = n256 + lane; c < p.N; c += 32u) {
            const float wv = float(w_row[c]);
            const device bfloat* xc = xb + ulong(c);
            acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
            acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
            if (has_b2) acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
        }
    } else {
        for (uint c = lane; c < p.N; c += 32u) {
            const float wv = float(w_row[c]);
            const device bfloat* xc = xb + ulong(c);
            acc0 = metal::fma(wv, float(xc[0ul * ns]), acc0);
            acc1 = metal::fma(wv, float(xc[1ul * ns]), acc1);
            if (has_b2) acc2 = metal::fma(wv, float(xc[2ul * ns]), acc2);
        }
    }
    acc0 = metal::simd_sum(acc0);
    acc1 = metal::simd_sum(acc1);
    if (has_b2) acc2 = metal::simd_sum(acc2);
    if (lane == 0u) {
        device float* yd = y + ulong(b0) * ys + ulong(row);
        yd[0ul * ys] = acc0;
        yd[1ul * ys] = acc1;
        if (has_b2) yd[2ul * ys] = acc2;
    }
}
