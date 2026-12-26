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

static inline float pups_silu_f32(float x) {
    return x * pups_sigmoid_f32(x);
}

static inline float pups_softplus_f32(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return metal::exp(x);
    }
    return metal::log(1.0f + metal::exp(x));
}

static inline half pups_to_half_clamped(float v) {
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

static inline void fwht_512_unscaled(thread float v[16], uint lane) {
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

// Orthonormal involutory 64-dim Walsh-Hadamard transform: H_64 = (1/8) * H_{2^6}.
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
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint total_rows = p.T * p.num_groups;
    if (tg_id >= total_rows) {
        return;
    }
    const uint g = tg_id % p.num_groups;
    const ulong x_base = ulong(tg_id) * ulong(p.group_dim);
    const ulong w_base = (p.share_w != 0u) ? 0ul : (ulong(g) * ulong(p.group_dim));

    float ss = 0.0f;
    for (uint c = tid; c < p.group_dim; c += 256u) {
        const float v = float(x[x_base + ulong(c)]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);

    threadgroup float sg_ss[8];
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
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_position_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint total_rows = p.T * p.num_groups;
    if (tg_id >= total_rows) {
        return;
    }
    const uint g = tg_id % p.num_groups;
    const ulong x_base = ulong(tg_id) * ulong(p.group_dim);
    const ulong w_base = (p.share_w != 0u) ? 0ul : (ulong(g) * ulong(p.group_dim));

    float ss = 0.0f;
    for (uint c = tid; c < p.group_dim; c += 256u) {
        const float v = float(x[x_base + ulong(c)]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);

    threadgroup float sg_ss[8];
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
