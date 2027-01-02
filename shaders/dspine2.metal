// =============================================================================
// dspine2.metal — DSpine2 Zero-Draft-KV Speculative Drafter Metal Kernels
// Target: tencent/Qwen4-35B-A3B-DSpine2-b8 (Apache-2.0, B = 7 draft tokens)
// Compatibility: Apple Silicon Metal 3.1 & Metal 4.0 under MTLMathModeFast
// Self-contained: all helpers & structs prefixed ds2_ for zero symbol collisions.
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_atomic>
using namespace metal;

#ifndef DS2_LOG2E_F
#define DS2_LOG2E_F 1.4426950408889634f
#endif
#ifndef DS2_LN2_F
#define DS2_LN2_F 0.6931471805599453f
#endif

// =============================================================================
// Helpers (MTLMathModeFast-safe, 0 warnings on Metal 3.1 & Metal 4.0)
// =============================================================================

static inline float ds2_sigmoid_f32(float x) {
    const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return (x < 0.0f) ? y : (1.0f - y);
}

static inline float ds2_silu_f32(float x) {
    return x * ds2_sigmoid_f32(x);
}

static inline float ds2_softplus_f32(float x) {
    return (x > 20.0f) ? x : metal::log(1.0f + metal::precise::exp(x));
}

static inline float ds2_logaddexp(float a, float b) {
    const float hi = metal::max(a, b);
    const float lo = metal::min(a, b);
    return hi + metal::log(1.0f + metal::precise::exp(lo - hi));
}

static inline bool ds2_is_nan_f32(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

static inline uint ds2_f32_ordered_key(float x) {
    const uint bits = as_type<uint>(x);
    if ((bits & 0x7FFFFFFFu) > 0x7F800000u) {
        return 0u; // NaN sorts lowest
    }
    return ((bits & 0x80000000u) != 0u) ? (~bits) : (bits | 0x80000000u);
}

static inline bool ds2_topk_better(float cur_v, uint cur_i, float best_v, uint best_i) {
    if (cur_i == 0xFFFFFFFFu) {
        return false;
    }
    if (best_i == 0xFFFFFFFFu) {
        return true;
    }
    const bool cur_nan  = ds2_is_nan_f32(cur_v);
    const bool best_nan = ds2_is_nan_f32(best_v);
    if (cur_nan) {
        return best_nan && (cur_i < best_i);
    }
    if (best_nan) {
        return true;
    }
    return (cur_v > best_v) || ((cur_v == best_v) && (cur_i < best_i));
}

static inline float4 ds2_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u));
}

// Exact same TurboQuant-4 Hadamard-64 centroids, Rademacher signs, and FWHT-64 as gdn_qsa.metal
constant float kDs2Tq4Centroids[16] = {
    -2.7325896f, -2.0690172f, -1.6180464f, -1.2562312f,
    -0.9423405f, -0.6567591f, -0.3880483f, -0.1283950f,
     0.1283950f,  0.3880483f,  0.6567591f,  0.9423405f,
     1.2562312f,  1.6180464f,  2.0690172f,  2.7325896f
};

static inline float ds2_tq4_sign(uint g) {
    uint h = g * 0x9E3779B9u + 0x7F4A7C15u;
    h ^= h >> 16;
    h *= 0x85EBCA6Bu;
    h ^= h >> 13;
    return ((h & 1u) != 0u) ? 1.0f : -1.0f;
}

static inline void ds2_fwht_64_scaled(thread float& a, thread float& b, uint lane) {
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

// =============================================================================
// 1. Elementwise SiLU & SwiGLU
// =============================================================================

struct Ds2SiluParams {
    uint count;
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void ds2_silu_bf16(
    const device bfloat* x   [[buffer(0)]],
    device bfloat*       out [[buffer(1)]],
    constant Ds2SiluParams& p [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    if (gid < p.count) {
        out[gid] = bfloat(ds2_silu_f32(float(x[gid])));
    }
}

struct Ds2SwigluParams {
    uint rows;
    uint inter;
    uint pad0;
    uint pad1;
};

kernel void ds2_swiglu_bf16(
    const device bfloat* gu  [[buffer(0)]], // [rows, 2 * inter]
    device bfloat*       out [[buffer(1)]], // [rows, inter]
    constant Ds2SwigluParams& p [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (r >= p.rows || c >= p.inter) {
        return;
    }
    const ulong base = ulong(r) * ulong(p.inter) * 2ul;
    const float g = float(gu[base + ulong(c)]);
    const float u = float(gu[base + ulong(p.inter) + ulong(c)]);
    out[ulong(r) * ulong(p.inter) + ulong(c)] = bfloat(ds2_silu_f32(g) * u);
}

// =============================================================================
// 2. Stage 1 Entry Kernels (aux_fusion, taps6, res_ctx, mtp_slot0, slot_init, h0..h6)
// =============================================================================

struct Ds2EntryParams {
    uint  H;     // 2048
    uint  valid; // 1 if anc_pos > 0, else 0
    float eps;   // 1e-6f
    uint  pad;
};

// Grid: threadgroups = (1, 6, 1), threads = (256, 1, 1) (8 SGs)
// tg_y = 0..4: aux_cat[i] = rms(aux[i], aux_norm[i]), taps6[i] = aux[i]*vp, res_ctx[i] = probs[i,:] @ taps6
// tg_y = 5:    taps6[5] = h_prev * vp
[[max_total_threads_per_threadgroup(256)]]
kernel void ds2_entry_aux_and_taps(
    const device bfloat* aux_prev   [[buffer(0)]], // [5, H]
    const device float*  aux_norms  [[buffer(1)]], // [5, H] f32
    const device bfloat* h_prev     [[buffer(2)]], // [H]
    const device float*  probs_5x6  [[buffer(3)]], // [5, 6] f32
    device bfloat*       aux_cat    [[buffer(4)]], // [5 * H]
    device bfloat*       taps6      [[buffer(5)]], // [6 * H]
    device bfloat*       res_ctx    [[buffer(6)]], // [5 * H]
    constant Ds2EntryParams& p      [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = tgid.y;
    const uint H = p.H;
    if (row >= 6u) {
        return;
    }

    if (row == 5u) {
        device bfloat* dst = taps6 + 5ul * ulong(H);
        for (uint c = tid; c < H; c += 256u) {
            dst[c] = (p.valid != 0u) ? h_prev[c] : bfloat(0.0f);
        }
        return;
    }

    threadgroup float tg_ss[8];
    const device bfloat* src = aux_prev + ulong(row) * ulong(H);
    const device float*  nw  = aux_norms + ulong(row) * ulong(H);
    device bfloat* dst_cat   = aux_cat + ulong(row) * ulong(H);
    device bfloat* dst_tap   = taps6 + ulong(row) * ulong(H);
    device bfloat* dst_res   = res_ctx + ulong(row) * ulong(H);

    if (p.valid == 0u) {
        for (uint c = tid; c < H; c += 256u) {
            dst_cat[c] = bfloat(0.0f);
            dst_tap[c] = bfloat(0.0f);
            dst_res[c] = bfloat(0.0f);
        }
        return;
    }

    float ss = 0.0f;
    for (uint c = tid; c < H; c += 256u) {
        const float v = float(src[c]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (lane == 0u) {
        tg_ss[sg] = ss;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) {
        tot += tg_ss[s];
    }
    const float inv_rms = metal::precise::rsqrt(tot / float(H) + p.eps);

    const float p0 = probs_5x6[row * 6u + 0u];
    const float p1 = probs_5x6[row * 6u + 1u];
    const float p2 = probs_5x6[row * 6u + 2u];
    const float p3 = probs_5x6[row * 6u + 3u];
    const float p4 = probs_5x6[row * 6u + 4u];
    const float p5 = probs_5x6[row * 6u + 5u];

    for (uint c = tid; c < H; c += 256u) {
        const float v = float(src[c]);
        dst_cat[c] = bfloat(v * inv_rms * nw[c]);
        dst_tap[c] = src[c];
        float rc = p0 * float(aux_prev[0ul * ulong(H) + ulong(c)]);
        rc = metal::fma(p1, float(aux_prev[1ul * ulong(H) + ulong(c)]), rc);
        rc = metal::fma(p2, float(aux_prev[2ul * ulong(H) + ulong(c)]), rc);
        rc = metal::fma(p3, float(aux_prev[3ul * ulong(H) + ulong(c)]), rc);
        rc = metal::fma(p4, float(aux_prev[4ul * ulong(H) + ulong(c)]), rc);
        rc = metal::fma(p5, float(h_prev[c]), rc);
        dst_res[c] = bfloat(rc);
    }
}

// Grid: threadgroups = (1, 7, 1), threads = (256, 1, 1)
// tg_y = 0: anc_rms, mtp_cat[0..H], si_cat[0..H]
// tg_y = 1: h_fused -> mtp_cat[H..2H], si_cat[H..2H]
// tg_y = 2..6 (l=0..4): ctx5[l] = rms(base_ctx + res_ctx[l], ctx_norm_w)
[[max_total_threads_per_threadgroup(256)]]
kernel void ds2_entry_embed_and_cats(
    const device bfloat* raw_e       [[buffer(0)]],  // [H]
    const device bfloat* h_prev      [[buffer(1)]],  // [H]
    const device bfloat* aux_up_out  [[buffer(2)]],  // [H]
    const device float*  mtp_ew      [[buffer(3)]],  // [H] f32
    const device float*  mtp_hw      [[buffer(4)]],  // [H] f32
    const device float*  si_ew       [[buffer(5)]],  // [H] f32
    const device float*  si_hw       [[buffer(6)]],  // [H] f32
    const device bfloat* base_ctx    [[buffer(7)]],  // [H]
    const device bfloat* res_ctx     [[buffer(8)]],  // [5, H]
    const device float*  ctx_norm_w  [[buffer(9)]],  // [H] f32
    device float*        anc_rms_out [[buffer(10)]], // [1] f32
    device bfloat*       mtp_cat     [[buffer(11)]], // [2 * H]
    device bfloat*       si_cat      [[buffer(12)]], // [2 * H]
    device bfloat*       ctx5        [[buffer(13)]], // [5, H]
    constant Ds2EntryParams& p       [[buffer(14)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint kind = tgid.y;
    const uint H = p.H;
    if (kind >= 7u) {
        return;
    }

    threadgroup float tg_ss[8];

    if (kind == 0u) {
        float ss = 0.0f;
        for (uint c = tid; c < H; c += 256u) {
            const float v = float(raw_e[c]);
            ss = metal::fma(v, v, ss);
        }
        ss = metal::simd_sum(ss);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) tot += tg_ss[s];
        const float e_sq = tot / float(H);
        const float inv_e = metal::precise::rsqrt(e_sq + p.eps);
        if (tid == 0u) {
            anc_rms_out[0] = metal::sqrt(metal::max(e_sq, 1e-6f));
        }
        for (uint c = tid; c < H; c += 256u) {
            const float v = float(raw_e[c]) * inv_e;
            mtp_cat[c] = bfloat(v * mtp_ew[c]);
            si_cat[c]  = bfloat(v * si_ew[c]);
        }
    } else if (kind == 1u) {
        if (p.valid == 0u) {
            for (uint c = tid; c < H; c += 256u) {
                mtp_cat[H + c] = bfloat(0.0f);
                si_cat[H + c]  = bfloat(0.0f);
            }
            return;
        }
        float ss = 0.0f;
        for (uint c = tid; c < H; c += 256u) {
            const float v = float(bfloat(float(h_prev[c]) + float(aux_up_out[c])));
            ss = metal::fma(v, v, ss);
        }
        ss = metal::simd_sum(ss);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) tot += tg_ss[s];
        const float inv_h = metal::precise::rsqrt(tot / float(H) + p.eps);
        for (uint c = tid; c < H; c += 256u) {
            const float v = float(bfloat(float(h_prev[c]) + float(aux_up_out[c]))) * inv_h;
            mtp_cat[H + c] = bfloat(v * mtp_hw[c]);
            si_cat[H + c]  = bfloat(v * si_hw[c]);
        }
    } else {
        const uint l = kind - 2u;
        const device bfloat* rc = res_ctx + ulong(l) * ulong(H);
        device bfloat* dst = ctx5 + ulong(l) * ulong(H);
        float ss = 0.0f;
        for (uint c = tid; c < H; c += 256u) {
            const float v = float(bfloat(float(base_ctx[c]) + float(rc[c])));
            ss = metal::fma(v, v, ss);
        }
        ss = metal::simd_sum(ss);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float tot = 0.0f;
        #pragma unroll
        for (uint s = 0u; s < 8u; ++s) tot += tg_ss[s];
        const float inv_c = metal::precise::rsqrt(tot / float(H) + p.eps);
        for (uint c = tid; c < H; c += 256u) {
            const float v = float(bfloat(float(base_ctx[c]) + float(rc[c])));
            dst[c] = bfloat(v * inv_c * ctx_norm_w[c]);
        }
    }
}

// Grid: threadgroups = (1, 7, 1), threads = (256, 1, 1)
// Assembles h[0..6] = [h0; hs] (+ ctx_delta0 if valid) and computes hn = rms(h, in_norm0).
[[max_total_threads_per_threadgroup(256)]]
kernel void ds2_entry_assemble_h(
    const device bfloat* raw_e      [[buffer(0)]], // [H]
    const device bfloat* mtp_delta  [[buffer(1)]], // [H]
    const device bfloat* si_embed   [[buffer(2)]], // [6, H]
    const device bfloat* tail_delta [[buffer(3)]], // [6, H]
    const device float*  anc_rms_in [[buffer(4)]], // [1] f32
    const device bfloat* ctx_delta0 [[buffer(5)]], // [H]
    const device float*  in_norm0   [[buffer(6)]], // [H] f32
    device bfloat*       h_out      [[buffer(7)]], // [7, H]
    device bfloat*       hn_out     [[buffer(8)]], // [7, H]
    constant Ds2EntryParams& p      [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint b = tgid.y;
    const uint H = p.H;
    if (b >= 7u) {
        return;
    }

    threadgroup float tg_ss[8];
    const float anc_rms = anc_rms_in[0];
    device bfloat* h_row  = h_out  + ulong(b) * ulong(H);
    device bfloat* hn_row = hn_out + ulong(b) * ulong(H);

    float ss = 0.0f;
    for (uint c = tid; c < H; c += 256u) {
        float v;
        if (b == 0u) {
            v = (p.valid != 0u)
                ? float(bfloat(float(raw_e[c]) + float(mtp_delta[c])))
                : float(raw_e[c]);
        } else {
            const ulong joff = ulong(b - 1u) * ulong(H) + ulong(c);
            v = float(bfloat(anc_rms * (float(si_embed[joff]) + float(tail_delta[joff]))));
        }
        if (p.valid != 0u) {
            v = float(bfloat(v + float(ctx_delta0[c])));
        }
        h_row[c] = bfloat(v);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (lane == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) tot += tg_ss[s];
    const float inv_rms = metal::precise::rsqrt(tot / float(H) + p.eps);

    for (uint c = tid; c < H; c += 256u) {
        hn_row[c] = bfloat(float(h_row[c]) * inv_rms * in_norm0[c]);
    }
}

struct Ds2BroadcastNormParams {
    uint  B;
    uint  H;
    uint  add_ctx; // 1 -> h[b] += ctx_delta before norm
    float eps;
};

// Grid: threadgroups = (1, B, 1), threads = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ds2_add_broadcast_and_rmsnorm(
    device bfloat*       h_inout   [[buffer(0)]], // [B, H]
    const device bfloat* ctx_delta [[buffer(1)]], // [H]
    const device float*  norm_w    [[buffer(2)]], // [H] f32
    device bfloat*       hn_out    [[buffer(3)]], // [B, H]
    constant Ds2BroadcastNormParams& p [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint b = tgid.y;
    const uint H = p.H;
    if (b >= p.B) {
        return;
    }

    threadgroup float tg_ss[8];
    device bfloat* h_row  = h_inout + ulong(b) * ulong(H);
    device bfloat* hn_row = hn_out  + ulong(b) * ulong(H);

    float ss = 0.0f;
    for (uint c = tid; c < H; c += 256u) {
        float v = float(h_row[c]);
        if (p.add_ctx != 0u) {
            v = float(bfloat(v + float(ctx_delta[c])));
            h_row[c] = bfloat(v);
        }
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (lane == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) tot += tg_ss[s];
    const float inv_rms = metal::precise::rsqrt(tot / float(H) + p.eps);

    for (uint c = tid; c < H; c += 256u) {
        hn_row[c] = bfloat(float(h_row[c]) * inv_rms * norm_w[c]);
    }
}

// =============================================================================
// 3. QSA Reader: Q/K Prep + Direct Hadamard-64 TQ4 Prefix + Causal Block + Sink
// =============================================================================

struct Ds2QsaPrepParams {
    uint  B;             // 7
    int   anc_pos;       // starting RoPE position a
    float eps;           // 1e-6f
    float neg_log2_step; // -log2(1e7) / 32.0f
};

// Grid: threadgroups = (20, B, 1), threads = (128, 1, 1) (4 SGs = 4 x 64-dim blocks)
[[max_total_threads_per_threadgroup(128)]]
kernel void ds2_qsa_qk_prep(
    const device bfloat* q_gate_in  [[buffer(0)]], // [B, 8192] ([B, 16, 512])
    const device bfloat* kv_in      [[buffer(1)]], // [B, 1024] ([B, 512 K + 512 V])
    const device float*  q_norm_1p  [[buffer(2)]], // [256] f32 (1.0 + q_norm)
    const device float*  k_norm_1p  [[buffer(3)]], // [256] f32 (1.0 + k_norm)
    const device float*  q_scale_1p [[buffer(4)]], // [16, 256] f32 (1.0 + q_scale)
    device bfloat*       q_out      [[buffer(5)]], // [16, B, 256]
    device bfloat*       gate_out   [[buffer(6)]], // [B, 4096]
    device bfloat*       k_blk_out  [[buffer(7)]], // [2, B, 256]
    device bfloat*       v_blk_out  [[buffer(8)]], // [2, B, 256]
    constant Ds2QsaPrepParams& p    [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    const uint kind = tgid.x;
    const uint t    = tgid.y;
    if (kind >= 20u || t >= p.B) {
        return;
    }
    const uint g0 = sg * 64u + lane * 2u;
    const float pos_f = float(p.anc_pos + int(t));
    threadgroup float tg_ss[4];

    if (kind < 16u) {
        const uint h = kind;
        const device bfloat* src = q_gate_in + ulong(t) * 8192ul + ulong(h) * 512ul;
        float a = float(src[g0]);
        float b = float(src[g0 + 1u]);

        device bfloat* g_dst = gate_out + (ulong(t) * 16ul + ulong(h)) * 256ul;
        g_dst[g0]      = src[256u + g0];
        g_dst[g0 + 1u] = src[256u + g0 + 1u];

        const float ss = metal::simd_sum(a * a + b * b);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = metal::precise::rsqrt(
            (tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) * (1.0f / 256.0f) + p.eps);

        a = float(bfloat((a * inv_rms) * q_norm_1p[g0]));
        b = float(bfloat((b * inv_rms) * q_norm_1p[g0 + 1u]));

        if (sg == 0u) {
            const float pa = metal::simd_shuffle_xor(a, ushort(16));
            const float pb = metal::simd_shuffle_xor(b, ushort(16));
            const uint f0 = (lane & 15u) * 2u;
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
            a = float(bfloat(a));
            b = float(bfloat(b));
        }

        const device float* qsc = q_scale_1p + ulong(h) * 256ul;
        const float sc0 = float(bfloat(qsc[g0]));
        const float sc1 = float(bfloat(qsc[g0 + 1u]));
        device bfloat* dst = q_out + (ulong(h) * ulong(p.B) + ulong(t)) * 256ul;
        dst[g0]      = bfloat(a * sc0);
        dst[g0 + 1u] = bfloat(b * sc1);
    } else if (kind < 18u) {
        const uint kv_h = kind - 16u;
        const device bfloat* src = kv_in + ulong(t) * 1024ul + ulong(kv_h) * 256ul;
        float a = float(src[g0]);
        float b = float(src[g0 + 1u]);

        const float ss = metal::simd_sum(a * a + b * b);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_rms = metal::precise::rsqrt(
            (tg_ss[0] + tg_ss[1] + tg_ss[2] + tg_ss[3]) * (1.0f / 256.0f) + p.eps);

        a = float(bfloat((a * inv_rms) * k_norm_1p[g0]));
        b = float(bfloat((b * inv_rms) * k_norm_1p[g0 + 1u]));

        if (sg == 0u) {
            const float pa = metal::simd_shuffle_xor(a, ushort(16));
            const float pb = metal::simd_shuffle_xor(b, ushort(16));
            const uint f0 = (lane & 15u) * 2u;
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
        device bfloat* dst = k_blk_out + (ulong(kv_h) * ulong(p.B) + ulong(t)) * 256ul;
        dst[g0]      = bfloat(a);
        dst[g0 + 1u] = bfloat(b);
    } else {
        const uint kv_h = kind - 18u;
        const device bfloat* src = kv_in + ulong(t) * 1024ul + 512ul + ulong(kv_h) * 256ul;
        device bfloat* dst = v_blk_out + (ulong(kv_h) * ulong(p.B) + ulong(t)) * 256ul;
        dst[g0]      = src[g0];
        dst[g0 + 1u] = src[g0 + 1u];
    }
}

struct Ds2FilterSparseParams {
    uint k_sel_in;
    uint max_out;
    int  tail_start;
    uint pad;
};

// Grid: (1, 1, 1), TG: (1, 1, 1) — filters indexer top-k blocks strictly < tail_start (max 384).
kernel void ds2_filter_sparse_blocks(
    const device int* sel_in  [[buffer(0)]],
    device int*       sel_out [[buffer(1)]],
    device uint*      n_out   [[buffer(2)]],
    constant Ds2FilterSparseParams& p [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid != 0u) {
        return;
    }
    uint cnt = 0u;
    for (uint i = 0u; i < p.k_sel_in && cnt < p.max_out; ++i) {
        const int blk = sel_in[i];
        if (blk >= 0 && (blk * 4 + 3) < p.tail_start) {
            sel_out[cnt++] = blk;
        }
    }
    for (uint i = cnt; i < p.max_out; ++i) {
        sel_out[i] = -1;
    }
    n_out[0] = cnt;
}

static inline float ds2_tq4_kdot_tok(
    const device uchar* kcp,
    float4 sk,
    const thread float (&qa)[4],
    const thread float (&qb)[4])
{
    const uchar b0 = kcp[0u];
    const uchar b1 = kcp[32u];
    const uchar b2 = kcp[64u];
    const uchar b3 = kcp[96u];
    float dot = metal::fma(qa[0], kDs2Tq4Centroids[b0 & 0x0Fu], qb[0] * kDs2Tq4Centroids[b0 >> 4]) * sk.x;
    dot = metal::fma(metal::fma(qa[1], kDs2Tq4Centroids[b1 & 0x0Fu], qb[1] * kDs2Tq4Centroids[b1 >> 4]), sk.y, dot);
    dot = metal::fma(metal::fma(qa[2], kDs2Tq4Centroids[b2 & 0x0Fu], qb[2] * kDs2Tq4Centroids[b2 >> 4]), sk.z, dot);
    dot = metal::fma(metal::fma(qa[3], kDs2Tq4Centroids[b3 & 0x0Fu], qb[3] * kDs2Tq4Centroids[b3 >> 4]), sk.w, dot);
    return dot;
}

static inline void ds2_tq4_vacc_tok(
    const device uchar* vcp,
    float4 sv,
    thread float (&acca)[4],
    thread float (&accb)[4])
{
    const uchar b0 = vcp[0u];
    const uchar b1 = vcp[32u];
    const uchar b2 = vcp[64u];
    const uchar b3 = vcp[96u];
    acca[0] = metal::fma(sv.x, kDs2Tq4Centroids[b0 & 0x0Fu], acca[0]);
    accb[0] = metal::fma(sv.x, kDs2Tq4Centroids[b0 >> 4],    accb[0]);
    acca[1] = metal::fma(sv.y, kDs2Tq4Centroids[b1 & 0x0Fu], acca[1]);
    accb[1] = metal::fma(sv.y, kDs2Tq4Centroids[b1 >> 4],    accb[1]);
    acca[2] = metal::fma(sv.z, kDs2Tq4Centroids[b2 & 0x0Fu], acca[2]);
    accb[2] = metal::fma(sv.z, kDs2Tq4Centroids[b2 >> 4],    accb[2]);
    acca[3] = metal::fma(sv.w, kDs2Tq4Centroids[b3 & 0x0Fu], acca[3]);
    accb[3] = metal::fma(sv.w, kDs2Tq4Centroids[b3 >> 4],    accb[3]);
}

static inline void ds2_tq4_step4(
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
    const float d0 = metal::simd_sum(ds2_tq4_kdot_tok(kc0 +   0ul, float4(ks4[0]), qa, qb));
    const float d1 = metal::simd_sum(ds2_tq4_kdot_tok(kc0 + 128ul, float4(ks4[1]), qa, qb));
    const float d2 = metal::simd_sum(ds2_tq4_kdot_tok(kc0 + 256ul, float4(ks4[2]), qa, qb));
    const float d3 = metal::simd_sum(ds2_tq4_kdot_tok(kc0 + 384ul, float4(ks4[3]), qa, qb));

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
    ds2_tq4_vacc_tok(vc0 +   0ul, float4(vs4[0]) * p0, acca, accb);
    ds2_tq4_vacc_tok(vc0 + 128ul, float4(vs4[1]) * p1, acca, accb);
    ds2_tq4_vacc_tok(vc0 + 256ul, float4(vs4[2]) * p2, acca, accb);
    ds2_tq4_vacc_tok(vc0 + 384ul, float4(vs4[3]) * p3, acca, accb);
}

static inline void ds2_tq4_step1(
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
    const float dot = metal::simd_sum(ds2_tq4_kdot_tok(kcp, float4(*ksp), qa, qb));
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
    ds2_tq4_vacc_tok(vcp, float4(*vsp) * pr, acca, accb);
}

struct Ds2QsaAttnParams {
    uint  B;          // 7
    uint  k_cap;      // target QSA gpu_cap
    int   prefix_len; // committed prefix length a (tokens [0..a))
    int   tail_start; // a - 512 when sparse, else 0
    uint  splits;     // split-KV count (1 or 4)
    uint  has_sparse; // 1 -> sparse blocks + local tail [tail_start..a), 0 -> dense [0..a)
    uint  has_pre;    // 1 -> prefix_len > 0, 0 -> empty prefix
    float scale;      // 0.0625f
};

// Pass 1: Direct Hadamard-64 TQ4 Prefix Attention (0 TG SRAM, split-KV across splits).
// Grid: threadgroups = (1, 2, B * splits), threads = (32, 8, 1) (256 threads = 8 Q heads per KV head)
[[max_total_threads_per_threadgroup(256)]]
kernel void ds2_qsa_tq4_attn_p1(
    const device bfloat* q             [[buffer(0)]], // [16, B, 256]
    const device uchar*  k_codes       [[buffer(1)]], // [2, k_cap, 128]
    const device half*   k_scales      [[buffer(2)]], // [2, k_cap, 4]
    const device uchar*  v_codes       [[buffer(3)]], // [2, k_cap, 128]
    const device half*   v_scales      [[buffer(4)]], // [2, k_cap, 4]
    const device int*    sel_blocks    [[buffer(5)]], // [<= 384] filtered sparse block IDs
    const device uint*   n_sparse_ptr  [[buffer(6)]], // [1] u32 valid sparse block count
    device float*        part_o        [[buffer(7)]], // [16, B, splits, 256] f32 (H64 domain)
    device float*        part_m        [[buffer(8)]], // [16, B, splits] f32 (base-2)
    device float*        part_l        [[buffer(9)]], // [16, B, splits] f32
    constant Ds2QsaAttnParams& p       [[buffer(10)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr int D = 256;
    constexpr int NB = 4;
    constexpr int C_TOK = 128;

    const uint kv_h  = tgid.y;
    const uint q_sp  = tgid.z;
    const uint q_idx = q_sp / p.splits;
    const uint sp    = q_sp % p.splits;
    if (kv_h >= 2u || q_idx >= p.B) {
        return;
    }
    const uint q_h = kv_h * 8u + sg;
    const float scale_log2 = p.scale * DS2_LOG2E_F;

    const device bfloat* qp = q + (ulong(q_h) * ulong(p.B) + ulong(q_idx)) * ulong(D);
    float qa[NB], qb[NB], acca[NB], accb[NB];
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint g0 = uint(b) * 64u + lane * 2u;
        qa[b] = float(qp[g0]) * ds2_tq4_sign(g0);
        qb[b] = float(qp[g0 + 1u]) * ds2_tq4_sign(g0 + 1u);
        ds2_fwht_64_scaled(qa[b], qb[b], lane);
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

    const int n_tok = metal::min(p.prefix_len, int(p.k_cap));

    if (p.has_sparse == 0u) {
        const int complete_blks = n_tok / 4;
        const int b_start = (int(sp) * complete_blks) / int(p.splits);
        const int b_end   = ((int(sp) + 1) * complete_blks) / int(p.splits);
        const int tok_end = (sp + 1u == p.splits) ? n_tok : (b_end * 4);
        int tok = b_start * 4;
        const device uchar* kc_p = kc_head + ulong(tok) * ulong(C_TOK);
        const device half4* ks_p = ks_head + ulong(tok);
        const device uchar* vc_p = vc_head + ulong(tok) * ulong(C_TOK);
        const device half4* vs_p = vs_head + ulong(tok);
        for (; tok + 4 <= tok_end; tok += 4, kc_p += 512ul, ks_p += 4ul, vc_p += 512ul, vs_p += 4ul) {
            ds2_tq4_step4(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
        }
        for (; tok < tok_end; ++tok, kc_p += 128ul, ks_p += 1ul, vc_p += 128ul, vs_p += 1ul) {
            ds2_tq4_step1(kc_p, ks_p, vc_p, vs_p, qa, qb, acca, accb, m, l);
        }
    } else {
        const int n_sparse = int(n_sparse_ptr[0]);
        const int loc_start = metal::max(0, metal::min(p.tail_start, n_tok));
        const int loc_len = n_tok - loc_start;
        const int loc_blks = loc_len / 4;
        const int total_blks = n_sparse + loc_blks;
        const int i_start = (int(sp) * total_blks) / int(p.splits);
        const int i_end   = ((int(sp) + 1) * total_blks) / int(p.splits);

        for (int idx = i_start; idx < i_end; ++idx) {
            int tok0;
            if (idx < n_sparse) {
                const int blk = sel_blocks[idx];
                if (blk < 0 || blk * 4 + 4 > n_tok) {
                    continue;
                }
                tok0 = blk * 4;
            } else {
                tok0 = loc_start + (idx - n_sparse) * 4;
            }
            ds2_tq4_step4(
                kc_head + ulong(tok0) * ulong(C_TOK),
                ks_head + ulong(tok0),
                vc_head + ulong(tok0) * ulong(C_TOK),
                vs_head + ulong(tok0),
                qa, qb, acca, accb, m, l);
        }
        if (sp + 1u == p.splits) {
            const int rem_start = loc_start + loc_blks * 4;
            for (int tok = rem_start; tok < n_tok; ++tok) {
                ds2_tq4_step1(
                    kc_head + ulong(tok) * ulong(C_TOK),
                    ks_head + ulong(tok),
                    vc_head + ulong(tok) * ulong(C_TOK),
                    vs_head + ulong(tok),
                    qa, qb, acca, accb, m, l);
            }
        }
    }

    const ulong slot = (ulong(q_h) * ulong(p.B) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
    device float* po = part_o + slot * ulong(D);
    #pragma unroll
    for (int b = 0; b < NB; ++b) {
        const uint g0 = uint(b) * 64u + lane * 2u;
        po[g0]      = acca[b];
        po[g0 + 1u] = accb[b];
    }
    if (lane == 0u) {
        part_m[slot] = (l > 0.0f) ? m : -1e30f;
        part_l[slot] = l;
    }
}

// Pass 2: Merge TQ4 prefix splits + inverse FWHT-64 + in-block causal BF16 SDPA + Sink + Gate!
// Grid: threadgroups = (1, 16, B), threads = (32, 4, 1) (4 SGs = 4 x 64-dim blocks)
[[max_total_threads_per_threadgroup(128)]]
kernel void ds2_qsa_tq4_attn_p2(
    const device bfloat* q           [[buffer(0)]],  // [16, B, 256]
    const device bfloat* k_blk       [[buffer(1)]],  // [2, B, 256]
    const device bfloat* v_blk       [[buffer(2)]],  // [2, B, 256]
    const device float*  part_o      [[buffer(3)]],  // [16, B, splits, 256]
    const device float*  part_m      [[buffer(4)]],  // [16, B, splits]
    const device float*  part_l      [[buffer(5)]],  // [16, B, splits]
    const device float*  sink_logits [[buffer(6)]],  // [16] f32 (natural log)
    const device bfloat* gate        [[buffer(7)]],  // [B, 4096]
    device bfloat*       out         [[buffer(8)]],  // [B, 4096]
    constant Ds2QsaAttnParams& p     [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3 (block b = sg)
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint D = 256u;
    const uint q_h   = tgid.y;
    const uint q_idx = tgid.z;
    if (q_h >= 16u || q_idx >= p.B) {
        return;
    }
    const uint kv_h = q_h >> 3;
    const uint g0   = sg * 64u + lane * 2u;

    // 1. Prefix split merge + inverse Hadamard-64
    bool has_pre_valid = false;
    float lse_pre = -1e30f;
    float o_pre_a = 0.0f;
    float o_pre_b = 0.0f;

    if (p.has_pre != 0u) {
        const ulong base = (ulong(q_h) * ulong(p.B) + ulong(q_idx)) * ulong(p.splits);
        float m_pre = -1e30f;
        for (uint sp = 0u; sp < p.splits; ++sp) {
            if (part_l[base + ulong(sp)] > 0.0f) {
                const float mv = part_m[base + ulong(sp)];
                if (!has_pre_valid || mv > m_pre) {
                    m_pre = mv;
                    has_pre_valid = true;
                }
            }
        }
        if (has_pre_valid) {
            float l_pre = 0.0f;
            float acc_a = 0.0f;
            float acc_b = 0.0f;
            for (uint sp = 0u; sp < p.splits; ++sp) {
                const float lv = part_l[base + ulong(sp)];
                if (lv <= 0.0f) {
                    continue;
                }
                const float w = metal::fast::exp2(part_m[base + ulong(sp)] - m_pre);
                l_pre += w * lv;
                const device float* po = part_o + (base + ulong(sp)) * ulong(D);
                acc_a = metal::fma(w, po[g0], acc_a);
                acc_b = metal::fma(w, po[g0 + 1u], acc_b);
            }
            if (l_pre > 0.0f) {
                const float inv_l = 1.0f / l_pre;
                float a = acc_a * inv_l;
                float b = acc_b * inv_l;
                ds2_fwht_64_scaled(a, b, lane);
                o_pre_a = a * ds2_tq4_sign(g0);
                o_pre_b = b * ds2_tq4_sign(g0 + 1u);
                lse_pre = (m_pre + metal::log2(l_pre)) * DS2_LN2_F;
            } else {
                has_pre_valid = false;
            }
        }
    }

    // 2. In-block causal BF16 attention over j = 0..=q_idx (<= 7 rows)
    const device bfloat* qp = q + (ulong(q_h) * ulong(p.B) + ulong(q_idx)) * ulong(D);
    const float q_a = float(qp[g0]);
    const float q_b = float(qp[g0 + 1u]);

    threadgroup float tg_dot[4];
    threadgroup float tg_scores[8];

    const uint n_blk = q_idx + 1u;
    for (uint j = 0u; j < n_blk; ++j) {
        const device bfloat* kp = k_blk + (ulong(kv_h) * ulong(p.B) + ulong(j)) * ulong(D);
        const float d_sg = metal::simd_sum(q_a * float(kp[g0]) + q_b * float(kp[g0 + 1u]));
        if (lane == 0u) {
            tg_dot[sg] = d_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u && lane == 0u) {
            tg_scores[j] = ((tg_dot[0] + tg_dot[1]) + (tg_dot[2] + tg_dot[3])) * p.scale;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float m_blk = tg_scores[0];
    for (uint j = 1u; j < n_blk; ++j) {
        m_blk = metal::max(m_blk, tg_scores[j]);
    }
    float l_blk = 0.0f;
    float o_blk_a = 0.0f;
    float o_blk_b = 0.0f;
    for (uint j = 0u; j < n_blk; ++j) {
        const float pj = metal::precise::exp(tg_scores[j] - m_blk);
        l_blk += pj;
        const device bfloat* vp = v_blk + (ulong(kv_h) * ulong(p.B) + ulong(j)) * ulong(D);
        o_blk_a = metal::fma(pj, float(vp[g0]), o_blk_a);
        o_blk_b = metal::fma(pj, float(vp[g0 + 1u]), o_blk_b);
    }
    const float inv_lb = 1.0f / l_blk;
    o_blk_a *= inv_lb;
    o_blk_b *= inv_lb;
    const float lse_blk = m_blk + metal::log(l_blk);

    // 3. Natural-log LSE merge with sink_logits[q_h] + sigmoid(gate)
    const float sink = sink_logits[q_h];
    const float lse_kv  = has_pre_valid ? ds2_logaddexp(lse_pre, lse_blk) : lse_blk;
    const float lse_all = ds2_logaddexp(lse_kv, sink);
    const float w_blk   = metal::precise::exp(lse_blk - lse_all);
    const float w_pre   = has_pre_valid ? metal::precise::exp(lse_pre - lse_all) : 0.0f;

    const ulong out_base = (ulong(q_idx) * 16ul + ulong(q_h)) * ulong(D);
    const float oa = (w_blk * o_blk_a + w_pre * o_pre_a) * ds2_sigmoid_f32(float(gate[out_base + ulong(g0)]));
    const float ob = (w_blk * o_blk_b + w_pre * o_pre_b) * ds2_sigmoid_f32(float(gate[out_base + ulong(g0 + 1u)]));
    out[out_base + ulong(g0)]      = bfloat(oa);
    out[out_base + ulong(g0 + 1u)] = bfloat(ob);
}

// =============================================================================
// 4. Non-Mutating GDN Reader (L2 readonly; L3 & L4 exact 7x7 Neumann WY)
//    Target S [32, 128, 128] FP32 is bound CONST — guaranteed 0-byte mutation!
// =============================================================================

struct Ds2GdnCatParams {
    uint H;              // 2048
    uint B;              // 7
    uint bnd_valid_mask; // bit i (0..2) = 1 if bnd row i is valid
    uint pad;
};

// Grid: threadgroups = (1, 10, 1), threads = (256, 1, 1)
kernel void ds2_gdn_cat_bnd_cur(
    const device bfloat* bnd_x  [[buffer(0)]], // [3, H]
    const device bfloat* hn_cur [[buffer(1)]], // [B, H]
    device bfloat*       out10  [[buffer(2)]], // [3 + B, H]
    constant Ds2GdnCatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const uint row = tgid.y;
    const uint H = p.H;
    if (row >= 3u + p.B) {
        return;
    }
    device bfloat* dst = out10 + ulong(row) * ulong(H);
    if (row < 3u) {
        const bool ok = ((p.bnd_valid_mask >> row) & 1u) != 0u;
        const device bfloat* src = bnd_x + ulong(row) * ulong(H);
        for (uint c = tid; c < H; c += 256u) {
            dst[c] = ok ? src[c] : bfloat(0.0f);
        }
    } else {
        const device bfloat* src = hn_cur + ulong(row - 3u) * ulong(H);
        for (uint c = tid; c < H; c += 256u) {
            dst[c] = src[c];
        }
    }
}

struct Ds2GdnConvParams {
    uint B;              // 7
    uint bnd_valid_mask; // bits 0..2
    uint mode_wy;        // 0 -> readonly (Q only, C=2048), 1 -> inblock_wy (Q,K,V, C=8192 + a,b gates)
    uint pad;
};

// Grid (readonly):   threadgroups = (16, B, 1), threads = (32, 1, 1) (16 Q heads)
// Grid (inblock_wy): threadgroups = (64, B, 1), threads = (32, 1, 1) (16 Q + 16 K + 32 V heads)
// Plus head 0..31 when mode_wy == 1 computes g[b, hv] and beta[b, hv] inside V-head TGs (32..63)!
[[max_total_threads_per_threadgroup(32)]]
kernel void ds2_gdn_conv_and_gates(
    const device bfloat* qkv_all [[buffer(0)]], // [3+B, 2048] (readonly) or [3+B, 8192] (wy)
    const device float*  conv_w  [[buffer(1)]], // [2048, 4] or [8192, 4] f32
    const device bfloat* ab_in   [[buffer(2)]], // [B, 64] bf16 (unused if mode_wy == 0)
    const device float*  a_log   [[buffer(3)]], // [32] f32
    const device float*  dt_bias [[buffer(4)]], // [32] f32
    device float*        q_out   [[buffer(5)]], // [B, 16, 128] f32 (L2-normed, unscaled)
    device float*        k_out   [[buffer(6)]], // [B, 16, 128] f32 (L2-normed)
    device float*        v_out   [[buffer(7)]], // [B, 32, 128] f32
    device float*        g_out   [[buffer(8)]], // [B, 32] f32
    device float*        b_out   [[buffer(9)]], // [B, 32] f32
    constant Ds2GdnConvParams& p [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint blk = tgid.x;
    const uint b   = tgid.y;
    const uint max_blk = (p.mode_wy != 0u) ? 64u : 16u;
    if (blk >= max_blk || b >= p.B) {
        return;
    }

    const ulong stride = (p.mode_wy != 0u) ? 8192ul : 2048ul;
    const uint c_base = blk * 128u + lane * 4u;

    const bool m0 = (b >= 3u) || (((p.bnd_valid_mask >> b) & 1u) != 0u);
    const bool m1 = (b + 1u >= 3u) || (((p.bnd_valid_mask >> (b + 1u)) & 1u) != 0u);
    const bool m2 = (b + 2u >= 3u) || (((p.bnd_valid_mask >> (b + 2u)) & 1u) != 0u);

    const device bfloat* s0 = qkv_all + ulong(b + 0u) * stride + ulong(c_base);
    const device bfloat* s1 = qkv_all + ulong(b + 1u) * stride + ulong(c_base);
    const device bfloat* s2 = qkv_all + ulong(b + 2u) * stride + ulong(c_base);
    const device bfloat* s3 = qkv_all + ulong(b + 3u) * stride + ulong(c_base);

    float4 val;
    #pragma unroll
    for (uint j = 0u; j < 4u; ++j) {
        const device float* wp = conv_w + ulong(c_base + j) * 4ul;
        float acc = wp[3] * float(s3[j]);
        if (m2) acc = metal::fma(wp[2], float(s2[j]), acc);
        if (m1) acc = metal::fma(wp[1], float(s1[j]), acc);
        if (m0) acc = metal::fma(wp[0], float(s0[j]), acc);
        val[j] = ds2_silu_f32(acc);
    }

    if (blk < 32u) {
        // Q (0..15) or K (16..31): L2 norm with eps = 1e-6 (matches drafter.py _l2n)
        const float ss = metal::simd_sum(metal::dot(val, val));
        const float inv = metal::precise::rsqrt(ss + 1e-6f);
        val *= inv;
        if (blk < 16u) {
            device float* dst = q_out + (ulong(b) * 16ul + ulong(blk)) * 128ul + ulong(lane) * 4ul;
            dst[0] = val.x; dst[1] = val.y; dst[2] = val.z; dst[3] = val.w;
        } else {
            const uint hk = blk - 16u;
            device float* dst = k_out + (ulong(b) * 16ul + ulong(hk)) * 128ul + ulong(lane) * 4ul;
            dst[0] = val.x; dst[1] = val.y; dst[2] = val.z; dst[3] = val.w;
        }
    } else {
        // V (32..63) + g & beta gates
        const uint hv = blk - 32u;
        device float* dst = v_out + (ulong(b) * 32ul + ulong(hv)) * 128ul + ulong(lane) * 4ul;
        dst[0] = val.x; dst[1] = val.y; dst[2] = val.z; dst[3] = val.w;
        if (lane == 0u) {
            const device bfloat* ab_row = ab_in + ulong(b) * 64ul;
            const float a_val = float(ab_row[hv]);
            const float b_val = float(ab_row[32u + hv]);
            const float sp = ds2_softplus_f32(a_val + dt_bias[hv]);
            g_out[ulong(b) * 32ul + ulong(hv)] = -metal::precise::exp(a_log[hv]) * sp;
            b_out[ulong(b) * 32ul + ulong(hv)] = ds2_sigmoid_f32(b_val);
        }
    }
}

struct Ds2GdnReadParams {
    uint  B;       // 7
    uint  s_valid; // 1 if anc_pos > 0
    float eps;     // 1e-6f
    float scale;   // 1 / sqrt(128)
};

// Layer 2 Read-Only GDN Reader: reads S [32, 128, 128] FP32 ONCE across all B=7 rows + gated RMSNorm!
// Grid: threadgroups = (32, 1, 1), threads = (128, 1, 1) (4 SGs)
[[max_total_threads_per_threadgroup(128)]]
kernel void ds2_gdn_readonly(
    const device float*  q_in   [[buffer(0)]], // [B, 16, 128] f32
    const device float*  S_ro   [[buffer(1)]], // [32, 128, 128] f32 (CONST READ-ONLY!)
    const device bfloat* z_in   [[buffer(2)]], // [B, 4096] bf16
    const device float*  norm_w [[buffer(3)]], // [128] f32
    device bfloat*       og_out [[buffer(4)]], // [B, 4096] bf16
    constant Ds2GdnReadParams& p [[buffer(5)]],
    uint  hv   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    if (hv >= 32u) {
        return;
    }
    const uint hk = hv >> 1;
    const uint B  = p.B;

    // Stage q[0..B, 128] into TG SRAM (7 * 128 * 4 = 3,584 B)
    alignas(16) threadgroup float q_s[7 * 128];
    alignas(16) threadgroup float o_s[7 * 128]; // 3,584 B (total 7.2 KB <= 12 KB)

    for (uint b = 0u; b < B; ++b) {
        q_s[b * 128u + tid] = q_in[(ulong(b) * 16ul + ulong(hk)) * 128ul + ulong(tid)];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.s_valid != 0u) {
        const device float4* S_head4 = reinterpret_cast<const device float4*>(S_ro + ulong(hv) * 16384ul);
        for (uint dv = sg; dv < 128u; dv += 4u) {
            const float4 sv = S_head4[ulong(dv) * 32ul + ulong(lane)];
            for (uint b = 0u; b < B; ++b) {
                const threadgroup float4* q4 = reinterpret_cast<const threadgroup float4*>(q_s + b * 128u);
                const float d = metal::simd_sum(metal::dot(sv, q4[lane]));
                if (lane == 0u) {
                    o_s[b * 128u + dv] = d * p.scale;
                }
            }
        }
    } else {
        for (uint b = 0u; b < B; ++b) {
            o_s[b * 128u + tid] = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Gated RMSNorm * sigmoid(z): 128 threads = 128 dv channels directly!
    threadgroup float tg_ss[4];
    for (uint b = 0u; b < B; ++b) {
        const float ov = o_s[b * 128u + tid];
        const float ss = metal::simd_sum(ov * ov);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_o = metal::precise::rsqrt(
            ((tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3])) * (1.0f / 128.0f) + p.eps);
        const ulong z_idx = (ulong(b) * 32ul + ulong(hv)) * 128ul + ulong(tid);
        const float zv = float(z_in[z_idx]);
        og_out[z_idx] = bfloat(ov * inv_o * norm_w[tid] * ds2_sigmoid_f32(zv));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Layers 3 & 4 Non-Mutating In-Block 7x7 Neumann WY GDN Reader!
// Exact inverse inv = ((I - L) @ (I + L^2)) @ (I + L^4) + read-only S [32, 128, 128] FP32 + gated RMSNorm!
// Grid: threadgroups = (32, 1, 1), threads = (128, 1, 1) (4 SGs; TG SRAM = 11.6 KB <= 12 KB)
[[max_total_threads_per_threadgroup(128)]]
kernel void ds2_gdn_inblock_wy7(
    const device float*  q_in    [[buffer(0)]], // [B, 16, 128] f32
    const device float*  k_in    [[buffer(1)]], // [B, 16, 128] f32
    const device float*  v_in    [[buffer(2)]], // [B, 32, 128] f32
    const device float*  g_in    [[buffer(3)]], // [B, 32] f32
    const device float*  beta_in [[buffer(4)]], // [B, 32] f32
    const device float*  S_ro    [[buffer(5)]], // [32, 128, 128] f32 (CONST READ-ONLY!)
    const device bfloat* z_in    [[buffer(6)]], // [B, 4096] bf16
    const device float*  norm_w  [[buffer(7)]], // [128] f32
    device bfloat*       og_out  [[buffer(8)]], // [B, 4096] bf16
    constant Ds2GdnReadParams& p [[buffer(9)]],
    uint  hv   [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    if (hv >= 32u) {
        return;
    }
    const uint hk = hv >> 1;
    const uint B  = p.B; // <= 7

    // TG SRAM layout: 7*128*4 (q_s) + 7*128*4 (k_s) + 7*128*4 (o_s) = 10,752 B + ~1,000 B small mats = 11.7 KB!
    alignas(16) threadgroup float q_s[7 * 128];
    alignas(16) threadgroup float k_s[7 * 128];
    alignas(16) threadgroup float o_s[7 * 128];
    threadgroup float cg_s[7];
    threadgroup float ecg_s[7];
    threadgroup float bh_s[7];
    threadgroup float qk_pd_s[49]; // (q*scale @ k^T) * (pd + I)
    threadgroup float mat_a[49];   // L -> (I-L)(I+L^2) -> inv
    threadgroup float mat_b[49];   // L^2 -> L^4
    threadgroup float mat_c[49];   // scratch

    for (uint b = 0u; b < B; ++b) {
        q_s[b * 128u + tid] = q_in[(ulong(b) * 16ul + ulong(hk)) * 128ul + ulong(tid)];
        k_s[b * 128u + tid] = k_in[(ulong(b) * 16ul + ulong(hk)) * 128ul + ulong(tid)];
    }
    if (tid == 0u) {
        float acc_g = 0.0f;
        for (uint b = 0u; b < B; ++b) {
            acc_g += g_in[ulong(b) * 32ul + ulong(hv)];
            cg_s[b]  = acc_g;
            ecg_s[b] = metal::precise::exp(acc_g);
            bh_s[b]  = beta_in[ulong(b) * 32ul + ulong(hv)];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Compute 7x7 L (strictly lower triangular) and qk_pd (lower triangular incl. diag)
    if (tid < B * B) {
        const uint i = tid / B;
        const uint j = tid % B;
        if (i >= j) {
            float dot_kk = 0.0f;
            float dot_qk = 0.0f;
            const threadgroup float* qi = q_s + i * 128u;
            const threadgroup float* ki = k_s + i * 128u;
            const threadgroup float* kj = k_s + j * 128u;
            for (uint d = 0u; d < 128u; ++d) {
                dot_kk = metal::fma(ki[d], kj[d], dot_kk);
                dot_qk = metal::fma(qi[d], kj[d], dot_qk);
            }
            const float decay = (i > j) ? metal::precise::exp(cg_s[i] - cg_s[j]) : 1.0f;
            qk_pd_s[i * B + j] = (dot_qk * p.scale) * decay;
            mat_a[i * B + j]   = (i > j) ? (dot_kk * bh_s[i] * decay) : 0.0f;
        } else {
            qk_pd_s[i * B + j] = 0.0f;
            mat_a[i * B + j]   = 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Neumann 7x7 inverse: L2 = L @ L
    if (tid < B * B) {
        const uint i = tid / B;
        const uint j = tid % B;
        float s = 0.0f;
        for (uint k = 0u; k < B; ++k) {
            s = metal::fma(mat_a[i * B + k], mat_a[k * B + j], s);
        }
        mat_b[tid] = s; // L2
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // mat_c = (I - L) @ (I + L2)
    if (tid < B * B) {
        const uint i = tid / B;
        const uint j = tid % B;
        float s = 0.0f;
        for (uint k = 0u; k < B; ++k) {
            const float a_ik = ((i == k) ? 1.0f : 0.0f) - mat_a[i * B + k];
            const float b_kj = ((k == j) ? 1.0f : 0.0f) + mat_b[k * B + j];
            s = metal::fma(a_ik, b_kj, s);
        }
        mat_c[tid] = s;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // mat_a = L4 = L2 @ L2
    if (tid < B * B) {
        const uint i = tid / B;
        const uint j = tid % B;
        float s = 0.0f;
        for (uint k = 0u; k < B; ++k) {
            s = metal::fma(mat_b[i * B + k], mat_b[k * B + j], s);
        }
        mat_a[tid] = s; // L4
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // mat_b = inv = mat_c @ (I + L4)
    if (tid < B * B) {
        const uint i = tid / B;
        const uint j = tid % B;
        float s = 0.0f;
        for (uint k = 0u; k < B; ++k) {
            const float b_kj = ((k == j) ? 1.0f : 0.0f) + mat_a[k * B + j];
            s = metal::fma(mat_c[i * B + k], b_kj, s);
        }
        mat_b[tid] = s; // inv = (I + L)^{-1}
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 2: Single read-only pass over S[hv, 128, 128] FP32 (coalesced float4 per SG) + WY solve!
    const device float4* S_head4 = reinterpret_cast<const device float4*>(S_ro + ulong(hv) * 16384ul);
    for (uint dv = sg; dv < 128u; dv += 4u) {
        float rq[7];
        float rk[7];
        if (p.s_valid != 0u) {
            const float4 sv = S_head4[ulong(dv) * 32ul + ulong(lane)];
            for (uint b = 0u; b < B; ++b) {
                const threadgroup float4* q4 = reinterpret_cast<const threadgroup float4*>(q_s + b * 128u);
                const threadgroup float4* k4 = reinterpret_cast<const threadgroup float4*>(k_s + b * 128u);
                rq[b] = metal::simd_sum(metal::dot(sv, q4[lane]));
                rk[b] = metal::simd_sum(metal::dot(sv, k4[lane]));
            }
        } else {
            for (uint b = 0u; b < B; ++b) {
                rq[b] = 0.0f;
                rk[b] = 0.0f;
            }
        }

        if (lane == 0u) {
            float rhs[7];
            for (uint i = 0u; i < B; ++i) {
                const float vv = v_in[(ulong(i) * 32ul + ulong(hv)) * 128ul + ulong(dv)];
                rhs[i] = (vv - rk[i] * ecg_s[i]) * bh_s[i];
            }
            float delta[7];
            for (uint i = 0u; i < B; ++i) {
                float d = 0.0f;
                for (uint j = 0u; j <= i; ++j) {
                    d = metal::fma(mat_b[i * B + j], rhs[j], d);
                }
                delta[i] = d;
            }
            for (uint i = 0u; i < B; ++i) {
                float intra = 0.0f;
                for (uint j = 0u; j <= i; ++j) {
                    intra = metal::fma(qk_pd_s[i * B + j], delta[j], intra);
                }
                o_s[i * 128u + dv] = rq[i] * p.scale * ecg_s[i] + intra;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Step 3: Gated RMSNorm * sigmoid(z)
    threadgroup float tg_ss[4];
    for (uint b = 0u; b < B; ++b) {
        const float ov = o_s[b * 128u + tid];
        const float ss = metal::simd_sum(ov * ov);
        if (lane == 0u) tg_ss[sg] = ss;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv_o = metal::precise::rsqrt(
            ((tg_ss[0] + tg_ss[1]) + (tg_ss[2] + tg_ss[3])) * (1.0f / 128.0f) + p.eps);
        const ulong z_idx = (ulong(b) * 32ul + ulong(hv)) * 128ul + ulong(tid);
        const float zv = float(z_in[z_idx]);
        og_out[z_idx] = bfloat(ov * inv_o * norm_w[tid] * ds2_sigmoid_f32(zv));
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 5. QSP Token Spine Bridge Kernels (Layers 3 & 4, pre-MLP)
// =============================================================================

struct Ds2QspTop16Params {
    uint  S;    // B - 1 = 6
    uint  K;    // 8192 (core vocab)
    float beta; // 0.5 + 11.5 * sigmoid(raw_inv_temp[hop])
    uint  pad;
};

// Grid: threadgroups = (S, 1, 1), threads = (128, 1, 1) (4 SGs)
[[max_total_threads_per_threadgroup(128)]]
kernel void ds2_qsp_top16_softmax(
    const device bfloat* logits_bf16 [[buffer(0)]], // [S, 8192] bf16
    device uint*         top16_ids   [[buffer(1)]], // [S, 16] u32 (indices into emb_core 0..8191)
    device float*        top16_probs [[buffer(2)]], // [S, 16] f32 (BF16-rounded softmax probs)
    constant Ds2QspTop16Params& p    [[buffer(3)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (slot >= p.S) {
        return;
    }
    const device bfloat* row = logits_bf16 + ulong(slot) * ulong(p.K);

    float tv[16];
    uint  ti[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) {
        tv[k] = -1e30f;
        ti[k] = 0xFFFFFFFFu;
    }
    float min_v = -1e30f;
    uint  min_i = 0xFFFFFFFFu;
    uint  min_pos = 0u;

    for (uint col = tid; col < p.K; col += 128u) {
        float val = float(row[col]);
        if (ds2_is_nan_f32(val)) {
            val = -1e30f;
        }
        if (!ds2_topk_better(val, col, min_v, min_i)) {
            continue;
        }
        tv[min_pos] = val;
        ti[min_pos] = col;

        uint wp = 0u;
        float wv = tv[0];
        uint  wi = ti[0];
        #pragma unroll
        for (uint k = 1u; k < 16u; ++k) {
            if (ds2_topk_better(wv, wi, tv[k], ti[k])) {
                wv = tv[k];
                wi = ti[k];
                wp = k;
            }
        }
        min_v = wv;
        min_i = wi;
        min_pos = wp;
    }

    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];
    threadgroup uint  tg_win_idx;
    threadgroup float out_vals[16];
    threadgroup uint  out_ids[16];

    for (uint out_k = 0u; out_k < 16u; ++out_k) {
        float bv = -1e30f;
        uint  bi = 0xFFFFFFFFu;
        uint  bp = 0u;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (ds2_topk_better(tv[k], ti[k], bv, bi)) {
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
            if (ds2_topk_better(ov, oi, wv, wi)) {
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
                if (ds2_topk_better(tg_v[s], tg_i[s], gv, gi)) {
                    gv = tg_v[s];
                    gi = tg_i[s];
                }
            }
            tg_win_idx = gi;
            out_vals[out_k] = gv;
            out_ids[out_k]  = (gi == 0xFFFFFFFFu) ? 0u : gi;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (bi == tg_win_idx && bi != 0xFFFFFFFFu) {
            tv[bp] = -1e30f;
            ti[bp] = 0xFFFFFFFFu;
        }
    }

    if (tid == 0u) {
        const float max_s = out_vals[0] * p.beta;
        float exps[16];
        float sum_e = 0.0f;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            exps[k] = metal::precise::exp(out_vals[k] * p.beta - max_s);
            sum_e += exps[k];
        }
        const float inv_e = 1.0f / sum_e;
        const ulong dst = ulong(slot) * 16ul;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            top16_ids[dst + ulong(k)]   = out_ids[k];
            top16_probs[dst + ulong(k)] = float(bfloat(exps[k] * inv_e));
        }
    }
}

struct Ds2QspMixParams {
    uint B; // 7
    uint H; // 2048
    uint pad0;
    uint pad1;
};

// Grid: threadgroups = (8, B, 1), threads = (256, 1, 1)
kernel void ds2_qsp_emb_mix(
    const device bfloat* raw_e       [[buffer(0)]], // [H]
    const device bfloat* emb_core    [[buffer(1)]], // [8192, H]
    const device uint*   top16_ids   [[buffer(2)]], // [B-1, 16]
    const device float*  top16_probs [[buffer(3)]], // [B-1, 16]
    device bfloat*       e_in_out    [[buffer(4)]], // [B, H]
    constant Ds2QspMixParams& p      [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint b = gid.y;
    if (c >= p.H || b >= p.B) {
        return;
    }
    if (b == 0u) {
        e_in_out[c] = raw_e[c];
        return;
    }
    const ulong s_off = ulong(b - 1u) * 16ul;
    float acc = 0.0f;
    #pragma unroll
    for (uint m = 0u; m < 16u; ++m) {
        const uint cid = top16_ids[s_off + ulong(m)];
        const float pr = top16_probs[s_off + ulong(m)];
        acc = metal::fma(pr, float(emb_core[ulong(cid) * ulong(p.H) + ulong(c)]), acc);
    }
    e_in_out[ulong(b) * ulong(p.H) + ulong(c)] = bfloat(acc);
}

struct Ds2QspAlibiParams {
    uint  B;     // 7
    uint  nh;    // 8
    uint  hd;    // 64
    float scale; // 1 / sqrt(64) = 0.125f
};

// Causal 8-head ALiBi spine attention (D=512, nh=8, hd=64).
// Grid: threadgroups = (8, 1, 1), threads = (32, 1, 1) (1 SG per head, 2 dims/lane)
[[max_total_threads_per_threadgroup(32)]]
kernel void ds2_qsp_alibi_attn(
    const device bfloat* q_in  [[buffer(0)]], // [B, 512]
    const device bfloat* kv_in [[buffer(1)]], // [B, 1024] ([B, 512 K + 512 V])
    device bfloat*       u_out [[buffer(2)]], // [B, 512]
    constant Ds2QspAlibiParams& p [[buffer(3)]],
    uint h    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (h >= p.nh) {
        return;
    }
    const uint B  = p.B; // <= 7
    const uint sd = p.nh * p.hd; // 512
    const uint d0 = lane * 2u;
    const uint h_off = h * p.hd + d0;
    const float slope = -0.25f * metal::precise::exp2(float(h) / float(metal::max(1u, p.nh - 1u)));

    float ka[7], kb[7], va[7], vb[7];
    for (uint j = 0u; j < B; ++j) {
        const device bfloat* kv_row = kv_in + ulong(j) * ulong(2u * sd);
        ka[j] = float(kv_row[h_off]);
        kb[j] = float(kv_row[h_off + 1u]);
        va[j] = float(kv_row[sd + h_off]);
        vb[j] = float(kv_row[sd + h_off + 1u]);
    }

    for (uint i = 0u; i < B; ++i) {
        const device bfloat* q_row = q_in + ulong(i) * ulong(sd);
        const float qa = float(q_row[h_off]);
        const float qb = float(q_row[h_off + 1u]);

        float sc[7];
        float m = -1e30f;
        for (uint j = 0u; j <= i; ++j) {
            const float dot = metal::simd_sum(qa * ka[j] + qb * kb[j]);
            const float s = dot * p.scale + slope * float(i - j);
            sc[j] = s;
            m = metal::max(m, s);
        }
        float sum_e = 0.0f;
        float oa = 0.0f;
        float ob = 0.0f;
        for (uint j = 0u; j <= i; ++j) {
            const float pj = metal::precise::exp(sc[j] - m);
            sum_e += pj;
            oa = metal::fma(pj, va[j], oa);
            ob = metal::fma(pj, vb[j], ob);
        }
        const float inv = 1.0f / sum_e;
        device bfloat* u_row = u_out + ulong(i) * ulong(sd);
        u_row[h_off]      = bfloat(oa * inv);
        u_row[h_off + 1u] = bfloat(ob * inv);
    }
}

struct Ds2QspWriteParams {
    uint  B;           // 7
    uint  H;           // 2048
    float write_scale; // write_scales[hop]
    uint  pad;
};

// Grid: threadgroups = (1, B, 1), threads = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ds2_qsp_write_residual(
    device bfloat*       h_inout [[buffer(0)]], // [B, H]
    const device bfloat* delta   [[buffer(1)]], // [B, H]
    constant Ds2QspWriteParams& p [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint b = tgid.y;
    const uint H = p.H;
    if (b >= p.B) {
        return;
    }
    threadgroup float tg_ss[8];
    device bfloat*       h_row = h_inout + ulong(b) * ulong(H);
    const device bfloat* d_row = delta   + ulong(b) * ulong(H);

    float ss = 0.0f;
    for (uint c = tid; c < H; c += 256u) {
        const float v = float(h_row[c]);
        ss = metal::fma(v, v, ss);
    }
    ss = metal::simd_sum(ss);
    if (lane == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) tot += tg_ss[s];
    const float rms = metal::sqrt(metal::max(tot / float(H), 1e-30f));
    const float sc  = rms * p.write_scale;

    for (uint c = tid; c < H; c += 256u) {
        h_row[c] = bfloat(metal::fma(sc, float(d_row[c]), float(h_row[c])));
    }
}

// =============================================================================
// 6. Stage 3 & 4: Pass-1 Exact Top-1024 Radix Select + Pass-2 Causal Tail Walk
// =============================================================================

struct Ds2Topk1024Params {
    uint B;          // 7
    uint V_short;    // valid columns to scan per row
    uint row_stride; // row stride in floats (>= V_short; equals vocab_size for full lm_head)
    uint K_out;      // 1024
    uint map_tiles;  // 1 -> vocab_id = tile_ids[col >> 4] * 16 + (col & 15)
    uint pad0;
    uint pad1;
    uint pad2;
};

// 4-Pass 8-bit MSD Radix Top-K (256 threads, 1.1 KB SRAM) -> exact top-K candidate vocab IDs!
// Grid: threadgroups = (1, B, 1), threads = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ds2_tail_topk1024(
    const device float* logits   [[buffer(0)]], // [B, V_short] f32
    const device uint*  tile_ids [[buffer(1)]], // [M_active] u32 (unused if map_tiles == 0)
    device uint*        cand_ids [[buffer(2)]], // [B, K_out] u32
    constant Ds2Topk1024Params& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint THREADS = 256u;
    constexpr uint kSimdgroups = 8u;
    const uint qi = tgid.y;
    const uint N  = p.V_short;
    const uint topk = metal::min(p.K_out, N);
    if (qi >= p.B || topk == 0u) {
        return;
    }

    device uint* row_out = cand_ids + ulong(qi) * ulong(p.K_out);
    if (N <= topk) {
        for (uint i = tid; i < p.K_out; i += THREADS) {
            if (i < N) {
                row_out[i] = (p.map_tiles != 0u)
                    ? (tile_ids[i >> 4] * 16u + (i & 15u))
                    : i;
            } else {
                row_out[i] = 0u;
            }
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

    const device float* row_scores = logits + ulong(qi) * ulong(p.row_stride);

    for (int shift = 24; shift >= 0; shift -= 8) {
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint prefix = state[0];
        const uint greater_before = state[1];
        for (uint index = tid; index < N; index += THREADS) {
            const uint key = ds2_f32_ordered_key(row_scores[index]);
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

    const uint segment = (N + THREADS - 1u) / THREADS;
    const uint start = tid * segment;
    const uint stop  = metal::min(start + segment, N);
    const uint count = (start < N) ? (stop - start) : 0u;

    uint local_greater = 0u;
    uint local_ties = 0u;
    for (uint step = 0u; step < count; ++step) {
        const uint key = ds2_f32_ordered_key(row_scores[start + step]);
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

    const uint tie_budget = (topk > greater_total) ? (topk - greater_total) : 0u;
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
    pre_selected += partial_a[sg];

    uint out_pos = pre_selected;
    uint ties_left = selected_ties;
    for (uint step = 0u; step < count; ++step) {
        const uint idx = start + step;
        const uint key = ds2_f32_ordered_key(row_scores[idx]);
        bool take = false;
        if (key > threshold) {
            take = true;
        } else if (key == threshold && ties_left > 0u) {
            take = true;
            --ties_left;
        }
        if (take && out_pos < topk) {
            row_out[out_pos++] = (p.map_tiles != 0u)
                ? (tile_ids[idx >> 4] * 16u + (idx & 15u))
                : idx;
        }
    }
}

struct Ds2TailPrepParams {
    uint  H;               // 2048
    uint  vocab_size;      // 248320
    uint  step_s;          // 0..6
    uint  has_metal_embed; // 0 = SsdStream (record miss), 1 = Q8 MetalResident, 2 = Q6 MetalResident
    uint  use_fallback;    // 1 = read emb_fallback directly (after CPU SSD gather)
    float eps;             // 1e-6f
    uint  pad0;
    uint  pad1;
};

// Prepares tail_cat[4096] = [h_tail_s, rms(e_cur, tail_en)] for step s on GPU!
// Resolves >95% of tokens directly from emb_core[8192, 2048] with 0 SSD reads!
// Grid: threadgroups = (1, 1, 1), threads = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ds2_tail_prep_cat(
    const device bfloat* h_tail_s        [[buffer(0)]],  // [H]
    const device uint*   cur_tok_buf     [[buffer(1)]],  // [1] u32
    const device short*  tok_to_core_idx [[buffer(2)]],  // [vocab_size] i16 (-1 if not in core)
    const device bfloat* emb_core        [[buffer(3)]],  // [8192, H] bf16
    const device bfloat* emb_fallback    [[buffer(4)]],  // [H] bf16
    const device uchar*  emb_q_or_ql     [[buffer(5)]],  // target MetalResident embed.q / ql
    const device uchar*  emb_qh          [[buffer(6)]],  // target MetalResident embed.qh (Q6 only)
    const device half*   emb_s           [[buffer(7)]],  // target MetalResident embed.s
    const device float*  tail_en         [[buffer(8)]],  // [H] f32
    device bfloat*       tail_cat_out    [[buffer(9)]],  // [2 * H] bf16
    device uint*         miss_step_out   [[buffer(10)]], // [1] u32 (init 7; first missed step)
    constant Ds2TailPrepParams& p        [[buffer(11)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint H = p.H;
    const uint raw_tok = cur_tok_buf[0];
    const uint tok = (raw_tok < p.vocab_size) ? raw_tok : 0u;
    const short cidx = (p.use_fallback != 0u) ? short(-1) : tok_to_core_idx[tok];

    if (cidx < 0 && p.use_fallback == 0u && p.has_metal_embed == 0u) {
        if (tid == 0u && miss_step_out[0] > p.step_s) {
            miss_step_out[0] = p.step_s;
        }
    }

    threadgroup float tg_ss[8];
    const uint n_groups = H >> 7;
    float e_vals[8]; // H / 256 = 8 elems per thread
    float ss = 0.0f;

    for (uint i = 0u; i < 8u; ++i) {
        const uint c = tid + i * 256u;
        if (c >= H) {
            e_vals[i] = 0.0f;
            continue;
        }
        tail_cat_out[c] = h_tail_s[c];
        float ev = 0.0f;
        if (cidx >= 0) {
            ev = float(emb_core[ulong(uint(cidx)) * ulong(H) + ulong(c)]);
        } else if (p.use_fallback != 0u) {
            ev = float(emb_fallback[c]);
        } else if (p.has_metal_embed == 1u) {
            const uint g = c >> 7;
            const float sc = float(emb_s[ulong(tok) * ulong(n_groups) + ulong(g)]);
            const uchar qb = emb_q_or_ql[ulong(tok) * ulong(H) + ulong(c)];
            ev = float(bfloat((float(int(qb) - 127)) * sc));
        } else if (p.has_metal_embed == 2u) {
            const uint g = c >> 7;
            const float sc = float(emb_s[ulong(tok) * ulong(n_groups) + ulong(g)]);
            const uchar qlb = emb_q_or_ql[ulong(tok) * ulong(H >> 1) + ulong(c >> 1)];
            const uint lo4 = ((c & 1u) == 0u) ? (uint(qlb) & 0xFu) : (uint(qlb) >> 4);
            const uchar qhb = emb_qh[ulong(tok) * ulong(H >> 2) + ulong(c >> 2)];
            const uint hi2 = (uint(qhb) >> ((c & 3u) * 2u)) & 3u;
            const int q6 = int(lo4 | (hi2 << 4)) - 32;
            ev = float(bfloat(float(q6) * sc));
        }
        e_vals[i] = ev;
        ss = metal::fma(ev, ev, ss);
    }

    ss = metal::simd_sum(ss);
    if (lane == 0u) tg_ss[sg] = ss;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float tot = 0.0f;
    #pragma unroll
    for (uint s = 0u; s < 8u; ++s) tot += tg_ss[s];
    const float inv_e = metal::precise::rsqrt(tot / float(H) + p.eps);

    for (uint i = 0u; i < 8u; ++i) {
        const uint c = tid + i * 256u;
        if (c < H) {
            tail_cat_out[H + c] = bfloat(e_vals[i] * inv_e * tail_en[c]);
        }
    }
}

struct Ds2GatherDotParams {
    uint K;          // 1024
    uint N;          // 2048 (multiple of 128)
    uint vocab_size; // 248320
    uint pad;
};

// Scattered K-row Q8 target lm_head dot product: scores[k] = dot(x, lm_head[cand_ids[k]])
// Grid: threadgroups = ((K + 3) / 4, 1, 1), threads = (128, 1, 1) (4 SGs, 1 row/SG)
[[max_total_threads_per_threadgroup(128)]]
kernel void ds2_gather_dot_q8(
    const device bfloat* x        [[buffer(0)]], // [N] bf16
    const device uint*   cand_ids [[buffer(1)]], // [K] u32
    const device uchar*  lm_q     [[buffer(2)]], // [V, N] u8 Q8 g128
    const device half*   lm_s     [[buffer(3)]], // [V, N/128] f16
    device float*        scores   [[buffer(4)]], // [K] f32
    constant Ds2GatherDotParams& p [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint k_idx = tg_id * 4u + sg;
    if (k_idx >= p.K) {
        return;
    }
    const uint raw_id = cand_ids[k_idx];
    const uint vid = (raw_id < p.vocab_size) ? raw_id : 0u;

    const uint n_groups = p.N >> 7;
    const uint n_chunks512 = p.N >> 9;
    const uint row_u4 = p.N >> 4;
    const uint grp_in_iter = lane >> 3;

    const device uint4* q4 = reinterpret_cast<const device uint4*>(lm_q) + ulong(vid) * ulong(row_u4);
    const device half*  sp = lm_s + ulong(vid) * ulong(n_groups);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    float acc = 0.0f;
    for (uint ch = 0u; ch < n_chunks512; ++ch) {
        const uint g = ch * 4u + grp_in_iter;
        const uint u4_idx = ch * 32u + lane;
        const uint4 xa = x4[ulong(u4_idx) * 2ul];
        const uint4 xc = x4[ulong(u4_idx) * 2ul + 1ul];
        const uint4 v  = q4[u4_idx];
        const float d = metal::dot(float4(as_type<uchar4>(v.x)) - 127.0f, ds2_bf4_to_f4(xa.xy))
                      + metal::dot(float4(as_type<uchar4>(v.y)) - 127.0f, ds2_bf4_to_f4(xa.zw))
                      + metal::dot(float4(as_type<uchar4>(v.z)) - 127.0f, ds2_bf4_to_f4(xc.xy))
                      + metal::dot(float4(as_type<uchar4>(v.w)) - 127.0f, ds2_bf4_to_f4(xc.zw));
        acc = metal::fma(float(sp[g]), d, acc);
    }

    const uint g_rem = n_chunks512 * 4u;
    if (g_rem < n_groups) {
        const device uint*  q1 = reinterpret_cast<const device uint*>(lm_q) + ulong(vid) * ulong(p.N >> 2);
        const device uint2* x2 = reinterpret_cast<const device uint2*>(x);
        for (uint g = g_rem; g < n_groups; ++g) {
            const uint idx = g * 32u + lane;
            const float d = metal::dot(float4(as_type<uchar4>(q1[idx])) - 127.0f, ds2_bf4_to_f4(x2[idx]));
            acc = metal::fma(float(sp[g]), d, acc);
        }
    }

    acc = metal::simd_sum(acc);
    if (lane == 0u) {
        scores[k_idx] = acc;
    }
}

// Scattered K-row Q6_0 target lm_head dot product: scores[k] = dot(x, lm_head[cand_ids[k]])
// Grid: threadgroups = ((K + 3) / 4, 1, 1), threads = (128, 1, 1) (4 SGs, 1 row/SG)
[[max_total_threads_per_threadgroup(128)]]
kernel void ds2_gather_dot_q6(
    const device bfloat* x        [[buffer(0)]], // [N] bf16
    const device uint*   cand_ids [[buffer(1)]], // [K] u32
    const device uchar*  lm_ql    [[buffer(2)]], // [V, N/2] u8
    const device uchar*  lm_qh    [[buffer(3)]], // [V, N/4] u8
    const device half*   lm_s     [[buffer(4)]], // [V, N/128] f16
    device float*        scores   [[buffer(5)]], // [K] f32
    constant Ds2GatherDotParams& p [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint k_idx = tg_id * 4u + sg;
    if (k_idx >= p.K) {
        return;
    }
    const uint raw_id = cand_ids[k_idx];
    const uint vid = (raw_id < p.vocab_size) ? raw_id : 0u;

    const uint n_groups = p.N >> 7;
    const device ushort* ql16 = reinterpret_cast<const device ushort*>(lm_ql) + ulong(vid) * ulong(p.N >> 2);
    const device uchar*  qh8  = lm_qh + ulong(vid) * ulong(p.N >> 2);
    const device half*   sp   = lm_s  + ulong(vid) * ulong(n_groups);
    const device uint2*  x2   = reinterpret_cast<const device uint2*>(x);

    float acc = 0.0f;
    for (uint g = 0u; g < n_groups; ++g) {
        const uint idx = g * 32u + lane;
        const uint l = uint(ql16[idx]);
        const uint h = uint(qh8[idx]);
        const float4 w = float4(
            float(( l        & 0xFu) | ((h & 0x03u) << 4)),
            float(((l >>  4) & 0xFu) | ((h & 0x0Cu) << 2)),
            float(((l >>  8) & 0xFu) | ( h & 0x30u      )),
            float(( l >> 12        ) | ((h & 0xC0u) >> 2))) - 32.0f;
        acc = metal::fma(float(sp[g]), metal::dot(w, ds2_bf4_to_f4(x2[idx])), acc);
    }

    acc = metal::simd_sum(acc);
    if (lane == 0u) {
        scores[k_idx] = acc;
    }
}

struct Ds2ArgmaxParams {
    uint K;      // 1024
    uint step_s; // 0..6
    uint pad0;
    uint pad1;
};

// Grid: (1, 1, 1), TG: (128, 1, 1) (4 SGs)
[[max_total_threads_per_threadgroup(128)]]
kernel void ds2_argmax_1024(
    const device float* scores       [[buffer(0)]], // [K] f32
    const device uint*  cand_ids     [[buffer(1)]], // [K] u32
    device uint*        draft_out    [[buffer(2)]], // [7] u32
    device uint*        cur_tok_out  [[buffer(3)]], // [1] u32
    constant Ds2ArgmaxParams& p      [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    float bv = -1e30f;
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < p.K; i += 128u) {
        const float v = scores[i];
        if (ds2_topk_better(v, i, bv, bi)) {
            bv = v;
            bi = i;
        }
    }
    #pragma unroll
    for (ushort s = 16; s >= 1; s >>= 1) {
        const float ov = metal::simd_shuffle_xor(bv, s);
        const uint  oi = metal::simd_shuffle_xor(bi, s);
        if (ds2_topk_better(ov, oi, bv, bi)) {
            bv = ov;
            bi = oi;
        }
    }
    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];
    if (lane == 0u) {
        tg_v[sg] = bv;
        tg_i[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0u) {
        float gv = tg_v[0];
        uint  gi = tg_i[0];
        #pragma unroll
        for (uint s = 1u; s < 4u; ++s) {
            if (ds2_topk_better(tg_v[s], tg_i[s], gv, gi)) {
                gv = tg_v[s];
                gi = tg_i[s];
            }
        }
        const uint tok = (gi != 0xFFFFFFFFu) ? cand_ids[gi] : cand_ids[0];
        draft_out[p.step_s] = tok;
        cur_tok_out[0]      = tok;
    }
}
