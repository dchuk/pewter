// =============================================================================
// pup_moe.metal — Pack-of-Pups 9-Bit LUT SoA MoE Kernels (Single Expert Buffer)
//
// Single ExpertPacked Layout (EXPERT_STRIDE_BYTES = 909312 bytes per slot):
//   gu_lo: [32, 4, 8, 32, 4] u32  @ offset      0 (524,288 B)
//   gu_hi: [32, 4, 32, 4]    u32  @ offset 524288 ( 65,536 B)
//   gu_sc: [32, 4, 32, 2]    half @ offset 589824 ( 16,384 B)
//   dn_lo: [64, 1, 8, 32, 4] u32  @ offset 606208 (262,144 B)
//   dn_hi: [64, 1, 32, 4]    u32  @ offset 868352 ( 32,768 B)
//   dn_sc: [64, 1, 32, 2]    half @ offset 901120 (  8,192 B)
//
// Indexing by `slot_id * 909312ul` supports BOTH full-resident (`use_slot_map=0`)
// AND bounded SLRU slab cache (`use_slot_map=1`, `slot_id = slot_map[exp_id]`).
// Target: Apple Silicon Metal 3.1 / 3.2 (G13 / M1 Pro and newer)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_atomic>
using namespace metal;

constant ulong kPupExpertStrideBytes = 909312ul;
constant ulong kPupGuLoOff = 0ul;
constant ulong kPupGuHiOff = 524288ul;
constant ulong kPupGuScOff = 589824ul;
constant ulong kPupDnLoOff = 606208ul;
constant ulong kPupDnHiOff = 868352ul;
constant ulong kPupDnScOff = 901120ul;

#ifndef PUPS_FWHT512_DEFINED
#define PUPS_FWHT512_DEFINED

#define PUPS_MOE_FWHT_STEP(MASK) {                                          \
    const float _s = ((lane & uint(MASK)) != 0u) ? -1.0f : 1.0f;            \
    _Pragma("clang loop unroll(full)")                                      \
    for (uint _i = 0u; _i < 16u; ++_i) {                                    \
        float _o = metal::simd_shuffle_xor(v[_i], ushort(MASK));            \
        v[_i] = metal::fma(_s, v[_i], _o);                                  \
    }                                                                       \
}

static inline void pup_fwht_512_unscaled(thread float v[16], uint lane) {
    #pragma unroll
    for (uint b = 0u; b < 16u; b += 2u) {
        float a = v[b], c = v[b + 1u];
        v[b] = a + c; v[b + 1u] = a - c;
    }
    #pragma unroll
    for (uint b = 0u; b < 16u; b += 4u) {
        #pragma unroll
        for (uint j = 0u; j < 2u; ++j) {
            float a = v[b + j], c = v[b + j + 2u];
            v[b + j] = a + c; v[b + j + 2u] = a - c;
        }
    }
    #pragma unroll
    for (uint b = 0u; b < 16u; b += 8u) {
        #pragma unroll
        for (uint j = 0u; j < 4u; ++j) {
            float a = v[b + j], c = v[b + j + 4u];
            v[b + j] = a + c; v[b + j + 4u] = a - c;
        }
    }
    #pragma unroll
    for (uint j = 0u; j < 8u; ++j) {
        float a = v[j], c = v[j + 8u];
        v[j] = a + c; v[j + 8u] = a - c;
    }
    PUPS_MOE_FWHT_STEP(1u);
    PUPS_MOE_FWHT_STEP(2u);
    PUPS_MOE_FWHT_STEP(4u);
    PUPS_MOE_FWHT_STEP(8u);
    PUPS_MOE_FWHT_STEP(16u);
}

#undef PUPS_MOE_FWHT_STEP

#endif // PUPS_FWHT512_DEFINED

// =============================================================================
// 1. Single-TG B=1 Fused Router [256, 2048] + Softmax + Top-8 + Shared Gate
// =============================================================================
// Grid:  threadgroups = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1)

struct PupRouterT1Params {
    uint norm_topk; // 1 -> normalize top-8 weights to sum to 1.0
    uint pad0;
    uint pad1;
    uint pad2;
};

kernel void pup_router_topk8_t1(
    const device bfloat* x             [[buffer(0)]], // [2048]
    const device bfloat* router_w      [[buffer(1)]], // [256, 2048]
    const device bfloat* shared_gate_w [[buffer(2)]], // [2048]
    device uint*         exp_ids       [[buffer(3)]], // [8]
    device float*        exp_w         [[buffer(4)]], // [8]
    device float*        s_gate        [[buffer(5)]], // [1]
    constant PupRouterT1Params& p      [[buffer(6)]],
    uint tid  [[thread_position_in_threadgroup]], // 0..255
    uint sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint lane [[thread_index_in_simdgroup]])      // 0..31
{
    threadgroup float tg_x[2048];      // 8 KB
    threadgroup float tg_logits[256];  // 1 KB
    threadgroup float tg_part[8];      // 32 B

    // Load x[2048] once into TG SRAM
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const uint c = i * 256u + tid;
        tg_x[c] = float(x[c]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Each of the 8 SGs computes 32 rows of router_w [256, 2048] with coalesced uint4 loads
    const uint c_lane = lane * 8u;
    for (uint r = sg; r < 256u; r += 8u) {
        const device uint4* wr4 = reinterpret_cast<const device uint4*>(router_w + ulong(r) * 2048ul);
        float acc = 0.0f;
        #pragma unroll
        for (uint ch = 0u; ch < 8u; ++ch) {
            const uint4 wv = wr4[ch * 32u + lane];
            const ushort2 u0 = as_type<ushort2>(wv.x), u1 = as_type<ushort2>(wv.y);
            const ushort2 u2 = as_type<ushort2>(wv.z), u3 = as_type<ushort2>(wv.w);
            const threadgroup float* xp = tg_x + ch * 256u + c_lane;
            acc = metal::fma(float(as_type<bfloat>(u0.x)), xp[0], acc);
            acc = metal::fma(float(as_type<bfloat>(u0.y)), xp[1], acc);
            acc = metal::fma(float(as_type<bfloat>(u1.x)), xp[2], acc);
            acc = metal::fma(float(as_type<bfloat>(u1.y)), xp[3], acc);
            acc = metal::fma(float(as_type<bfloat>(u2.x)), xp[4], acc);
            acc = metal::fma(float(as_type<bfloat>(u2.y)), xp[5], acc);
            acc = metal::fma(float(as_type<bfloat>(u3.x)), xp[6], acc);
            acc = metal::fma(float(as_type<bfloat>(u3.y)), xp[7], acc);
        }
        const float sum = metal::simd_sum(acc);
        if (lane == 0u) {
            tg_logits[r] = sum;
        }
    }

    // SG 0 also computes shared_gate_w dot product + sigmoid
    if (sg == 0u) {
        const device uint4* sw4 = reinterpret_cast<const device uint4*>(shared_gate_w);
        float acc = 0.0f;
        #pragma unroll
        for (uint ch = 0u; ch < 8u; ++ch) {
            const uint4 wv = sw4[ch * 32u + lane];
            const ushort2 u0 = as_type<ushort2>(wv.x), u1 = as_type<ushort2>(wv.y);
            const ushort2 u2 = as_type<ushort2>(wv.z), u3 = as_type<ushort2>(wv.w);
            const threadgroup float* xp = tg_x + ch * 256u + c_lane;
            acc = metal::fma(float(as_type<bfloat>(u0.x)), xp[0], acc);
            acc = metal::fma(float(as_type<bfloat>(u0.y)), xp[1], acc);
            acc = metal::fma(float(as_type<bfloat>(u1.x)), xp[2], acc);
            acc = metal::fma(float(as_type<bfloat>(u1.y)), xp[3], acc);
            acc = metal::fma(float(as_type<bfloat>(u2.x)), xp[4], acc);
            acc = metal::fma(float(as_type<bfloat>(u2.y)), xp[5], acc);
            acc = metal::fma(float(as_type<bfloat>(u3.x)), xp[6], acc);
            acc = metal::fma(float(as_type<bfloat>(u3.y)), xp[7], acc);
        }
        const float tot = metal::simd_sum(acc);
        if (lane == 0u) {
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(tot)));
            s_gate[0] = (tot < 0.0f) ? y : (1.0f - y);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax over 256 logits across 256 threads
    const float logit = tg_logits[tid];
    const float sg_max = metal::simd_max(logit);
    if (lane == 0u) tg_part[sg] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gmax = metal::max(
        metal::max(metal::max(tg_part[0], tg_part[1]), metal::max(tg_part[2], tg_part[3])),
        metal::max(metal::max(tg_part[4], tg_part[5]), metal::max(tg_part[6], tg_part[7])));
    const float ex = metal::exp(logit - gmax);
    const float sg_sum = metal::simd_sum(ex);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) tg_part[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_sum = 1.0f / (tg_part[0] + tg_part[1] + tg_part[2] + tg_part[3]
                                + tg_part[4] + tg_part[5] + tg_part[6] + tg_part[7]);
    tg_logits[tid] = ex * inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Exact Top-8 selection in SG 0 (register-only, 8 probs/lane)
    if (sg == 0u) {
        float lg[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            lg[i] = tg_logits[i * 32u + lane];
        }
        float w_sum = 0.0f;
        uint my_id = 0u;
        float my_val = 0.0f;
        uint used_small = 0u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float bv = -1.0f;
            uint bi = 0u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint idx = i * 32u + lane;
                if (metal::isfinite(lg[i]) && lg[i] > bv) {
                    bv = lg[i];
                    bi = idx;
                }
            }
            const float gbv = metal::simd_max(bv);
            uint winner;
            float wv;
            if (metal::isfinite(gbv) && gbv >= 0.0f) {
                const uint cand = (bv == gbv) ? bi : 0xFFFFFFFFu;
                winner = metal::simd_min(cand);
                wv = gbv;
            } else {
                winner = k;
                for (uint ce = 0u; ce < 8u; ++ce) {
                    if ((used_small & (1u << ce)) == 0u) { winner = ce; break; }
                }
                wv = 0.0f;
            }
            if (winner < 8u) used_small |= (1u << winner);
            if (lane == k) {
                my_id = winner;
                my_val = wv;
            }
            w_sum += wv;
            if (k < 7u) {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (i * 32u + lane == winner) lg[i] = -2.0f;
                }
            }
        }
        if (lane < 8u) {
            exp_ids[lane] = my_id;
            exp_w[lane] = (p.norm_topk != 0u) ? ((w_sum > 0.0f) ? (my_val / w_sum) : 0.0f) : my_val;
        }
    }
}

// =============================================================================
// 1b. Multi-TG Parallel B=1 Router GEMV [256, 2048] + Shared Gate [2048] + Finish
// =============================================================================
// pup_router_gemv_t1:
//   Grid: threadgroups = (33, 1, 1), threadsPerThreadgroup = (256, 1, 1) (8 SGs/TG)
//   - TGs 0..31: each SG computes 1 row of router_w [256, 2048] -> router_logits[256] f32
//   - TG 32 (SG 0): computes shared_gate_w [2048] dot product + sigmoid -> s_gate[0] f32
kernel void pup_router_gemv_t1(
    const device bfloat* x             [[buffer(0)]], // [2048]
    const device bfloat* router_w      [[buffer(1)]], // [256, 2048]
    const device bfloat* shared_gate_w [[buffer(2)]], // [2048]
    device float*        router_logits [[buffer(3)]], // [256]
    device float*        s_gate        [[buffer(4)]], // [1]
    uint tgid [[threadgroup_position_in_grid]],       // 0..32
    uint sg   [[simdgroup_index_in_threadgroup]],     // 0..7
    uint lane [[thread_index_in_simdgroup]])          // 0..31
{
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    if (tgid < 32u) {
        const uint r = tgid * 8u + sg;
        const device uint4* wr4 = reinterpret_cast<const device uint4*>(router_w + ulong(r) * 2048ul);
        float acc = 0.0f;
        #pragma unroll
        for (uint ch = 0u; ch < 8u; ++ch) {
            const uint idx = ch * 32u + lane;
            const uint4 wv = wr4[idx];
            const uint4 xv = x4[idx];
            const ushort2 wu0 = as_type<ushort2>(wv.x), wu1 = as_type<ushort2>(wv.y);
            const ushort2 wu2 = as_type<ushort2>(wv.z), wu3 = as_type<ushort2>(wv.w);
            const ushort2 xu0 = as_type<ushort2>(xv.x), xu1 = as_type<ushort2>(xv.y);
            const ushort2 xu2 = as_type<ushort2>(xv.z), xu3 = as_type<ushort2>(xv.w);
            acc = metal::fma(float(as_type<bfloat>(wu0.x)), float(as_type<bfloat>(xu0.x)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu0.y)), float(as_type<bfloat>(xu0.y)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu1.x)), float(as_type<bfloat>(xu1.x)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu1.y)), float(as_type<bfloat>(xu1.y)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu2.x)), float(as_type<bfloat>(xu2.x)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu2.y)), float(as_type<bfloat>(xu2.y)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu3.x)), float(as_type<bfloat>(xu3.x)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu3.y)), float(as_type<bfloat>(xu3.y)), acc);
        }
        const float sum = metal::simd_sum(acc);
        if (lane == 0u) {
            router_logits[r] = sum;
        }
    } else if (tgid == 32u && sg == 0u) {
        const device uint4* sw4 = reinterpret_cast<const device uint4*>(shared_gate_w);
        float acc = 0.0f;
        #pragma unroll
        for (uint ch = 0u; ch < 8u; ++ch) {
            const uint idx = ch * 32u + lane;
            const uint4 wv = sw4[idx];
            const uint4 xv = x4[idx];
            const ushort2 wu0 = as_type<ushort2>(wv.x), wu1 = as_type<ushort2>(wv.y);
            const ushort2 wu2 = as_type<ushort2>(wv.z), wu3 = as_type<ushort2>(wv.w);
            const ushort2 xu0 = as_type<ushort2>(xv.x), xu1 = as_type<ushort2>(xv.y);
            const ushort2 xu2 = as_type<ushort2>(xv.z), xu3 = as_type<ushort2>(xv.w);
            acc = metal::fma(float(as_type<bfloat>(wu0.x)), float(as_type<bfloat>(xu0.x)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu0.y)), float(as_type<bfloat>(xu0.y)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu1.x)), float(as_type<bfloat>(xu1.x)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu1.y)), float(as_type<bfloat>(xu1.y)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu2.x)), float(as_type<bfloat>(xu2.x)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu2.y)), float(as_type<bfloat>(xu2.y)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu3.x)), float(as_type<bfloat>(xu3.x)), acc);
            acc = metal::fma(float(as_type<bfloat>(wu3.y)), float(as_type<bfloat>(xu3.y)), acc);
        }
        const float tot = metal::simd_sum(acc);
        if (lane == 0u) {
            const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(tot)));
            s_gate[0] = (tot < 0.0f) ? y : (1.0f - y);
        }
    }
}

// pup_router_topk8_finish:
//   Grid: threadgroups = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1)
//   Reads router_logits[256] (1 KB hot in L2), computes softmax + exact top-8 + norm.
kernel void pup_router_topk8_finish(
    const device float* router_logits [[buffer(0)]], // [256]
    device uint*        exp_ids       [[buffer(1)]], // [8]
    device float*       exp_w         [[buffer(2)]], // [8]
    constant PupRouterT1Params& p     [[buffer(3)]],
    uint tid  [[thread_position_in_threadgroup]], // 0..255
    uint sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint lane [[thread_index_in_simdgroup]])      // 0..31
{
    threadgroup float tg_logits[256]; // 1 KB
    threadgroup float tg_part[8];     // 32 B

    const float logit = router_logits[tid];
    const float sg_max = metal::simd_max(logit);
    if (lane == 0u) tg_part[sg] = sg_max;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float gmax = metal::max(
        metal::max(metal::max(tg_part[0], tg_part[1]), metal::max(tg_part[2], tg_part[3])),
        metal::max(metal::max(tg_part[4], tg_part[5]), metal::max(tg_part[6], tg_part[7])));
    const float ex = metal::exp(logit - gmax);
    const float sg_sum = metal::simd_sum(ex);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane == 0u) tg_part[sg] = sg_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const float inv_sum = 1.0f / (tg_part[0] + tg_part[1] + tg_part[2] + tg_part[3]
                                + tg_part[4] + tg_part[5] + tg_part[6] + tg_part[7]);
    tg_logits[tid] = ex * inv_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        float lg[8];
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            lg[i] = tg_logits[i * 32u + lane];
        }
        float w_sum = 0.0f;
        uint my_id = 0u;
        float my_val = 0.0f;
        uint used_small = 0u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float bv = -1.0f;
            uint bi = 0u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint idx = i * 32u + lane;
                if (metal::isfinite(lg[i]) && lg[i] > bv) {
                    bv = lg[i];
                    bi = idx;
                }
            }
            const float gbv = metal::simd_max(bv);
            uint winner;
            float wv;
            if (metal::isfinite(gbv) && gbv >= 0.0f) {
                const uint cand = (bv == gbv) ? bi : 0xFFFFFFFFu;
                winner = metal::simd_min(cand);
                wv = gbv;
            } else {
                winner = k;
                for (uint ce = 0u; ce < 8u; ++ce) {
                    if ((used_small & (1u << ce)) == 0u) { winner = ce; break; }
                }
                wv = 0.0f;
            }
            if (winner < 8u) used_small |= (1u << winner);
            if (lane == k) {
                my_id = winner;
                my_val = wv;
            }
            w_sum += wv;
            if (k < 7u) {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (i * 32u + lane == winner) lg[i] = -2.0f;
                }
            }
        }
        if (lane < 8u) {
            exp_ids[lane] = my_id;
            exp_w[lane] = (p.norm_topk != 0u) ? ((w_sum > 0.0f) ? (my_val / w_sum) : 0.0f) : my_val;
        }
    }
}

// =============================================================================
// 2. Activation Transforms: pup_wht512_signs, pup_swiglu_wht512_signs, pup_swiglu_split
// =============================================================================

struct PupWhtParams {
    uint rows;   // T (or N)
    uint in_dim; // 2048 (must be multiple of 512)
};

// Grid: threadgroups = (rows * (in_dim / 512), 1, 1), threadsPerThreadgroup = (32, 1, 1)
kernel void pup_wht512_signs(
    const device bfloat* x     [[buffer(0)]], // [rows, in_dim]
    const device float*  signs [[buffer(1)]], // [in_dim]
    device half*         out   [[buffer(2)]], // [rows, in_dim] f16
    constant PupWhtParams& p   [[buffer(3)]],
    uint sg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    constexpr float INV_SQRT_512 = 0.04419417382415922f;
    const uint nb = p.in_dim >> 9;
    if (sg_id >= p.rows * nb) {
        return;
    }
    const uint row = sg_id / nb;
    const uint blk = sg_id % nb;
    const ulong row_base = ulong(row) * ulong(p.in_dim) + ulong(blk) * 512ul;
    const uint sign_base = blk * 512u;

    float v[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint c = i * 32u + lane;
        v[i] = float(x[row_base + ulong(c)]);
    }
    pup_fwht_512_unscaled(v, lane);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint c = i * 32u + lane;
        const float val = v[i] * INV_SQRT_512 * signs[sign_base + c];
        out[row_base + ulong(c)] = half(metal::clamp(val, -65504.0f, 65504.0f));
    }
}

// Grid: threadgroups = (N, 1, 1), threadsPerThreadgroup = (32, 1, 1)
kernel void pup_swiglu_wht512_signs(
    const device float* gate_up   [[buffer(0)]], // [N, 1024] FP32
    const device float* signs_512 [[buffer(1)]], // [512] FP32
    device half*        out       [[buffer(2)]], // [N, 512] FP16
    constant PupWhtParams& p      [[buffer(3)]], // p.rows = N
    uint row  [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    constexpr float INV_SQRT_512 = 0.04419417382415922f;
    if (row >= p.rows) {
        return;
    }
    const ulong base_in  = ulong(row) * 1024ul;
    const ulong base_out = ulong(row) * 512ul;

    float v[16];
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint c = i * 32u + lane;
        const float g = gate_up[base_in + ulong(c)];
        const float u = gate_up[base_in + 512ul + ulong(c)];
        const float sg_v = g / (1.0f + metal::fast::exp(-g));
        v[i] = sg_v * u;
    }
    pup_fwht_512_unscaled(v, lane);
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint c = i * 32u + lane;
        const float val = v[i] * INV_SQRT_512 * signs_512[c];
        out[base_out + ulong(c)] = half(metal::clamp(val, -65504.0f, 65504.0f));
    }
}

struct PupSwigluParams {
    uint rows;  // N
    uint inter; // 512 (shared expert) or 6144 (DFlash2 MLP)
};

// Grid: threadgroups = ((inter + 255) / 256, rows, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void pup_swiglu_split(
    const device bfloat* gate_up [[buffer(0)]], // [rows, 2 * inter]
    device bfloat*       out     [[buffer(1)]], // [rows, inter]
    constant PupSwigluParams& p  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint row = gid.y;
    if (col >= p.inter || row >= p.rows) {
        return;
    }
    const ulong base = ulong(row) * ulong(p.inter * 2u);
    const float g = float(gate_up[base + ulong(col)]);
    const float u = float(gate_up[base + ulong(p.inter) + ulong(col)]);
    const float sg_v = g / (1.0f + metal::fast::exp(-g));
    out[ulong(row) * ulong(p.inter) + ulong(col)] = bfloat(sg_v * u);
}

// =============================================================================
// 3. T=1 Indexed 9-Bit LUT SoA Expert Kernels + Fused Combine-Inject
// =============================================================================

// Fast independent 9-bit LUT index macros (uchar4 byte extract + single shift+mask)
#define PUP_LUT_IDX0(lb, hb) (uint((lb).x) | (((hb) << 8) & 0x100u))
#define PUP_LUT_IDX1(lb, hb) (uint((lb).y) | (((hb) << 7) & 0x100u))
#define PUP_LUT_IDX2(lb, hb) (uint((lb).z) | (((hb) << 6) & 0x100u))
#define PUP_LUT_IDX3(lb, hb) (uint((lb).w) | (((hb) << 5) & 0x100u))

#define PUP_UNPACK_W4_1(LUT, XG, V, HW, SA, SB) {                                      \
    { const uchar4 _b = as_type<uchar4>((V).x);                                        \
      SA = metal::fma(LUT[uint(_b.x) | (((HW) << 8) & 0x100u)], (XG)[ 0], SA);         \
      SB = metal::fma(LUT[uint(_b.y) | (((HW) << 7) & 0x100u)], (XG)[ 1], SB);         \
      SA = metal::fma(LUT[uint(_b.z) | (((HW) << 6) & 0x100u)], (XG)[ 2], SA);         \
      SB = metal::fma(LUT[uint(_b.w) | (((HW) << 5) & 0x100u)], (XG)[ 3], SB); }       \
    { const uchar4 _b = as_type<uchar4>((V).y);                                        \
      SA = metal::fma(LUT[uint(_b.x) | (((HW) << 4) & 0x100u)], (XG)[ 4], SA);         \
      SB = metal::fma(LUT[uint(_b.y) | (((HW) << 3) & 0x100u)], (XG)[ 5], SB);         \
      SA = metal::fma(LUT[uint(_b.z) | (((HW) << 2) & 0x100u)], (XG)[ 6], SA);         \
      SB = metal::fma(LUT[uint(_b.w) | (((HW) << 1) & 0x100u)], (XG)[ 7], SB); }       \
    { const uchar4 _b = as_type<uchar4>((V).z);                                        \
      SA = metal::fma(LUT[uint(_b.x) | ( (HW)       & 0x100u)], (XG)[ 8], SA);         \
      SB = metal::fma(LUT[uint(_b.y) | (((HW) >> 1) & 0x100u)], (XG)[ 9], SB);         \
      SA = metal::fma(LUT[uint(_b.z) | (((HW) >> 2) & 0x100u)], (XG)[10], SA);         \
      SB = metal::fma(LUT[uint(_b.w) | (((HW) >> 3) & 0x100u)], (XG)[11], SB); }       \
    { const uchar4 _b = as_type<uchar4>((V).w);                                        \
      SA = metal::fma(LUT[uint(_b.x) | (((HW) >> 4) & 0x100u)], (XG)[12], SA);         \
      SB = metal::fma(LUT[uint(_b.y) | (((HW) >> 5) & 0x100u)], (XG)[13], SB);         \
      SA = metal::fma(LUT[uint(_b.z) | (((HW) >> 6) & 0x100u)], (XG)[14], SA);         \
      SB = metal::fma(LUT[uint(_b.w) | (((HW) >> 7) & 0x100u)], (XG)[15], SB); }       \
}

// 2-tile simultaneous unpack: reads each half4 activation ONCE from TG SRAM and reuses it
// across 2 output tiles (64 rows/SG, 2 rows/lane) with exact same FMA order (0-ULP parity!).
#define PUP_UNPACK_W4_2(LUT, XG, V0, HW0, SA0, SB0, V1, HW1, SA1, SB1) {              \
    { const half4 _x0 = (XG)[ 0], _x1 = (XG)[ 1], _x2 = (XG)[ 2], _x3 = (XG)[ 3];     \
      const uchar4 _b0 = as_type<uchar4>((V0).x);                                     \
      const uchar4 _b1 = as_type<uchar4>((V1).x);                                     \
      SA0 = metal::fma(LUT[uint(_b0.x) | (((HW0) << 8) & 0x100u)], _x0, SA0);         \
      SA1 = metal::fma(LUT[uint(_b1.x) | (((HW1) << 8) & 0x100u)], _x0, SA1);         \
      SB0 = metal::fma(LUT[uint(_b0.y) | (((HW0) << 7) & 0x100u)], _x1, SB0);         \
      SB1 = metal::fma(LUT[uint(_b1.y) | (((HW1) << 7) & 0x100u)], _x1, SB1);         \
      SA0 = metal::fma(LUT[uint(_b0.z) | (((HW0) << 6) & 0x100u)], _x2, SA0);         \
      SA1 = metal::fma(LUT[uint(_b1.z) | (((HW1) << 6) & 0x100u)], _x2, SA1);         \
      SB0 = metal::fma(LUT[uint(_b0.w) | (((HW0) << 5) & 0x100u)], _x3, SB0);         \
      SB1 = metal::fma(LUT[uint(_b1.w) | (((HW1) << 5) & 0x100u)], _x3, SB1); }       \
    { const half4 _x4 = (XG)[ 4], _x5 = (XG)[ 5], _x6 = (XG)[ 6], _x7 = (XG)[ 7];     \
      const uchar4 _b0 = as_type<uchar4>((V0).y);                                     \
      const uchar4 _b1 = as_type<uchar4>((V1).y);                                     \
      SA0 = metal::fma(LUT[uint(_b0.x) | (((HW0) << 4) & 0x100u)], _x4, SA0);         \
      SA1 = metal::fma(LUT[uint(_b1.x) | (((HW1) << 4) & 0x100u)], _x4, SA1);         \
      SB0 = metal::fma(LUT[uint(_b0.y) | (((HW0) << 3) & 0x100u)], _x5, SB0);         \
      SB1 = metal::fma(LUT[uint(_b1.y) | (((HW1) << 3) & 0x100u)], _x5, SB1);         \
      SA0 = metal::fma(LUT[uint(_b0.z) | (((HW0) << 2) & 0x100u)], _x6, SA0);         \
      SA1 = metal::fma(LUT[uint(_b1.z) | (((HW1) << 2) & 0x100u)], _x6, SA1);         \
      SB0 = metal::fma(LUT[uint(_b0.w) | (((HW0) << 1) & 0x100u)], _x7, SB0);         \
      SB1 = metal::fma(LUT[uint(_b1.w) | (((HW1) << 1) & 0x100u)], _x7, SB1); }       \
    { const half4 _x8 = (XG)[ 8], _x9 = (XG)[ 9], _x10 = (XG)[10], _x11 = (XG)[11];   \
      const uchar4 _b0 = as_type<uchar4>((V0).z);                                     \
      const uchar4 _b1 = as_type<uchar4>((V1).z);                                     \
      SA0 = metal::fma(LUT[uint(_b0.x) | ( (HW0)       & 0x100u)], _x8, SA0);         \
      SA1 = metal::fma(LUT[uint(_b1.x) | ( (HW1)       & 0x100u)], _x8, SA1);         \
      SB0 = metal::fma(LUT[uint(_b0.y) | (((HW0) >> 1) & 0x100u)], _x9, SB0);         \
      SB1 = metal::fma(LUT[uint(_b1.y) | (((HW1) >> 1) & 0x100u)], _x9, SB1);         \
      SA0 = metal::fma(LUT[uint(_b0.z) | (((HW0) >> 2) & 0x100u)], _x10, SA0);        \
      SA1 = metal::fma(LUT[uint(_b1.z) | (((HW1) >> 2) & 0x100u)], _x10, SA1);        \
      SB0 = metal::fma(LUT[uint(_b0.w) | (((HW0) >> 3) & 0x100u)], _x11, SB0);        \
      SB1 = metal::fma(LUT[uint(_b1.w) | (((HW1) >> 3) & 0x100u)], _x11, SB1); }      \
    { const half4 _x12 = (XG)[12], _x13 = (XG)[13], _x14 = (XG)[14], _x15 = (XG)[15]; \
      const uchar4 _b0 = as_type<uchar4>((V0).w);                                     \
      const uchar4 _b1 = as_type<uchar4>((V1).w);                                     \
      SA0 = metal::fma(LUT[uint(_b0.x) | (((HW0) >> 4) & 0x100u)], _x12, SA0);        \
      SA1 = metal::fma(LUT[uint(_b1.x) | (((HW1) >> 4) & 0x100u)], _x12, SA1);        \
      SB0 = metal::fma(LUT[uint(_b0.y) | (((HW0) >> 5) & 0x100u)], _x13, SB0);        \
      SB1 = metal::fma(LUT[uint(_b1.y) | (((HW1) >> 5) & 0x100u)], _x13, SB1);        \
      SA0 = metal::fma(LUT[uint(_b0.z) | (((HW0) >> 6) & 0x100u)], _x14, SA0);        \
      SA1 = metal::fma(LUT[uint(_b1.z) | (((HW1) >> 6) & 0x100u)], _x14, SA1);        \
      SB0 = metal::fma(LUT[uint(_b0.w) | (((HW0) >> 7) & 0x100u)], _x15, SB0);        \
      SB1 = metal::fma(LUT[uint(_b1.w) | (((HW1) >> 7) & 0x100u)], _x15, SB1); }      \
}

struct PupMoeExecParams {
    uint top_k;               // 8
    uint use_slot_map;        // 0 -> slot_id = exp_id; 1 -> slot_id = slot_map[exp_id]
    uint do_inject;           // 1 -> in-place h += inj_w * mlp_out; 0 -> write sub_out[T, 2048]
    uint T;                   // token count (1 for t1, 2..16 for smallb, >16 for prefill)
    uint apply_sgate_sigmoid; // 1 -> apply sigmoid(s_gate[tok]); 0 -> s_gate[tok] already sigmoided
};

// pup_moe_gu_t1: [1, 2048] f16 -> [8, 1024] f32 (num_sg = 4, 2.62 KB LUT + 4 KB tg_x = 6.62 KB TG SRAM)
// Grid: threadgroups = (8, 8, 1), threadsPerThreadgroup = (128, 1, 1)
kernel void pup_moe_gu_t1(
    const device half*  x_rot       [[buffer(0)]], // [2048] f16
    const device uint*  exp_ids     [[buffer(1)]], // [8]
    const device uchar* experts_buf [[buffer(2)]], // [N_slots, 909312]
    const device half*  lut_f16     [[buffer(3)]], // [328, 4] f16
    const device uint*  slot_map    [[buffer(4)]], // [256] (used if use_slot_map != 0)
    device float*       out         [[buffer(5)]], // [8, 1024] f32
    constant PupMoeExecParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 32u;
    constexpr uint NB512 = 4u;
    constexpr uint OUT_DIM = 1024u;

    const uint k_slot = tgid.y;
    if (k_slot >= p.top_k) {
        return;
    }
    const uint exp_id  = exp_ids[k_slot];
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint tile = tgid.x * 4u + sg;

    threadgroup uint4 tg_u4[164];   // 2,624 B LUT
    threadgroup uint4 tg_x_u4[256]; // 4,096 B x_rot (total 6,720 B <= 12 KB)
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_x   = reinterpret_cast<threadgroup half4*>(tg_x_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    const device uint4* x_u4  = reinterpret_cast<const device uint4*>(x_rot);
    tg_u4[tid] = lut4[tid];
    if (tid < 36u) {
        tg_u4[tid + 128u] = lut4[tid + 128u];
    }
    tg_x_u4[tid]        = x_u4[tid];
    tg_x_u4[tid + 128u] = x_u4[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile >= M32) {
        return;
    }
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const ulong blk0 = ulong(tile) * ulong(NB512);
    const device uint4* lo_base = reinterpret_cast<const device uint4*>(ep + kPupGuLoOff) + blk0 * 256ul + ulong(lane);
    const device uint4* hi_base = reinterpret_cast<const device uint4*>(ep + kPupGuHiOff) + blk0 * 32ul  + ulong(lane);
    const device half2* sc_base = reinterpret_cast<const device half2*>(ep + kPupGuScOff) + blk0 * 32ul  + ulong(lane);

    float acc = 0.0f;
    for (uint kb = 0u; kb < NB512; ++kb) {
        const uint4 hi = hi_base[ulong(kb) * 32ul];
        const half2 sc = sc_base[ulong(kb) * 32ul];
        const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
        const threadgroup half4* x_kb = tg_x + kb * 128u;

        half4 s0a = half4(0.0h), s0b = half4(0.0h);
        uint4 v = lo_kb[0u];
        for (uint g = 0u; g < 4u; ++g) {
            const uint4 vn = lo_kb[(g + 1u) * 32u];
            const uint hw = ((g < 2u) ? hi.x : hi.y) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_1(tg_lut, x_kb + g * 16u, v, hw, s0a, s0b);
            v = vn;
        }
        const half4 s0 = s0a + s0b;
        acc = metal::fma(float(sc.x), (float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)), acc);

        half4 s1a = half4(0.0h), s1b = half4(0.0h);
        for (uint g = 4u; g < 8u; ++g) {
            const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
            const uint hw = ((g < 6u) ? hi.z : hi.w) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_1(tg_lut, x_kb + g * 16u, v, hw, s1a, s1b);
            v = vn;
        }
        const half4 s1 = s1a + s1b;
        acc = metal::fma(float(sc.y), (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc);
    }

    out[ulong(k_slot) * ulong(OUT_DIM) + ulong(tile * 32u + lane)] = acc;
}

// pup_moe_dn2d_t1: [8, 512] f16 -> [8, 2048] f32 (num_sg = 8, 2.62 KB LUT + 1 KB tg_m = 3.62 KB TG SRAM)
// Grid: threadgroups = (8, 8, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void pup_moe_dn2d_t1(
    const device half*  mid_rot     [[buffer(0)]], // [8, 512] f16
    const device uint*  exp_ids     [[buffer(1)]], // [8]
    const device uchar* experts_buf [[buffer(2)]], // [N_slots, 909312]
    const device half*  lut_f16     [[buffer(3)]], // [328, 4] f16
    const device uint*  slot_map    [[buffer(4)]], // [256]
    device float*       out         [[buffer(5)]], // [8, 2048] f32
    constant PupMoeExecParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 64u;
    constexpr uint OUT_DIM = 2048u;

    const uint k_slot = tgid.y;
    if (k_slot >= p.top_k) {
        return;
    }
    const uint exp_id  = exp_ids[k_slot];
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint tile = tgid.x * 8u + sg;

    threadgroup uint4 tg_u4[164];  // 2,624 B LUT
    threadgroup uint4 tg_m_u4[64]; // 1,024 B mid_rot[k_slot] (total 3,648 B)
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_m   = reinterpret_cast<threadgroup half4*>(tg_m_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    const device uint4* mid4  = reinterpret_cast<const device uint4*>(mid_rot) + ulong(k_slot) * 64ul;
    if (tid < 164u) {
        tg_u4[tid] = lut4[tid];
    } else if (tid < 228u) {
        tg_m_u4[tid - 164u] = mid4[tid - 164u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile >= M32) {
        return;
    }
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const ulong blk0 = ulong(tile);
    const device uint4* lo_kb = reinterpret_cast<const device uint4*>(ep + kPupDnLoOff) + blk0 * 256ul + ulong(lane);
    const uint4 hi = (reinterpret_cast<const device uint4*>(ep + kPupDnHiOff))[blk0 * 32ul + ulong(lane)];
    const half2 sc = (reinterpret_cast<const device half2*>(ep + kPupDnScOff))[blk0 * 32ul + ulong(lane)];

    half4 s0a = half4(0.0h), s0b = half4(0.0h);
    for (uint g = 0u; g < 4u; ++g) {
        const uint4 v = lo_kb[g * 32u];
        const uint hw = ((g < 2u) ? hi.x : hi.y) >> ((g & 1u) * 16u);
        PUP_UNPACK_W4_1(tg_lut, tg_m + g * 16u, v, hw, s0a, s0b);
    }
    const half4 s0 = s0a + s0b;
    float acc = float(sc.x) * ((float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)));

    half4 s1a = half4(0.0h), s1b = half4(0.0h);
    for (uint g = 4u; g < 8u; ++g) {
        const uint4 v = lo_kb[g * 32u];
        const uint hw = ((g < 6u) ? hi.z : hi.w) >> ((g & 1u) * 16u);
        PUP_UNPACK_W4_1(tg_lut, tg_m + g * 16u, v, hw, s1a, s1b);
    }
    const half4 s1 = s1a + s1b;
    acc = metal::fma(float(sc.y), (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc);

    out[ulong(k_slot) * ulong(OUT_DIM) + ulong(tile * 32u + lane)] = acc;
}

// 2-Tile (`32`-row per half-tile / 2 rows per lane) Routed Expert Decode Variants
// (`ashhart/TensorFold` PR #12217, gated by `PEWTER_MOE_32ROW=0|1`):
// Reuses each TG-staged activation half4 across 2 output tiles in registers and doubles FMA ILP.

// pup_moe_gu_t1_32row: [1, 2048] f16 -> [8, 1024] f32 (num_sg = 2, 2 tiles/SG = 128 rows/TG)
// Grid: threadgroups = (8, 8, 1), threadsPerThreadgroup = (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void pup_moe_gu_t1_32row(
    const device half*  x_rot       [[buffer(0)]], // [2048] f16
    const device uint*  exp_ids     [[buffer(1)]], // [8]
    const device uchar* experts_buf [[buffer(2)]], // [N_slots, 909312]
    const device half*  lut_f16     [[buffer(3)]], // [328, 4] f16
    const device uint*  slot_map    [[buffer(4)]], // [256] (used if use_slot_map != 0)
    device float*       out         [[buffer(5)]], // [8, 1024] f32
    constant PupMoeExecParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 32u;
    constexpr uint NB512 = 4u;
    constexpr uint OUT_DIM = 1024u;

    const uint k_slot = tgid.y;
    if (k_slot >= p.top_k) {
        return;
    }
    const uint exp_id  = exp_ids[k_slot];
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint tile0 = tgid.x * 4u + sg * 2u;
    const uint tile1 = tile0 + 1u;

    threadgroup uint4 tg_u4[164];   // 2,624 B LUT
    threadgroup uint4 tg_x_u4[256]; // 4,096 B x_rot (total 6,720 B)
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_x   = reinterpret_cast<threadgroup half4*>(tg_x_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    const device uint4* x_u4  = reinterpret_cast<const device uint4*>(x_rot);
    tg_u4[tid]        = lut4[tid];
    tg_u4[tid + 64u]  = lut4[tid + 64u];
    if (tid < 36u) {
        tg_u4[tid + 128u] = lut4[tid + 128u];
    }
    tg_x_u4[tid]        = x_u4[tid];
    tg_x_u4[tid + 64u]  = x_u4[tid + 64u];
    tg_x_u4[tid + 128u] = x_u4[tid + 128u];
    tg_x_u4[tid + 192u] = x_u4[tid + 192u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile0 >= M32) {
        return;
    }
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const ulong blk0_0 = ulong(tile0) * ulong(NB512);
    const ulong blk0_1 = ulong(tile1) * ulong(NB512);
    const device uint4* lo_base0 = reinterpret_cast<const device uint4*>(ep + kPupGuLoOff) + blk0_0 * 256ul + ulong(lane);
    const device uint4* hi_base0 = reinterpret_cast<const device uint4*>(ep + kPupGuHiOff) + blk0_0 * 32ul  + ulong(lane);
    const device half2* sc_base0 = reinterpret_cast<const device half2*>(ep + kPupGuScOff) + blk0_0 * 32ul  + ulong(lane);
    const device uint4* lo_base1 = reinterpret_cast<const device uint4*>(ep + kPupGuLoOff) + blk0_1 * 256ul + ulong(lane);
    const device uint4* hi_base1 = reinterpret_cast<const device uint4*>(ep + kPupGuHiOff) + blk0_1 * 32ul  + ulong(lane);
    const device half2* sc_base1 = reinterpret_cast<const device half2*>(ep + kPupGuScOff) + blk0_1 * 32ul  + ulong(lane);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint kb = 0u; kb < NB512; ++kb) {
        const uint4 hi0 = hi_base0[ulong(kb) * 32ul];
        const half2 sc0 = sc_base0[ulong(kb) * 32ul];
        const uint4 hi1 = hi_base1[ulong(kb) * 32ul];
        const half2 sc1 = sc_base1[ulong(kb) * 32ul];
        const device uint4* lo_kb0 = lo_base0 + ulong(kb) * 256ul;
        const device uint4* lo_kb1 = lo_base1 + ulong(kb) * 256ul;
        const threadgroup half4* x_kb = tg_x + kb * 128u;

        half4 s0a_0 = half4(0.0h), s0b_0 = half4(0.0h);
        half4 s0a_1 = half4(0.0h), s0b_1 = half4(0.0h);
        uint4 v0 = lo_kb0[0u];
        uint4 v1 = lo_kb1[0u];
        for (uint g = 0u; g < 4u; ++g) {
            const uint4 v0n = lo_kb0[(g + 1u) * 32u];
            const uint4 v1n = lo_kb1[(g + 1u) * 32u];
            const uint hw0 = ((g < 2u) ? hi0.x : hi0.y) >> ((g & 1u) * 16u);
            const uint hw1 = ((g < 2u) ? hi1.x : hi1.y) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_2(tg_lut, x_kb + g * 16u, v0, hw0, s0a_0, s0b_0, v1, hw1, s0a_1, s0b_1);
            v0 = v0n;
            v1 = v1n;
        }
        const half4 s0_0 = s0a_0 + s0b_0;
        const half4 s0_1 = s0a_1 + s0b_1;
        acc0 = metal::fma(float(sc0.x), (float(s0_0.x) + float(s0_0.y)) + (float(s0_0.z) + float(s0_0.w)), acc0);
        acc1 = metal::fma(float(sc1.x), (float(s0_1.x) + float(s0_1.y)) + (float(s0_1.z) + float(s0_1.w)), acc1);

        half4 s1a_0 = half4(0.0h), s1b_0 = half4(0.0h);
        half4 s1a_1 = half4(0.0h), s1b_1 = half4(0.0h);
        for (uint g = 4u; g < 8u; ++g) {
            const uint4 v0n = (g < 7u) ? lo_kb0[(g + 1u) * 32u] : v0;
            const uint4 v1n = (g < 7u) ? lo_kb1[(g + 1u) * 32u] : v1;
            const uint hw0 = ((g < 6u) ? hi0.z : hi0.w) >> ((g & 1u) * 16u);
            const uint hw1 = ((g < 6u) ? hi1.z : hi1.w) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_2(tg_lut, x_kb + g * 16u, v0, hw0, s1a_0, s1b_0, v1, hw1, s1a_1, s1b_1);
            v0 = v0n;
            v1 = v1n;
        }
        const half4 s1_0 = s1a_0 + s1b_0;
        const half4 s1_1 = s1a_1 + s1b_1;
        acc0 = metal::fma(float(sc0.y), (float(s1_0.x) + float(s1_0.y)) + (float(s1_0.z) + float(s1_0.w)), acc0);
        acc1 = metal::fma(float(sc1.y), (float(s1_1.x) + float(s1_1.y)) + (float(s1_1.z) + float(s1_1.w)), acc1);
    }

    const ulong row_base = ulong(k_slot) * ulong(OUT_DIM);
    out[row_base + ulong(tile0 * 32u + lane)] = acc0;
    out[row_base + ulong(tile1 * 32u + lane)] = acc1;
}

// pup_moe_dn2d_t1_32row: [8, 512] f16 -> [8, 2048] f32 (num_sg = 4, 2 tiles/SG = 256 rows/TG)
// Grid: threadgroups = (8, 8, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void pup_moe_dn2d_t1_32row(
    const device half*  mid_rot     [[buffer(0)]], // [8, 512] f16
    const device uint*  exp_ids     [[buffer(1)]], // [8]
    const device uchar* experts_buf [[buffer(2)]], // [N_slots, 909312]
    const device half*  lut_f16     [[buffer(3)]], // [328, 4] f16
    const device uint*  slot_map    [[buffer(4)]], // [256]
    device float*       out         [[buffer(5)]], // [8, 2048] f32
    constant PupMoeExecParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 64u;
    constexpr uint OUT_DIM = 2048u;

    const uint k_slot = tgid.y;
    if (k_slot >= p.top_k) {
        return;
    }
    const uint exp_id  = exp_ids[k_slot];
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint tile0 = tgid.x * 8u + sg * 2u;
    const uint tile1 = tile0 + 1u;

    threadgroup uint4 tg_u4[164];  // 2,624 B LUT
    threadgroup uint4 tg_m_u4[64]; // 1,024 B mid_rot[k_slot] (total 3,648 B)
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_m   = reinterpret_cast<threadgroup half4*>(tg_m_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    const device uint4* mid4  = reinterpret_cast<const device uint4*>(mid_rot) + ulong(k_slot) * 64ul;
    tg_u4[tid] = lut4[tid];
    if (tid < 36u) {
        tg_u4[tid + 128u] = lut4[tid + 128u];
    }
    if (tid < 64u) {
        tg_m_u4[tid] = mid4[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile0 >= M32) {
        return;
    }
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const ulong blk0_0 = ulong(tile0);
    const ulong blk0_1 = ulong(tile1);
    const device uint4* lo_kb0 = reinterpret_cast<const device uint4*>(ep + kPupDnLoOff) + blk0_0 * 256ul + ulong(lane);
    const uint4 hi0 = (reinterpret_cast<const device uint4*>(ep + kPupDnHiOff))[blk0_0 * 32ul + ulong(lane)];
    const half2 sc0 = (reinterpret_cast<const device half2*>(ep + kPupDnScOff))[blk0_0 * 32ul + ulong(lane)];
    const device uint4* lo_kb1 = reinterpret_cast<const device uint4*>(ep + kPupDnLoOff) + blk0_1 * 256ul + ulong(lane);
    const uint4 hi1 = (reinterpret_cast<const device uint4*>(ep + kPupDnHiOff))[blk0_1 * 32ul + ulong(lane)];
    const half2 sc1 = (reinterpret_cast<const device half2*>(ep + kPupDnScOff))[blk0_1 * 32ul + ulong(lane)];

    half4 s0a_0 = half4(0.0h), s0b_0 = half4(0.0h);
    half4 s0a_1 = half4(0.0h), s0b_1 = half4(0.0h);
    for (uint g = 0u; g < 4u; ++g) {
        const uint4 v0 = lo_kb0[g * 32u];
        const uint4 v1 = lo_kb1[g * 32u];
        const uint hw0 = ((g < 2u) ? hi0.x : hi0.y) >> ((g & 1u) * 16u);
        const uint hw1 = ((g < 2u) ? hi1.x : hi1.y) >> ((g & 1u) * 16u);
        PUP_UNPACK_W4_2(tg_lut, tg_m + g * 16u, v0, hw0, s0a_0, s0b_0, v1, hw1, s0a_1, s0b_1);
    }
    const half4 s0_0 = s0a_0 + s0b_0;
    const half4 s0_1 = s0a_1 + s0b_1;
    float acc0 = float(sc0.x) * ((float(s0_0.x) + float(s0_0.y)) + (float(s0_0.z) + float(s0_0.w)));
    float acc1 = float(sc1.x) * ((float(s0_1.x) + float(s0_1.y)) + (float(s0_1.z) + float(s0_1.w)));

    half4 s1a_0 = half4(0.0h), s1b_0 = half4(0.0h);
    half4 s1a_1 = half4(0.0h), s1b_1 = half4(0.0h);
    for (uint g = 4u; g < 8u; ++g) {
        const uint4 v0 = lo_kb0[g * 32u];
        const uint4 v1 = lo_kb1[g * 32u];
        const uint hw0 = ((g < 6u) ? hi0.z : hi0.w) >> ((g & 1u) * 16u);
        const uint hw1 = ((g < 6u) ? hi1.z : hi1.w) >> ((g & 1u) * 16u);
        PUP_UNPACK_W4_2(tg_lut, tg_m + g * 16u, v0, hw0, s1a_0, s1b_0, v1, hw1, s1a_1, s1b_1);
    }
    const half4 s1_0 = s1a_0 + s1b_0;
    const half4 s1_1 = s1a_1 + s1b_1;
    acc0 = metal::fma(float(sc0.y), (float(s1_0.x) + float(s1_0.y)) + (float(s1_0.z) + float(s1_0.w)), acc0);
    acc1 = metal::fma(float(sc1.y), (float(s1_1.x) + float(s1_1.y)) + (float(s1_1.z) + float(s1_1.w)), acc1);

    const ulong row_base = ulong(k_slot) * ulong(OUT_DIM);
    out[row_base + ulong(tile0 * 32u + lane)] = acc0;
    out[row_base + ulong(tile1 * 32u + lane)] = acc1;
}

// Fused T=1 weighted reduce + shared expert combine + direct in-place 4-stream HC inject!
// Grid: threadgroups = (8, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void pup_moe_t1_reduce_combine_inject(
    const device float*  dn_2d    [[buffer(0)]], // [8, 2048] f32
    const device float*  exp_w    [[buffer(1)]], // [8] f32
    const device bfloat* sh_out   [[buffer(2)]], // [2048] bf16
    const device float*  s_gate   [[buffer(3)]], // [1] f32
    const device bfloat* inj_w    [[buffer(4)]], // [4] bf16
    device bfloat*       h_4stream [[buffer(5)]], // [8192] bf16 in-place (or [2048] if do_inject == 0)
    constant PupMoeExecParams& p  [[buffer(6)]],
    uint col [[thread_position_in_grid]])
{
    if (col >= 2048u) {
        return;
    }
    float acc = float(sh_out[col]) * s_gate[0];
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        acc = metal::fma(exp_w[k], dn_2d[ulong(k) * 2048ul + ulong(col)], acc);
    }
    const bfloat mlp_bf = bfloat(acc);
    if (p.do_inject != 0u) {
        const float sub = float(mlp_bf);
        const float w0 = float(inj_w[0]), w1 = float(inj_w[1]);
        const float w2 = float(inj_w[2]), w3 = float(inj_w[3]);
        h_4stream[0ul * 2048ul + ulong(col)] = bfloat(float(h_4stream[0ul * 2048ul + ulong(col)]) + float(bfloat(sub * w0)));
        h_4stream[1ul * 2048ul + ulong(col)] = bfloat(float(h_4stream[1ul * 2048ul + ulong(col)]) + float(bfloat(sub * w1)));
        h_4stream[2ul * 2048ul + ulong(col)] = bfloat(float(h_4stream[2ul * 2048ul + ulong(col)]) + float(bfloat(sub * w2)));
        h_4stream[3ul * 2048ul + ulong(col)] = bfloat(float(h_4stream[3ul * 2048ul + ulong(col)]) + float(bfloat(sub * w3)));
    } else {
        h_4stream[col] = mlp_bf;
    }
}

// =============================================================================
// 4. Small-B (2 <= T <= 16) Pure-GPU Route + Bucket + Bucketed Experts + Combine
// =============================================================================

struct PupRouteParams {
    uint T;
    uint norm_topk; // 1 -> normalize top-8 weights
    uint pad0;
    uint pad1;
};

// 1-TG (256 threads, 384 B TG SRAM) softmax + top-8 + bucket for 1 <= T <= 16.
// Grid: threadgroups = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void pup_moe_smallb_route_bucket(
    const device float* router_logits [[buffer(0)]], // [T, 256] f32
    device float*       top_val       [[buffer(1)]], // [T, 8] f32
    device uint*        n_active_out  [[buffer(2)]], // [1] u32
    device ushort*      slot_e        [[buffer(3)]], // [T * 8] u16
    device ushort*      slot_off      [[buffer(4)]], // [T * 8] u16
    device ushort*      slot_cnt      [[buffer(5)]], // [T * 8] u16
    device uchar*       sorted_tok    [[buffer(6)]], // [T * 8] u8
    device uchar*       tok_row_map   [[buffer(7)]], // [T * 8] u8
    constant PupRouteParams& p        [[buffer(8)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n_tok = p.T;
    const uint total_pairs = n_tok * 8u;

    threadgroup ushort s_idx[128];
    threadgroup uint sg_slot_sums[8];
    threadgroup uint sg_slot_offs[8];
    threadgroup uint sg_row_sums[8];
    threadgroup uint sg_row_offs[8];

    for (uint tok = sg; tok < n_tok; tok += 8u) {
        float lg[8];
        float lmax = -INFINITY;
        const ulong row_base = ulong(tok) * 256ul;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float v = router_logits[row_base + ulong(i * 32u + lane)];
            lg[i] = v;
            lmax = metal::max(lmax, v);
        }
        const float gmax = metal::simd_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float e = metal::exp(lg[i] - gmax);
            lg[i] = e;
            lsum += e;
        }
        const float inv_sum = 1.0f / metal::simd_sum(lsum);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            lg[i] *= inv_sum;
        }

        float w_sum = 0.0f;
        uint my_id = 0u;
        float my_val = 0.0f;
        uint used_small = 0u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float bv = -1.0f;
            uint bi = 0u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint idx = i * 32u + lane;
                if (metal::isfinite(lg[i]) && lg[i] > bv) {
                    bv = lg[i];
                    bi = idx;
                }
            }
            const float gbv = metal::simd_max(bv);
            uint winner;
            float wv;
            if (metal::isfinite(gbv) && gbv >= 0.0f) {
                const uint cand = (bv == gbv) ? bi : 0xFFFFFFFFu;
                winner = metal::simd_min(cand);
                wv = gbv;
            } else {
                winner = k;
                for (uint ce = 0u; ce < 8u; ++ce) {
                    if ((used_small & (1u << ce)) == 0u) { winner = ce; break; }
                }
                wv = 0.0f;
            }
            if (winner < 8u) used_small |= (1u << winner);
            if (lane == k) {
                my_id = winner;
                my_val = wv;
            }
            w_sum += wv;
            if (k < 7u) {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (i * 32u + lane == winner) lg[i] = -2.0f;
                }
            }
        }
        if (lane < 8u) {
            const uint pair_idx = tok * 8u + lane;
            s_idx[pair_idx] = ushort(my_id);
            top_val[pair_idx] = (p.norm_topk != 0u) ? ((w_sum > 0.0f) ? (my_val / w_sum) : 0.0f) : my_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2: 256-expert bucket counting (1 thread/expert)
    uchar my_pairs[16];
    uchar my_toks[16];
    uint cnt = 0u;
    for (uint i = 0u; i < total_pairs; ++i) {
        if (uint(s_idx[i]) == tid && cnt < 16u) {
            my_pairs[cnt] = uchar(i);
            my_toks[cnt]  = uchar(i >> 3);
            cnt += 1u;
        }
    }

    // 3-tier heavy-first ordering: cnt>=3 first, cnt==2 second, cnt==1 last!
    // Launches slowest buckets at t=0 so fast cnt==1 buckets balance the tail across all 16 GPU cores.
    const uint t3 = (cnt >= 3u) ? 1u : 0u;
    const uint t2 = (cnt == 2u) ? 1u : 0u;
    const uint t1 = (cnt == 1u) ? 1u : 0u;
    const uint e3 = metal::simd_prefix_exclusive_sum(t3);
    const uint s3 = metal::simd_sum(t3);
    const uint e2 = metal::simd_prefix_exclusive_sum(t2);
    const uint s2 = metal::simd_sum(t2);
    const uint e1 = metal::simd_prefix_exclusive_sum(t1);
    const uint s1 = metal::simd_sum(t1);
    const uint row_excl = metal::simd_prefix_exclusive_sum(cnt);
    const uint row_tot  = metal::simd_sum(cnt);
    if (lane == 0u) {
        sg_slot_sums[sg] = (s3 << 20) | (s2 << 10) | s1;
        sg_row_sums[sg]  = row_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint pk = (lane < 8u) ? sg_slot_sums[lane] : 0u;
        const uint o3 = metal::simd_prefix_exclusive_sum(pk >> 20);
        const uint o2 = metal::simd_prefix_exclusive_sum((pk >> 10) & 0x3FFu);
        const uint o1 = metal::simd_prefix_exclusive_sum(pk & 0x3FFu);
        const uint rv = (lane < 8u) ? sg_row_sums[lane] : 0u;
        const uint ro = metal::simd_prefix_exclusive_sum(rv);
        if (lane < 8u) {
            sg_slot_offs[lane] = (o3 << 20) | (o2 << 10) | o1;
            sg_row_offs[lane]  = ro;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tot3 = (sg_slot_offs[7] >> 20) + (sg_slot_sums[7] >> 20);
    const uint tot2 = ((sg_slot_offs[7] >> 10) & 0x3FFu) + ((sg_slot_sums[7] >> 10) & 0x3FFu);
    const uint tot1 = (sg_slot_offs[7] & 0x3FFu) + (sg_slot_sums[7] & 0x3FFu);
    const uint my_o = sg_slot_offs[sg];
    const uint slot = (t3 != 0u)
        ? ((my_o >> 20) + e3)
        : ((t2 != 0u) ? (tot3 + ((my_o >> 10) & 0x3FFu) + e2)
                      : (tot3 + tot2 + (my_o & 0x3FFu) + e1));
    const uint row_off = sg_row_offs[sg] + row_excl;
    if (tid == 0u) {
        n_active_out[0] = tot3 + tot2 + tot1;
    }
    if (cnt > 0u) {
        slot_e[slot]   = ushort(tid);
        slot_off[slot] = ushort(row_off);
        slot_cnt[slot] = ushort(cnt);
        for (uint k = 0u; k < cnt; ++k) {
            const uint r = row_off + k;
            sorted_tok[r] = my_toks[k];
            tok_row_map[my_pairs[k]] = uchar(r);
        }
    }
}

// 1-TG (256 threads) softmax + top-8 + spill-free scalar uint64_t 128-slot simd_ballot dedup
// & bucketing for 2 <= T <= 16 (`KyaniteLabs/SandRunes` PR #502 `3d365adc`, gated by
// `PUPS_SIMD_BALLOT_DEDUP`). Eliminates per-thread stack arrays (`my_pairs[16]`/`my_toks[16]`)
// and skips scanning for all non-colliding experts (~95% of threads) via simd_ballot.
// 100% bit-exact output vs `pup_moe_smallb_route_bucket`.
// Grid: threadgroups = (1, 1, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void pup_moe_smallb_route_bucket_ballot(
    const device float* router_logits [[buffer(0)]], // [T, 256] f32
    device float*       top_val       [[buffer(1)]], // [T, 8] f32
    device uint*        n_active_out  [[buffer(2)]], // [1] u32
    device ushort*      slot_e        [[buffer(3)]], // [T * 8] u16
    device ushort*      slot_off      [[buffer(4)]], // [T * 8] u16
    device ushort*      slot_cnt      [[buffer(5)]], // [T * 8] u16
    device uchar*       sorted_tok    [[buffer(6)]], // [T * 8] u8
    device uchar*       tok_row_map   [[buffer(7)]], // [T * 8] u8
    constant PupRouteParams& p        [[buffer(8)]],
    uint tid  [[thread_position_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n_tok = p.T;
    const uint total_pairs = n_tok * 8u;

    threadgroup ushort      s_idx[128];
    threadgroup atomic_uint tg_present[8];
    threadgroup atomic_uint tg_collide[8];
    threadgroup uchar       tg_first_pair[256];
    threadgroup uint        sg_slot_sums[8];
    threadgroup uint        sg_slot_offs[8];
    threadgroup uint        sg_row_sums[8];
    threadgroup uint        sg_row_offs[8];

    if (tid < 8u) {
        atomic_store_explicit(&tg_present[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&tg_collide[tid], 0u, memory_order_relaxed);
    }

    for (uint tok = sg; tok < n_tok; tok += 8u) {
        float lg[8];
        float lmax = -INFINITY;
        const ulong row_base = ulong(tok) * 256ul;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float v = router_logits[row_base + ulong(i * 32u + lane)];
            lg[i] = v;
            lmax = metal::max(lmax, v);
        }
        const float gmax = metal::simd_max(lmax);
        float lsum = 0.0f;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const float e = metal::exp(lg[i] - gmax);
            lg[i] = e;
            lsum += e;
        }
        const float inv_sum = 1.0f / metal::simd_sum(lsum);
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            lg[i] *= inv_sum;
        }

        float w_sum = 0.0f;
        uint my_id = 0u;
        float my_val = 0.0f;
        uint used_small = 0u;
        #pragma unroll
        for (uint k = 0u; k < 8u; ++k) {
            float bv = -1.0f;
            uint bi = 0u;
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                const uint idx = i * 32u + lane;
                if (metal::isfinite(lg[i]) && lg[i] > bv) {
                    bv = lg[i];
                    bi = idx;
                }
            }
            const float gbv = metal::simd_max(bv);
            uint winner;
            float wv;
            if (metal::isfinite(gbv) && gbv >= 0.0f) {
                const uint cand = (bv == gbv) ? bi : 0xFFFFFFFFu;
                winner = metal::simd_min(cand);
                wv = gbv;
            } else {
                winner = k;
                for (uint ce = 0u; ce < 8u; ++ce) {
                    if ((used_small & (1u << ce)) == 0u) { winner = ce; break; }
                }
                wv = 0.0f;
            }
            if (winner < 8u) used_small |= (1u << winner);
            if (lane == k) {
                my_id = winner;
                my_val = wv;
            }
            w_sum += wv;
            if (k < 7u) {
                #pragma unroll
                for (uint i = 0u; i < 8u; ++i) {
                    if (i * 32u + lane == winner) lg[i] = -2.0f;
                }
            }
        }
        if (lane < 8u) {
            const uint pair_idx = tok * 8u + lane;
            s_idx[pair_idx] = ushort(my_id);
            top_val[pair_idx] = (p.norm_topk != 0u) ? ((w_sum > 0.0f) ? (my_val / w_sum) : 0.0f) : my_val;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2a: Mark 256-expert presence & collision bitmaps (1 thread per pair <= 128).
    if (tid < total_pairs) {
        const uint e = uint(s_idx[tid]);
        const uint bit = 1u << (e & 31u);
        const uint prev = atomic_fetch_or_explicit(&tg_present[e >> 5], bit, memory_order_relaxed);
        if ((prev & bit) != 0u) {
            atomic_fetch_or_explicit(&tg_collide[e >> 5], bit, memory_order_relaxed);
        } else {
            tg_first_pair[e] = uchar(tid);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase 2b: Spill-free scalar uint64_t 128-slot bitmask build gated by simd_ballot.
    const uint lane_bit = 1u << lane;
    const bool is_present = (atomic_load_explicit(&tg_present[sg], memory_order_relaxed) & lane_bit) != 0u;
    const bool is_collide = (atomic_load_explicit(&tg_collide[sg], memory_order_relaxed) & lane_bit) != 0u;
    const ulong sg_coll_ballot = ulong(simd_vote::vote_t(metal::simd_ballot(is_collide)));

    ulong m_lo = 0ul;
    ulong m_hi = 0ul;
    uint cnt = 0u;

    if (is_present && !is_collide) {
        const uint p_idx = uint(tg_first_pair[tid]);
        if (p_idx < 64u) {
            m_lo = 1ul << p_idx;
        } else {
            m_hi = 1ul << (p_idx - 64u);
        }
        cnt = 1u;
    } else if (sg_coll_ballot != 0ul && is_collide) {
        const uint n_lo = metal::min(total_pairs, 64u);
        for (uint i = 0u; i < n_lo; ++i) {
            if (uint(s_idx[i]) == tid) {
                m_lo |= (1ul << i);
            }
        }
        for (uint i = 64u; i < total_pairs; ++i) {
            if (uint(s_idx[i]) == tid) {
                m_hi |= (1ul << (i - 64u));
            }
        }
        cnt = uint(metal::popcount(m_lo)) + uint(metal::popcount(m_hi));
    }

    // 3-tier heavy-first ordering: cnt>=3 first, cnt==2 second, cnt==1 last (bit-exact with legacy).
    const uint t3 = (cnt >= 3u) ? 1u : 0u;
    const uint t2 = (cnt == 2u) ? 1u : 0u;
    const uint t1 = (cnt == 1u) ? 1u : 0u;
    const uint e3 = metal::simd_prefix_exclusive_sum(t3);
    const uint s3 = metal::simd_sum(t3);
    const uint e2 = metal::simd_prefix_exclusive_sum(t2);
    const uint s2 = metal::simd_sum(t2);
    const uint e1 = metal::simd_prefix_exclusive_sum(t1);
    const uint s1 = metal::simd_sum(t1);
    const uint row_excl = metal::simd_prefix_exclusive_sum(cnt);
    const uint row_tot  = metal::simd_sum(cnt);
    if (lane == 0u) {
        sg_slot_sums[sg] = (s3 << 20) | (s2 << 10) | s1;
        sg_row_sums[sg]  = row_tot;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint pk = (lane < 8u) ? sg_slot_sums[lane] : 0u;
        const uint o3 = metal::simd_prefix_exclusive_sum(pk >> 20);
        const uint o2 = metal::simd_prefix_exclusive_sum((pk >> 10) & 0x3FFu);
        const uint o1 = metal::simd_prefix_exclusive_sum(pk & 0x3FFu);
        const uint rv = (lane < 8u) ? sg_row_sums[lane] : 0u;
        const uint ro = metal::simd_prefix_exclusive_sum(rv);
        if (lane < 8u) {
            sg_slot_offs[lane] = (o3 << 20) | (o2 << 10) | o1;
            sg_row_offs[lane]  = ro;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tot3 = (sg_slot_offs[7] >> 20) + (sg_slot_sums[7] >> 20);
    const uint tot2 = ((sg_slot_offs[7] >> 10) & 0x3FFu) + ((sg_slot_sums[7] >> 10) & 0x3FFu);
    const uint tot1 = (sg_slot_offs[7] & 0x3FFu) + (sg_slot_sums[7] & 0x3FFu);
    const uint my_o = sg_slot_offs[sg];
    const uint slot = (t3 != 0u)
        ? ((my_o >> 20) + e3)
        : ((t2 != 0u) ? (tot3 + ((my_o >> 10) & 0x3FFu) + e2)
                      : (tot3 + tot2 + (my_o & 0x3FFu) + e1));
    const uint row_off = sg_row_offs[sg] + row_excl;
    if (tid == 0u) {
        n_active_out[0] = tot3 + tot2 + tot1;
    }
    if (cnt > 0u) {
        slot_e[slot]   = ushort(tid);
        slot_off[slot] = ushort(row_off);
        slot_cnt[slot] = ushort(cnt);
        uint r = row_off;
        ulong rem_lo = m_lo;
        while (rem_lo != 0ul) {
            const uint p_idx = uint(metal::ctz(rem_lo));
            rem_lo &= (rem_lo - 1ul);
            sorted_tok[r] = uchar(p_idx >> 3);
            tok_row_map[p_idx] = uchar(r);
            r += 1u;
        }
        ulong rem_hi = m_hi;
        while (rem_hi != 0ul) {
            const uint p_idx = 64u + uint(metal::ctz(rem_hi));
            rem_hi &= (rem_hi - 1ul);
            sorted_tok[r] = uchar(p_idx >> 3);
            tok_row_map[p_idx] = uchar(r);
            r += 1u;
        }
    }
}

// pup_moe_smallb_gu: Grid threadgroups = (8, T * 8, 1), threads = (128, 1, 1)
// Zero-spill register-only fast paths for cnt==1 (TG-cached x), cnt==2, and cnt>=3!
kernel void pup_moe_smallb_gu(
    const device half*   x_in         [[buffer(0)]], // [T, 2048] f16
    const device uint*   n_active_out [[buffer(1)]], // [1]
    const device ushort* slot_e       [[buffer(2)]], // [T * 8]
    const device ushort* slot_off     [[buffer(3)]], // [T * 8]
    const device ushort* slot_cnt     [[buffer(4)]], // [T * 8]
    const device uchar*  sorted_tok   [[buffer(5)]], // [T * 8]
    const device uchar*  experts_buf  [[buffer(6)]], // [N_slots, 909312]
    const device half*   lut_f16      [[buffer(7)]], // [328, 4] f16
    const device uint*   slot_map     [[buffer(8)]], // [256]
    device float*        out          [[buffer(9)]], // [T * 8, 1024] f32
    constant PupMoeExecParams& p      [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 32u;
    constexpr uint NB512 = 4u;
    constexpr uint OUT_DIM = 1024u;
    constexpr uint IN_DIM4 = 512u; // 2048 / 4

    const uint slot = tgid.y;
    if (slot >= n_active_out[0]) {
        return;
    }
    const uint cnt = uint(slot_cnt[slot]);
    if (cnt == 0u) {
        return;
    }
    const uint exp_id  = uint(slot_e[slot]);
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint off     = uint(slot_off[slot]);

    threadgroup uint4 tg_u4[164];   // 2,624 B LUT
    threadgroup uint4 tg_x_u4[256]; // 4,096 B x_in[tok0] for cnt==1 (total 6,720 B)
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_x   = reinterpret_cast<threadgroup half4*>(tg_x_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    tg_u4[tid] = lut4[tid];
    if (tid < 36u) {
        tg_u4[tid + 128u] = lut4[tid + 128u];
    }
    if (cnt <= 2u) {
        const uint xi = uint(sorted_tok[off]);
        const device uint4* x_u4 = reinterpret_cast<const device uint4*>(x_in) + ulong(xi) * 256ul;
        tg_x_u4[tid]        = x_u4[tid];
        tg_x_u4[tid + 128u] = x_u4[tid + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile = tgid.x * 4u + sg;
    if (tile >= M32) {
        return;
    }

    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;
    const ulong blk0 = ulong(tile) * ulong(NB512);
    const device uint4* lo_base = reinterpret_cast<const device uint4*>(ep + kPupGuLoOff) + blk0 * 256ul + ulong(lane);
    const device uint4* hi_base = reinterpret_cast<const device uint4*>(ep + kPupGuHiOff) + blk0 * 32ul  + ulong(lane);
    const device half2* sc_base = reinterpret_cast<const device half2*>(ep + kPupGuScOff) + blk0 * 32ul  + ulong(lane);
    const uint out_row = tile * 32u + lane;

    if (cnt == 1u) {
        // ~75% of buckets in B=8: unrolled PUP_UNPACK_W4_1 + 1-ahead uint4 prefetch
        float acc = 0.0f;
        for (uint kb = 0u; kb < NB512; ++kb) {
            const uint4 hi = hi_base[ulong(kb) * 32ul];
            const half2 sc = sc_base[ulong(kb) * 32ul];
            const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
            const threadgroup half4* x_kb = tg_x + kb * 128u;
            half4 s0a = half4(0.0h), s0b = half4(0.0h);
            uint4 v = lo_kb[0u];
            for (uint g = 0u; g < 4u; ++g) {
                const uint4 vn = lo_kb[(g + 1u) * 32u];
                const uint hw = ((g < 2u) ? hi.x : hi.y) >> ((g & 1u) * 16u);
                PUP_UNPACK_W4_1(tg_lut, x_kb + g * 16u, v, hw, s0a, s0b);
                v = vn;
            }
            const half4 s0 = s0a + s0b;
            acc = metal::fma(float(sc.x), (float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)), acc);

            half4 s1a = half4(0.0h), s1b = half4(0.0h);
            for (uint g = 4u; g < 8u; ++g) {
                const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
                const uint hw = ((g < 6u) ? hi.z : hi.w) >> ((g & 1u) * 16u);
                PUP_UNPACK_W4_1(tg_lut, x_kb + g * 16u, v, hw, s1a, s1b);
                v = vn;
            }
            const half4 s1 = s1a + s1b;
            acc = metal::fma(float(sc.y), (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc);
        }
        out[ulong(off) * ulong(OUT_DIM) + ulong(out_row)] = acc;
    } else if (cnt == 2u) {
        // ~20% of buckets in B=8: tok0 TG-cached + tok1 L1, 1 LUT lookup per weight, 1-ahead prefetch
        const device half4* x4_all = reinterpret_cast<const device half4*>(x_in);
        const device half4* x1_ptr = x4_all + ulong(sorted_tok[off + 1u]) * ulong(IN_DIM4);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint kb = 0u; kb < NB512; ++kb) {
            const uint4 hi = hi_base[ulong(kb) * 32ul];
            const half2 sc = sc_base[ulong(kb) * 32ul];
            const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
            const threadgroup half4* x0_kb = tg_x + kb * 128u;
            const ulong k4_kb = ulong(kb) * 128ul;
            uint4 v = lo_kb[0u];
            for (uint h = 0u; h < 2u; ++h) {
                const uint g_base = h * 4u;
                half4 s0a_0 = half4(0.0h), s0b_0 = half4(0.0h);
                half4 s0a_1 = half4(0.0h), s0b_1 = half4(0.0h);
                for (uint gi = 0u; gi < 4u; ++gi) {
                    const uint g = g_base + gi;
                    const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
                    const uint hi_w = (h == 0u) ? ((gi < 2u) ? hi.x : hi.y) : ((gi < 2u) ? hi.z : hi.w);
                    uint hb = hi_w >> ((gi & 1u) * 16u);
                    const threadgroup half4* xg0 = x0_kb + g * 16u;
                    const device half4* xg1 = x1_ptr + k4_kb + ulong(g * 16u);
                    for (uint w = 0u; w < 4u; ++w) {
                        const uchar4 b = as_type<uchar4>(v[w]);
                        const half4 w0 = tg_lut[PUP_LUT_IDX0(b, hb)];
                        s0a_0 = metal::fma(w0, xg0[w * 4u + 0u], s0a_0);
                        s0a_1 = metal::fma(w0, xg1[w * 4u + 0u], s0a_1);
                        const half4 w1 = tg_lut[PUP_LUT_IDX1(b, hb)];
                        s0b_0 = metal::fma(w1, xg0[w * 4u + 1u], s0b_0);
                        s0b_1 = metal::fma(w1, xg1[w * 4u + 1u], s0b_1);
                        const half4 w2 = tg_lut[PUP_LUT_IDX2(b, hb)];
                        s0a_0 = metal::fma(w2, xg0[w * 4u + 2u], s0a_0);
                        s0a_1 = metal::fma(w2, xg1[w * 4u + 2u], s0a_1);
                        const half4 w3 = tg_lut[PUP_LUT_IDX3(b, hb)];
                        s0b_0 = metal::fma(w3, xg0[w * 4u + 3u], s0b_0);
                        s0b_1 = metal::fma(w3, xg1[w * 4u + 3u], s0b_1);
                        hb >>= 4;
                    }
                    v = vn;
                }
                const half4 s0_0 = s0a_0 + s0b_0;
                const half4 s0_1 = s0a_1 + s0b_1;
                const float sc_f = (h == 0u) ? float(sc.x) : float(sc.y);
                acc0 = metal::fma(sc_f, (float(s0_0.x) + float(s0_0.y)) + (float(s0_0.z) + float(s0_0.w)), acc0);
                acc1 = metal::fma(sc_f, (float(s0_1.x) + float(s0_1.y)) + (float(s0_1.z) + float(s0_1.w)), acc1);
            }
        }
        out[ulong(off + 0u) * ulong(OUT_DIM) + ulong(out_row)] = acc0;
        out[ulong(off + 1u) * ulong(OUT_DIM) + ulong(out_row)] = acc1;
    } else {
        // ~5% of buckets (cnt >= 3): register-only 4-wide scalar tile (0 stack arrays!)
        const device half4* x4_all = reinterpret_cast<const device half4*>(x_in);
        for (uint p_start = 0u; p_start < cnt; p_start += 4u) {
            const uint n_sub = metal::min(4u, cnt - p_start);
            const uint xo0 = uint(sorted_tok[off + p_start + 0u]) * IN_DIM4;
            const uint xo1 = (n_sub > 1u) ? (uint(sorted_tok[off + p_start + 1u]) * IN_DIM4) : xo0;
            const uint xo2 = (n_sub > 2u) ? (uint(sorted_tok[off + p_start + 2u]) * IN_DIM4) : xo0;
            const uint xo3 = (n_sub > 3u) ? (uint(sorted_tok[off + p_start + 3u]) * IN_DIM4) : xo0;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (uint kb = 0u; kb < NB512; ++kb) {
                const uint4 hi = hi_base[ulong(kb) * 32ul];
                const half2 sc = sc_base[ulong(kb) * 32ul];
                const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
                const uint k4_kb = kb * 128u;
                for (uint h = 0u; h < 2u; ++h) {
                    const uint g_base = h * 4u;
                    half4 s0 = half4(0.0h), s1 = half4(0.0h), s2 = half4(0.0h), s3 = half4(0.0h);
                    for (uint gi = 0u; gi < 4u; ++gi) {
                        const uint g = g_base + gi;
                        const uint4 v = lo_kb[g * 32u];
                        const uint hi_w = (h == 0u) ? ((gi < 2u) ? hi.x : hi.y) : ((gi < 2u) ? hi.z : hi.w);
                        uint hb = hi_w >> ((gi & 1u) * 16u);
                        const uint k4_g = k4_kb + g * 16u;
                        for (uint w = 0u; w < 4u; ++w) {
                            const uchar4 b = as_type<uchar4>(v[w]);
                            const uint ko = k4_g + w * 4u;
                            for (uint q = 0u; q < 4u; ++q) {
                                const half4 wv = tg_lut[uint(b[q]) | ((hb << 8) & 0x100u)];
                                hb >>= 1;
                                s0 = metal::fma(wv, x4_all[xo0 + ko + q], s0);
                                s1 = metal::fma(wv, x4_all[xo1 + ko + q], s1);
                                s2 = metal::fma(wv, x4_all[xo2 + ko + q], s2);
                                s3 = metal::fma(wv, x4_all[xo3 + ko + q], s3);
                            }
                        }
                    }
                    const float sc_f = (h == 0u) ? float(sc.x) : float(sc.y);
                    acc0 = metal::fma(sc_f, (float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)), acc0);
                    acc1 = metal::fma(sc_f, (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc1);
                    acc2 = metal::fma(sc_f, (float(s2.x) + float(s2.y)) + (float(s2.z) + float(s2.w)), acc2);
                    acc3 = metal::fma(sc_f, (float(s3.x) + float(s3.y)) + (float(s3.z) + float(s3.w)), acc3);
                }
            }
            out[ulong(off + p_start + 0u) * ulong(OUT_DIM) + ulong(out_row)] = acc0;
            if (n_sub > 1u) out[ulong(off + p_start + 1u) * ulong(OUT_DIM) + ulong(out_row)] = acc1;
            if (n_sub > 2u) out[ulong(off + p_start + 2u) * ulong(OUT_DIM) + ulong(out_row)] = acc2;
            if (n_sub > 3u) out[ulong(off + p_start + 3u) * ulong(OUT_DIM) + ulong(out_row)] = acc3;
        }
    }
}

// pup_moe_smallb_dn: Grid threadgroups = (16, T * 8, 1), threads = (128, 1, 1)
// Zero-spill register-only fast paths for cnt==1 & cnt==2 (TG-cached mid_in), and cnt>=3!
kernel void pup_moe_smallb_dn(
    const device half*   mid_in       [[buffer(0)]], // [T * 8, 512] f16
    const device uint*   n_active_out [[buffer(1)]], // [1]
    const device ushort* slot_e       [[buffer(2)]], // [T * 8]
    const device ushort* slot_off     [[buffer(3)]], // [T * 8]
    const device ushort* slot_cnt     [[buffer(4)]], // [T * 8]
    const device uchar*  experts_buf  [[buffer(5)]], // [N_slots, 909312]
    const device half*   lut_f16      [[buffer(6)]], // [328, 4] f16
    const device uint*   slot_map     [[buffer(7)]], // [256]
    device float*        out          [[buffer(8)]], // [T * 8, 2048] f32
    constant PupMoeExecParams& p      [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 64u;
    constexpr uint OUT_DIM = 2048u;
    constexpr uint IN_DIM4 = 128u; // 512 / 4

    const uint slot = tgid.y;
    if (slot >= n_active_out[0]) {
        return;
    }
    const uint cnt = uint(slot_cnt[slot]);
    if (cnt == 0u) {
        return;
    }
    const uint exp_id  = uint(slot_e[slot]);
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint off     = uint(slot_off[slot]);

    threadgroup uint4 tg_u4[164];   // 2,624 B LUT
    threadgroup uint4 tg_m_u4[128]; // 2,048 B mid_in[off..off+cnt] for cnt<=2 (total 4,672 B)
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_m   = reinterpret_cast<threadgroup half4*>(tg_m_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    tg_u4[tid] = lut4[tid];
    if (tid < 36u) {
        tg_u4[tid + 128u] = lut4[tid + 128u];
    }
    if (cnt <= 2u) {
        const device uint4* mid4_off = reinterpret_cast<const device uint4*>(mid_in) + ulong(off) * 64ul;
        const uint n_u4 = cnt * 64u;
        if (tid < n_u4) {
            tg_m_u4[tid] = mid4_off[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile = tgid.x * 4u + sg;
    if (tile >= M32) {
        return;
    }

    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;
    const ulong blk0 = ulong(tile);
    const device uint4* lo_kb = reinterpret_cast<const device uint4*>(ep + kPupDnLoOff) + blk0 * 256ul + ulong(lane);
    const uint4 hi = (reinterpret_cast<const device uint4*>(ep + kPupDnHiOff))[blk0 * 32ul + ulong(lane)];
    const half2 sc = (reinterpret_cast<const device half2*>(ep + kPupDnScOff))[blk0 * 32ul + ulong(lane)];
    const uint out_row = tile * 32u + lane;

    if (cnt == 1u) {
        // ~75% of buckets: unrolled PUP_UNPACK_W4_1 + 1-ahead uint4 prefetch (zero h-loop overhead!)
        half4 s0a = half4(0.0h), s0b = half4(0.0h);
        uint4 v = lo_kb[0u];
        for (uint g = 0u; g < 4u; ++g) {
            const uint4 vn = lo_kb[(g + 1u) * 32u];
            const uint hw = ((g < 2u) ? hi.x : hi.y) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_1(tg_lut, tg_m + g * 16u, v, hw, s0a, s0b);
            v = vn;
        }
        const half4 s0 = s0a + s0b;
        float acc = float(sc.x) * ((float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)));

        half4 s1a = half4(0.0h), s1b = half4(0.0h);
        for (uint g = 4u; g < 8u; ++g) {
            const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
            const uint hw = ((g < 6u) ? hi.z : hi.w) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_1(tg_lut, tg_m + g * 16u, v, hw, s1a, s1b);
            v = vn;
        }
        const half4 s1 = s1a + s1b;
        acc = metal::fma(float(sc.y), (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc);
        out[ulong(off) * ulong(OUT_DIM) + ulong(out_row)] = acc;
    } else if (cnt == 2u) {
        // ~20% of buckets: 0 arrays, BOTH mid_in tokens TG-cached!
        float acc0 = 0.0f, acc1 = 0.0f;
        uint4 v = lo_kb[0u];
        for (uint h = 0u; h < 2u; ++h) {
            const uint g_base = h * 4u;
            half4 s0a_0 = half4(0.0h), s0b_0 = half4(0.0h);
            half4 s0a_1 = half4(0.0h), s0b_1 = half4(0.0h);
            for (uint gi = 0u; gi < 4u; ++gi) {
                const uint g = g_base + gi;
                const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
                const uint hi_w = (h == 0u) ? ((gi < 2u) ? hi.x : hi.y) : ((gi < 2u) ? hi.z : hi.w);
                uint hb = hi_w >> ((gi & 1u) * 16u);
                const threadgroup half4* xg0 = tg_m + g * 16u;
                const threadgroup half4* xg1 = tg_m + 128u + g * 16u;
                for (uint w = 0u; w < 4u; ++w) {
                    const uchar4 b = as_type<uchar4>(v[w]);
                    const half4 w0 = tg_lut[PUP_LUT_IDX0(b, hb)];
                    s0a_0 = metal::fma(w0, xg0[w * 4u + 0u], s0a_0);
                    s0a_1 = metal::fma(w0, xg1[w * 4u + 0u], s0a_1);
                    const half4 w1 = tg_lut[PUP_LUT_IDX1(b, hb)];
                    s0b_0 = metal::fma(w1, xg0[w * 4u + 1u], s0b_0);
                    s0b_1 = metal::fma(w1, xg1[w * 4u + 1u], s0b_1);
                    const half4 w2 = tg_lut[PUP_LUT_IDX2(b, hb)];
                    s0a_0 = metal::fma(w2, xg0[w * 4u + 2u], s0a_0);
                    s0a_1 = metal::fma(w2, xg1[w * 4u + 2u], s0a_1);
                    const half4 w3 = tg_lut[PUP_LUT_IDX3(b, hb)];
                    s0b_0 = metal::fma(w3, xg0[w * 4u + 3u], s0b_0);
                    s0b_1 = metal::fma(w3, xg1[w * 4u + 3u], s0b_1);
                    hb >>= 4;
                }
                v = vn;
            }
            const half4 s0_0 = s0a_0 + s0b_0;
            const half4 s0_1 = s0a_1 + s0b_1;
            const float sc_f = (h == 0u) ? float(sc.x) : float(sc.y);
            acc0 = metal::fma(sc_f, (float(s0_0.x) + float(s0_0.y)) + (float(s0_0.z) + float(s0_0.w)), acc0);
            acc1 = metal::fma(sc_f, (float(s0_1.x) + float(s0_1.y)) + (float(s0_1.z) + float(s0_1.w)), acc1);
        }
        out[ulong(off + 0u) * ulong(OUT_DIM) + ulong(out_row)] = acc0;
        out[ulong(off + 1u) * ulong(OUT_DIM) + ulong(out_row)] = acc1;
    } else {
        // ~5% of buckets (cnt >= 3): register-only 4-wide scalar tile (0 stack arrays!)
        const device half4* x4_all = reinterpret_cast<const device half4*>(mid_in);
        for (uint p_start = 0u; p_start < cnt; p_start += 4u) {
            const uint n_sub = metal::min(4u, cnt - p_start);
            const uint xo0 = (off + p_start + 0u) * IN_DIM4;
            const uint xo1 = (n_sub > 1u) ? ((off + p_start + 1u) * IN_DIM4) : xo0;
            const uint xo2 = (n_sub > 2u) ? ((off + p_start + 2u) * IN_DIM4) : xo0;
            const uint xo3 = (n_sub > 3u) ? ((off + p_start + 3u) * IN_DIM4) : xo0;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (uint h = 0u; h < 2u; ++h) {
                const uint g_base = h * 4u;
                half4 s0 = half4(0.0h), s1 = half4(0.0h), s2 = half4(0.0h), s3 = half4(0.0h);
                for (uint gi = 0u; gi < 4u; ++gi) {
                    const uint g = g_base + gi;
                    const uint4 v = lo_kb[g * 32u];
                    const uint hi_w = (h == 0u) ? ((gi < 2u) ? hi.x : hi.y) : ((gi < 2u) ? hi.z : hi.w);
                    uint hb = hi_w >> ((gi & 1u) * 16u);
                    const uint k4_g = g * 16u;
                    for (uint w = 0u; w < 4u; ++w) {
                        const uchar4 b = as_type<uchar4>(v[w]);
                        const uint ko = k4_g + w * 4u;
                        for (uint q = 0u; q < 4u; ++q) {
                            const half4 wv = tg_lut[uint(b[q]) | ((hb << 8) & 0x100u)];
                            hb >>= 1;
                            s0 = metal::fma(wv, x4_all[xo0 + ko + q], s0);
                            s1 = metal::fma(wv, x4_all[xo1 + ko + q], s1);
                            s2 = metal::fma(wv, x4_all[xo2 + ko + q], s2);
                            s3 = metal::fma(wv, x4_all[xo3 + ko + q], s3);
                        }
                    }
                }
                const float sc_f = (h == 0u) ? float(sc.x) : float(sc.y);
                acc0 = metal::fma(sc_f, (float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)), acc0);
                acc1 = metal::fma(sc_f, (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc1);
                acc2 = metal::fma(sc_f, (float(s2.x) + float(s2.y)) + (float(s2.z) + float(s2.w)), acc2);
                acc3 = metal::fma(sc_f, (float(s3.x) + float(s3.y)) + (float(s3.z) + float(s3.w)), acc3);
            }
            out[ulong(off + p_start + 0u) * ulong(OUT_DIM) + ulong(out_row)] = acc0;
            if (n_sub > 1u) out[ulong(off + p_start + 1u) * ulong(OUT_DIM) + ulong(out_row)] = acc1;
            if (n_sub > 2u) out[ulong(off + p_start + 2u) * ulong(OUT_DIM) + ulong(out_row)] = acc2;
            if (n_sub > 3u) out[ulong(off + p_start + 3u) * ulong(OUT_DIM) + ulong(out_row)] = acc3;
        }
    }
}

// Fused Small-B combine + shared expert + optional in-place 4-stream HC inject!
// Grid: threadgroups = (8, T, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void pup_moe_smallb_combine_inject(
    const device float*  d_out       [[buffer(0)]], // [T * 8, 2048] f32
    const device uchar*  tok_row_map [[buffer(1)]], // [T * 8] u8
    const device float*  top_val     [[buffer(2)]], // [T * 8] f32
    const device bfloat* sh_out      [[buffer(3)]], // [T, 2048] bf16
    const device float*  s_gate      [[buffer(4)]], // [T] f32 (sigmoid already applied or raw? sigmoid applied!)
    const device bfloat* inj_w       [[buffer(5)]], // [T, 4] bf16
    device bfloat*       h_4stream   [[buffer(6)]], // [T, 8192] bf16 in-place (or [T, 2048] if do_inject == 0)
    constant PupMoeExecParams& p     [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint tok = gid.y;
    if (col >= 2048u || tok >= p.T) {
        return;
    }
    float sg_v = s_gate[tok];
    if (p.apply_sgate_sigmoid != 0u) {
        const float y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(sg_v)));
        sg_v = (sg_v < 0.0f) ? y : (1.0f - y);
    }
    float acc = float(sh_out[ulong(tok) * 2048ul + ulong(col)]) * sg_v;
    const ulong mbase = ulong(tok) * 8ul;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint row = uint(tok_row_map[mbase + k]);
        acc = metal::fma(top_val[mbase + k], d_out[ulong(row) * 2048ul + ulong(col)], acc);
    }
    const bfloat mlp_bf = bfloat(acc);
    if (p.do_inject != 0u) {
        const float sub = float(mlp_bf);
        const ulong wb = ulong(tok) * 4ul;
        const float w0 = float(inj_w[wb + 0ul]), w1 = float(inj_w[wb + 1ul]);
        const float w2 = float(inj_w[wb + 2ul]), w3 = float(inj_w[wb + 3ul]);
        const ulong hb = ulong(tok) * 8192ul + ulong(col);
        h_4stream[hb + 0ul * 2048ul] = bfloat(float(h_4stream[hb + 0ul * 2048ul]) + float(bfloat(sub * w0)));
        h_4stream[hb + 1ul * 2048ul] = bfloat(float(h_4stream[hb + 1ul * 2048ul]) + float(bfloat(sub * w1)));
        h_4stream[hb + 2ul * 2048ul] = bfloat(float(h_4stream[hb + 2ul * 2048ul]) + float(bfloat(sub * w2)));
        h_4stream[hb + 3ul * 2048ul] = bfloat(float(h_4stream[hb + 3ul * 2048ul]) + float(bfloat(sub * w3)));
    } else {
        h_4stream[ulong(tok) * 2048ul + ulong(col)] = mlp_bf;
    }
}

// =============================================================================
// 5. Prefill (T > 16) Pure-GPU Softmax+TopK, Zero-Atomic Counting Sort + Tiles,
//    Zero-Expansion simdgroup_half8x8 MMA Experts, and Combine!
// =============================================================================

// 1-SG/row exact FP32 softmax + top-8 + norm (0 B TG SRAM, 0 barriers)
// Grid: threadgroups = (1, (T + 3) / 4, 1), threadsPerThreadgroup = (32, 4, 1)
kernel void pup_moe_prefill_softmax_topk(
    const device float* router_logits [[buffer(0)]], // [T, 256] f32
    device uint*        top_idx       [[buffer(1)]], // [T, 8] u32
    device float*       top_val       [[buffer(2)]], // [T, 8] f32
    constant PupRouteParams& p        [[buffer(3)]],
    uint2 gid  [[thread_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint row = gid.y;
    if (row >= p.T) {
        return;
    }
    const ulong row_base = ulong(row) * 256ul;

    float lg[8];
    float lmax = -INFINITY;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float v = router_logits[row_base + ulong(i * 32u + lane)];
        lg[i] = v;
        lmax = metal::max(lmax, v);
    }
    const float gmax = metal::simd_max(lmax);
    float lsum = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        const float e = metal::exp(lg[i] - gmax);
        lg[i] = e;
        lsum += e;
    }
    const float inv_sum = 1.0f / metal::simd_sum(lsum);
    #pragma unroll
    for (uint i = 0u; i < 8u; ++i) {
        lg[i] *= inv_sum;
    }

    float w_sum = 0.0f;
    uint my_id = 0u;
    float my_val = 0.0f;
    uint used_small = 0u;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        float bv = -1.0f;
        uint bi = 0u;
        #pragma unroll
        for (uint i = 0u; i < 8u; ++i) {
            const uint idx = i * 32u + lane;
            if (metal::isfinite(lg[i]) && lg[i] > bv) {
                bv = lg[i];
                bi = idx;
            }
        }
        const float gbv = metal::simd_max(bv);
        uint winner;
        float wv;
        if (metal::isfinite(gbv) && gbv >= 0.0f) {
            const uint cand = (bv == gbv) ? bi : 0xFFFFFFFFu;
            winner = metal::simd_min(cand);
            wv = gbv;
        } else {
            winner = k;
            for (uint ce = 0u; ce < 8u; ++ce) {
                if ((used_small & (1u << ce)) == 0u) { winner = ce; break; }
            }
            wv = 0.0f;
        }
        if (winner < 8u) used_small |= (1u << winner);
        if (lane == k) {
            my_id = winner;
            my_val = wv;
        }
        w_sum += wv;
        if (k < 7u) {
            #pragma unroll
            for (uint i = 0u; i < 8u; ++i) {
                if (i * 32u + lane == winner) lg[i] = -2.0f;
            }
        }
    }
    if (lane < 8u) {
        const ulong dst = ulong(row) * 8ul + ulong(lane);
        top_idx[dst] = my_id;
        top_val[dst] = (p.norm_topk != 0u) ? ((w_sum > 0.0f) ? (my_val / w_sum) : 0.0f) : my_val;
    }
}

// 1-TG (512 threads = 16 SGs, 8.2 KB TG SRAM) zero-atomic stable counting sort + BM<=32 tile builder.
// Writes n_tiles_out[0] = total_32, n_tiles_out[1] = total_16, n_tiles_out[2] = total_32 + total_16!
// Grid: threadgroups = (1, 1, 1), threadsPerThreadgroup = (512, 1, 1)
[[max_total_threads_per_threadgroup(512)]]
kernel void pup_moe_prefill_counting_sort_tiles(
    const device uint* top_idx     [[buffer(0)]], // [T, 8] u32
    device uint*       sorted_tok  [[buffer(1)]], // [T * 8] u32
    device uint*       inv_perm    [[buffer(2)]], // [T * 8] u32
    device uint*       n_tiles_out [[buffer(3)]], // [3] u32 ([0]=n32, [1]=n16, [2]=total_tiles)
    device ushort*     tile_e      [[buffer(4)]], // [max_tiles] u16
    device uint*       tile_off    [[buffer(5)]], // [max_tiles] u32
    device ushort*     tile_cnt    [[buffer(6)]], // [max_tiles] u16
    constant PupRouteParams& p     [[buffer(7)]],
    uint tid  [[thread_position_in_threadgroup]], // 0..511
    uint sg   [[simdgroup_index_in_threadgroup]], // 0..15
    uint lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint E = 256u;
    constexpr uint CHUNKS = 16u;
    const uint n_tok = p.T;
    const uint per = (n_tok + CHUNKS - 1u) / CHUNKS;
    const uint t0 = metal::min(n_tok, sg * per);
    const uint t1 = metal::min(n_tok, t0 + per);

    threadgroup ushort base[CHUNKS * E]; // 8,192 B
    threadgroup uint sg_rows[8];
    threadgroup uint sg_s32[8];
    threadgroup uint sg_s16[8];
    threadgroup uint sg_o_rows[8];
    threadgroup uint sg_o32[8];
    threadgroup uint sg_o16[8];

    for (uint i = tid; i < CHUNKS * E; i += 512u) {
        base[i] = ushort(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase A: Per-chunk counting (0 atomics; each token's 8 experts are distinct)
    for (uint t = t0; t < t1; ++t) {
        if (lane < 8u) {
            const uint e = top_idx[ulong(t) * 8ul + ulong(lane)];
            if (e < E) {
                base[sg * E + e] += ushort(1);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase B: Prefix sums over 256 experts
    uint total = 0u, full32 = 0u, rem = 0u, n32 = 0u, n16 = 0u;
    uint e_row = 0u, e32 = 0u, e16 = 0u;
    if (sg < 8u) {
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; ++c) {
            total += uint(base[c * E + tid]);
        }
        full32 = total >> 5;
        rem    = total & 31u;
        n32    = full32 + ((rem > 16u) ? 1u : 0u);
        n16    = ((rem > 0u) && (rem <= 16u)) ? 1u : 0u;

        e_row = metal::simd_prefix_exclusive_sum(total);
        const uint s_row = metal::simd_sum(total);
        e32 = metal::simd_prefix_exclusive_sum(n32);
        const uint s32 = metal::simd_sum(n32);
        e16 = metal::simd_prefix_exclusive_sum(n16);
        const uint s16 = metal::simd_sum(n16);

        if (lane == 0u) {
            sg_rows[sg] = s_row;
            sg_s32[sg]  = s32;
            sg_s16[sg]  = s16;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint vr = (lane < 8u) ? sg_rows[lane] : 0u;
        const uint orow = metal::simd_prefix_exclusive_sum(vr);
        const uint v32 = (lane < 8u) ? sg_s32[lane] : 0u;
        const uint o32 = metal::simd_prefix_exclusive_sum(v32);
        const uint v16 = (lane < 8u) ? sg_s16[lane] : 0u;
        const uint o16 = metal::simd_prefix_exclusive_sum(v16);
        if (lane < 8u) {
            sg_o_rows[lane] = orow;
            sg_o32[lane]    = o32;
            sg_o16[lane]    = o16;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 8u) {
        const uint total_32 = sg_o32[7] + sg_s32[7];
        const uint total_16 = sg_o16[7] + sg_s16[7];
        if (tid == 0u) {
            n_tiles_out[0] = total_32;
            n_tiles_out[1] = total_16;
            n_tiles_out[2] = total_32 + total_16;
        }
        const uint lo = sg_o_rows[sg] + e_row;
        uint running = lo;
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; ++c) {
            const uint v = uint(base[c * E + tid]);
            base[c * E + tid] = ushort(running);
            running += v;
        }

        const uint base32 = sg_o32[sg] + e32;
        for (uint j = 0u; j < n32; ++j) {
            const uint off = lo + (j << 5);
            const uint left = total - (j << 5);
            tile_e[base32 + j]   = ushort(tid);
            tile_off[base32 + j] = off;
            tile_cnt[base32 + j] = ushort((left < 32u) ? left : 32u);
        }
        if (n16 != 0u) {
            const uint idx16 = total_32 + sg_o16[sg] + e16;
            tile_e[idx16]   = ushort(tid);
            tile_off[idx16] = lo + (full32 << 5);
            tile_cnt[idx16] = ushort(rem);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase C: Stable scatter
    for (uint t = t0; t < t1; ++t) {
        if (lane < 8u) {
            const uint i = t * 8u + lane;
            const uint e = top_idx[i];
            if (e < E) {
                const uint pos = uint(base[sg * E + e]);
                base[sg * E + e] = ushort(pos + 1u);
                sorted_tok[pos] = t;
                inv_perm[i] = pos;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Zero-expansion simdgroup_half8x8 MMA prefill gate_up_proj (BM=32, BN=64, 6.9 KB TG SRAM -> 4 TGs/core!)
// Row-major sW[64 * 36] with 128-thread contiguous half4 unpack + hardware-transposed simdgroup_load!
// Grid: threadgroups = (16, max_tiles, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void pup_moe_prefill_mma_gu(
    const device half*   x_f16       [[buffer(0)]], // [T, 2048] f16
    const device uint*   n_tiles_buf [[buffer(1)]], // [3] (n_tiles = n_tiles_buf[2])
    const device ushort* tile_e      [[buffer(2)]], // [max_tiles]
    const device uint*   tile_off    [[buffer(3)]], // [max_tiles]
    const device ushort* tile_cnt    [[buffer(4)]], // [max_tiles]
    const device uint*   sorted_tok  [[buffer(5)]], // [T * 8]
    const device uchar*  experts_buf [[buffer(6)]], // [N_slots, 909312]
    const device half*   lut_f16     [[buffer(7)]], // [328, 4] f16
    const device uint*   slot_map    [[buffer(8)]], // [256]
    device float*        out         [[buffer(9)]], // [T * 8, 1024] f32
    constant PupMoeExecParams& p     [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint NB512 = 4u;
    constexpr uint IN_DIM = 2048u;
    constexpr uint OUT_DIM = 1024u;

    const uint n_blk = tgid.x; // 0..15 (64 rows each)
    const uint t_idx = tgid.y;
    const uint n_tiles = n_tiles_buf[0] + n_tiles_buf[1];
    if (t_idx >= n_tiles || n_blk >= 16u) {
        return;
    }

    const uint exp_id  = uint(tile_e[t_idx]);
    const uint tok_off = tile_off[t_idx];
    const uint tok_cnt = uint(tile_cnt[t_idx]);
    if (tok_cnt == 0u) {
        return;
    }

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    // Reading 2.6 KB LUT from L1 cache frees 2.6 KB TG SRAM -> 6.9 KB/TG -> 4 TGs/core!
    const device half4* d_lut = reinterpret_cast<const device half4*>(lut_f16);
    threadgroup half  sX[32 * 36];  // 2,304 B
    threadgroup half4 sW4[64 * 9];  // 4,608 B (64 rows x 36 halfs, row-major!)
    threadgroup half* sW = reinterpret_cast<threadgroup half*>(sW4);

    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    // All 128 threads cooperate on contiguous half4 unpack into row-major sW4:
    // tid 0..63 -> K=0..15 (sw_dst[0..3]), tid 64..127 -> K=16..31 (sw_dst[4..7])
    const uint w_row  = tid & 63u;
    const uint w_half = tid >> 6;
    const uint w_tile = n_blk * 2u + (w_row >> 5);
    const uint w_lane = w_row & 31u;
    const ulong blk0  = ulong(w_tile) * ulong(NB512);
    const device uint4* lo_base = reinterpret_cast<const device uint4*>(ep + kPupGuLoOff) + blk0 * 256ul + ulong(w_lane);
    const device uint4* hi_base = reinterpret_cast<const device uint4*>(ep + kPupGuHiOff) + blk0 * 32ul  + ulong(w_lane);
    const device half2* sc_base = reinterpret_cast<const device half2*>(ep + kPupGuScOff) + blk0 * 32ul  + ulong(w_lane);
    threadgroup half4* sw_dst   = sW4 + w_row * 9u + w_half * 4u;

    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const bool x_v   = (x_tok < tok_cnt);
    const ulong x_row_base = x_v ? (ulong(sorted_tok[tok_off + x_tok]) * ulong(IN_DIM) + ulong(x_qtr) * 8ul) : 0ul;
    threadgroup uint4* sx_dst = reinterpret_cast<threadgroup uint4*>(sX + x_tok * 36u + x_qtr * 8u);

    // Dedicated Split-K fast path for tok_cnt <= 8 (~32% of tiles at T=512!):
    // Skips dead A1/C[1] rows completely (half the MMAs, zero branches inside K-loop)!
    if (tok_cnt <= 8u) {
        simdgroup_float8x8 C0[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            C0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (!x_v && x_tok < 8u) {
            *sx_dst = uint4(0u);
        }
        const uint k_off = sg_m * 16u;

        for (uint kb = 0u; kb < NB512; ++kb) {
            const uint4 hi = hi_base[ulong(kb) * 32ul];
            const half2 sc = sc_base[ulong(kb) * 32ul];
            const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
            const ulong k_kb = ulong(kb) * 512ul;

            for (uint g = 0u; g < 8u; ++g) {
                const uint4 qv  = lo_kb[g * 32u];
                const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
                const uint hw   = hi_w >> ((g & 1u) * 16u);
                const half s_h  = (g < 4u) ? sc.x : sc.y;
                const ulong k_g = k_kb + ulong(g * 64u);

                for (uint half_i = 0u; half_i < 2u; ++half_i) {
                    if (x_v) {
                        *sx_dst = *(reinterpret_cast<const device uint4*>(x_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                    }
                    const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                    const uchar4 lb = as_type<uchar4>(lw);
                    const uint hb = hw >> (half_i * 8u + w_half * 4u);
                    sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                    sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                    sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                    sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint ks = 0u; ks < 16u; ks += 8u) {
                        simdgroup_half8x8 A0, Bmat[4];
                        simdgroup_load(A0, sX + 0u * 36u + k_off + ks, 36ul);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + k_off + ks, 36ul, ulong2(0, 0), true);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            simdgroup_multiply_accumulate(C0[j], A0, Bmat[j], C0[j]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        threadgroup float* sC = reinterpret_cast<threadgroup float*>(sW4);
        threadgroup float* myC = sC + sg * 256u;
        const uint m_base = n_blk * 64u + sg_n * 32u;
        #pragma unroll
        for (uint bj = 0u; bj < 4u; ++bj) {
            simdgroup_store(C0[bj], myC + bj * 8u, 32ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_m == 0u) {
            const threadgroup float* peerC = sC + (sg + 2u) * 256u;
            for (uint r = 0u; r < tok_cnt; ++r) {
                const uint idx = r * 32u + lane;
                out[ulong(tok_off + r) * ulong(OUT_DIM) + ulong(m_base + lane)] = myC[idx] + peerC[idx];
            }
        }
        return;
    }

    // Scoped Split-K across sg_m for 9 <= tok_cnt <= 16:
    // All 4 SGs stay active at full 2x4 tile efficiency (half K-steps/SG, zero idle SGs).
    if (tok_cnt <= 16u) {
        simdgroup_float8x8 C[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (!x_v && x_tok < 16u) {
            *sx_dst = uint4(0u);
        }
        const uint k_off = sg_m * 16u;

        for (uint kb = 0u; kb < NB512; ++kb) {
            const uint4 hi = hi_base[ulong(kb) * 32ul];
            const half2 sc = sc_base[ulong(kb) * 32ul];
            const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
            const ulong k_kb = ulong(kb) * 512ul;

            for (uint g = 0u; g < 8u; ++g) {
                const uint4 qv  = lo_kb[g * 32u];
                const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
                const uint hw   = hi_w >> ((g & 1u) * 16u);
                const half s_h  = (g < 4u) ? sc.x : sc.y;
                const ulong k_g = k_kb + ulong(g * 64u);

                for (uint half_i = 0u; half_i < 2u; ++half_i) {
                    if (x_v) {
                        *sx_dst = *(reinterpret_cast<const device uint4*>(x_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                    }
                    const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                    const uchar4 lb = as_type<uchar4>(lw);
                    const uint hb = hw >> (half_i * 8u + w_half * 4u);
                    sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                    sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                    sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                    sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint ks = 0u; ks < 16u; ks += 8u) {
                        simdgroup_half8x8 A0, A1, Bmat[4];
                        simdgroup_load(A0, sX + 0u * 36u + k_off + ks, 36ul);
                        simdgroup_load(A1, sX + 8u * 36u + k_off + ks, 36ul);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + k_off + ks, 36ul, ulong2(0, 0), true);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            simdgroup_multiply_accumulate(C[0][j], A0, Bmat[j], C[0][j]);
                            simdgroup_multiply_accumulate(C[1][j], A1, Bmat[j], C[1][j]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        threadgroup float* sC = reinterpret_cast<threadgroup float*>(sW4);
        threadgroup float* myC = sC + sg * 256u;
        const uint m_base = n_blk * 64u + sg_n * 32u;
        for (uint bi = 0u; bi < 2u; ++bi) {
            const uint t_base = bi * 8u;
            #pragma unroll
            for (uint bj = 0u; bj < 4u; ++bj) {
                simdgroup_store(C[bi][bj], myC + bj * 8u, 32ul);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_m == 0u) {
                const threadgroup float* peerC = sC + (sg + 2u) * 256u;
                for (uint r = 0u; r < 8u; ++r) {
                    if ((t_base + r) < tok_cnt) {
                        const uint idx = r * 32u + lane;
                        out[ulong(tok_off + t_base + r) * ulong(OUT_DIM) + ulong(m_base + lane)] = myC[idx] + peerC[idx];
                    }
                }
            }
            if (bi == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // tok_cnt > 16: full 2x2 SG layout (M=32, N=64)
    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (!x_v) {
        *sx_dst = uint4(0u);
    }

    for (uint kb = 0u; kb < NB512; ++kb) {
        const uint4 hi = hi_base[ulong(kb) * 32ul];
        const half2 sc = sc_base[ulong(kb) * 32ul];
        const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
        const ulong k_kb = ulong(kb) * 512ul;

        for (uint g = 0u; g < 8u; ++g) {
            const uint4 qv  = lo_kb[g * 32u];
            const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
            const uint hw   = hi_w >> ((g & 1u) * 16u);
            const half s_h  = (g < 4u) ? sc.x : sc.y;
            const ulong k_g = k_kb + ulong(g * 64u);

            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                if (x_v) {
                    *sx_dst = *(reinterpret_cast<const device uint4*>(x_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                }
                const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                const uchar4 lb = as_type<uchar4>(lw);
                const uint hb = hw >> (half_i * 8u + w_half * 4u);
                sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, A1, Bmat[4];
                    simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 36u + ks, 36ul);
                    simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 36u + ks, 36ul);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(C[0][j], A0, Bmat[j], C[0][j]);
                        simdgroup_multiply_accumulate(C[1][j], A1, Bmat[j], C[1][j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW4) + sg * 128u;
    const uint m_base = n_blk * 64u + sg_n * 32u;
    for (uint bi = 0u; bi < 2u; ++bi) {
        const uint t_base = sg_m * 16u + bi * 8u;
        for (uint bj = 0u; bj < 2u; ++bj) {
            simdgroup_store(C[bi][bj * 2u + 0u], myC + 0u, 16ul);
            simdgroup_store(C[bi][bj * 2u + 1u], myC + 8u, 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint mb = m_base + bj * 16u;
            for (uint r = 0u; r < 8u; r += 2u) {
                const uint lr = r + (lane >> 4);
                const uint lc = lane & 15u;
                if ((t_base + lr) < tok_cnt) {
                    out[ulong(tok_off + t_base + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Zero-expansion simdgroup_half8x8 MMA prefill down_proj (BM=32, BN=64, 6.9 KB TG SRAM -> 4 TGs/core!)
// Row-major sW[64 * 36] with 128-thread contiguous half4 unpack + hardware-transposed simdgroup_load!
// Grid: threadgroups = (32, max_tiles, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void pup_moe_prefill_mma_dn(
    const device half*   mid_f16     [[buffer(0)]], // [T * 8, 512] f16
    const device uint*   n_tiles_buf [[buffer(1)]], // [3]
    const device ushort* tile_e      [[buffer(2)]], // [max_tiles]
    const device uint*   tile_off    [[buffer(3)]], // [max_tiles]
    const device ushort* tile_cnt    [[buffer(4)]], // [max_tiles]
    const device uchar*  experts_buf [[buffer(5)]], // [N_slots, 909312]
    const device half*   lut_f16     [[buffer(6)]], // [328, 4] f16
    const device uint*   slot_map    [[buffer(7)]], // [256]
    device float*        out         [[buffer(8)]], // [T * 8, 2048] f32
    constant PupMoeExecParams& p     [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint IN_DIM = 512u;
    constexpr uint OUT_DIM = 2048u;

    const uint n_blk = tgid.x; // 0..31 (64 rows each)
    const uint t_idx = tgid.y;
    const uint n_tiles = n_tiles_buf[0] + n_tiles_buf[1];
    if (t_idx >= n_tiles || n_blk >= 32u) {
        return;
    }

    const uint exp_id  = uint(tile_e[t_idx]);
    const uint tok_off = tile_off[t_idx];
    const uint tok_cnt = uint(tile_cnt[t_idx]);
    if (tok_cnt == 0u) {
        return;
    }

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    const device half4* d_lut = reinterpret_cast<const device half4*>(lut_f16);
    threadgroup half  sX[32 * 36];  // 2,304 B
    threadgroup half4 sW4[64 * 9];  // 4,608 B (64 rows x 36 halfs, row-major!)
    threadgroup half* sW = reinterpret_cast<threadgroup half*>(sW4);

    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const uint w_row  = tid & 63u;
    const uint w_half = tid >> 6;
    const uint w_tile = n_blk * 2u + (w_row >> 5);
    const uint w_lane = w_row & 31u;
    const ulong blk0  = ulong(w_tile);
    const device uint4* lo_kb = reinterpret_cast<const device uint4*>(ep + kPupDnLoOff) + blk0 * 256ul + ulong(w_lane);
    const uint4 hi = (reinterpret_cast<const device uint4*>(ep + kPupDnHiOff))[blk0 * 32ul + ulong(w_lane)];
    const half2 sc = (reinterpret_cast<const device half2*>(ep + kPupDnScOff))[blk0 * 32ul + ulong(w_lane)];
    threadgroup half4* sw_dst = sW4 + w_row * 9u + w_half * 4u;

    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const bool x_v   = (x_tok < tok_cnt);
    const ulong x_row_base = x_v ? (ulong(tok_off + x_tok) * ulong(IN_DIM) + ulong(x_qtr) * 8ul) : 0ul;
    threadgroup uint4* sx_dst = reinterpret_cast<threadgroup uint4*>(sX + x_tok * 36u + x_qtr * 8u);

    if (tok_cnt <= 8u) {
        simdgroup_float8x8 C0[4];
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            C0[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (!x_v && x_tok < 8u) {
            *sx_dst = uint4(0u);
        }
        const uint k_off = sg_m * 16u;

        for (uint g = 0u; g < 8u; ++g) {
            const uint4 qv  = lo_kb[g * 32u];
            const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
            const uint hw   = hi_w >> ((g & 1u) * 16u);
            const half s_h  = (g < 4u) ? sc.x : sc.y;
            const ulong k_g = ulong(g * 64u);

            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                if (x_v) {
                    *sx_dst = *(reinterpret_cast<const device uint4*>(mid_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                }
                const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                const uchar4 lb = as_type<uchar4>(lw);
                const uint hb = hw >> (half_i * 8u + w_half * 4u);
                sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint ks = 0u; ks < 16u; ks += 8u) {
                    simdgroup_half8x8 A0, Bmat[4];
                    simdgroup_load(A0, sX + 0u * 36u + k_off + ks, 36ul);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + k_off + ks, 36ul, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(C0[j], A0, Bmat[j], C0[j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float* sC = reinterpret_cast<threadgroup float*>(sW4);
        threadgroup float* myC = sC + sg * 256u;
        const uint m_base = n_blk * 64u + sg_n * 32u;
        #pragma unroll
        for (uint bj = 0u; bj < 4u; ++bj) {
            simdgroup_store(C0[bj], myC + bj * 8u, 32ul);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_m == 0u) {
            const threadgroup float* peerC = sC + (sg + 2u) * 256u;
            for (uint r = 0u; r < tok_cnt; ++r) {
                const uint idx = r * 32u + lane;
                out[ulong(tok_off + r) * ulong(OUT_DIM) + ulong(m_base + lane)] = myC[idx] + peerC[idx];
            }
        }
        return;
    }

    if (tok_cnt <= 16u) {
        simdgroup_float8x8 C[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (!x_v && x_tok < 16u) {
            *sx_dst = uint4(0u);
        }
        const uint k_off = sg_m * 16u;

        for (uint g = 0u; g < 8u; ++g) {
            const uint4 qv  = lo_kb[g * 32u];
            const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
            const uint hw   = hi_w >> ((g & 1u) * 16u);
            const half s_h  = (g < 4u) ? sc.x : sc.y;
            const ulong k_g = ulong(g * 64u);

            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                if (x_v) {
                    *sx_dst = *(reinterpret_cast<const device uint4*>(mid_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                }
                const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                const uchar4 lb = as_type<uchar4>(lw);
                const uint hb = hw >> (half_i * 8u + w_half * 4u);
                sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint ks = 0u; ks < 16u; ks += 8u) {
                    simdgroup_half8x8 A0, A1, Bmat[4];
                    simdgroup_load(A0, sX + 0u * 36u + k_off + ks, 36ul);
                    simdgroup_load(A1, sX + 8u * 36u + k_off + ks, 36ul);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + k_off + ks, 36ul, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(C[0][j], A0, Bmat[j], C[0][j]);
                        simdgroup_multiply_accumulate(C[1][j], A1, Bmat[j], C[1][j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float* sC = reinterpret_cast<threadgroup float*>(sW4);
        threadgroup float* myC = sC + sg * 256u;
        const uint m_base = n_blk * 64u + sg_n * 32u;
        for (uint bi = 0u; bi < 2u; ++bi) {
            const uint t_base = bi * 8u;
            #pragma unroll
            for (uint bj = 0u; bj < 4u; ++bj) {
                simdgroup_store(C[bi][bj], myC + bj * 8u, 32ul);
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            if (sg_m == 0u) {
                const threadgroup float* peerC = sC + (sg + 2u) * 256u;
                for (uint r = 0u; r < 8u; ++r) {
                    if ((t_base + r) < tok_cnt) {
                        const uint idx = r * 32u + lane;
                        out[ulong(tok_off + t_base + r) * ulong(OUT_DIM) + ulong(m_base + lane)] = myC[idx] + peerC[idx];
                    }
                }
            }
            if (bi == 0u) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    simdgroup_float8x8 C[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i)
        #pragma unroll
        for (int j = 0; j < 4; ++j)
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    if (!x_v) {
        *sx_dst = uint4(0u);
    }

    for (uint g = 0u; g < 8u; ++g) {
        const uint4 qv  = lo_kb[g * 32u];
        const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
        const uint hw   = hi_w >> ((g & 1u) * 16u);
        const half s_h  = (g < 4u) ? sc.x : sc.y;
        const ulong k_g = ulong(g * 64u);

        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            if (x_v) {
                *sx_dst = *(reinterpret_cast<const device uint4*>(mid_f16 + x_row_base + k_g + ulong(half_i * 32u)));
            }
            const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
            const uchar4 lb = as_type<uchar4>(lw);
            const uint hb = hw >> (half_i * 8u + w_half * 4u);
            sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
            sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
            sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
            sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, Bmat[4];
                simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 36u + ks, 36ul);
                simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 36u + ks, 36ul);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(C[0][j], A0, Bmat[j], C[0][j]);
                    simdgroup_multiply_accumulate(C[1][j], A1, Bmat[j], C[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW4) + sg * 128u;
    const uint m_base = n_blk * 64u + sg_n * 32u;
    for (uint bi = 0u; bi < 2u; ++bi) {
        const uint t_base = sg_m * 16u + bi * 8u;
        for (uint bj = 0u; bj < 2u; ++bj) {
            simdgroup_store(C[bi][bj * 2u + 0u], myC + 0u, 16ul);
            simdgroup_store(C[bi][bj * 2u + 1u], myC + 8u, 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint mb = m_base + bj * 16u;
            for (uint r = 0u; r < 8u; r += 2u) {
                const uint lr = r + (lane >> 4);
                const uint lc = lane & 15u;
                if ((t_base + lr) < tok_cnt) {
                    out[ulong(tok_off + t_base + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// Prefill combine: gathers d_out[inv_perm], weighted sum + sh_out * sigmoid(s_gate_raw or s_gate) -> [T, 2048] BF16
// (or directly injects into h_4stream[T, 8192] when p.do_inject != 0!)
// Grid: threadgroups = (8, T, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void pup_moe_prefill_combine(
    const device float*  d_out      [[buffer(0)]], // [T * 8, 2048] f32
    const device uint*   inv_perm   [[buffer(1)]], // [T * 8] u32
    const device float*  top_val    [[buffer(2)]], // [T * 8] f32
    const device bfloat* sh_out     [[buffer(3)]], // [T, 2048] bf16
    const device bfloat* s_gate_raw [[buffer(4)]], // [T] bf16 (pre-sigmoid raw shared_gate logit; applies sigmoid!)
    const device bfloat* inj_w      [[buffer(5)]], // [T, 4] bf16 (unused if do_inject == 0)
    device bfloat*       out        [[buffer(6)]], // [T, 2048] bf16 (or h_4stream [T, 8192] if do_inject != 0)
    constant PupMoeExecParams& p    [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint col = gid.x;
    const uint tok = gid.y;
    if (col >= 2048u || tok >= p.T) {
        return;
    }
    const float sg_logit = float(s_gate_raw[tok]);
    const float sg_y = 1.0f / (1.0f + metal::precise::exp(metal::fabs(sg_logit)));
    const float sg_val = (sg_logit < 0.0f) ? sg_y : (1.0f - sg_y);

    float acc = float(sh_out[ulong(tok) * 2048ul + ulong(col)]) * sg_val;
    const ulong mbase = ulong(tok) * 8ul;
    #pragma unroll
    for (uint k = 0u; k < 8u; ++k) {
        const uint row = inv_perm[mbase + k];
        acc = metal::fma(top_val[mbase + k], d_out[ulong(row) * 2048ul + ulong(col)], acc);
    }
    const bfloat mlp_bf = bfloat(acc);
    if (p.do_inject != 0u) {
        const float sub = float(mlp_bf);
        const ulong wb = ulong(tok) * 4ul;
        const float w0 = float(inj_w[wb + 0ul]), w1 = float(inj_w[wb + 1ul]);
        const float w2 = float(inj_w[wb + 2ul]), w3 = float(inj_w[wb + 3ul]);
        const ulong hb = ulong(tok) * 8192ul + ulong(col);
        out[hb + 0ul * 2048ul] = bfloat(float(out[hb + 0ul * 2048ul]) + float(bfloat(sub * w0)));
        out[hb + 1ul * 2048ul] = bfloat(float(out[hb + 1ul * 2048ul]) + float(bfloat(sub * w1)));
        out[hb + 2ul * 2048ul] = bfloat(float(out[hb + 2ul * 2048ul]) + float(bfloat(sub * w2)));
        out[hb + 3ul * 2048ul] = bfloat(float(out[hb + 3ul * 2048ul]) + float(bfloat(sub * w3)));
    } else {
        out[ulong(tok) * 2048ul + ulong(col)] = mlp_bf;
    }
}

// =============================================================================
// 6. Adaptive BM in {8, 16, 32, 64} Contiguous Expert-Span Prefill MoE Kernels
//    (gated by `PUPS_ADAPTIVE_MOE_TILES`, default ON; 0-ULP bit-exact vs BM=32!)
// =============================================================================

// 1-TG (512 threads = 16 SGs, 8.2 KB TG SRAM) zero-atomic stable counting sort + adaptive
// BM in {8, 16, 32, 64} contiguous expert-span tile builder:
// - Emits all tiles for each expert `e` contiguously so expert weights stay L2-hot across tiles.
// - Packs `33..=64`-token spans into single `BM=64` tiles (2x fewer expert weight unpacks!).
// - Writes n_tiles_out[0] = total_64, n_tiles_out[1] = total_small, n_tiles_out[2] = total_tiles.
// Grid: threadgroups = (1, 1, 1), threadsPerThreadgroup = (512, 1, 1)
[[max_total_threads_per_threadgroup(512)]]
kernel void pup_moe_prefill_counting_sort_tiles_adaptive(
    const device uint* top_idx     [[buffer(0)]], // [T, 8] u32
    device uint*       sorted_tok  [[buffer(1)]], // [T * 8] u32
    device uint*       inv_perm    [[buffer(2)]], // [T * 8] u32
    device uint*       n_tiles_out [[buffer(3)]], // [3] u32 ([0]=n64, [1]=n_small, [2]=total_tiles)
    device ushort*     tile_e      [[buffer(4)]], // [max_tiles] u16
    device uint*       tile_off    [[buffer(5)]], // [max_tiles] u32
    device ushort*     tile_cnt    [[buffer(6)]], // [max_tiles] u16
    constant PupRouteParams& p     [[buffer(7)]],
    uint tid  [[thread_position_in_threadgroup]], // 0..511
    uint sg   [[simdgroup_index_in_threadgroup]], // 0..15
    uint lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint E = 256u;
    constexpr uint CHUNKS = 16u;
    const uint n_tok = p.T;
    const uint per = (n_tok + CHUNKS - 1u) / CHUNKS;
    const uint t0 = metal::min(n_tok, sg * per);
    const uint t1 = metal::min(n_tok, t0 + per);

    threadgroup ushort base[CHUNKS * E]; // 8,192 B
    threadgroup uint sg_rows[8];
    threadgroup uint sg_tiles[8];
    threadgroup uint sg_s64[8];
    threadgroup uint sg_ssmall[8];
    threadgroup uint sg_o_rows[8];
    threadgroup uint sg_o_tiles[8];

    for (uint i = tid; i < CHUNKS * E; i += 512u) {
        base[i] = ushort(0);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase A: Per-chunk counting (0 atomics; each token's 8 experts are distinct)
    for (uint t = t0; t < t1; ++t) {
        if (lane < 8u) {
            const uint e = top_idx[ulong(t) * 8ul + ulong(lane)];
            if (e < E) {
                base[sg * E + e] += ushort(1);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase B: Prefix sums over 256 experts -> contiguous expert-span tile spans
    uint total = 0u, full64 = 0u, rem64 = 0u, n64 = 0u, n_small = 0u, n_exp_tiles = 0u;
    uint e_row = 0u, e_tile = 0u;
    if (sg < 8u) {
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; ++c) {
            total += uint(base[c * E + tid]);
        }
        full64      = total >> 6;
        rem64       = total & 63u;
        n64         = full64 + ((rem64 > 32u) ? 1u : 0u);
        n_small     = ((rem64 > 0u) && (rem64 <= 32u)) ? 1u : 0u;
        n_exp_tiles = n64 + n_small;

        e_row  = metal::simd_prefix_exclusive_sum(total);
        const uint s_row = metal::simd_sum(total);
        e_tile = metal::simd_prefix_exclusive_sum(n_exp_tiles);
        const uint s_tile  = metal::simd_sum(n_exp_tiles);
        const uint s_64    = metal::simd_sum(n64);
        const uint s_small = metal::simd_sum(n_small);

        if (lane == 0u) {
            sg_rows[sg]   = s_row;
            sg_tiles[sg]  = s_tile;
            sg_s64[sg]    = s_64;
            sg_ssmall[sg] = s_small;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const uint vr = (lane < 8u) ? sg_rows[lane] : 0u;
        const uint orow = metal::simd_prefix_exclusive_sum(vr);
        const uint vt = (lane < 8u) ? sg_tiles[lane] : 0u;
        const uint otile = metal::simd_prefix_exclusive_sum(vt);
        const uint tot_64 = metal::simd_sum((lane < 8u) ? sg_s64[lane] : 0u);
        const uint tot_sm = metal::simd_sum((lane < 8u) ? sg_ssmall[lane] : 0u);
        if (lane < 8u) {
            sg_o_rows[lane]  = orow;
            sg_o_tiles[lane] = otile;
        }
        if (lane == 0u) {
            n_tiles_out[0] = tot_64;
            n_tiles_out[1] = tot_sm;
            n_tiles_out[2] = tot_64 + tot_sm;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg < 8u) {
        const uint lo = sg_o_rows[sg] + e_row;
        uint running = lo;
        #pragma unroll
        for (uint c = 0u; c < CHUNKS; ++c) {
            const uint v = uint(base[c * E + tid]);
            base[c * E + tid] = ushort(running);
            running += v;
        }

        const uint t_base = sg_o_tiles[sg] + e_tile;
        for (uint j = 0u; j < n64; ++j) {
            const uint off  = lo + (j << 6);
            const uint left = total - (j << 6);
            tile_e[t_base + j]   = ushort(tid);
            tile_off[t_base + j] = off;
            tile_cnt[t_base + j] = ushort((left < 64u) ? left : 64u);
        }
        if (n_small != 0u) {
            const uint idx_sm = t_base + n64;
            tile_e[idx_sm]   = ushort(tid);
            tile_off[idx_sm] = lo + (full64 << 6);
            tile_cnt[idx_sm] = ushort(rem64);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Phase C: Stable scatter
    for (uint t = t0; t < t1; ++t) {
        if (lane < 8u) {
            const uint i = t * 8u + lane;
            const uint e = top_idx[i];
            if (e < E) {
                const uint pos = uint(base[sg * E + e]);
                base[sg * E + e] = ushort(pos + 1u);
                sorted_tok[pos] = t;
                inv_perm[i] = pos;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Adaptive BM in {8, 16, 32, 64} zero-expansion simdgroup_half8x8 MMA prefill gate_up_proj:
// - BM=8  (1..=8):   4-way N-split (`C0[2]`, 0 Split-K barriers, 2x fewer B loads, 0-ULP vs BM=32!)
// - BM=16 (9..=16):  4-way N-split (`C[2][2]`, 0 Split-K barriers, 2x fewer B loads, 0-ULP vs BM=32!)
// - BM=32 (17..=32): 2x2 SG layout (`C[2][4]`, 0-ULP vs BM=32!)
// - BM=64 (33..=64): 2x2 SG layout (`C_lo[2][4] + C_hi[2][4]`), 1 sW4 unpack per K-tile for BOTH
//   32-token halves (2x fewer expert weight loads & LUT unpacks!), 0-ULP bit-exact vs BM=32!
// TG SRAM: 6,912 B (4 TGs/core on Apple7 32 KB TG SRAM).
// Grid: threadgroups = (16, max_tiles, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void pup_moe_prefill_mma_gu_adaptive(
    const device half*   x_f16       [[buffer(0)]], // [T, 2048] f16
    const device uint*   n_tiles_buf [[buffer(1)]], // [3] (n_tiles = n_tiles_buf[2])
    const device ushort* tile_e      [[buffer(2)]], // [max_tiles]
    const device uint*   tile_off    [[buffer(3)]], // [max_tiles]
    const device ushort* tile_cnt    [[buffer(4)]], // [max_tiles]
    const device uint*   sorted_tok  [[buffer(5)]], // [T * 8]
    const device uchar*  experts_buf [[buffer(6)]], // [N_slots, 909312]
    const device half*   lut_f16     [[buffer(7)]], // [328, 4] f16
    const device uint*   slot_map    [[buffer(8)]], // [256]
    device float*        out         [[buffer(9)]], // [T * 8, 1024] f32
    constant PupMoeExecParams& p     [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint NB512 = 4u;
    constexpr uint IN_DIM = 2048u;
    constexpr uint OUT_DIM = 1024u;

    const uint n_blk = tgid.x; // 0..15 (64 rows each)
    const uint t_idx = tgid.y;
    const uint n_tiles = n_tiles_buf[2];
    if (t_idx >= n_tiles || n_blk >= 16u) {
        return;
    }

    const uint exp_id  = uint(tile_e[t_idx]);
    const uint tok_off = tile_off[t_idx];
    const uint tok_cnt = uint(tile_cnt[t_idx]);
    if (tok_cnt == 0u) {
        return;
    }

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    const device half4* d_lut = reinterpret_cast<const device half4*>(lut_f16);
    threadgroup half  sX[32 * 36];  // 2,304 B
    threadgroup half4 sW4[64 * 9];  // 4,608 B (64 rows x 36 halfs, row-major)
    threadgroup half* sW = reinterpret_cast<threadgroup half*>(sW4);

    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const uint w_row  = tid & 63u;
    const uint w_half = tid >> 6;
    const uint w_tile = n_blk * 2u + (w_row >> 5);
    const uint w_lane = w_row & 31u;
    const ulong blk0  = ulong(w_tile) * ulong(NB512);
    const device uint4* lo_base = reinterpret_cast<const device uint4*>(ep + kPupGuLoOff) + blk0 * 256ul + ulong(w_lane);
    const device uint4* hi_base = reinterpret_cast<const device uint4*>(ep + kPupGuHiOff) + blk0 * 32ul  + ulong(w_lane);
    const device half2* sc_base = reinterpret_cast<const device half2*>(ep + kPupGuScOff) + blk0 * 32ul  + ulong(w_lane);
    threadgroup half4* sw_dst   = sW4 + w_row * 9u + w_half * 4u;

    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const bool x_v   = (x_tok < tok_cnt);
    const ulong x_row_base = x_v ? (ulong(sorted_tok[tok_off + x_tok]) * ulong(IN_DIM) + ulong(x_qtr) * 8ul) : 0ul;
    threadgroup uint4* sx_dst = reinterpret_cast<threadgroup uint4*>(sX + x_tok * 36u + x_qtr * 8u);

    // Tier 1: BM=8 (1 <= tok_cnt <= 8) — 4-way N-split (each SG owns 16 N-cols, sequential ks=0..24)
    if (tok_cnt <= 8u) {
        simdgroup_float8x8 C0[2];
        C0[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C0[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (!x_v && x_tok < 8u) {
            *sx_dst = uint4(0u);
        }

        for (uint kb = 0u; kb < NB512; ++kb) {
            const uint4 hi = hi_base[ulong(kb) * 32ul];
            const half2 sc = sc_base[ulong(kb) * 32ul];
            const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
            const ulong k_kb = ulong(kb) * 512ul;

            for (uint g = 0u; g < 8u; ++g) {
                const uint4 qv  = lo_kb[g * 32u];
                const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
                const uint hw   = hi_w >> ((g & 1u) * 16u);
                const half s_h  = (g < 4u) ? sc.x : sc.y;
                const ulong k_g = k_kb + ulong(g * 64u);

                for (uint half_i = 0u; half_i < 2u; ++half_i) {
                    if (x_v) {
                        *sx_dst = *(reinterpret_cast<const device uint4*>(x_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                    }
                    const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                    const uchar4 lb = as_type<uchar4>(lw);
                    const uint hb = hw >> (half_i * 8u + w_half * 4u);
                    sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                    sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                    sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                    sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint ks = 0u; ks < 32u; ks += 8u) {
                        simdgroup_half8x8 A0, B0, B1;
                        simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                        simdgroup_load(B0, sW + (sg * 16u + 0u) * 36u + ks, 36ul, ulong2(0, 0), true);
                        simdgroup_load(B1, sW + (sg * 16u + 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(C0[0], A0, B0, C0[0]);
                        simdgroup_multiply_accumulate(C0[1], A0, B1, C0[1]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW4) + sg * 128u;
        const uint mb = n_blk * 64u + sg * 16u;
        simdgroup_store(C0[0], myC + 0u, 16ul);
        simdgroup_store(C0[1], myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4);
            const uint lc = lane & 15u;
            if (lr < tok_cnt) {
                out[ulong(tok_off + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
            }
        }
        return;
    }

    // Tier 2: BM=16 (9 <= tok_cnt <= 16) — 4-way N-split (`C[2][2]`, sequential ks=0..24)
    if (tok_cnt <= 16u) {
        simdgroup_float8x8 C[2][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (!x_v && x_tok < 16u) {
            *sx_dst = uint4(0u);
        }

        for (uint kb = 0u; kb < NB512; ++kb) {
            const uint4 hi = hi_base[ulong(kb) * 32ul];
            const half2 sc = sc_base[ulong(kb) * 32ul];
            const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
            const ulong k_kb = ulong(kb) * 512ul;

            for (uint g = 0u; g < 8u; ++g) {
                const uint4 qv  = lo_kb[g * 32u];
                const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
                const uint hw   = hi_w >> ((g & 1u) * 16u);
                const half s_h  = (g < 4u) ? sc.x : sc.y;
                const ulong k_g = k_kb + ulong(g * 64u);

                for (uint half_i = 0u; half_i < 2u; ++half_i) {
                    if (x_v) {
                        *sx_dst = *(reinterpret_cast<const device uint4*>(x_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                    }
                    const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                    const uchar4 lb = as_type<uchar4>(lw);
                    const uint hb = hw >> (half_i * 8u + w_half * 4u);
                    sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                    sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                    sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                    sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint ks = 0u; ks < 32u; ks += 8u) {
                        simdgroup_half8x8 A0, A1, B0, B1;
                        simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                        simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                        simdgroup_load(B0, sW + (sg * 16u + 0u) * 36u + ks, 36ul, ulong2(0, 0), true);
                        simdgroup_load(B1, sW + (sg * 16u + 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                        simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
                        simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                        simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
                        simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW4) + sg * 128u;
        const uint mb = n_blk * 64u + sg * 16u;
        for (uint bi = 0u; bi < 2u; ++bi) {
            const uint t_base = bi * 8u;
            simdgroup_store(C[bi][0], myC + 0u, 16ul);
            simdgroup_store(C[bi][1], myC + 8u, 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 8u; r += 2u) {
                const uint lr = r + (lane >> 4);
                const uint lc = lane & 15u;
                if ((t_base + lr) < tok_cnt) {
                    out[ulong(tok_off + t_base + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Tier 3: BM=32 (17 <= tok_cnt <= 32) — 2x2 SG layout (`C[2][4]`)
    if (tok_cnt <= 32u) {
        simdgroup_float8x8 C[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (!x_v) {
            *sx_dst = uint4(0u);
        }

        for (uint kb = 0u; kb < NB512; ++kb) {
            const uint4 hi = hi_base[ulong(kb) * 32ul];
            const half2 sc = sc_base[ulong(kb) * 32ul];
            const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
            const ulong k_kb = ulong(kb) * 512ul;

            for (uint g = 0u; g < 8u; ++g) {
                const uint4 qv  = lo_kb[g * 32u];
                const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
                const uint hw   = hi_w >> ((g & 1u) * 16u);
                const half s_h  = (g < 4u) ? sc.x : sc.y;
                const ulong k_g = k_kb + ulong(g * 64u);

                for (uint half_i = 0u; half_i < 2u; ++half_i) {
                    if (x_v) {
                        *sx_dst = *(reinterpret_cast<const device uint4*>(x_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                    }
                    const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                    const uchar4 lb = as_type<uchar4>(lw);
                    const uint hb = hw >> (half_i * 8u + w_half * 4u);
                    sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                    sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                    sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                    sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                    threadgroup_barrier(mem_flags::mem_threadgroup);

                    #pragma unroll
                    for (uint ks = 0u; ks < 32u; ks += 8u) {
                        simdgroup_half8x8 A0, A1, Bmat[4];
                        simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 36u + ks, 36ul);
                        simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 36u + ks, 36ul);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            simdgroup_multiply_accumulate(C[0][j], A0, Bmat[j], C[0][j]);
                            simdgroup_multiply_accumulate(C[1][j], A1, Bmat[j], C[1][j]);
                        }
                    }
                    threadgroup_barrier(mem_flags::mem_threadgroup);
                }
            }
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW4) + sg * 128u;
        const uint m_base = n_blk * 64u + sg_n * 32u;
        for (uint bi = 0u; bi < 2u; ++bi) {
            const uint t_base = sg_m * 16u + bi * 8u;
            for (uint bj = 0u; bj < 2u; ++bj) {
                simdgroup_store(C[bi][bj * 2u + 0u], myC + 0u, 16ul);
                simdgroup_store(C[bi][bj * 2u + 1u], myC + 8u, 16ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint mb = m_base + bj * 16u;
                for (uint r = 0u; r < 8u; r += 2u) {
                    const uint lr = r + (lane >> 4);
                    const uint lc = lane & 15u;
                    if ((t_base + lr) < tok_cnt) {
                        out[ulong(tok_off + t_base + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // Tier 4: BM=64 (33 <= tok_cnt <= 64) — single sW4 unpack shared across BOTH 32-token halves!
    const uint x_tok_hi = 32u + x_tok;
    const bool x_v_hi = (x_tok_hi < tok_cnt);
    const ulong x_row_base_hi = x_v_hi
        ? (ulong(sorted_tok[tok_off + x_tok_hi]) * ulong(IN_DIM) + ulong(x_qtr) * 8ul)
        : 0ul;
    const bool sg_hi_active = (sg_m == 0u) || (tok_cnt > 48u);

    simdgroup_float8x8 C_lo[2][4];
    simdgroup_float8x8 C_hi[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            C_lo[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            C_hi[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint kb = 0u; kb < NB512; ++kb) {
        const uint4 hi = hi_base[ulong(kb) * 32ul];
        const half2 sc = sc_base[ulong(kb) * 32ul];
        const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
        const ulong k_kb = ulong(kb) * 512ul;

        for (uint g = 0u; g < 8u; ++g) {
            const uint4 qv  = lo_kb[g * 32u];
            const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
            const uint hw   = hi_w >> ((g & 1u) * 16u);
            const half s_h  = (g < 4u) ? sc.x : sc.y;
            const ulong k_g = k_kb + ulong(g * 64u);

            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                const ulong k_off_i = k_g + ulong(half_i * 32u);
                // First 32 rows (all 32 valid since tok_cnt > 32) + single sW4 unpack
                *sx_dst = *(reinterpret_cast<const device uint4*>(x_f16 + x_row_base + k_off_i));
                const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                const uchar4 lb = as_type<uchar4>(lw);
                const uint hb = hw >> (half_i * 8u + w_half * 4u);
                sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, A1, Bmat[4];
                    simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 36u + ks, 36ul);
                    simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 36u + ks, 36ul);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(C_lo[0][j], A0, Bmat[j], C_lo[0][j]);
                        simdgroup_multiply_accumulate(C_lo[1][j], A1, Bmat[j], C_lo[1][j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Second 32 rows (32..tok_cnt-1) reusing sW4 directly from TG SRAM!
                *sx_dst = x_v_hi
                    ? *(reinterpret_cast<const device uint4*>(x_f16 + x_row_base_hi + k_off_i))
                    : uint4(0u);
                threadgroup_barrier(mem_flags::mem_threadgroup);

                if (sg_hi_active) {
                    #pragma unroll
                    for (uint ks = 0u; ks < 32u; ks += 8u) {
                        simdgroup_half8x8 A0, A1, Bmat[4];
                        simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 36u + ks, 36ul);
                        simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 36u + ks, 36ul);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j)
                            simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                        #pragma unroll
                        for (uint j = 0u; j < 4u; ++j) {
                            simdgroup_multiply_accumulate(C_hi[0][j], A0, Bmat[j], C_hi[0][j]);
                            simdgroup_multiply_accumulate(C_hi[1][j], A1, Bmat[j], C_hi[1][j]);
                        }
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }

    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW4) + sg * 128u;
    const uint m_base = n_blk * 64u + sg_n * 32u;
    for (uint bi = 0u; bi < 2u; ++bi) {
        const uint t_base = sg_m * 16u + bi * 8u;
        for (uint bj = 0u; bj < 2u; ++bj) {
            simdgroup_store(C_lo[bi][bj * 2u + 0u], myC + 0u, 16ul);
            simdgroup_store(C_lo[bi][bj * 2u + 1u], myC + 8u, 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint mb = m_base + bj * 16u;
            for (uint r = 0u; r < 8u; r += 2u) {
                const uint lr = r + (lane >> 4);
                const uint lc = lane & 15u;
                out[ulong(tok_off + t_base + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (sg_hi_active) {
        for (uint bi = 0u; bi < 2u; ++bi) {
            const uint t_base = 32u + sg_m * 16u + bi * 8u;
            if (t_base >= tok_cnt) {
                break;
            }
            for (uint bj = 0u; bj < 2u; ++bj) {
                simdgroup_store(C_hi[bi][bj * 2u + 0u], myC + 0u, 16ul);
                simdgroup_store(C_hi[bi][bj * 2u + 1u], myC + 8u, 16ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint mb = m_base + bj * 16u;
                for (uint r = 0u; r < 8u; r += 2u) {
                    const uint lr = r + (lane >> 4);
                    const uint lc = lane & 15u;
                    if ((t_base + lr) < tok_cnt) {
                        out[ulong(tok_off + t_base + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// Adaptive BM in {8, 16, 32, 64} zero-expansion simdgroup_half8x8 MMA prefill down_proj:
// 0-ULP bit-exact parity with fixed BM=32 across all 4 tiers!
// Grid: threadgroups = (32, max_tiles, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void pup_moe_prefill_mma_dn_adaptive(
    const device half*   mid_f16     [[buffer(0)]], // [T * 8, 512] f16
    const device uint*   n_tiles_buf [[buffer(1)]], // [3] (n_tiles = n_tiles_buf[2])
    const device ushort* tile_e      [[buffer(2)]], // [max_tiles]
    const device uint*   tile_off    [[buffer(3)]], // [max_tiles]
    const device ushort* tile_cnt    [[buffer(4)]], // [max_tiles]
    const device uchar*  experts_buf [[buffer(5)]], // [N_slots, 909312]
    const device half*   lut_f16     [[buffer(6)]], // [328, 4] f16
    const device uint*   slot_map    [[buffer(7)]], // [256]
    device float*        out         [[buffer(8)]], // [T * 8, 2048] f32
    constant PupMoeExecParams& p     [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint IN_DIM = 512u;
    constexpr uint OUT_DIM = 2048u;

    const uint n_blk = tgid.x; // 0..31 (64 rows each)
    const uint t_idx = tgid.y;
    const uint n_tiles = n_tiles_buf[2];
    if (t_idx >= n_tiles || n_blk >= 32u) {
        return;
    }

    const uint exp_id  = uint(tile_e[t_idx]);
    const uint tok_off = tile_off[t_idx];
    const uint tok_cnt = uint(tile_cnt[t_idx]);
    if (tok_cnt == 0u) {
        return;
    }

    const uint sg_m = sg >> 1;
    const uint sg_n = sg & 1u;

    const device half4* d_lut = reinterpret_cast<const device half4*>(lut_f16);
    threadgroup half  sX[32 * 36];  // 2,304 B
    threadgroup half4 sW4[64 * 9];  // 4,608 B
    threadgroup half* sW = reinterpret_cast<threadgroup half*>(sW4);

    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const uint w_row  = tid & 63u;
    const uint w_half = tid >> 6;
    const uint w_tile = n_blk * 2u + (w_row >> 5);
    const uint w_lane = w_row & 31u;
    const ulong blk0  = ulong(w_tile);
    const device uint4* lo_kb = reinterpret_cast<const device uint4*>(ep + kPupDnLoOff) + blk0 * 256ul + ulong(w_lane);
    const uint4 hi = (reinterpret_cast<const device uint4*>(ep + kPupDnHiOff))[blk0 * 32ul + ulong(w_lane)];
    const half2 sc = (reinterpret_cast<const device half2*>(ep + kPupDnScOff))[blk0 * 32ul + ulong(w_lane)];
    threadgroup half4* sw_dst = sW4 + w_row * 9u + w_half * 4u;

    const uint x_tok = tid >> 2;
    const uint x_qtr = tid & 3u;
    const bool x_v   = (x_tok < tok_cnt);
    const ulong x_row_base = x_v ? (ulong(tok_off + x_tok) * ulong(IN_DIM) + ulong(x_qtr) * 8ul) : 0ul;
    threadgroup uint4* sx_dst = reinterpret_cast<threadgroup uint4*>(sX + x_tok * 36u + x_qtr * 8u);

    // Tier 1: BM=8 (1 <= tok_cnt <= 8)
    if (tok_cnt <= 8u) {
        simdgroup_float8x8 C0[2];
        C0[0] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        C0[1] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (!x_v && x_tok < 8u) {
            *sx_dst = uint4(0u);
        }

        for (uint g = 0u; g < 8u; ++g) {
            const uint4 qv  = lo_kb[g * 32u];
            const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
            const uint hw   = hi_w >> ((g & 1u) * 16u);
            const half s_h  = (g < 4u) ? sc.x : sc.y;
            const ulong k_g = ulong(g * 64u);

            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                if (x_v) {
                    *sx_dst = *(reinterpret_cast<const device uint4*>(mid_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                }
                const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                const uchar4 lb = as_type<uchar4>(lw);
                const uint hb = hw >> (half_i * 8u + w_half * 4u);
                sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, B0, B1;
                    simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                    simdgroup_load(B0, sW + (sg * 16u + 0u) * 36u + ks, 36ul, ulong2(0, 0), true);
                    simdgroup_load(B1, sW + (sg * 16u + 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C0[0], A0, B0, C0[0]);
                    simdgroup_multiply_accumulate(C0[1], A0, B1, C0[1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW4) + sg * 128u;
        const uint mb = n_blk * 64u + sg * 16u;
        simdgroup_store(C0[0], myC + 0u, 16ul);
        simdgroup_store(C0[1], myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4);
            const uint lc = lane & 15u;
            if (lr < tok_cnt) {
                out[ulong(tok_off + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
            }
        }
        return;
    }

    // Tier 2: BM=16 (9 <= tok_cnt <= 16)
    if (tok_cnt <= 16u) {
        simdgroup_float8x8 C[2][2];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 2; ++j)
                C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (!x_v && x_tok < 16u) {
            *sx_dst = uint4(0u);
        }

        for (uint g = 0u; g < 8u; ++g) {
            const uint4 qv  = lo_kb[g * 32u];
            const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
            const uint hw   = hi_w >> ((g & 1u) * 16u);
            const half s_h  = (g < 4u) ? sc.x : sc.y;
            const ulong k_g = ulong(g * 64u);

            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                if (x_v) {
                    *sx_dst = *(reinterpret_cast<const device uint4*>(mid_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                }
                const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                const uchar4 lb = as_type<uchar4>(lw);
                const uint hb = hw >> (half_i * 8u + w_half * 4u);
                sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, A1, B0, B1;
                    simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                    simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                    simdgroup_load(B0, sW + (sg * 16u + 0u) * 36u + ks, 36ul, ulong2(0, 0), true);
                    simdgroup_load(B1, sW + (sg * 16u + 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                    simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
                    simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
                    simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
                    simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW4) + sg * 128u;
        const uint mb = n_blk * 64u + sg * 16u;
        for (uint bi = 0u; bi < 2u; ++bi) {
            const uint t_base = bi * 8u;
            simdgroup_store(C[bi][0], myC + 0u, 16ul);
            simdgroup_store(C[bi][1], myC + 8u, 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            for (uint r = 0u; r < 8u; r += 2u) {
                const uint lr = r + (lane >> 4);
                const uint lc = lane & 15u;
                if ((t_base + lr) < tok_cnt) {
                    out[ulong(tok_off + t_base + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
                }
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
        return;
    }

    // Tier 3: BM=32 (17 <= tok_cnt <= 32)
    if (tok_cnt <= 32u) {
        simdgroup_float8x8 C[2][4];
        #pragma unroll
        for (int i = 0; i < 2; ++i)
            #pragma unroll
            for (int j = 0; j < 4; ++j)
                C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        if (!x_v) {
            *sx_dst = uint4(0u);
        }

        for (uint g = 0u; g < 8u; ++g) {
            const uint4 qv  = lo_kb[g * 32u];
            const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
            const uint hw   = hi_w >> ((g & 1u) * 16u);
            const half s_h  = (g < 4u) ? sc.x : sc.y;
            const ulong k_g = ulong(g * 64u);

            for (uint half_i = 0u; half_i < 2u; ++half_i) {
                if (x_v) {
                    *sx_dst = *(reinterpret_cast<const device uint4*>(mid_f16 + x_row_base + k_g + ulong(half_i * 32u)));
                }
                const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
                const uchar4 lb = as_type<uchar4>(lw);
                const uint hb = hw >> (half_i * 8u + w_half * 4u);
                sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
                sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
                sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
                sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
                threadgroup_barrier(mem_flags::mem_threadgroup);

                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, A1, Bmat[4];
                    simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 36u + ks, 36ul);
                    simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 36u + ks, 36ul);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(C[0][j], A0, Bmat[j], C[0][j]);
                        simdgroup_multiply_accumulate(C[1][j], A1, Bmat[j], C[1][j]);
                    }
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW4) + sg * 128u;
        const uint m_base = n_blk * 64u + sg_n * 32u;
        for (uint bi = 0u; bi < 2u; ++bi) {
            const uint t_base = sg_m * 16u + bi * 8u;
            for (uint bj = 0u; bj < 2u; ++bj) {
                simdgroup_store(C[bi][bj * 2u + 0u], myC + 0u, 16ul);
                simdgroup_store(C[bi][bj * 2u + 1u], myC + 8u, 16ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint mb = m_base + bj * 16u;
                for (uint r = 0u; r < 8u; r += 2u) {
                    const uint lr = r + (lane >> 4);
                    const uint lc = lane & 15u;
                    if ((t_base + lr) < tok_cnt) {
                        out[ulong(tok_off + t_base + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
        return;
    }

    // Tier 4: BM=64 (33 <= tok_cnt <= 64)
    const uint x_tok_hi = 32u + x_tok;
    const bool x_v_hi = (x_tok_hi < tok_cnt);
    const ulong x_row_base_hi = x_v_hi
        ? (ulong(tok_off + x_tok_hi) * ulong(IN_DIM) + ulong(x_qtr) * 8ul)
        : 0ul;
    const bool sg_hi_active = (sg_m == 0u) || (tok_cnt > 48u);

    simdgroup_float8x8 C_lo[2][4];
    simdgroup_float8x8 C_hi[2][4];
    #pragma unroll
    for (int i = 0; i < 2; ++i) {
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            C_lo[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            C_hi[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    for (uint g = 0u; g < 8u; ++g) {
        const uint4 qv  = lo_kb[g * 32u];
        const uint hi_w = (g < 4u) ? ((g < 2u) ? hi.x : hi.y) : ((g < 6u) ? hi.z : hi.w);
        const uint hw   = hi_w >> ((g & 1u) * 16u);
        const half s_h  = (g < 4u) ? sc.x : sc.y;
        const ulong k_g = ulong(g * 64u);

        for (uint half_i = 0u; half_i < 2u; ++half_i) {
            const ulong k_off_i = k_g + ulong(half_i * 32u);
            *sx_dst = *(reinterpret_cast<const device uint4*>(mid_f16 + x_row_base + k_off_i));
            const uint lw = (half_i == 0u) ? ((w_half == 0u) ? qv.x : qv.y) : ((w_half == 0u) ? qv.z : qv.w);
            const uchar4 lb = as_type<uchar4>(lw);
            const uint hb = hw >> (half_i * 8u + w_half * 4u);
            sw_dst[0] = d_lut[PUP_LUT_IDX0(lb, hb)] * s_h;
            sw_dst[1] = d_lut[PUP_LUT_IDX1(lb, hb)] * s_h;
            sw_dst[2] = d_lut[PUP_LUT_IDX2(lb, hb)] * s_h;
            sw_dst[3] = d_lut[PUP_LUT_IDX3(lb, hb)] * s_h;
            threadgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, Bmat[4];
                simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 36u + ks, 36ul);
                simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 36u + ks, 36ul);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j)
                    simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                #pragma unroll
                for (uint j = 0u; j < 4u; ++j) {
                    simdgroup_multiply_accumulate(C_lo[0][j], A0, Bmat[j], C_lo[0][j]);
                    simdgroup_multiply_accumulate(C_lo[1][j], A1, Bmat[j], C_lo[1][j]);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);

            *sx_dst = x_v_hi
                ? *(reinterpret_cast<const device uint4*>(mid_f16 + x_row_base_hi + k_off_i))
                : uint4(0u);
            threadgroup_barrier(mem_flags::mem_threadgroup);

            if (sg_hi_active) {
                #pragma unroll
                for (uint ks = 0u; ks < 32u; ks += 8u) {
                    simdgroup_half8x8 A0, A1, Bmat[4];
                    simdgroup_load(A0, sX + (sg_m * 16u + 0u) * 36u + ks, 36ul);
                    simdgroup_load(A1, sX + (sg_m * 16u + 8u) * 36u + ks, 36ul);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j)
                        simdgroup_load(Bmat[j], sW + (sg_n * 32u + j * 8u) * 36u + ks, 36ul, ulong2(0, 0), true);
                    #pragma unroll
                    for (uint j = 0u; j < 4u; ++j) {
                        simdgroup_multiply_accumulate(C_hi[0][j], A0, Bmat[j], C_hi[0][j]);
                        simdgroup_multiply_accumulate(C_hi[1][j], A1, Bmat[j], C_hi[1][j]);
                    }
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }

    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW4) + sg * 128u;
    const uint m_base = n_blk * 64u + sg_n * 32u;
    for (uint bi = 0u; bi < 2u; ++bi) {
        const uint t_base = sg_m * 16u + bi * 8u;
        for (uint bj = 0u; bj < 2u; ++bj) {
            simdgroup_store(C_lo[bi][bj * 2u + 0u], myC + 0u, 16ul);
            simdgroup_store(C_lo[bi][bj * 2u + 1u], myC + 8u, 16ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            const uint mb = m_base + bj * 16u;
            for (uint r = 0u; r < 8u; r += 2u) {
                const uint lr = r + (lane >> 4);
                const uint lc = lane & 15u;
                out[ulong(tok_off + t_base + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    if (sg_hi_active) {
        for (uint bi = 0u; bi < 2u; ++bi) {
            const uint t_base = 32u + sg_m * 16u + bi * 8u;
            if (t_base >= tok_cnt) {
                break;
            }
            for (uint bj = 0u; bj < 2u; ++bj) {
                simdgroup_store(C_hi[bi][bj * 2u + 0u], myC + 0u, 16ul);
                simdgroup_store(C_hi[bi][bj * 2u + 1u], myC + 8u, 16ul);
                simdgroup_barrier(mem_flags::mem_threadgroup);
                const uint mb = m_base + bj * 16u;
                for (uint r = 0u; r < 8u; r += 2u) {
                    const uint lr = r + (lane >> 4);
                    const uint lc = lane & 15u;
                    if ((t_base + lr) < tok_cnt) {
                        out[ulong(tok_off + t_base + lr) * ulong(OUT_DIM) + ulong(mb + lc)] = myC[lr * 16u + lc];
                    }
                }
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}

// =============================================================================
// 7. Wave 1B / 2A Runtime Helpers:
//    - pup_apply_resident_logit_bias (opt-in PUPS_EXPERT_CACHE_BIAS > 0.0)
//    - pup_write_sentinel_u32 (opt-in PEWTER_UMA_SENTINEL=1 lock-free UMA sync)
// =============================================================================

struct PupResidentBiasParams {
    uint  T;
    float bias;
    uint  pad0;
    uint  pad1;
};

// Grid: threadgroups = (1, T, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void pup_apply_resident_logit_bias(
    device float*                     router_logits [[buffer(0)]], // [T, 256] f32 in-place
    const device ulong*               resident_mask [[buffer(1)]], // [4] u64 (256-bit mask)
    constant PupResidentBiasParams&   p             [[buffer(2)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const uint tok = tgid.y;
    if (tok >= p.T || tid >= 256u) {
        return;
    }
    if ((resident_mask[tid >> 6] & (1ul << (tid & 63u))) != 0ul) {
        router_logits[ulong(tok) * 256ul + ulong(tid)] += p.bias;
    }
}

struct PupSentinelParams {
    uint stamp;
    uint pad0;
    uint pad1;
    uint pad2;
};

// Single-thread UMA completion sentinel stamp (`haseebeqx/mist` `dc3f800c40`, `PEWTER_UMA_SENTINEL=1`).
// Grid: threadgroups = (1, 1, 1), threadsPerThreadgroup = (1, 1, 1)
[[max_total_threads_per_threadgroup(1)]]
kernel void pup_write_sentinel_u32(
    device atomic_uint*         sentinel [[buffer(0)]],
    constant PupSentinelParams& p        [[buffer(1)]])
{
    atomic_store_explicit(sentinel, p.stamp, memory_order_relaxed);
}

// =============================================================================
// 8. Sprint Batch A1 Kernels:
//    - Bit-exact progressive SSD MoE prefix reduce + resume inject (`PUPS_PROGRESSIVE_SSD_MOE`)
//    - Grouped short-prefill MoE (`9 <= T <= 64`, `PUPS_SHORT_PREFILL_MOE`)
//    - Non-temporal streaming weight T=1 MoE variants (`PEWTER_NONTEMPORAL_LOADS`)
// =============================================================================

struct PupMoeProgReduceParams {
    uint prefix_len; // contiguous resident router prefix [0..prefix_len)
    uint do_inject;  // 1 -> in-place 4-stream HC inject; 0 -> write [2048] bf16
    uint pad0;
    uint pad1;
};

// Stage 1 progressive prefix accumulator: reduces `sh_out * s_gate` + contiguous resident
// router prefix `k in [0..prefix_len)` in exact router order into `prog_acc[2048]` (8 KiB)
// while SSD cold misses finish loading.
// Grid: threadgroups = (8, 1, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void pup_moe_t1_reduce_prefix(
    const device float*             dn_2d    [[buffer(0)]], // [8, 2048] f32
    const device float*             exp_w    [[buffer(1)]], // [8] f32
    const device bfloat*            sh_out   [[buffer(2)]], // [2048] bf16
    const device float*             s_gate   [[buffer(3)]], // [1] f32
    device float*                   prog_acc [[buffer(4)]], // [2048] f32
    constant PupMoeProgReduceParams& p       [[buffer(5)]],
    uint col [[thread_position_in_grid]])
{
    if (col >= 2048u) {
        return;
    }
    const uint lim = metal::min(p.prefix_len, 8u);
    float acc = float(sh_out[col]) * s_gate[0];
    for (uint k = 0u; k < lim; ++k) {
        acc = metal::fma(exp_w[k], dn_2d[ulong(k) * 2048ul + ulong(col)], acc);
    }
    prog_acc[col] = acc;
}

// Stage 2 progressive resume + 4-stream HC inject: resumes from `prog_acc[col]` at
// `k = prefix_len..8` in exact router order (0-ULP bit-exact with `pup_moe_t1_reduce_combine_inject`).
// Grid: threadgroups = (8, 1, 1), threadsPerThreadgroup = (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void pup_moe_t1_reduce_resume_inject(
    const device float*             dn_2d     [[buffer(0)]], // [8, 2048] f32
    const device float*             exp_w     [[buffer(1)]], // [8] f32
    const device float*             prog_acc  [[buffer(2)]], // [2048] f32
    const device bfloat*            inj_w     [[buffer(3)]], // [4] bf16
    device bfloat*                  h_4stream [[buffer(4)]], // [8192] bf16 (or [2048] if do_inject == 0)
    constant PupMoeProgReduceParams& p        [[buffer(5)]],
    uint col [[thread_position_in_grid]])
{
    if (col >= 2048u) {
        return;
    }
    const uint start_k = metal::min(p.prefix_len, 8u);
    float acc = prog_acc[col];
    for (uint k = start_k; k < 8u; ++k) {
        acc = metal::fma(exp_w[k], dn_2d[ulong(k) * 2048ul + ulong(col)], acc);
    }
    const bfloat mlp_bf = bfloat(acc);
    if (p.do_inject != 0u) {
        const float sub = float(mlp_bf);
        const float w0 = float(inj_w[0]), w1 = float(inj_w[1]);
        const float w2 = float(inj_w[2]), w3 = float(inj_w[3]);
        h_4stream[0ul * 2048ul + ulong(col)] = bfloat(float(h_4stream[0ul * 2048ul + ulong(col)]) + float(bfloat(sub * w0)));
        h_4stream[1ul * 2048ul + ulong(col)] = bfloat(float(h_4stream[1ul * 2048ul + ulong(col)]) + float(bfloat(sub * w1)));
        h_4stream[2ul * 2048ul + ulong(col)] = bfloat(float(h_4stream[2ul * 2048ul + ulong(col)]) + float(bfloat(sub * w2)));
        h_4stream[3ul * 2048ul + ulong(col)] = bfloat(float(h_4stream[3ul * 2048ul + ulong(col)]) + float(bfloat(sub * w3)));
    } else {
        h_4stream[col] = mlp_bf;
    }
}

// Grouped short-prefill MoE gate_up_proj for 9 <= T <= 64 (`PUPS_SHORT_PREFILL_MOE`):
// Reuses each expert weight load across up to 4 token pairs in exact per-row dot order
// with zero barriers inside the K-loop (clean alternative to adaptive BM MMA tiles).
// Grid: threadgroups = (8, dispatch_tiles, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void pup_moe_short_prefill_gu(
    const device half*   x_f16       [[buffer(0)]], // [T, 2048] f16
    const device uint*   n_tiles_buf [[buffer(1)]], // [3] (n_tiles = n_tiles_buf[2])
    const device ushort* tile_e      [[buffer(2)]], // [max_tiles]
    const device uint*   tile_off    [[buffer(3)]], // [max_tiles]
    const device ushort* tile_cnt    [[buffer(4)]], // [max_tiles]
    const device uint*   sorted_tok  [[buffer(5)]], // [T * 8] u32
    const device uchar*  experts_buf [[buffer(6)]], // [N_slots, 909312]
    const device half*   lut_f16     [[buffer(7)]], // [328, 4] f16
    const device uint*   slot_map    [[buffer(8)]], // [256]
    device float*        out         [[buffer(9)]], // [T * 8, 1024] f32
    constant PupMoeExecParams& p     [[buffer(10)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 32u;
    constexpr uint NB512 = 4u;
    constexpr uint OUT_DIM = 1024u;
    constexpr uint IN_DIM4 = 512u; // 2048 / 4

    const uint t_idx = tgid.y;
    const uint n_tiles = n_tiles_buf[0] + n_tiles_buf[1];
    if (t_idx >= n_tiles) {
        return;
    }
    const uint cnt = uint(tile_cnt[t_idx]);
    if (cnt == 0u) {
        return;
    }
    const uint exp_id  = uint(tile_e[t_idx]);
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint off = tile_off[t_idx];

    threadgroup uint4 tg_u4[164];   // 2,624 B LUT
    threadgroup uint4 tg_x_u4[256]; // 4,096 B x_f16[tok0] for cnt <= 2 (total 6,720 B)
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_x   = reinterpret_cast<threadgroup half4*>(tg_x_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    tg_u4[tid] = lut4[tid];
    if (tid < 36u) {
        tg_u4[tid + 128u] = lut4[tid + 128u];
    }
    if (cnt <= 2u) {
        const uint xi = sorted_tok[off];
        const device uint4* x_u4 = reinterpret_cast<const device uint4*>(x_f16) + ulong(xi) * 256ul;
        tg_x_u4[tid]        = x_u4[tid];
        tg_x_u4[tid + 128u] = x_u4[tid + 128u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile = tgid.x * 4u + sg;
    if (tile >= M32) {
        return;
    }

    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;
    const ulong blk0 = ulong(tile) * ulong(NB512);
    const device uint4* lo_base = reinterpret_cast<const device uint4*>(ep + kPupGuLoOff) + blk0 * 256ul + ulong(lane);
    const device uint4* hi_base = reinterpret_cast<const device uint4*>(ep + kPupGuHiOff) + blk0 * 32ul  + ulong(lane);
    const device half2* sc_base = reinterpret_cast<const device half2*>(ep + kPupGuScOff) + blk0 * 32ul  + ulong(lane);
    const uint out_row = tile * 32u + lane;

    if (cnt == 1u) {
        float acc = 0.0f;
        for (uint kb = 0u; kb < NB512; ++kb) {
            const uint4 hi = hi_base[ulong(kb) * 32ul];
            const half2 sc = sc_base[ulong(kb) * 32ul];
            const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
            const threadgroup half4* x_kb = tg_x + kb * 128u;
            half4 s0a = half4(0.0h), s0b = half4(0.0h);
            uint4 v = lo_kb[0u];
            for (uint g = 0u; g < 4u; ++g) {
                const uint4 vn = lo_kb[(g + 1u) * 32u];
                const uint hw = ((g < 2u) ? hi.x : hi.y) >> ((g & 1u) * 16u);
                PUP_UNPACK_W4_1(tg_lut, x_kb + g * 16u, v, hw, s0a, s0b);
                v = vn;
            }
            const half4 s0 = s0a + s0b;
            acc = metal::fma(float(sc.x), (float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)), acc);

            half4 s1a = half4(0.0h), s1b = half4(0.0h);
            for (uint g = 4u; g < 8u; ++g) {
                const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
                const uint hw = ((g < 6u) ? hi.z : hi.w) >> ((g & 1u) * 16u);
                PUP_UNPACK_W4_1(tg_lut, x_kb + g * 16u, v, hw, s1a, s1b);
                v = vn;
            }
            const half4 s1 = s1a + s1b;
            acc = metal::fma(float(sc.y), (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc);
        }
        out[ulong(off) * ulong(OUT_DIM) + ulong(out_row)] = acc;
    } else if (cnt == 2u) {
        const device half4* x4_all = reinterpret_cast<const device half4*>(x_f16);
        const device half4* x1_ptr = x4_all + ulong(sorted_tok[off + 1u]) * ulong(IN_DIM4);
        float acc0 = 0.0f, acc1 = 0.0f;
        for (uint kb = 0u; kb < NB512; ++kb) {
            const uint4 hi = hi_base[ulong(kb) * 32ul];
            const half2 sc = sc_base[ulong(kb) * 32ul];
            const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
            const threadgroup half4* x0_kb = tg_x + kb * 128u;
            const ulong k4_kb = ulong(kb) * 128ul;
            uint4 v = lo_kb[0u];
            for (uint h = 0u; h < 2u; ++h) {
                const uint g_base = h * 4u;
                half4 s0a_0 = half4(0.0h), s0b_0 = half4(0.0h);
                half4 s0a_1 = half4(0.0h), s0b_1 = half4(0.0h);
                for (uint gi = 0u; gi < 4u; ++gi) {
                    const uint g = g_base + gi;
                    const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
                    const uint hi_w = (h == 0u) ? ((gi < 2u) ? hi.x : hi.y) : ((gi < 2u) ? hi.z : hi.w);
                    uint hb = hi_w >> ((gi & 1u) * 16u);
                    const threadgroup half4* xg0 = x0_kb + g * 16u;
                    const device half4* xg1 = x1_ptr + k4_kb + ulong(g * 16u);
                    for (uint w = 0u; w < 4u; ++w) {
                        const uchar4 b = as_type<uchar4>(v[w]);
                        const half4 w0 = tg_lut[PUP_LUT_IDX0(b, hb)];
                        s0a_0 = metal::fma(w0, xg0[w * 4u + 0u], s0a_0);
                        s0a_1 = metal::fma(w0, xg1[w * 4u + 0u], s0a_1);
                        const half4 w1 = tg_lut[PUP_LUT_IDX1(b, hb)];
                        s0b_0 = metal::fma(w1, xg0[w * 4u + 1u], s0b_0);
                        s0b_1 = metal::fma(w1, xg1[w * 4u + 1u], s0b_1);
                        const half4 w2 = tg_lut[PUP_LUT_IDX2(b, hb)];
                        s0a_0 = metal::fma(w2, xg0[w * 4u + 2u], s0a_0);
                        s0a_1 = metal::fma(w2, xg1[w * 4u + 2u], s0a_1);
                        const half4 w3 = tg_lut[PUP_LUT_IDX3(b, hb)];
                        s0b_0 = metal::fma(w3, xg0[w * 4u + 3u], s0b_0);
                        s0b_1 = metal::fma(w3, xg1[w * 4u + 3u], s0b_1);
                        hb >>= 4;
                    }
                    v = vn;
                }
                const half4 s0_0 = s0a_0 + s0b_0;
                const half4 s0_1 = s0a_1 + s0b_1;
                const float sc_f = (h == 0u) ? float(sc.x) : float(sc.y);
                acc0 = metal::fma(sc_f, (float(s0_0.x) + float(s0_0.y)) + (float(s0_0.z) + float(s0_0.w)), acc0);
                acc1 = metal::fma(sc_f, (float(s0_1.x) + float(s0_1.y)) + (float(s0_1.z) + float(s0_1.w)), acc1);
            }
        }
        out[ulong(off + 0u) * ulong(OUT_DIM) + ulong(out_row)] = acc0;
        out[ulong(off + 1u) * ulong(OUT_DIM) + ulong(out_row)] = acc1;
    } else {
        // Grouped 4-token-pair weight reuse in exact per-row dot order (0 stack arrays!).
        const device half4* x4_all = reinterpret_cast<const device half4*>(x_f16);
        for (uint p_start = 0u; p_start < cnt; p_start += 4u) {
            const uint n_sub = metal::min(4u, cnt - p_start);
            const ulong xo0 = ulong(sorted_tok[off + p_start + 0u]) * ulong(IN_DIM4);
            const ulong xo1 = (n_sub > 1u) ? (ulong(sorted_tok[off + p_start + 1u]) * ulong(IN_DIM4)) : xo0;
            const ulong xo2 = (n_sub > 2u) ? (ulong(sorted_tok[off + p_start + 2u]) * ulong(IN_DIM4)) : xo0;
            const ulong xo3 = (n_sub > 3u) ? (ulong(sorted_tok[off + p_start + 3u]) * ulong(IN_DIM4)) : xo0;
            const device half4* xp0 = x4_all + xo0;
            const device half4* xp1 = x4_all + xo1;
            const device half4* xp2 = x4_all + xo2;
            const device half4* xp3 = x4_all + xo3;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

            for (uint kb = 0u; kb < NB512; ++kb) {
                const uint4 hi = hi_base[ulong(kb) * 32ul];
                const half2 sc = sc_base[ulong(kb) * 32ul];
                const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
                const ulong k4_kb = ulong(kb) * 128ul;
                uint4 v = lo_kb[0u];
                for (uint h = 0u; h < 2u; ++h) {
                    const uint g_base = h * 4u;
                    half4 s0a = half4(0.0h), s0b = half4(0.0h);
                    half4 s1a = half4(0.0h), s1b = half4(0.0h);
                    half4 s2a = half4(0.0h), s2b = half4(0.0h);
                    half4 s3a = half4(0.0h), s3b = half4(0.0h);
                    for (uint gi = 0u; gi < 4u; ++gi) {
                        const uint g = g_base + gi;
                        const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
                        const uint hi_w = (h == 0u) ? ((gi < 2u) ? hi.x : hi.y) : ((gi < 2u) ? hi.z : hi.w);
                        uint hb = hi_w >> ((gi & 1u) * 16u);
                        const ulong k4_g = k4_kb + ulong(g * 16u);
                        const device half4* xg0 = xp0 + k4_g;
                        const device half4* xg1 = xp1 + k4_g;
                        const device half4* xg2 = xp2 + k4_g;
                        const device half4* xg3 = xp3 + k4_g;
                        for (uint w = 0u; w < 4u; ++w) {
                            const uchar4 b = as_type<uchar4>(v[w]);
                            const half4 w0 = tg_lut[PUP_LUT_IDX0(b, hb)];
                            s0a = metal::fma(w0, xg0[w * 4u + 0u], s0a);
                            s1a = metal::fma(w0, xg1[w * 4u + 0u], s1a);
                            s2a = metal::fma(w0, xg2[w * 4u + 0u], s2a);
                            s3a = metal::fma(w0, xg3[w * 4u + 0u], s3a);
                            const half4 w1 = tg_lut[PUP_LUT_IDX1(b, hb)];
                            s0b = metal::fma(w1, xg0[w * 4u + 1u], s0b);
                            s1b = metal::fma(w1, xg1[w * 4u + 1u], s1b);
                            s2b = metal::fma(w1, xg2[w * 4u + 1u], s2b);
                            s3b = metal::fma(w1, xg3[w * 4u + 1u], s3b);
                            const half4 w2 = tg_lut[PUP_LUT_IDX2(b, hb)];
                            s0a = metal::fma(w2, xg0[w * 4u + 2u], s0a);
                            s1a = metal::fma(w2, xg1[w * 4u + 2u], s1a);
                            s2a = metal::fma(w2, xg2[w * 4u + 2u], s2a);
                            s3a = metal::fma(w2, xg3[w * 4u + 2u], s3a);
                            const half4 w3 = tg_lut[PUP_LUT_IDX3(b, hb)];
                            s0b = metal::fma(w3, xg0[w * 4u + 3u], s0b);
                            s1b = metal::fma(w3, xg1[w * 4u + 3u], s1b);
                            s2b = metal::fma(w3, xg2[w * 4u + 3u], s2b);
                            s3b = metal::fma(w3, xg3[w * 4u + 3u], s3b);
                            hb >>= 4;
                        }
                        v = vn;
                    }
                    const half4 s0 = s0a + s0b;
                    const half4 s1 = s1a + s1b;
                    const half4 s2 = s2a + s2b;
                    const half4 s3 = s3a + s3b;
                    const float sc_f = (h == 0u) ? float(sc.x) : float(sc.y);
                    acc0 = metal::fma(sc_f, (float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)), acc0);
                    acc1 = metal::fma(sc_f, (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc1);
                    acc2 = metal::fma(sc_f, (float(s2.x) + float(s2.y)) + (float(s2.z) + float(s2.w)), acc2);
                    acc3 = metal::fma(sc_f, (float(s3.x) + float(s3.y)) + (float(s3.z) + float(s3.w)), acc3);
                }
            }
            out[ulong(off + p_start + 0u) * ulong(OUT_DIM) + ulong(out_row)] = acc0;
            if (n_sub > 1u) out[ulong(off + p_start + 1u) * ulong(OUT_DIM) + ulong(out_row)] = acc1;
            if (n_sub > 2u) out[ulong(off + p_start + 2u) * ulong(OUT_DIM) + ulong(out_row)] = acc2;
            if (n_sub > 3u) out[ulong(off + p_start + 3u) * ulong(OUT_DIM) + ulong(out_row)] = acc3;
        }
    }
}

// Grouped short-prefill MoE down_proj for 9 <= T <= 64 (`PUPS_SHORT_PREFILL_MOE`):
// Reuses each expert weight load across up to 4 token pairs in exact per-row dot order.
// Grid: threadgroups = (16, dispatch_tiles, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void pup_moe_short_prefill_dn(
    const device half*   mid_f16     [[buffer(0)]], // [T * 8, 512] f16
    const device uint*   n_tiles_buf [[buffer(1)]], // [3]
    const device ushort* tile_e      [[buffer(2)]], // [max_tiles]
    const device uint*   tile_off    [[buffer(3)]], // [max_tiles]
    const device ushort* tile_cnt    [[buffer(4)]], // [max_tiles]
    const device uchar*  experts_buf [[buffer(5)]], // [N_slots, 909312]
    const device half*   lut_f16     [[buffer(6)]], // [328, 4] f16
    const device uint*   slot_map    [[buffer(7)]], // [256]
    device float*        out         [[buffer(8)]], // [T * 8, 2048] f32
    constant PupMoeExecParams& p     [[buffer(9)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 64u;
    constexpr uint OUT_DIM = 2048u;
    constexpr uint IN_DIM4 = 128u; // 512 / 4

    const uint t_idx = tgid.y;
    const uint n_tiles = n_tiles_buf[0] + n_tiles_buf[1];
    if (t_idx >= n_tiles) {
        return;
    }
    const uint cnt = uint(tile_cnt[t_idx]);
    if (cnt == 0u) {
        return;
    }
    const uint exp_id  = uint(tile_e[t_idx]);
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint off = tile_off[t_idx];

    threadgroup uint4 tg_u4[164];   // 2,624 B LUT
    threadgroup uint4 tg_m_u4[128]; // 2,048 B mid_f16[off..off+cnt] for cnt <= 2 (total 4,672 B)
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_m   = reinterpret_cast<threadgroup half4*>(tg_m_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    tg_u4[tid] = lut4[tid];
    if (tid < 36u) {
        tg_u4[tid + 128u] = lut4[tid + 128u];
    }
    if (cnt <= 2u) {
        const device uint4* mid4_off = reinterpret_cast<const device uint4*>(mid_f16) + ulong(off) * 64ul;
        const uint n_u4 = cnt * 64u;
        if (tid < n_u4) {
            tg_m_u4[tid] = mid4_off[tid];
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint tile = tgid.x * 4u + sg;
    if (tile >= M32) {
        return;
    }

    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;
    const ulong blk0 = ulong(tile);
    const device uint4* lo_kb = reinterpret_cast<const device uint4*>(ep + kPupDnLoOff) + blk0 * 256ul + ulong(lane);
    const uint4 hi = (reinterpret_cast<const device uint4*>(ep + kPupDnHiOff))[blk0 * 32ul + ulong(lane)];
    const half2 sc = (reinterpret_cast<const device half2*>(ep + kPupDnScOff))[blk0 * 32ul + ulong(lane)];
    const uint out_row = tile * 32u + lane;

    if (cnt == 1u) {
        half4 s0a = half4(0.0h), s0b = half4(0.0h);
        uint4 v = lo_kb[0u];
        for (uint g = 0u; g < 4u; ++g) {
            const uint4 vn = lo_kb[(g + 1u) * 32u];
            const uint hw = ((g < 2u) ? hi.x : hi.y) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_1(tg_lut, tg_m + g * 16u, v, hw, s0a, s0b);
            v = vn;
        }
        const half4 s0 = s0a + s0b;
        float acc = float(sc.x) * ((float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)));

        half4 s1a = half4(0.0h), s1b = half4(0.0h);
        for (uint g = 4u; g < 8u; ++g) {
            const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
            const uint hw = ((g < 6u) ? hi.z : hi.w) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_1(tg_lut, tg_m + g * 16u, v, hw, s1a, s1b);
            v = vn;
        }
        const half4 s1 = s1a + s1b;
        acc = metal::fma(float(sc.y), (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc);
        out[ulong(off) * ulong(OUT_DIM) + ulong(out_row)] = acc;
    } else if (cnt == 2u) {
        float acc0 = 0.0f, acc1 = 0.0f;
        uint4 v = lo_kb[0u];
        for (uint h = 0u; h < 2u; ++h) {
            const uint g_base = h * 4u;
            half4 s0a_0 = half4(0.0h), s0b_0 = half4(0.0h);
            half4 s0a_1 = half4(0.0h), s0b_1 = half4(0.0h);
            for (uint gi = 0u; gi < 4u; ++gi) {
                const uint g = g_base + gi;
                const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
                const uint hi_w = (h == 0u) ? ((gi < 2u) ? hi.x : hi.y) : ((gi < 2u) ? hi.z : hi.w);
                uint hb = hi_w >> ((gi & 1u) * 16u);
                const threadgroup half4* xg0 = tg_m + g * 16u;
                const threadgroup half4* xg1 = tg_m + 128u + g * 16u;
                for (uint w = 0u; w < 4u; ++w) {
                    const uchar4 b = as_type<uchar4>(v[w]);
                    const half4 w0 = tg_lut[PUP_LUT_IDX0(b, hb)];
                    s0a_0 = metal::fma(w0, xg0[w * 4u + 0u], s0a_0);
                    s0a_1 = metal::fma(w0, xg1[w * 4u + 0u], s0a_1);
                    const half4 w1 = tg_lut[PUP_LUT_IDX1(b, hb)];
                    s0b_0 = metal::fma(w1, xg0[w * 4u + 1u], s0b_0);
                    s0b_1 = metal::fma(w1, xg1[w * 4u + 1u], s0b_1);
                    const half4 w2 = tg_lut[PUP_LUT_IDX2(b, hb)];
                    s0a_0 = metal::fma(w2, xg0[w * 4u + 2u], s0a_0);
                    s0a_1 = metal::fma(w2, xg1[w * 4u + 2u], s0a_1);
                    const half4 w3 = tg_lut[PUP_LUT_IDX3(b, hb)];
                    s0b_0 = metal::fma(w3, xg0[w * 4u + 3u], s0b_0);
                    s0b_1 = metal::fma(w3, xg1[w * 4u + 3u], s0b_1);
                    hb >>= 4;
                }
                v = vn;
            }
            const half4 s0_0 = s0a_0 + s0b_0;
            const half4 s0_1 = s0a_1 + s0b_1;
            const float sc_f = (h == 0u) ? float(sc.x) : float(sc.y);
            acc0 = metal::fma(sc_f, (float(s0_0.x) + float(s0_0.y)) + (float(s0_0.z) + float(s0_0.w)), acc0);
            acc1 = metal::fma(sc_f, (float(s0_1.x) + float(s0_1.y)) + (float(s0_1.z) + float(s0_1.w)), acc1);
        }
        out[ulong(off + 0u) * ulong(OUT_DIM) + ulong(out_row)] = acc0;
        out[ulong(off + 1u) * ulong(OUT_DIM) + ulong(out_row)] = acc1;
    } else {
        const device half4* x4_all = reinterpret_cast<const device half4*>(mid_f16);
        for (uint p_start = 0u; p_start < cnt; p_start += 4u) {
            const uint n_sub = metal::min(4u, cnt - p_start);
            const ulong xo0 = ulong(off + p_start + 0u) * ulong(IN_DIM4);
            const ulong xo1 = (n_sub > 1u) ? (ulong(off + p_start + 1u) * ulong(IN_DIM4)) : xo0;
            const ulong xo2 = (n_sub > 2u) ? (ulong(off + p_start + 2u) * ulong(IN_DIM4)) : xo0;
            const ulong xo3 = (n_sub > 3u) ? (ulong(off + p_start + 3u) * ulong(IN_DIM4)) : xo0;
            const device half4* xp0 = x4_all + xo0;
            const device half4* xp1 = x4_all + xo1;
            const device half4* xp2 = x4_all + xo2;
            const device half4* xp3 = x4_all + xo3;
            float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;
            uint4 v = lo_kb[0u];

            for (uint h = 0u; h < 2u; ++h) {
                const uint g_base = h * 4u;
                half4 s0a = half4(0.0h), s0b = half4(0.0h);
                half4 s1a = half4(0.0h), s1b = half4(0.0h);
                half4 s2a = half4(0.0h), s2b = half4(0.0h);
                half4 s3a = half4(0.0h), s3b = half4(0.0h);
                for (uint gi = 0u; gi < 4u; ++gi) {
                    const uint g = g_base + gi;
                    const uint4 vn = (g < 7u) ? lo_kb[(g + 1u) * 32u] : v;
                    const uint hi_w = (h == 0u) ? ((gi < 2u) ? hi.x : hi.y) : ((gi < 2u) ? hi.z : hi.w);
                    uint hb = hi_w >> ((gi & 1u) * 16u);
                    const ulong k4_g = ulong(g * 16u);
                    const device half4* xg0 = xp0 + k4_g;
                    const device half4* xg1 = xp1 + k4_g;
                    const device half4* xg2 = xp2 + k4_g;
                    const device half4* xg3 = xp3 + k4_g;
                    for (uint w = 0u; w < 4u; ++w) {
                        const uchar4 b = as_type<uchar4>(v[w]);
                        const half4 w0 = tg_lut[PUP_LUT_IDX0(b, hb)];
                        s0a = metal::fma(w0, xg0[w * 4u + 0u], s0a);
                        s1a = metal::fma(w0, xg1[w * 4u + 0u], s1a);
                        s2a = metal::fma(w0, xg2[w * 4u + 0u], s2a);
                        s3a = metal::fma(w0, xg3[w * 4u + 0u], s3a);
                        const half4 w1 = tg_lut[PUP_LUT_IDX1(b, hb)];
                        s0b = metal::fma(w1, xg0[w * 4u + 1u], s0b);
                        s1b = metal::fma(w1, xg1[w * 4u + 1u], s1b);
                        s2b = metal::fma(w1, xg2[w * 4u + 1u], s2b);
                        s3b = metal::fma(w1, xg3[w * 4u + 1u], s3b);
                        const half4 w2 = tg_lut[PUP_LUT_IDX2(b, hb)];
                        s0a = metal::fma(w2, xg0[w * 4u + 2u], s0a);
                        s1a = metal::fma(w2, xg1[w * 4u + 2u], s1a);
                        s2a = metal::fma(w2, xg2[w * 4u + 2u], s2a);
                        s3a = metal::fma(w2, xg3[w * 4u + 2u], s3a);
                        const half4 w3 = tg_lut[PUP_LUT_IDX3(b, hb)];
                        s0b = metal::fma(w3, xg0[w * 4u + 3u], s0b);
                        s1b = metal::fma(w3, xg1[w * 4u + 3u], s1b);
                        s2b = metal::fma(w3, xg2[w * 4u + 3u], s2b);
                        s3b = metal::fma(w3, xg3[w * 4u + 3u], s3b);
                        hb >>= 4;
                    }
                    v = vn;
                }
                const half4 s0 = s0a + s0b;
                const half4 s1 = s1a + s1b;
                const half4 s2 = s2a + s2b;
                const half4 s3 = s3a + s3b;
                const float sc_f = (h == 0u) ? float(sc.x) : float(sc.y);
                acc0 = metal::fma(sc_f, (float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)), acc0);
                acc1 = metal::fma(sc_f, (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc1);
                acc2 = metal::fma(sc_f, (float(s2.x) + float(s2.y)) + (float(s2.z) + float(s2.w)), acc2);
                acc3 = metal::fma(sc_f, (float(s3.x) + float(s3.y)) + (float(s3.z) + float(s3.w)), acc3);
            }
            out[ulong(off + p_start + 0u) * ulong(OUT_DIM) + ulong(out_row)] = acc0;
            if (n_sub > 1u) out[ulong(off + p_start + 1u) * ulong(OUT_DIM) + ulong(out_row)] = acc1;
            if (n_sub > 2u) out[ulong(off + p_start + 2u) * ulong(OUT_DIM) + ulong(out_row)] = acc2;
            if (n_sub > 3u) out[ulong(off + p_start + 3u) * ulong(OUT_DIM) + ulong(out_row)] = acc3;
        }
    }
}

// Opt-in Non-Temporal Streaming-Weight T=1 Routed Expert Variants (`PEWTER_NONTEMPORAL_LOADS=1`,
// `trymirai/uzu` Apple GPU cache-control): streams single-use expert weights with
// `__builtin_nontemporal_load` so KV cache & activations stay hot in L2 (0-ULP bit-exact!).

// Grid: threadgroups = (8, 8, 1), threadsPerThreadgroup = (128, 1, 1)
kernel void pup_moe_gu_t1_nt(
    const device half*  x_rot       [[buffer(0)]],
    const device uint*  exp_ids     [[buffer(1)]],
    const device uchar* experts_buf [[buffer(2)]],
    const device half*  lut_f16     [[buffer(3)]],
    const device uint*  slot_map    [[buffer(4)]],
    device float*       out         [[buffer(5)]],
    constant PupMoeExecParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 32u;
    constexpr uint NB512 = 4u;
    constexpr uint OUT_DIM = 1024u;

    const uint k_slot = tgid.y;
    if (k_slot >= p.top_k) {
        return;
    }
    const uint exp_id  = exp_ids[k_slot];
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint tile = tgid.x * 4u + sg;

    threadgroup uint4 tg_u4[164];
    threadgroup uint4 tg_x_u4[256];
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_x   = reinterpret_cast<threadgroup half4*>(tg_x_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    const device uint4* x_u4  = reinterpret_cast<const device uint4*>(x_rot);
    tg_u4[tid] = lut4[tid];
    if (tid < 36u) {
        tg_u4[tid + 128u] = lut4[tid + 128u];
    }
    tg_x_u4[tid]        = x_u4[tid];
    tg_x_u4[tid + 128u] = x_u4[tid + 128u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile >= M32) {
        return;
    }
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const ulong blk0 = ulong(tile) * ulong(NB512);
    const device uint4* lo_base = reinterpret_cast<const device uint4*>(ep + kPupGuLoOff) + blk0 * 256ul + ulong(lane);
    const device uint4* hi_base = reinterpret_cast<const device uint4*>(ep + kPupGuHiOff) + blk0 * 32ul  + ulong(lane);
    const device half2* sc_base = reinterpret_cast<const device half2*>(ep + kPupGuScOff) + blk0 * 32ul  + ulong(lane);

    float acc = 0.0f;
    for (uint kb = 0u; kb < NB512; ++kb) {
        const uint4 hi = __builtin_nontemporal_load(hi_base + ulong(kb) * 32ul);
        const half2 sc = __builtin_nontemporal_load(sc_base + ulong(kb) * 32ul);
        const device uint4* lo_kb = lo_base + ulong(kb) * 256ul;
        const threadgroup half4* x_kb = tg_x + kb * 128u;

        half4 s0a = half4(0.0h), s0b = half4(0.0h);
        uint4 v = __builtin_nontemporal_load(lo_kb);
        for (uint g = 0u; g < 4u; ++g) {
            const uint4 vn = __builtin_nontemporal_load(lo_kb + (g + 1u) * 32u);
            const uint hw = ((g < 2u) ? hi.x : hi.y) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_1(tg_lut, x_kb + g * 16u, v, hw, s0a, s0b);
            v = vn;
        }
        const half4 s0 = s0a + s0b;
        acc = metal::fma(float(sc.x), (float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)), acc);

        half4 s1a = half4(0.0h), s1b = half4(0.0h);
        for (uint g = 4u; g < 8u; ++g) {
            const uint4 vn = (g < 7u) ? __builtin_nontemporal_load(lo_kb + (g + 1u) * 32u) : v;
            const uint hw = ((g < 6u) ? hi.z : hi.w) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_1(tg_lut, x_kb + g * 16u, v, hw, s1a, s1b);
            v = vn;
        }
        const half4 s1 = s1a + s1b;
        acc = metal::fma(float(sc.y), (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc);
    }

    out[ulong(k_slot) * ulong(OUT_DIM) + ulong(tile * 32u + lane)] = acc;
}

// Grid: threadgroups = (8, 8, 1), threadsPerThreadgroup = (256, 1, 1)
kernel void pup_moe_dn2d_t1_nt(
    const device half*  mid_rot     [[buffer(0)]],
    const device uint*  exp_ids     [[buffer(1)]],
    const device uchar* experts_buf [[buffer(2)]],
    const device half*  lut_f16     [[buffer(3)]],
    const device uint*  slot_map    [[buffer(4)]],
    device float*       out         [[buffer(5)]],
    constant PupMoeExecParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 64u;
    constexpr uint OUT_DIM = 2048u;

    const uint k_slot = tgid.y;
    if (k_slot >= p.top_k) {
        return;
    }
    const uint exp_id  = exp_ids[k_slot];
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint tile = tgid.x * 8u + sg;

    threadgroup uint4 tg_u4[164];
    threadgroup uint4 tg_m_u4[64];
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_m   = reinterpret_cast<threadgroup half4*>(tg_m_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    const device uint4* mid4  = reinterpret_cast<const device uint4*>(mid_rot) + ulong(k_slot) * 64ul;
    if (tid < 164u) {
        tg_u4[tid] = lut4[tid];
    } else if (tid < 228u) {
        tg_m_u4[tid - 164u] = mid4[tid - 164u];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile >= M32) {
        return;
    }
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const ulong blk0 = ulong(tile);
    const device uint4* lo_kb = reinterpret_cast<const device uint4*>(ep + kPupDnLoOff) + blk0 * 256ul + ulong(lane);
    const uint4 hi = __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(ep + kPupDnHiOff) + blk0 * 32ul + ulong(lane));
    const half2 sc = __builtin_nontemporal_load(reinterpret_cast<const device half2*>(ep + kPupDnScOff) + blk0 * 32ul + ulong(lane));

    half4 s0a = half4(0.0h), s0b = half4(0.0h);
    for (uint g = 0u; g < 4u; ++g) {
        const uint4 v = __builtin_nontemporal_load(lo_kb + g * 32u);
        const uint hw = ((g < 2u) ? hi.x : hi.y) >> ((g & 1u) * 16u);
        PUP_UNPACK_W4_1(tg_lut, tg_m + g * 16u, v, hw, s0a, s0b);
    }
    const half4 s0 = s0a + s0b;
    float acc = float(sc.x) * ((float(s0.x) + float(s0.y)) + (float(s0.z) + float(s0.w)));

    half4 s1a = half4(0.0h), s1b = half4(0.0h);
    for (uint g = 4u; g < 8u; ++g) {
        const uint4 v = __builtin_nontemporal_load(lo_kb + g * 32u);
        const uint hw = ((g < 6u) ? hi.z : hi.w) >> ((g & 1u) * 16u);
        PUP_UNPACK_W4_1(tg_lut, tg_m + g * 16u, v, hw, s1a, s1b);
    }
    const half4 s1 = s1a + s1b;
    acc = metal::fma(float(sc.y), (float(s1.x) + float(s1.y)) + (float(s1.z) + float(s1.w)), acc);

    out[ulong(k_slot) * ulong(OUT_DIM) + ulong(tile * 32u + lane)] = acc;
}

// Grid: threadgroups = (8, 8, 1), threadsPerThreadgroup = (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void pup_moe_gu_t1_32row_nt(
    const device half*  x_rot       [[buffer(0)]],
    const device uint*  exp_ids     [[buffer(1)]],
    const device uchar* experts_buf [[buffer(2)]],
    const device half*  lut_f16     [[buffer(3)]],
    const device uint*  slot_map    [[buffer(4)]],
    device float*       out         [[buffer(5)]],
    constant PupMoeExecParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 32u;
    constexpr uint NB512 = 4u;
    constexpr uint OUT_DIM = 1024u;

    const uint k_slot = tgid.y;
    if (k_slot >= p.top_k) {
        return;
    }
    const uint exp_id  = exp_ids[k_slot];
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint tile0 = tgid.x * 4u + sg * 2u;
    const uint tile1 = tile0 + 1u;

    threadgroup uint4 tg_u4[164];
    threadgroup uint4 tg_x_u4[256];
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_x   = reinterpret_cast<threadgroup half4*>(tg_x_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    const device uint4* x_u4  = reinterpret_cast<const device uint4*>(x_rot);
    tg_u4[tid]        = lut4[tid];
    tg_u4[tid + 64u]  = lut4[tid + 64u];
    if (tid < 36u) {
        tg_u4[tid + 128u] = lut4[tid + 128u];
    }
    tg_x_u4[tid]        = x_u4[tid];
    tg_x_u4[tid + 64u]  = x_u4[tid + 64u];
    tg_x_u4[tid + 128u] = x_u4[tid + 128u];
    tg_x_u4[tid + 192u] = x_u4[tid + 192u];
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile0 >= M32) {
        return;
    }
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const ulong blk0_0 = ulong(tile0) * ulong(NB512);
    const ulong blk0_1 = ulong(tile1) * ulong(NB512);
    const device uint4* lo_base0 = reinterpret_cast<const device uint4*>(ep + kPupGuLoOff) + blk0_0 * 256ul + ulong(lane);
    const device uint4* hi_base0 = reinterpret_cast<const device uint4*>(ep + kPupGuHiOff) + blk0_0 * 32ul  + ulong(lane);
    const device half2* sc_base0 = reinterpret_cast<const device half2*>(ep + kPupGuScOff) + blk0_0 * 32ul  + ulong(lane);
    const device uint4* lo_base1 = reinterpret_cast<const device uint4*>(ep + kPupGuLoOff) + blk0_1 * 256ul + ulong(lane);
    const device uint4* hi_base1 = reinterpret_cast<const device uint4*>(ep + kPupGuHiOff) + blk0_1 * 32ul  + ulong(lane);
    const device half2* sc_base1 = reinterpret_cast<const device half2*>(ep + kPupGuScOff) + blk0_1 * 32ul  + ulong(lane);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    for (uint kb = 0u; kb < NB512; ++kb) {
        const uint4 hi0 = __builtin_nontemporal_load(hi_base0 + ulong(kb) * 32ul);
        const half2 sc0 = __builtin_nontemporal_load(sc_base0 + ulong(kb) * 32ul);
        const uint4 hi1 = __builtin_nontemporal_load(hi_base1 + ulong(kb) * 32ul);
        const half2 sc1 = __builtin_nontemporal_load(sc_base1 + ulong(kb) * 32ul);
        const device uint4* lo_kb0 = lo_base0 + ulong(kb) * 256ul;
        const device uint4* lo_kb1 = lo_base1 + ulong(kb) * 256ul;
        const threadgroup half4* x_kb = tg_x + kb * 128u;

        half4 s0a_0 = half4(0.0h), s0b_0 = half4(0.0h);
        half4 s0a_1 = half4(0.0h), s0b_1 = half4(0.0h);
        uint4 v0 = __builtin_nontemporal_load(lo_kb0);
        uint4 v1 = __builtin_nontemporal_load(lo_kb1);
        for (uint g = 0u; g < 4u; ++g) {
            const uint4 v0n = __builtin_nontemporal_load(lo_kb0 + (g + 1u) * 32u);
            const uint4 v1n = __builtin_nontemporal_load(lo_kb1 + (g + 1u) * 32u);
            const uint hw0 = ((g < 2u) ? hi0.x : hi0.y) >> ((g & 1u) * 16u);
            const uint hw1 = ((g < 2u) ? hi1.x : hi1.y) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_2(tg_lut, x_kb + g * 16u, v0, hw0, s0a_0, s0b_0, v1, hw1, s0a_1, s0b_1);
            v0 = v0n;
            v1 = v1n;
        }
        const half4 s0_0 = s0a_0 + s0b_0;
        const half4 s0_1 = s0a_1 + s0b_1;
        acc0 = metal::fma(float(sc0.x), (float(s0_0.x) + float(s0_0.y)) + (float(s0_0.z) + float(s0_0.w)), acc0);
        acc1 = metal::fma(float(sc1.x), (float(s0_1.x) + float(s0_1.y)) + (float(s0_1.z) + float(s0_1.w)), acc1);

        half4 s1a_0 = half4(0.0h), s1b_0 = half4(0.0h);
        half4 s1a_1 = half4(0.0h), s1b_1 = half4(0.0h);
        for (uint g = 4u; g < 8u; ++g) {
            const uint4 v0n = (g < 7u) ? __builtin_nontemporal_load(lo_kb0 + (g + 1u) * 32u) : v0;
            const uint4 v1n = (g < 7u) ? __builtin_nontemporal_load(lo_kb1 + (g + 1u) * 32u) : v1;
            const uint hw0 = ((g < 6u) ? hi0.z : hi0.w) >> ((g & 1u) * 16u);
            const uint hw1 = ((g < 6u) ? hi1.z : hi1.w) >> ((g & 1u) * 16u);
            PUP_UNPACK_W4_2(tg_lut, x_kb + g * 16u, v0, hw0, s1a_0, s1b_0, v1, hw1, s1a_1, s1b_1);
            v0 = v0n;
            v1 = v1n;
        }
        const half4 s1_0 = s1a_0 + s1b_0;
        const half4 s1_1 = s1a_1 + s1b_1;
        acc0 = metal::fma(float(sc0.y), (float(s1_0.x) + float(s1_0.y)) + (float(s1_0.z) + float(s1_0.w)), acc0);
        acc1 = metal::fma(float(sc1.y), (float(s1_1.x) + float(s1_1.y)) + (float(s1_1.z) + float(s1_1.w)), acc1);
    }

    const ulong row_base = ulong(k_slot) * ulong(OUT_DIM);
    out[row_base + ulong(tile0 * 32u + lane)] = acc0;
    out[row_base + ulong(tile1 * 32u + lane)] = acc1;
}

// Grid: threadgroups = (8, 8, 1), threadsPerThreadgroup = (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void pup_moe_dn2d_t1_32row_nt(
    const device half*  mid_rot     [[buffer(0)]],
    const device uint*  exp_ids     [[buffer(1)]],
    const device uchar* experts_buf [[buffer(2)]],
    const device half*  lut_f16     [[buffer(3)]],
    const device uint*  slot_map    [[buffer(4)]],
    device float*       out         [[buffer(5)]],
    constant PupMoeExecParams& p    [[buffer(6)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint M32 = 64u;
    constexpr uint OUT_DIM = 2048u;

    const uint k_slot = tgid.y;
    if (k_slot >= p.top_k) {
        return;
    }
    const uint exp_id  = exp_ids[k_slot];
    const uint slot_id = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (p.use_slot_map != 0u && slot_id == 0xFFFFFFFFu) {
        return;
    }
    const uint tile0 = tgid.x * 8u + sg * 2u;
    const uint tile1 = tile0 + 1u;

    threadgroup uint4 tg_u4[164];
    threadgroup uint4 tg_m_u4[64];
    threadgroup half4* tg_lut = reinterpret_cast<threadgroup half4*>(tg_u4);
    threadgroup half4* tg_m   = reinterpret_cast<threadgroup half4*>(tg_m_u4);
    const device uint4* lut4  = reinterpret_cast<const device uint4*>(lut_f16);
    const device uint4* mid4  = reinterpret_cast<const device uint4*>(mid_rot) + ulong(k_slot) * 64ul;
    tg_u4[tid] = lut4[tid];
    if (tid < 36u) {
        tg_u4[tid + 128u] = lut4[tid + 128u];
    }
    if (tid < 64u) {
        tg_m_u4[tid] = mid4[tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tile0 >= M32) {
        return;
    }
    const device uchar* ep = experts_buf + ulong(slot_id) * kPupExpertStrideBytes;

    const ulong blk0_0 = ulong(tile0);
    const ulong blk0_1 = ulong(tile1);
    const device uint4* lo_kb0 = reinterpret_cast<const device uint4*>(ep + kPupDnLoOff) + blk0_0 * 256ul + ulong(lane);
    const uint4 hi0 = __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(ep + kPupDnHiOff) + blk0_0 * 32ul + ulong(lane));
    const half2 sc0 = __builtin_nontemporal_load(reinterpret_cast<const device half2*>(ep + kPupDnScOff) + blk0_0 * 32ul + ulong(lane));
    const device uint4* lo_kb1 = reinterpret_cast<const device uint4*>(ep + kPupDnLoOff) + blk0_1 * 256ul + ulong(lane);
    const uint4 hi1 = __builtin_nontemporal_load(reinterpret_cast<const device uint4*>(ep + kPupDnHiOff) + blk0_1 * 32ul + ulong(lane));
    const half2 sc1 = __builtin_nontemporal_load(reinterpret_cast<const device half2*>(ep + kPupDnScOff) + blk0_1 * 32ul + ulong(lane));

    half4 s0a_0 = half4(0.0h), s0b_0 = half4(0.0h);
    half4 s0a_1 = half4(0.0h), s0b_1 = half4(0.0h);
    for (uint g = 0u; g < 4u; ++g) {
        const uint4 v0 = __builtin_nontemporal_load(lo_kb0 + g * 32u);
        const uint4 v1 = __builtin_nontemporal_load(lo_kb1 + g * 32u);
        const uint hw0 = ((g < 2u) ? hi0.x : hi0.y) >> ((g & 1u) * 16u);
        const uint hw1 = ((g < 2u) ? hi1.x : hi1.y) >> ((g & 1u) * 16u);
        PUP_UNPACK_W4_2(tg_lut, tg_m + g * 16u, v0, hw0, s0a_0, s0b_0, v1, hw1, s0a_1, s0b_1);
    }
    const half4 s0_0 = s0a_0 + s0b_0;
    const half4 s0_1 = s0a_1 + s0b_1;
    float acc0 = float(sc0.x) * ((float(s0_0.x) + float(s0_0.y)) + (float(s0_0.z) + float(s0_0.w)));
    float acc1 = float(sc1.x) * ((float(s0_1.x) + float(s0_1.y)) + (float(s0_1.z) + float(s0_1.w)));

    half4 s1a_0 = half4(0.0h), s1b_0 = half4(0.0h);
    half4 s1a_1 = half4(0.0h), s1b_1 = half4(0.0h);
    for (uint g = 4u; g < 8u; ++g) {
        const uint4 v0 = __builtin_nontemporal_load(lo_kb0 + g * 32u);
        const uint4 v1 = __builtin_nontemporal_load(lo_kb1 + g * 32u);
        const uint hw0 = ((g < 6u) ? hi0.z : hi0.w) >> ((g & 1u) * 16u);
        const uint hw1 = ((g < 6u) ? hi1.z : hi1.w) >> ((g & 1u) * 16u);
        PUP_UNPACK_W4_2(tg_lut, tg_m + g * 16u, v0, hw0, s1a_0, s1b_0, v1, hw1, s1a_1, s1b_1);
    }
    const half4 s1_0 = s1a_0 + s1b_0;
    const half4 s1_1 = s1a_1 + s1b_1;
    acc0 = metal::fma(float(sc0.y), (float(s1_0.x) + float(s1_0.y)) + (float(s1_0.z) + float(s1_0.w)), acc0);
    acc1 = metal::fma(float(sc1.y), (float(s1_1.x) + float(s1_1.y)) + (float(s1_1.z) + float(s1_1.w)), acc1);

    const ulong row_base = ulong(k_slot) * ulong(OUT_DIM);
    out[row_base + ulong(tile0 * 32u + lane)] = acc0;
    out[row_base + ulong(tile1 * 32u + lane)] = acc1;
}
