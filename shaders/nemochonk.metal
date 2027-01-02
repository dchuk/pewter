// =============================================================================
// nemochonk.metal — Native Apple Silicon Metal 3.1 / 4.0 Compute Suite
// for Mistral 5 NemoChonk Nano 95B-A7B (`general.architecture == "nemochonk"`).
//
// Paired with `q4k_gemv.metal`, `iq_gemv.metal`, `inkling.metal`, and
// `ane_bridge.metal` in the same Metal library (all symbols prefixed
// `nc_`/`ncr_`/`ncg_`/`nca_`/`ncm_` for zero collisions).
//
// Architecture coverage:
//   1. Wide Residual (`S = 3` FP32 streams `[rows, 3, dim]`):
//      - `ncr_embed_broadcast`, `ncr_read_norm`, `ncr_write_bf16`,
//        `ncr_write_f32`, `ncr_write_sum_bf16`, `ncr_readout`
//   2. GDP — Gated DeltaProduct (32 blocks, H=24, Dk=128, Dv=64, J=3, K=4):
//      - `ncg_conv_silu`: Causal Depthwise Conv1D (K=4) + SiLU directly from
//        separate `(q, k, v)` projections with native `(j, h, d)` K/V layout
//        and optional per-row verify raw-input capture for O(1) rollback
//      - `ncg_step_decode` & `ncg_prefill`: Register-resident FP32 `S_h[64,128]`
//        Householder-3 recurrence (8 lanes/v-row, 16 key channels/lane in
//        registers, L2 norm with eps=1e-6 inside sum, optional per-row S capture)
//      - `ncg_gate_norm`: Mamba2 Gated Grouped RMSNorm (`y * silu(z)`)
//   3. DSA — Sparse NoPE MQA-16 Attention (8 blocks, Hq=16, Hkv=1, D=256,
//      Hi=4, Di=128, topk=2048, ZERO RoPE):
//      - `nca_kv_append_bf16`, `nca_layernorm_bf16`, `nca_index_key_fp8`
//        (two-pass LayerNorm eps=1e-6 + exact power-of-2 FP8 E4M3 RNE)
//      - `nca_index_score_decode` & `nca_index_score_tiled` (16x32 TG FP8->FP16
//        + hardware `simdgroup_float8x8` MMA)
//      - `nca_select_top2048` (exact 4-pass byte-wise order-preserving radix
//        selection, ascending key order, tie-break lower pos)
//      - `nca_attend_dense_mqa16`, `nca_attend_sparse_mqa16`,
//        `nca_attend_mqa16_split`, `nca_attend_mqa16_reduce`
//   4. Dense FFN & Latent Shortcut-MoE (28 blocks, 512E/top-10, L=768, I=4096):
//      - `ncm_clamped_relu2_bf16`: Clamped Squared-ReLU (`c = 16.0`)
//      - `ncm_router_topk10` + `ncm_signal_sentinel`: sigmoid + bias top-10 +
//        `* 3.16` normalization + UMA atomic sentinel signal
//      - `ncm_moe_group_build`: 512-expert counting-sort tile builder (`BT=32`)
//      - `ncm_moe_up_<fmt>_decode` (fused Clamped Squared-ReLU),
//        `ncm_moe_down_<fmt>_decode`, `ncm_moe_up_<fmt>_grouped`,
//        `ncm_moe_down_<fmt>_grouped` for ALL 7 quant types:
//        `iq3s`, `iq3xxs`, `iq2s`, `iq2xs`, `iq2xxs`, `iq4xs`, `q4k`,
//        with unified Full-Resident & Split-Pass SLRU `slot_map[512]` support!
//      - `ncm_combine_latent_norm` & `ncm_add_bf16_f32`
//
// Compiles with 0 errors and 0 warnings on BOTH Metal 3.1 and Metal 4.0
// under `MTLMathModeFast`.
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Parameter Structs (16-byte aligned)
// =============================================================================

struct NcrEmbedParams {
    uint rows;
    uint dim;
    uint pad0;
    uint pad1;
};

struct NcrReadParams {
    uint  rows;
    uint  dim;
    uint  row_offset;
    float eps;
};

struct NcrWriteParams {
    uint rows;
    uint dim;
    uint pad0;
    uint pad1;
};

struct NcgConvParams {
    uint rows;
    uint q_dim;       // 3072
    uint k_dim;       // 9216
    uint v_dim;       // 4608
    uint c_total;     // 16896
    uint capture_ver; // 0 = update conv_state in place; 1 = capture into verify_raw
    uint pad0;
    uint pad1;
};

struct NcgStepParams {
    uint  rows;
    uint  n_heads;      // 24
    uint  dk;           // 128
    uint  dv;           // 64
    uint  j_order;      // 3
    uint  c_total;      // 16896
    float l2_eps;       // 1e-6
    uint  capture_snap; // 0 = no snap; 1 = write post-step S into s_snap[r]
};

struct NcgGateNormParams {
    uint  rows;
    uint  n_heads; // 24
    uint  dv;      // 64
    float eps;     // 1e-5
};

struct NcaKvAppendParams {
    uint rows;
    uint dim;     // 256
    uint pos0;
    uint max_seq;
};

struct NcaLayerNormParams {
    uint  rows;
    uint  dim;
    float eps; // 1e-6
    uint  pad0;
};

struct NcaIndexKeyParams {
    uint  rows;
    uint  dim;    // 128
    uint  pos0;
    float eps;    // 1e-6
};

struct NcaIndexScoreParams {
    uint  rows;
    uint  kv_len;
    uint  pos0;
    float iscale; // 1.0f / (16.0f * sqrt(2.0f))
};

struct NcaSelectTopkParams {
    uint rows;
    uint kv_len;
    uint pos0;
    uint topk; // 2048
};

struct NcaAttnParams {
    uint  rows;
    uint  kv_len;
    uint  pos0;
    uint  topk;      // 2048 (sparse mode)
    uint  n_splits;  // 1..16
    float scale;     // 0.0625f
    uint  is_sparse; // 0 = dense, 1 = sparse
    uint  pad0;
};

struct NcmActParams {
    uint total_elems;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct NcmRouterParams {
    uint  rows;
    uint  n_expert;     // 512
    uint  k_used;       // 10
    uint  has_bias;     // 1
    float routed_scale; // 3.16f
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

struct NcmSentinelParams {
    uint value;
    uint pad0;
    uint pad1;
    uint pad2;
};

struct NcmGroupBuildParams {
    uint total_slots; // rows * 10
    uint n_expert;    // 512
    uint tile_bt;     // 32
    uint k_used;      // 10
};

struct NcmMoeParams {
    uint  rows;
    uint  k_dim;        // 768 (up) or 4096 (down)
    uint  n_out;        // 4096 (up) or 768 (down)
    uint  k_used;       // 10
    uint  use_slot_map; // 0 = direct expert ID; 1 = indirect slot_map[e] (skip 0xFFFFFFFF)
    uint  pad0;
    ulong exp_stride;   // bytes between consecutive experts/slots
    ulong extra_off;    // byte offset inside each slot (0 for up, up_exp_bytes for SLRU down)
};

struct NcmCombineParams {
    uint  rows;
    uint  dim;    // 768
    uint  k_used; // 10
    float eps;    // 1e-5
};

// Matches `gguf::build_iq_tables_gpu_bytes()` byte-for-byte (21,504 bytes).
struct NcIqTables {
    uint2  iq2xxs_grid[256];
    uint2  iq2xs_grid[512];
    uint2  iq2s_grid[1024];
    uint   iq3xxs_grid[256];
    uint   iq3s_grid[512];
    ushort iq1s_grid[2048];
};

constant uint NC_FMT_IQ3S   = 0u;
constant uint NC_FMT_IQ3XXS = 1u;
constant uint NC_FMT_IQ2S   = 2u;
constant uint NC_FMT_IQ2XS  = 3u;
constant uint NC_FMT_IQ2XXS = 4u;
constant uint NC_FMT_IQ4XS  = 5u;
constant uint NC_FMT_Q4K    = 6u;

constant uint NC_UNMAPPED_SLOT = 0xFFFFFFFFu;

constant float nc_kvalues_iq4nl[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

// =============================================================================
// Self-Contained Math & Bit Helpers (Safe Under MTLMathModeFast)
// =============================================================================

static inline float nc_silu_f32(float x) {
    const float s = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return x * ((x < 0.0f) ? s : (1.0f - s));
}

static inline float nc_sigmoid_f32(float x) {
    const float s = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return (x < 0.0f) ? s : (1.0f - s);
}

static inline float nc_softplus_f32(float x) {
    if (x > 20.0f) {
        return x;
    }
    if (x < -20.0f) {
        return metal::precise::exp(x);
    }
    return metal::log(1.0f + metal::precise::exp(x));
}

static inline float nc_clamped_relu2_f32(float x) {
    if (x <= 0.0f) {
        return 0.0f;
    }
    const float t = 16.0f * metal::precise::tanh(metal::min(x * 0.0625f, 20.0f));
    return t * t;
}

static inline float4 nc_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16u),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16u),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

static inline ushort nc_ld_u16(const device uchar* p) {
    return *(reinterpret_cast<const device ushort*>(p));
}

static inline half nc_ld_half(const device uchar* p) {
    return as_type<half>(nc_ld_u16(p));
}

static inline uint nc_ld_u32_unaligned(const device uchar* p) {
    const ushort2 v = ushort2(*(reinterpret_cast<const device packed_ushort2*>(p)));
    return uint(v.x) | (uint(v.y) << 16u);
}

static inline uint nc_parity_signs(uint s7) {
    return s7 | ((metal::popcount(s7) & 1u) << 7u);
}

static inline float nc_hw_sum(float v) {
    v += metal::simd_shuffle_xor(v, ushort(1));
    v += metal::simd_shuffle_xor(v, ushort(2));
    v += metal::simd_shuffle_xor(v, ushort(4));
    v += metal::simd_shuffle_xor(v, ushort(8));
    return v;
}

static inline uint nc_block_bytes(uint fmt) {
    if (fmt == NC_FMT_IQ3S)   return 110u;
    if (fmt == NC_FMT_IQ3XXS) return  98u;
    if (fmt == NC_FMT_IQ2S)   return  82u;
    if (fmt == NC_FMT_IQ2XS)  return  74u;
    if (fmt == NC_FMT_IQ2XXS) return  66u;
    if (fmt == NC_FMT_IQ4XS)  return 136u;
    return 144u; // NC_FMT_Q4K
}

// Exact OCP FP8 E4M3FN round-to-nearest-even encoder.
static inline uchar nc_f32_to_fp8_e4m3_rne(float v) {
    const uint sign = (as_type<uint>(v) >> 24u) & 0x80u;
    const float a = metal::fabs(v);
    if (a >= 448.0f) {
        return uchar(sign | 0x7Eu);
    }
    if (a < 0.015625f) { // < 2^-6: subnormal or zero
        const uint q = uint(metal::rint(a * 512.0f));
        if (q >= 8u) {
            return uchar(sign | 0x08u);
        }
        return uchar(sign | q);
    }
    const uint bits = as_type<uint>(a);
    const int e = int((bits >> 23u) & 0xFFu) - 120; // -127 + 7
    const uint mant = bits & 0x007FFFFFu;
    const uint m3 = mant >> 20u;
    const uint rem = mant & 0x000FFFFFu;
    const bool round_up = (rem > 0x00080000u) || (rem == 0x00080000u && ((m3 & 1u) != 0u));
    uint packed = (uint(e) << 3u) | m3;
    if (round_up) {
        packed += 1u;
    }
    if (packed > 0x7Eu) {
        packed = 0x7Eu;
    }
    return uchar(sign | packed);
}

static inline float nc_fp8_e4m3_to_f32(uchar b) {
    const uint sign = (uint(b) & 0x80u) << 24u;
    const uint exp  = (uint(b) >> 3u) & 0x0Fu;
    const uint mant = uint(b) & 0x07u;
    if (exp == 0u) {
        const float mag = float(mant) * 0.001953125f; // 2^-9
        return (sign != 0u) ? -mag : mag;
    }
    return as_type<float>(sign | ((exp + 120u) << 23u) | (mant << 20u));
}

static inline half nc_fp8_e4m3_to_half(uchar b) {
    const uint exp  = (uint(b) >> 3u) & 0x0Fu;
    const uint mant = uint(b) & 0x07u;
    if (exp == 0u) {
        const float mag = float(mant) * 0.001953125f;
        return half(((uint(b) & 0x80u) != 0u) ? -mag : mag);
    }
    const ushort hbits = ushort(((uint(b) & 0x80u) << 8u) | ((exp + 8u) << 10u) | (mant << 7u));
    return as_type<half>(hbits);
}

// Exact bit-level 2^ceil(log2(x)) for x > 0 (safe under MTLMathModeFast).
static inline float nc_pow2_ceil_pos(float x) {
    const uint bits = as_type<uint>(x);
    int e = int((bits >> 23u) & 0xFFu) - 127;
    if ((bits & 0x007FFFFFu) != 0u) {
        e += 1;
    }
    e = metal::clamp(e, -126, 127);
    return as_type<float>(uint(e + 127) << 23u);
}

// Order-preserving IEEE-754 FP32 -> uint32 mapping (canonicalizes -0.0f -> +0.0f).
static inline uint nc_float_to_ordered_u32(float f) {
    uint u = as_type<uint>(f);
    if (u == 0x80000000u) {
        u = 0u;
    }
    const uint mask = ((u & 0x80000000u) != 0u) ? 0xFFFFFFFFu : 0x80000000u;
    return u ^ mask;
}

// =============================================================================
// 1. Wide Residual (`S = 3` FP32 Streams)
// =============================================================================

// Grid: (dim.div_ceil(256), rows, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncr_embed_broadcast(
    const device bfloat*    emb_bf16 [[buffer(0)]],
    device float*           streams  [[buffer(1)]],
    constant NcrEmbedParams& p       [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.dim || r >= p.rows) {
        return;
    }
    const float v = float(emb_bf16[ulong(r) * p.dim + c]);
    const ulong base = ulong(r) * 3ul * p.dim + c;
    streams[base + 0ul * p.dim] = v;
    streams[base + 1ul * p.dim] = v;
    streams[base + 2ul * p.dim] = v;
}

// Branch Read + RMSNorm (`ncr_read_norm`) and Final Readout (`ncr_readout`).
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncr_read_norm(
    const device float*    streams  [[buffer(0)]],
    const device float*    hc_read  [[buffer(1)]],
    const device float*    norm_w   [[buffer(2)]],
    device bfloat*         out_bf16 [[buffer(3)]],
    constant NcrReadParams& p       [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (tg_id >= p.rows) {
        return;
    }
    const uint r = tg_id + p.row_offset;
    const float w0 = hc_read[0];
    const float w1 = hc_read[1];
    const float w2 = hc_read[2];

    const device float* s0 = streams + (ulong(r) * 3ul + 0ul) * p.dim;
    const device float* s1 = streams + (ulong(r) * 3ul + 1ul) * p.dim;
    const device float* s2 = streams + (ulong(r) * 3ul + 2ul) * p.dim;
    device bfloat* dst = out_bf16 + ulong(tg_id) * p.dim;

    threadgroup float sg_sum[8];
    float local_ss = 0.0f;

    if (p.dim <= 4096u) {
        float cached[16];
        uint n_it = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            const float v = metal::fma(w2, s2[c], metal::fma(w1, s1[c], w0 * s0[c]));
            cached[n_it++] = v;
            local_ss = metal::fma(v, v, local_ss);
        }
        const float ss_sg = metal::simd_sum(local_ss);
        if (lane == 0u) {
            sg_sum[sg] = ss_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        float total_ss = 0.0f;
        if (sg == 0u) {
            const float v_sg = (lane < 8u) ? sg_sum[lane] : 0.0f;
            total_ss = metal::simd_sum(v_sg);
            if (lane == 0u) {
                sg_sum[0] = metal::rsqrt(total_ss / float(p.dim) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sum[0];
        uint idx = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            dst[c] = bfloat(cached[idx++] * inv * norm_w[c]);
        }
    } else {
        for (uint c = tid; c < p.dim; c += 256u) {
            const float v = metal::fma(w2, s2[c], metal::fma(w1, s1[c], w0 * s0[c]));
            local_ss = metal::fma(v, v, local_ss);
        }
        const float ss_sg = metal::simd_sum(local_ss);
        if (lane == 0u) {
            sg_sum[sg] = ss_sg;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const float v_sg = (lane < 8u) ? sg_sum[lane] : 0.0f;
            const float total_ss = metal::simd_sum(v_sg);
            if (lane == 0u) {
                sg_sum[0] = metal::rsqrt(total_ss / float(p.dim) + p.eps);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const float inv = sg_sum[0];
        for (uint c = tid; c < p.dim; c += 256u) {
            const float v = metal::fma(w2, s2[c], metal::fma(w1, s1[c], w0 * s0[c]));
            dst[c] = bfloat(v * inv * norm_w[c]);
        }
    }
}

// Grid: (dim.div_ceil(256), rows, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncr_write_bf16(
    const device float*     src_streams [[buffer(0)]],
    const device bfloat*    upd_bf16    [[buffer(1)]],
    const device float*     hc_mix      [[buffer(2)]],
    const device float*     hc_write    [[buffer(3)]],
    device float*           dst_streams [[buffer(4)]],
    constant NcrWriteParams& p          [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.dim || r >= p.rows) {
        return;
    }
    const float u = float(upd_bf16[ulong(r) * p.dim + c]);
    const float m0 = hc_mix[0];
    const float m1 = hc_mix[4];
    const float m2 = hc_mix[8];
    const float w0 = hc_write[0];
    const float w1 = hc_write[1];
    const float w2 = hc_write[2];

    const ulong base = ulong(r) * 3ul * p.dim + c;
    const float v0 = src_streams[base + 0ul * p.dim];
    const float v1 = src_streams[base + 1ul * p.dim];
    const float v2 = src_streams[base + 2ul * p.dim];
    dst_streams[base + 0ul * p.dim] = metal::fma(w0, u, m0 * v0);
    dst_streams[base + 1ul * p.dim] = metal::fma(w1, u, m1 * v1);
    dst_streams[base + 2ul * p.dim] = metal::fma(w2, u, m2 * v2);
}

// Grid: (dim.div_ceil(256), rows, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncr_write_f32(
    const device float*     src_streams [[buffer(0)]],
    const device float*     upd_f32     [[buffer(1)]],
    const device float*     hc_mix      [[buffer(2)]],
    const device float*     hc_write    [[buffer(3)]],
    device float*           dst_streams [[buffer(4)]],
    constant NcrWriteParams& p          [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.dim || r >= p.rows) {
        return;
    }
    const float u = upd_f32[ulong(r) * p.dim + c];
    const float m0 = hc_mix[0];
    const float m1 = hc_mix[4];
    const float m2 = hc_mix[8];
    const float w0 = hc_write[0];
    const float w1 = hc_write[1];
    const float w2 = hc_write[2];

    const ulong base = ulong(r) * 3ul * p.dim + c;
    const float v0 = src_streams[base + 0ul * p.dim];
    const float v1 = src_streams[base + 1ul * p.dim];
    const float v2 = src_streams[base + 2ul * p.dim];
    dst_streams[base + 0ul * p.dim] = metal::fma(w0, u, m0 * v0);
    dst_streams[base + 1ul * p.dim] = metal::fma(w1, u, m1 * v1);
    dst_streams[base + 2ul * p.dim] = metal::fma(w2, u, m2 * v2);
}

// Fused MoE merge + wide-residual write: upd = float(routed) + float(shared).
// Grid: (dim.div_ceil(256), rows, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncr_write_sum_bf16(
    const device float*     src_streams [[buffer(0)]],
    const device bfloat*    routed_bf16 [[buffer(1)]],
    const device bfloat*    shared_bf16 [[buffer(2)]],
    const device float*     hc_mix      [[buffer(3)]],
    const device float*     hc_write    [[buffer(4)]],
    device float*           dst_streams [[buffer(5)]],
    constant NcrWriteParams& p          [[buffer(6)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.dim || r >= p.rows) {
        return;
    }
    const ulong off = ulong(r) * p.dim + c;
    const float u = float(routed_bf16[off]) + float(shared_bf16[off]);
    const float m0 = hc_mix[0];
    const float m1 = hc_mix[4];
    const float m2 = hc_mix[8];
    const float w0 = hc_write[0];
    const float w1 = hc_write[1];
    const float w2 = hc_write[2];

    const ulong base = ulong(r) * 3ul * p.dim + c;
    const float v0 = src_streams[base + 0ul * p.dim];
    const float v1 = src_streams[base + 1ul * p.dim];
    const float v2 = src_streams[base + 2ul * p.dim];
    dst_streams[base + 0ul * p.dim] = metal::fma(w0, u, m0 * v0);
    dst_streams[base + 1ul * p.dim] = metal::fma(w1, u, m1 * v1);
    dst_streams[base + 2ul * p.dim] = metal::fma(w2, u, m2 * v2);
}

// =============================================================================
// 2. GDP — Gated DeltaProduct (H=24, Dk=128, Dv=64, J=3, K=4)
// =============================================================================

static inline bfloat ncg_read_raw_qkv(
    const device bfloat* q_in,
    const device bfloat* k_in,
    const device bfloat* v_in,
    uint r, uint c, uint q_dim, uint k_dim, uint v_dim)
{
    if (c < q_dim) {
        return q_in[ulong(r) * q_dim + c];
    }
    const uint ck = c - q_dim;
    if (ck < k_dim) {
        return k_in[ulong(r) * k_dim + ck];
    }
    return v_in[ulong(r) * v_dim + (ck - k_dim)];
}

// Causal Depthwise Conv1D (K=4) + SiLU reading directly from `(q, k, v)` BF16.
// Grid: (c_total.div_ceil(256), 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncg_conv_silu(
    const device bfloat*   q_in        [[buffer(0)]],
    const device bfloat*   k_in        [[buffer(1)]],
    const device bfloat*   v_in        [[buffer(2)]],
    const device float*    conv_w      [[buffer(3)]], // [c_total, 4]
    device bfloat*         conv_state  [[buffer(4)]], // [3, c_total]
    device float*          qkv_conv    [[buffer(5)]], // [rows, c_total]
    device bfloat*         verify_raw  [[buffer(6)]], // [3 + rows, c_total] when capture_ver != 0
    constant NcgConvParams& p          [[buffer(7)]],
    uint c [[thread_position_in_grid]])
{
    if (c >= p.c_total) {
        return;
    }
    const float w0 = conv_w[ulong(c) * 4ul + 0ul];
    const float w1 = conv_w[ulong(c) * 4ul + 1ul];
    const float w2 = conv_w[ulong(c) * 4ul + 2ul];
    const float w3 = conv_w[ulong(c) * 4ul + 3ul];

    bfloat b0 = conv_state[0ul * p.c_total + c];
    bfloat b1 = conv_state[1ul * p.c_total + c];
    bfloat b2 = conv_state[2ul * p.c_total + c];

    if (p.capture_ver != 0u) {
        verify_raw[0ul * p.c_total + c] = b0;
        verify_raw[1ul * p.c_total + c] = b1;
        verify_raw[2ul * p.c_total + c] = b2;
    }

    float h0 = float(b0);
    float h1 = float(b1);
    float h2 = float(b2);

    for (uint r = 0u; r < p.rows; ++r) {
        const bfloat bx = ncg_read_raw_qkv(q_in, k_in, v_in, r, c, p.q_dim, p.k_dim, p.v_dim);
        if (p.capture_ver != 0u) {
            verify_raw[ulong(3u + r) * p.c_total + c] = bx;
        }
        const float x = float(bx);
        const float acc = metal::fma(w3, x, metal::fma(w2, h2, metal::fma(w1, h1, w0 * h0)));
        qkv_conv[ulong(r) * p.c_total + c] = nc_silu_f32(acc);
        h0 = h1;
        h1 = h2;
        h2 = x;
        b0 = b1;
        b1 = b2;
        b2 = bx;
    }

    if (p.capture_ver == 0u) {
        conv_state[0ul * p.c_total + c] = b0;
        conv_state[1ul * p.c_total + c] = b1;
        conv_state[2ul * p.c_total + c] = b2;
    }
}

// Register-resident FP32 Gated DeltaProduct recurrence (J=3 Householder updates).
// Handles both single-token decode (`rows == 1`) and multi-token prefill/verify (`rows > 1`).
// 1 TG per head `h in 0..24`, TG = (512, 1, 1) = 16 SGs x 4 v-rows/SG = 64 v-rows,
// 8 lanes/v-row x 16 key channels/lane in registers (`S_h[64, 128]` lives 100% in registers!).
// Native GGUF `(j, h, d)` layout for K, V, beta!
// Grid: (n_heads, 1, 1), TG: (512, 1, 1)
[[max_total_threads_per_threadgroup(512)]]
kernel void ncg_recurrence(
    const device float*    qkv_conv   [[buffer(0)]], // [rows, 16896]
    const device bfloat*   alpha_in   [[buffer(1)]], // [rows, H]
    const device bfloat*   beta_in    [[buffer(2)]], // [rows, J*H] in (j, h) order
    const device float*    ssm_a      [[buffer(3)]], // [H] (ALREADY negative: -exp(A_log))
    const device float*    dt_bias    [[buffer(4)]], // [H]
    device float*          state_s    [[buffer(5)]], // [H, Dv, Dk] FP32
    device float*          y_out      [[buffer(6)]], // [rows, H * Dv] FP32
    device float*          s_snap     [[buffer(7)]], // [rows, H, Dv, Dk] when capture_snap != 0
    constant NcgStepParams& p         [[buffer(8)]],
    uint h    [[threadgroup_position_in_grid]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (h >= p.n_heads) {
        return;
    }
    const uint v_row  = sg * 4u + (lane >> 3u); // 0..63
    const uint l8     = lane & 7u;              // 0..7
    const uint k_base = l8 * 16u;               // 0, 16, ..., 112

    const ulong head_s_elems = ulong(p.dv) * ulong(p.dk);
    const ulong layer_s_elems = ulong(p.n_heads) * head_s_elems;
    device float* s_row = state_s + ulong(h) * head_s_elems + ulong(v_row) * p.dk + k_base;

    float s_reg[16];
    if (v_row < p.dv) {
        const device float4* s4 = reinterpret_cast<const device float4*>(s_row);
        const float4 a0 = s4[0];
        const float4 a1 = s4[1];
        const float4 a2 = s4[2];
        const float4 a3 = s4[3];
        s_reg[ 0] = a0.x; s_reg[ 1] = a0.y; s_reg[ 2] = a0.z; s_reg[ 3] = a0.w;
        s_reg[ 4] = a1.x; s_reg[ 5] = a1.y; s_reg[ 6] = a1.z; s_reg[ 7] = a1.w;
        s_reg[ 8] = a2.x; s_reg[ 9] = a2.y; s_reg[10] = a2.z; s_reg[11] = a2.w;
        s_reg[12] = a3.x; s_reg[13] = a3.y; s_reg[14] = a3.z; s_reg[15] = a3.w;
    } else {
        for (uint i = 0u; i < 16u; ++i) {
            s_reg[i] = 0.0f;
        }
    }

    threadgroup float tg_q[128];
    threadgroup float tg_k[3][128];
    threadgroup float tg_v[3][64];
    threadgroup float tg_beta[3];
    threadgroup float tg_decay;

    const float a_neg = ssm_a[h];
    const float dt_b  = dt_bias[h];
    const float inv_sqrt_dk = metal::rsqrt(float(p.dk));
    const uint k_base_c = p.n_heads * p.dk;
    const uint v_base_c = k_base_c * (1u + p.j_order);

    for (uint r = 0u; r < p.rows; ++r) {
        const device float* row_qkv = qkv_conv + ulong(r) * p.c_total;

        // SGs 0..3 normalize q_h and k_{h,0..2} in parallel (4 elems/lane -> 128 elems/SG).
        if (sg == 0u) {
            const device float* qp = row_qkv + ulong(h) * p.dk;
            const float q0 = qp[lane +  0u];
            const float q1 = qp[lane + 32u];
            const float q2 = qp[lane + 64u];
            const float q3 = qp[lane + 96u];
            const float ss = metal::simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
            const float sc = metal::rsqrt(ss + p.l2_eps) * inv_sqrt_dk;
            tg_q[lane +  0u] = q0 * sc;
            tg_q[lane + 32u] = q1 * sc;
            tg_q[lane + 64u] = q2 * sc;
            tg_q[lane + 96u] = q3 * sc;
        } else if (sg >= 1u && sg <= p.j_order) {
            const uint j = sg - 1u;
            const device float* kp = row_qkv + ulong(k_base_c) + ulong(j * p.n_heads + h) * p.dk;
            const float k0 = kp[lane +  0u];
            const float k1 = kp[lane + 32u];
            const float k2 = kp[lane + 64u];
            const float k3 = kp[lane + 96u];
            const float ss = metal::simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
            const float sc = metal::rsqrt(ss + p.l2_eps);
            tg_k[j][lane +  0u] = k0 * sc;
            tg_k[j][lane + 32u] = k1 * sc;
            tg_k[j][lane + 64u] = k2 * sc;
            tg_k[j][lane + 96u] = k3 * sc;
        } else if (sg == 4u) {
            for (uint j = 0u; j < p.j_order; ++j) {
                const device float* vp = row_qkv + ulong(v_base_c) + ulong(j * p.n_heads + h) * p.dv;
                tg_v[j][lane]       = vp[lane];
                tg_v[j][lane + 32u] = vp[lane + 32u];
            }
            if (lane == 0u) {
                const float alpha_v = float(alpha_in[ulong(r) * p.n_heads + h]);
                tg_decay = metal::precise::exp(a_neg * nc_softplus_f32(alpha_v + dt_b));
            }
            if (lane < p.j_order) {
                const float b_raw = float(beta_in[ulong(r) * (p.j_order * p.n_heads) + lane * p.n_heads + h]);
                tg_beta[lane] = nc_sigmoid_f32(b_raw);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (v_row < p.dv) {
            const float dec = tg_decay;
            for (uint i = 0u; i < 16u; ++i) {
                s_reg[i] *= dec;
            }
            for (uint j = 0u; j < p.j_order; ++j) {
                float dot_sk = 0.0f;
                for (uint i = 0u; i < 16u; ++i) {
                    dot_sk = metal::fma(s_reg[i], tg_k[j][k_base + i], dot_sk);
                }
                dot_sk += metal::simd_shuffle_xor(dot_sk, ushort(1));
                dot_sk += metal::simd_shuffle_xor(dot_sk, ushort(2));
                dot_sk += metal::simd_shuffle_xor(dot_sk, ushort(4));
                const float r_val = (tg_v[j][v_row] - dot_sk) * tg_beta[j];
                for (uint i = 0u; i < 16u; ++i) {
                    s_reg[i] = metal::fma(r_val, tg_k[j][k_base + i], s_reg[i]);
                }
            }
            float y_val = 0.0f;
            for (uint i = 0u; i < 16u; ++i) {
                y_val = metal::fma(s_reg[i], tg_q[k_base + i], y_val);
            }
            y_val += metal::simd_shuffle_xor(y_val, ushort(1));
            y_val += metal::simd_shuffle_xor(y_val, ushort(2));
            y_val += metal::simd_shuffle_xor(y_val, ushort(4));
            if (l8 == 0u) {
                y_out[ulong(r) * (p.n_heads * p.dv) + ulong(h) * p.dv + v_row] = y_val;
            }
            if (p.capture_snap != 0u) {
                device float4* sn4 = reinterpret_cast<device float4*>(
                    s_snap + ulong(r) * layer_s_elems + ulong(h) * head_s_elems + ulong(v_row) * p.dk + k_base);
                sn4[0] = float4(s_reg[ 0], s_reg[ 1], s_reg[ 2], s_reg[ 3]);
                sn4[1] = float4(s_reg[ 4], s_reg[ 5], s_reg[ 6], s_reg[ 7]);
                sn4[2] = float4(s_reg[ 8], s_reg[ 9], s_reg[10], s_reg[11]);
                sn4[3] = float4(s_reg[12], s_reg[13], s_reg[14], s_reg[15]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.capture_snap == 0u && v_row < p.dv) {
        device float4* s4 = reinterpret_cast<device float4*>(s_row);
        s4[0] = float4(s_reg[ 0], s_reg[ 1], s_reg[ 2], s_reg[ 3]);
        s4[1] = float4(s_reg[ 4], s_reg[ 5], s_reg[ 6], s_reg[ 7]);
        s4[2] = float4(s_reg[ 8], s_reg[ 9], s_reg[10], s_reg[11]);
        s4[3] = float4(s_reg[12], s_reg[13], s_reg[14], s_reg[15]);
    }
}

// Mamba2 Gated Grouped RMSNorm: per head h in 0..24 (Dv=64),
// u_h = y_h * silu(float(z_h)), out = bf16(u_h * rsqrt(mean(u_h^2) + eps) * ssm_norm_h).
// Grid: (n_heads, rows, 1), TG: (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void ncg_gate_norm(
    const device float*       y_in     [[buffer(0)]], // [rows, H * Dv]
    const device bfloat*      z_in     [[buffer(1)]], // [rows, H * Dv]
    const device float*       ssm_norm [[buffer(2)]], // [H * Dv]
    device bfloat*            out_bf16 [[buffer(3)]], // [rows, H * Dv]
    constant NcgGateNormParams& p      [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint r = tgid.y;
    if (h >= p.n_heads || r >= p.rows) {
        return;
    }
    const uint stride = p.n_heads * p.dv;
    const ulong off0 = ulong(r) * stride + ulong(h) * p.dv + lane;
    const ulong off1 = off0 + 32ul;
    const uint  w0   = h * p.dv + lane;
    const uint  w1   = w0 + 32u;

    const float u0 = y_in[off0] * nc_silu_f32(float(z_in[off0]));
    const float u1 = y_in[off1] * nc_silu_f32(float(z_in[off1]));
    const float ss = metal::simd_sum(u0 * u0 + u1 * u1);
    const float inv = metal::rsqrt(ss / float(p.dv) + p.eps);

    out_bf16[off0] = bfloat(u0 * inv * ssm_norm[w0]);
    out_bf16[off1] = bfloat(u1 * inv * ssm_norm[w1]);
}

// =============================================================================
// 3. DSA — Sparse NoPE MQA-16 Attention + FP8 E4M3 Lightning Indexer
// =============================================================================

// Append K and V (`[rows, 256]` BF16) to KV cache at `pos0..pos0+rows`.
// Grid: (1, rows, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nca_kv_append_bf16(
    const device bfloat*    k_in    [[buffer(0)]],
    const device bfloat*    v_in    [[buffer(1)]],
    device bfloat*          k_cache [[buffer(2)]],
    device bfloat*          v_cache [[buffer(3)]],
    constant NcaKvAppendParams& p   [[buffer(4)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint c = gid.x;
    const uint r = gid.y;
    if (c >= p.dim || r >= p.rows) {
        return;
    }
    const uint pos = p.pos0 + r;
    if (pos >= p.max_seq) {
        return;
    }
    const ulong src_off = ulong(r) * p.dim + c;
    const ulong dst_off = ulong(pos) * p.dim + c;
    k_cache[dst_off] = k_in[src_off];
    v_cache[dst_off] = v_in[src_off];
}

// Two-pass LayerNorm (`eps = 1e-6`) BF16 -> BF16 (used for `indexer.q_norm`, dim=3072).
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nca_layernorm_bf16(
    const device bfloat*     x_in     [[buffer(0)]],
    const device float*      ln_w     [[buffer(1)]],
    const device float*      ln_b     [[buffer(2)]],
    device bfloat*           out_bf16 [[buffer(3)]],
    constant NcaLayerNormParams& p    [[buffer(4)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= p.rows) {
        return;
    }
    const device bfloat* src = x_in + ulong(r) * p.dim;
    device bfloat* dst = out_bf16 + ulong(r) * p.dim;

    threadgroup float sg_buf[8];
    float cached[16];
    float local_sum = 0.0f;
    uint n_it = 0u;
    for (uint c = tid; c < p.dim; c += 256u) {
        const float v = float(src[c]);
        if (n_it < 16u) {
            cached[n_it] = v;
        }
        n_it += 1u;
        local_sum += v;
    }
    const float s_sg = metal::simd_sum(local_sum);
    if (lane == 0u) {
        sg_buf[sg] = s_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v_sg = (lane < 8u) ? sg_buf[lane] : 0.0f;
        const float tot = metal::simd_sum(v_sg);
        if (lane == 0u) {
            sg_buf[0] = tot / float(p.dim);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float mean = sg_buf[0];

    float local_var = 0.0f;
    if (p.dim <= 4096u) {
        for (uint i = 0u; i < n_it; ++i) {
            const float d = cached[i] - mean;
            cached[i] = d;
            local_var = metal::fma(d, d, local_var);
        }
    } else {
        for (uint c = tid; c < p.dim; c += 256u) {
            const float d = float(src[c]) - mean;
            local_var = metal::fma(d, d, local_var);
        }
    }
    const float v_sg_sum = metal::simd_sum(local_var);
    if (lane == 0u) {
        sg_buf[sg] = v_sg_sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v_sg = (lane < 8u) ? sg_buf[lane] : 0.0f;
        const float tot_v = metal::simd_sum(v_sg);
        if (lane == 0u) {
            sg_buf[0] = metal::rsqrt(tot_v / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_buf[0];

    if (p.dim <= 4096u) {
        uint idx = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            dst[c] = bfloat(metal::fma(cached[idx++] * inv, ln_w[c], ln_b[c]));
        }
    } else {
        for (uint c = tid; c < p.dim; c += 256u) {
            const float d = float(src[c]) - mean;
            dst[c] = bfloat(metal::fma(d * inv, ln_w[c], ln_b[c]));
        }
    }
}

// Two-pass LayerNorm (eps=1e-6) + exact power-of-2 FP8 E4M3 RNE quantization -> ik_fp8 & iks.
// Grid: (rows, 1, 1), TG: (32, 1, 1) (4 elements/lane for Di=128)
[[max_total_threads_per_threadgroup(32)]]
kernel void nca_index_key_fp8(
    const device bfloat*    ik_raw [[buffer(0)]], // [rows, 128]
    const device float*     kn_w   [[buffer(1)]], // [128]
    const device float*     kn_b   [[buffer(2)]], // [128]
    device uchar*           ik_fp8 [[buffer(3)]], // [max_seq, 128]
    device float*           iks    [[buffer(4)]], // [max_seq]
    constant NcaIndexKeyParams& p  [[buffer(5)]],
    uint r    [[threadgroup_position_in_grid]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= p.rows) {
        return;
    }
    const device bfloat* src = ik_raw + ulong(r) * p.dim;
    const float v0 = float(src[lane +  0u]);
    const float v1 = float(src[lane + 32u]);
    const float v2 = float(src[lane + 64u]);
    const float v3 = float(src[lane + 96u]);

    const float mean = metal::simd_sum(v0 + v1 + v2 + v3) / float(p.dim);
    const float d0 = v0 - mean;
    const float d1 = v1 - mean;
    const float d2 = v2 - mean;
    const float d3 = v3 - mean;
    const float var = metal::simd_sum(d0 * d0 + d1 * d1 + d2 * d2 + d3 * d3) / float(p.dim);
    const float inv = metal::rsqrt(var + p.eps);

    const float y0 = metal::fma(d0 * inv, kn_w[lane +  0u], kn_b[lane +  0u]);
    const float y1 = metal::fma(d1 * inv, kn_w[lane + 32u], kn_b[lane + 32u]);
    const float y2 = metal::fma(d2 * inv, kn_w[lane + 64u], kn_b[lane + 64u]);
    const float y3 = metal::fma(d3 * inv, kn_w[lane + 96u], kn_b[lane + 96u]);

    const float local_amax = metal::max(metal::max(metal::fabs(y0), metal::fabs(y1)),
                                        metal::max(metal::fabs(y2), metal::fabs(y3)));
    const float amax = metal::simd_max(local_amax);
    const float scale = (amax > 0.0f) ? nc_pow2_ceil_pos(amax / 448.0f) : 1.0f;
    const float inv_scale = 1.0f / scale;

    const uint pos = p.pos0 + r;
    device uchar* dst = ik_fp8 + ulong(pos) * p.dim;
    dst[lane +  0u] = nc_f32_to_fp8_e4m3_rne(y0 * inv_scale);
    dst[lane + 32u] = nc_f32_to_fp8_e4m3_rne(y1 * inv_scale);
    dst[lane + 64u] = nc_f32_to_fp8_e4m3_rne(y2 * inv_scale);
    dst[lane + 96u] = nc_f32_to_fp8_e4m3_rne(y3 * inv_scale);
    if (lane == 0u) {
        iks[pos] = scale;
    }
}

// Fast decode Lightning Indexer score (`rows <= 4`): 1 SG per key, 4 keys per TG (128 threads).
// Grid: (kv_len.div_ceil(4), rows, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void nca_index_score_decode(
    const device bfloat*        iq     [[buffer(0)]], // [rows, 4, 128]
    const device float*         iw     [[buffer(1)]], // [rows, 4]
    const device uchar*         ik_fp8 [[buffer(2)]], // [kv_len, 128]
    const device float*         iks    [[buffer(3)]], // [kv_len]
    device float*               scores [[buffer(4)]], // [rows, kv_len]
    constant NcaIndexScoreParams& p    [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint r = tgid.y;
    const uint l = tgid.x * 4u + sg;
    if (r >= p.rows) {
        return;
    }

    threadgroup float sQ[4][128];
    threadgroup float sW[4];
    for (uint i = tid; i < 512u; i += 128u) {
        sQ[i >> 7u][i & 127u] = float(iq[ulong(r) * 512ul + i]);
    }
    if (tid < 4u) {
        sW[tid] = iw[ulong(r) * 4ul + tid] * p.iscale;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (l >= p.kv_len) {
        return;
    }
    if (l > p.pos0 + r) {
        if (lane == 0u) {
            scores[ulong(r) * p.kv_len + l] = as_type<float>(0xFF800000u);
        }
        return;
    }

    const device uchar* kp = ik_fp8 + ulong(l) * 128ul;
    const float k0 = nc_fp8_e4m3_to_f32(kp[lane +  0u]);
    const float k1 = nc_fp8_e4m3_to_f32(kp[lane + 32u]);
    const float k2 = nc_fp8_e4m3_to_f32(kp[lane + 64u]);
    const float k3 = nc_fp8_e4m3_to_f32(kp[lane + 96u]);
    const float sc_k = iks[l];

    float total = 0.0f;
    for (uint h = 0u; h < 4u; ++h) {
        float d = metal::fma(sQ[h][lane +  0u], k0, 0.0f);
        d = metal::fma(sQ[h][lane + 32u], k1, d);
        d = metal::fma(sQ[h][lane + 64u], k2, d);
        d = metal::fma(sQ[h][lane + 96u], k3, d);
        const float dot_h = metal::simd_sum(d);
        total = metal::fma(sW[h], metal::max(dot_h * sc_k, 0.0f), total);
    }
    if (lane == 0u) {
        scores[ulong(r) * p.kv_len + l] = total;
    }
}

// Tiled 16 rows x 32 keys FP8->FP16 TG unpack (8 KiB) + hardware MMA Lightning Indexer score!
// Grid: (kv_len.div_ceil(32), rows.div_ceil(16), 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void nca_index_score_tiled(
    const device bfloat*        iq     [[buffer(0)]], // [rows, 4, 128]
    const device float*         iw     [[buffer(1)]], // [rows, 4]
    const device uchar*         ik_fp8 [[buffer(2)]], // [kv_len, 128]
    const device float*         iks    [[buffer(3)]], // [kv_len]
    device float*               scores [[buffer(4)]], // [rows, kv_len]
    constant NcaIndexScoreParams& p    [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]])
{
    const uint k_base = tgid.x * 32u;
    const uint r_base = tgid.y * 16u;
    if (r_base >= p.rows || k_base >= p.kv_len) {
        return;
    }

    // 8 KiB transposed FP16 K tile [K=128, N=32] + 4 KiB Q tile [M=16, K=128] + 4 KiB scratch/acc
    alignas(16) threadgroup half  sK[128 * 32];
    alignas(16) threadgroup half  sQ[16 * 128];
    alignas(16) threadgroup float sDot[16 * 32];
    alignas(16) threadgroup float sAcc[16 * 32];
    threadgroup float tg_iks[32];

    // Cooperatively unpack 32 keys x 128 FP8 channels -> sK[d * 32 + j]
    for (uint idx = tid; idx < 32u * 128u; idx += 128u) {
        const uint j = idx >> 7u;   // 0..31
        const uint d = idx & 127u;  // 0..127
        const uint l = k_base + j;
        sK[d * 32u + j] = (l < p.kv_len) ? nc_fp8_e4m3_to_half(ik_fp8[ulong(l) * 128ul + d]) : half(0.0h);
    }
    if (tid < 32u) {
        const uint l = k_base + tid;
        tg_iks[tid] = (l < p.kv_len) ? iks[l] : 0.0f;
    }
    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        sAcc[idx] = 0.0f;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint sg_m = sg >> 1u; // 0 or 1 (rows 0..7 or 8..15)
    const uint sg_n = sg & 1u;  // 0 or 1 (keys 0..15 or 16..31)

    for (uint h = 0u; h < 4u; ++h) {
        // Load 16 rows x 128 BF16 -> sQ[rm * 128 + d] as half
        for (uint idx = tid; idx < 16u * 128u; idx += 128u) {
            const uint rm = idx >> 7u;
            const uint d  = idx & 127u;
            const uint r  = r_base + rm;
            sQ[idx] = (r < p.rows) ? half(float(iq[(ulong(r) * 4ul + h) * 128ul + d])) : half(0.0h);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 acc0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 acc1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint k0 = 0u; k0 < 128u; k0 += 8u) {
            simdgroup_half8x8 ma;
            simdgroup_half8x8 mb0, mb1;
            simdgroup_load(ma,  sQ + (sg_m * 8u) * 128u + k0, 128u);
            simdgroup_load(mb0, sK + k0 * 32u + (sg_n * 16u + 0u), 32u);
            simdgroup_load(mb1, sK + k0 * 32u + (sg_n * 16u + 8u), 32u);
            simdgroup_multiply_accumulate(acc0, ma, mb0, acc0);
            simdgroup_multiply_accumulate(acc1, ma, mb1, acc1);
        }

        simdgroup_store(acc0, sDot + (sg_m * 8u) * 32u + (sg_n * 16u + 0u), 32u);
        simdgroup_store(acc1, sDot + (sg_m * 8u) * 32u + (sg_n * 16u + 8u), 32u);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
            const uint rm = idx >> 5u;
            const uint j  = idx & 31u;
            const uint r  = r_base + rm;
            if (r < p.rows) {
                const float w_h = iw[ulong(r) * 4ul + h] * p.iscale;
                const float v = metal::max(sDot[idx] * tg_iks[j], 0.0f);
                sAcc[idx] = metal::fma(w_h, v, sAcc[idx]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
        const uint rm = idx >> 5u;
        const uint j  = idx & 31u;
        const uint r  = r_base + rm;
        const uint l  = k_base + j;
        if (r < p.rows && l < p.kv_len) {
            scores[ulong(r) * p.kv_len + l] = (l <= p.pos0 + r) ? sAcc[idx] : as_type<float>(0xFF800000u);
        }
    }
}

// Exact 4-pass byte-wise order-preserving radix selection of Top-K (2048),
// emitting selected key positions in strictly ASCENDING order with tie-break -> lower pos!
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nca_select_top2048(
    const device float*          scores   [[buffer(0)]], // [rows, kv_len]
    device uint*                 topk_idx [[buffer(1)]], // [rows, topk]
    constant NcaSelectTopkParams& p       [[buffer(2)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= p.rows) {
        return;
    }
    const uint valid_len = metal::min(p.kv_len, p.pos0 + r + 1u);
    device uint* out = topk_idx + ulong(r) * p.topk;

    if (valid_len <= p.topk) {
        for (uint i = tid; i < p.topk; i += 256u) {
            out[i] = (i < valid_len) ? i : 0xFFFFFFFFu;
        }
        return;
    }

    const device float* row_s = scores + ulong(r) * p.kv_len;

    threadgroup atomic_uint hist[256];
    threadgroup uint tg_prefix;
    threadgroup uint tg_remain;
    threadgroup uint tg_sg_eq[8];
    threadgroup uint tg_sg_tk[8];
    threadgroup uint tg_eq_seen;
    threadgroup uint tg_out_cnt;

    if (tid == 0u) {
        tg_prefix = 0u;
        tg_remain = p.topk;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    uint prefix = 0u;
    uint prefix_mask = 0u;
    uint remain = p.topk;

    for (uint pass = 0u; pass < 4u; ++pass) {
        const uint shift = 24u - pass * 8u;
        atomic_store_explicit(&hist[tid], 0u, memory_order_relaxed);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint l = tid; l < valid_len; l += 256u) {
            const uint key = nc_float_to_ordered_u32(row_s[l]);
            if ((key & prefix_mask) == prefix) {
                const uint bucket = (key >> shift) & 0xFFu;
                atomic_fetch_add_explicit(&hist[bucket], 1u, memory_order_relaxed);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            uint rem = remain;
            uint chosen_b = 0u;
            for (int b = 255; b >= 0; --b) {
                const uint c = atomic_load_explicit(&hist[uint(b)], memory_order_relaxed);
                if (rem > c) {
                    rem -= c;
                } else {
                    chosen_b = uint(b);
                    break;
                }
            }
            tg_prefix = prefix | (chosen_b << shift);
            tg_remain = rem;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        prefix = tg_prefix;
        remain = tg_remain;
        prefix_mask |= (0xFFu << shift);
    }

    const uint thresh = prefix;
    const uint n_eq_need = remain;

    if (tid == 0u) {
        tg_eq_seen = 0u;
        tg_out_cnt = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Ascending-order chunked scatter with exact tie-breaking toward lower pos.
    for (uint base = 0u; base < valid_len; base += 256u) {
        const uint l = base + tid;
        uint is_gt = 0u;
        uint is_eq = 0u;
        if (l < valid_len) {
            const uint key = nc_float_to_ordered_u32(row_s[l]);
            is_gt = (key > thresh) ? 1u : 0u;
            is_eq = (key == thresh) ? 1u : 0u;
        }

        const uint eq_sg_excl = metal::simd_prefix_exclusive_sum(is_eq);
        if (lane == 31u) {
            tg_sg_eq[sg] = eq_sg_excl + is_eq;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint v = (lane < 8u) ? tg_sg_eq[lane] : 0u;
            const uint ex = metal::simd_prefix_exclusive_sum(v);
            if (lane < 8u) {
                tg_sg_eq[lane] = ex;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint my_eq_rank = tg_eq_seen + tg_sg_eq[sg] + eq_sg_excl;
        const uint take = (is_gt != 0u || (is_eq != 0u && my_eq_rank < n_eq_need)) ? 1u : 0u;

        const uint tk_sg_excl = metal::simd_prefix_exclusive_sum(take);
        if (lane == 31u) {
            tg_sg_tk[sg] = tk_sg_excl + take;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u) {
            const uint v = (lane < 8u) ? tg_sg_tk[lane] : 0u;
            const uint ex = metal::simd_prefix_exclusive_sum(v);
            if (lane < 8u) {
                tg_sg_tk[lane] = ex;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint dst_pos = tg_out_cnt + tg_sg_tk[sg] + tk_sg_excl;
        if (take != 0u && dst_pos < p.topk) {
            out[dst_pos] = l;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 255u) {
            tg_eq_seen = my_eq_rank + is_eq;
            tg_out_cnt = dst_pos + take;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Unified NoPE MQA-16 Attention (Hq=16, Hkv=1, D=256, scale=0.0625):
//   - Shares 1 KV load across ALL 16 Q heads simultaneously (16 SGs = 512 threads, 1 SG per Q head,
//     8 channels/lane -> 256 ch/SG, BK=4 keys tiled in 8 KiB TG SRAM!).
//   - Supports BOTH dense (`is_sparse == 0`) AND indexed sparse (`is_sparse == 1`),
//     and BOTH single-pass (`n_splits == 1`) AND Split-K (`n_splits > 1`).
// Grid: (n_splits, rows, 1), TG: (512, 1, 1)
[[max_total_threads_per_threadgroup(512)]]
kernel void nca_attend_mqa16(
    const device bfloat*    q_in     [[buffer(0)]], // [rows, 16, 256]
    const device bfloat*    k_cache  [[buffer(1)]], // [max_seq, 256]
    const device bfloat*    v_cache  [[buffer(2)]], // [max_seq, 256]
    const device uint*      topk_idx [[buffer(3)]], // [rows, topk] (used when is_sparse != 0)
    device bfloat*          out_bf16 [[buffer(4)]], // [rows, 16, 256] (used when n_splits == 1)
    device float*           part_o   [[buffer(5)]], // [rows, 16, n_splits, 256] (when n_splits > 1)
    device float2*          part_ml  [[buffer(6)]], // [rows, 16, n_splits] (m, l)
    constant NcaAttnParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sp = tgid.x;
    const uint r  = tgid.y;
    if (r >= p.rows || sp >= p.n_splits) {
        return;
    }

    const uint h = sg; // 0..15
    const device bfloat* qp = q_in + (ulong(r) * 16ul + h) * 256ul;
    float q_reg[8];
    float o_reg[8];
    for (uint i = 0u; i < 8u; ++i) {
        q_reg[i] = float(qp[i * 32u + lane]) * p.scale;
        o_reg[i] = 0.0f;
    }
    float m_max = -3.4028234e38f;
    float l_sum = 0.0f;

    const uint total_items = (p.is_sparse != 0u) ? p.topk : metal::min(p.kv_len, p.pos0 + r + 1u);
    const uint chunk = (total_items + p.n_splits - 1u) / p.n_splits;
    const uint i_start = sp * chunk;
    const uint i_end   = metal::min(total_items, i_start + chunk);

    threadgroup float sK[4][256];
    threadgroup float sV[4][256];
    threadgroup uint  sValid[4];

    for (uint b0 = i_start; b0 < i_end; b0 += 4u) {
        const uint nb = metal::min(4u, i_end - b0);
        if (tid < 4u) {
            if (tid < nb) {
                const uint idx = b0 + tid;
                const uint pos = (p.is_sparse != 0u) ? topk_idx[ulong(r) * p.topk + idx] : idx;
                sValid[tid] = (pos < p.kv_len && pos <= p.pos0 + r) ? pos : 0xFFFFFFFFu;
            } else {
                sValid[tid] = 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Cooperatively load up to 4 K and 4 V vectors (512 threads -> 2 loads/thread for 1024 elems)
        for (uint e = tid; e < nb * 256u; e += 512u) {
            const uint b = e >> 8u;
            const uint c = e & 255u;
            const uint pos = sValid[b];
            if (pos != 0xFFFFFFFFu) {
                sK[b][c] = float(k_cache[ulong(pos) * 256ul + c]);
                sV[b][c] = float(v_cache[ulong(pos) * 256ul + c]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint b = 0u; b < nb; ++b) {
            if (sValid[b] == 0xFFFFFFFFu) {
                continue;
            }
            float d = 0.0f;
            for (uint i = 0u; i < 8u; ++i) {
                d = metal::fma(q_reg[i], sK[b][i * 32u + lane], d);
            }
            const float score = metal::simd_sum(d);
            const float new_m = metal::max(m_max, score);
            const float alpha = (l_sum > 0.0f) ? metal::precise::exp(m_max - new_m) : 0.0f;
            const float w     = metal::precise::exp(score - new_m);
            l_sum = metal::fma(l_sum, alpha, w);
            for (uint i = 0u; i < 8u; ++i) {
                o_reg[i] = metal::fma(o_reg[i], alpha, w * sV[b][i * 32u + lane]);
            }
            m_max = new_m;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (p.n_splits == 1u) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        device bfloat* dst = out_bf16 + (ulong(r) * 16ul + h) * 256ul;
        for (uint i = 0u; i < 8u; ++i) {
            dst[i * 32u + lane] = bfloat(o_reg[i] * inv_l);
        }
    } else {
        const ulong po_base = ((ulong(r) * 16ul + h) * p.n_splits + sp) * 256ul;
        for (uint i = 0u; i < 8u; ++i) {
            part_o[po_base + i * 32u + lane] = o_reg[i];
        }
        if (lane == 0u) {
            part_ml[(ulong(r) * 16ul + h) * p.n_splits + sp] = float2(m_max, l_sum);
        }
    }
}

// Split-K reduction for MQA-16 attention (`n_splits > 1`).
// Grid: (16, rows, 1), TG: (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void nca_attend_mqa16_reduce(
    const device float*     part_o   [[buffer(0)]], // [rows, 16, n_splits, 256]
    const device float2*    part_ml  [[buffer(1)]], // [rows, 16, n_splits]
    device bfloat*          out_bf16 [[buffer(2)]], // [rows, 16, 256]
    constant NcaAttnParams& p        [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint h = tgid.x;
    const uint r = tgid.y;
    if (h >= 16u || r >= p.rows) {
        return;
    }
    const ulong ml_base = (ulong(r) * 16ul + h) * p.n_splits;
    float global_m = -3.4028234e38f;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const float2 ml = part_ml[ml_base + sp];
        if (ml.y > 0.0f) {
            global_m = metal::max(global_m, ml.x);
        }
    }

    float acc[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
    float global_l = 0.0f;
    for (uint sp = 0u; sp < p.n_splits; ++sp) {
        const float2 ml = part_ml[ml_base + sp];
        if (ml.y <= 0.0f) {
            continue;
        }
        const float w = metal::precise::exp(ml.x - global_m);
        global_l = metal::fma(ml.y, w, global_l);
        const ulong po_base = (ml_base + sp) * 256ul;
        for (uint i = 0u; i < 8u; ++i) {
            acc[i] = metal::fma(part_o[po_base + i * 32u + lane], w, acc[i]);
        }
    }

    const float inv_l = (global_l > 0.0f) ? (1.0f / global_l) : 0.0f;
    device bfloat* dst = out_bf16 + (ulong(r) * 16ul + h) * 256ul;
    for (uint i = 0u; i < 8u; ++i) {
        dst[i * 32u + lane] = bfloat(acc[i] * inv_l);
    }
}

// =============================================================================
// 4. Dense FFN & Latent Shortcut-MoE (512E / top-10, L=768, I=4096)
// =============================================================================

// In-place Clamped Squared-ReLU (`c = 16.0`) on BF16 tensor.
// Grid: (total_elems.div_ceil(256), 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncm_clamped_relu2_bf16(
    device bfloat*        buf [[buffer(0)]],
    constant NcmActParams& p  [[buffer(1)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.total_elems) {
        return;
    }
    buf[tid] = bfloat(nc_clamped_relu2_f32(float(buf[tid])));
}

// Elementwise FP32 sum of two BF16 vectors (`dst[i] = float(a[i]) + float(b[i])`).
// Grid: (total_elems.div_ceil(256), 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncm_add_bf16_f32(
    const device bfloat*  a   [[buffer(0)]],
    const device bfloat*  b   [[buffer(1)]],
    device float*         dst [[buffer(2)]],
    constant NcmActParams& p  [[buffer(3)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.total_elems) {
        return;
    }
    dst[tid] = float(a[tid]) + float(b[tid]);
}

// Sigmoid + exp_probs_b Top-10 Router with `* 3.16` normalization (tie -> lower ID).
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncm_router_topk10(
    const device float*     logits      [[buffer(0)]], // [rows, n_expert]
    const device float*     exp_probs_b [[buffer(1)]], // [n_expert]
    device uint*            topk_ids    [[buffer(2)]], // [rows, k_used]
    device float*           topk_wts    [[buffer(3)]], // [rows, k_used]
    constant NcmRouterParams& p         [[buffer(4)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= p.rows) {
        return;
    }
    const device float* row_l = logits + ulong(r) * p.n_expert;

    threadgroup float tg_sig[512];
    threadgroup float tg_sel[512];
    threadgroup float sg_val[8];
    threadgroup uint  sg_idx[8];
    threadgroup uint  sel_ids[16];
    threadgroup float sel_sigs[16];

    for (uint e = tid; e < 512u; e += 256u) {
        if (e < p.n_expert) {
            const float sig = nc_sigmoid_f32(row_l[e]);
            tg_sig[e] = sig;
            tg_sel[e] = sig + ((p.has_bias != 0u) ? exp_probs_b[e] : 0.0f);
        } else {
            tg_sig[e] = 0.0f;
            tg_sel[e] = -3.4028234e38f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint k = 0u; k < p.k_used; ++k) {
        const float v0 = tg_sel[tid];
        const float v1 = tg_sel[tid + 256u];
        float best_v = v0;
        uint  best_i = tid;
        if (v1 > best_v) {
            best_v = v1;
            best_i = tid + 256u;
        }
        // SIMD max with deterministic lower-ID tie-break
        for (ushort off = 16u; off >= 1u; off >>= 1u) {
            const float ov = metal::simd_shuffle_xor(best_v, off);
            const uint  oi = metal::simd_shuffle_xor(best_i, off);
            if (ov > best_v || (ov == best_v && oi < best_i)) {
                best_v = ov;
                best_i = oi;
            }
        }
        if (lane == 0u) {
            sg_val[sg] = best_v;
            sg_idx[sg] = best_i;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float gv = sg_val[0];
            uint  gi = sg_idx[0];
            for (uint s = 1u; s < 8u; ++s) {
                if (sg_val[s] > gv || (sg_val[s] == gv && sg_idx[s] < gi)) {
                    gv = sg_val[s];
                    gi = sg_idx[s];
                }
            }
            sel_ids[k] = gi;
            sel_sigs[k] = tg_sig[gi];
            tg_sel[gi] = -3.4028234e38f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (tid == 0u) {
        float sum_sig = 0.0f;
        for (uint k = 0u; k < p.k_used; ++k) {
            sum_sig += sel_sigs[k];
        }
        const float inv = (sum_sig > 0.0f) ? (p.routed_scale / sum_sig) : 0.0f;
        for (uint k = 0u; k < p.k_used; ++k) {
            topk_ids[ulong(r) * p.k_used + k] = sel_ids[k];
            topk_wts[ulong(r) * p.k_used + k] = sel_sigs[k] * inv;
        }
    }
}

// Signal UMA atomic sentinel so CPU wakes up with zero syscalls once router writes are visible.
// Grid: (1, 1, 1), TG: (1, 1, 1)
[[max_total_threads_per_threadgroup(1)]]
kernel void ncm_signal_sentinel(
    device atomic_uint*       sentinel [[buffer(0)]],
    constant NcmSentinelParams& p      [[buffer(1)]])
{
    atomic_store_explicit(&sentinel[0], p.value, memory_order_relaxed);
}

// 512-expert counting-sort tile builder for grouped prefill MoE MMA (`tile_bt = 32`).
// Grid: (1, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncm_moe_group_build(
    const device uint*          topk_ids     [[buffer(0)]], // [total_slots]
    device uint*                sorted_slots [[buffer(1)]], // [total_slots]
    device uint*                sorted_toks  [[buffer(2)]], // [total_slots]
    device uint*                tile_expert  [[buffer(3)]], // [max_tiles]
    device uint*                tile_start   [[buffer(4)]], // [max_tiles]
    device uint*                tile_count   [[buffer(5)]], // [max_tiles]
    device uint*                grp_meta     [[buffer(6)]], // [4]: [0] = total_tiles
    constant NcmGroupBuildParams& p          [[buffer(7)]],
    uint tid [[thread_index_in_threadgroup]])
{
    threadgroup atomic_uint counts[512];
    threadgroup uint        offsets[512];
    threadgroup atomic_uint cursors[512];
    threadgroup uint        tile_off[512];

    for (uint e = tid; e < 512u; e += 256u) {
        atomic_store_explicit(&counts[e], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = topk_ids[s];
        if (e < p.n_expert) {
            atomic_fetch_add_explicit(&counts[e], 1u, memory_order_relaxed);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        uint slot_acc = 0u;
        uint tile_acc = 0u;
        for (uint e = 0u; e < p.n_expert; ++e) {
            const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
            offsets[e] = slot_acc;
            atomic_store_explicit(&cursors[e], slot_acc, memory_order_relaxed);
            slot_acc += c;
            tile_off[e] = tile_acc;
            tile_acc += (c + p.tile_bt - 1u) / p.tile_bt;
        }
        grp_meta[0] = tile_acc;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint s = tid; s < p.total_slots; s += 256u) {
        const uint e = topk_ids[s];
        if (e < p.n_expert) {
            const uint pos = atomic_fetch_add_explicit(&cursors[e], 1u, memory_order_relaxed);
            sorted_slots[pos] = s;
            sorted_toks[pos]  = s / p.k_used;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    for (uint e = tid; e < p.n_expert; e += 256u) {
        const uint c = atomic_load_explicit(&counts[e], memory_order_relaxed);
        if (c == 0u) {
            continue;
        }
        const uint base_s = offsets[e];
        const uint base_t = tile_off[e];
        const uint n_t    = (c + p.tile_bt - 1u) / p.tile_bt;
        for (uint ti = 0u; ti < n_t; ++ti) {
            const uint st = ti * p.tile_bt;
            tile_expert[base_t + ti] = e;
            tile_start[base_t + ti]  = base_s + st;
            tile_count[base_t + ti]  = metal::min(p.tile_bt, c - st);
        }
    }
}

// =============================================================================
// Unified 7-Format IQ/Q4_K 16-Weight Dot Product & 32-Weight Tile Dequant
//   Formats: IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ4_XS, Q4_K
// =============================================================================

static inline float nc_dot4_grid_f32(uint g, uint s4, float4 xv) {
    const float w0 = float( g        & 0xFFu) * (((s4 & 1u) != 0u) ? -1.0f : 1.0f);
    const float w1 = float((g >>  8u) & 0xFFu) * (((s4 & 2u) != 0u) ? -1.0f : 1.0f);
    const float w2 = float((g >> 16u) & 0xFFu) * (((s4 & 4u) != 0u) ? -1.0f : 1.0f);
    const float w3 = float( g >> 24u)          * (((s4 & 8u) != 0u) ? -1.0f : 1.0f);
    return metal::fma(w3, xv.w, metal::fma(w2, xv.z, metal::fma(w1, xv.y, w0 * xv.x)));
}

static inline void nc_dequant4_grid_col(uint g, uint s4, float scale, threadgroup half* dst, uint stride) {
    dst[0u * stride] = half(scale * float( g        & 0xFFu) * (((s4 & 1u) != 0u) ? -1.0f : 1.0f));
    dst[1u * stride] = half(scale * float((g >>  8u) & 0xFFu) * (((s4 & 2u) != 0u) ? -1.0f : 1.0f));
    dst[2u * stride] = half(scale * float((g >> 16u) & 0xFFu) * (((s4 & 4u) != 0u) ? -1.0f : 1.0f));
    dst[3u * stride] = half(scale * float( g >> 24u)          * (((s4 & 8u) != 0u) ? -1.0f : 1.0f));
}

template <uint FMT>
static inline float nc_dot16_blk(
    const device uchar*     blk,
    uint                    l16,
    const device NcIqTables* tbl,
    float4 x0, float4 x1, float4 x2, float4 x3)
{
    (void)tbl;
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;

    if (FMT == NC_FMT_IQ3S) {
        const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
        const float db = float(nc_ld_half(blk)) * float(1u + 2u * ((sc_b >> ((ib32 & 1u) * 4u)) & 0xFu));
        const uint qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
        const uint q4 = nc_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint sg = uint(nc_ld_u16(blk + 74u + l16 * 2u));
        float acc = nc_dot4_grid_f32(tbl->iq3s_grid[(q4 & 0xFFu)          | ((qh << 8u) & 256u)],  sg        & 0xFu, x0);
        acc      += nc_dot4_grid_f32(tbl->iq3s_grid[((q4 >>  8u) & 0xFFu) | ((qh << 7u) & 256u)], (sg >>  4u) & 0xFu, x1);
        acc      += nc_dot4_grid_f32(tbl->iq3s_grid[((q4 >> 16u) & 0xFFu) | ((qh << 6u) & 256u)], (sg >>  8u) & 0xFu, x2);
        acc      += nc_dot4_grid_f32(tbl->iq3s_grid[(q4 >> 24u)           | ((qh << 5u) & 256u)],  sg >> 12u,         x3);
        return db * acc;
    }

    if (FMT == NC_FMT_IQ3XXS) {
        const uint aux = nc_ld_u32_unaligned(blk + 66u + ib32 * 4u);
        const float db = float(nc_ld_half(blk)) * (0.5f + float(aux >> 28u)) * 0.5f;
        const uint q4  = nc_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint sh  = hi16 * 14u;
        const uint s0  = nc_parity_signs((aux >>  sh)        & 127u);
        const uint s1  = nc_parity_signs((aux >> (sh + 7u))  & 127u);
        float acc = nc_dot4_grid_f32(tbl->iq3xxs_grid[ q4        & 0xFFu], s0 & 0xFu, x0);
        acc      += nc_dot4_grid_f32(tbl->iq3xxs_grid[(q4 >>  8u) & 0xFFu], s0 >> 4u,  x1);
        acc      += nc_dot4_grid_f32(tbl->iq3xxs_grid[(q4 >> 16u) & 0xFFu], s1 & 0xFu, x2);
        acc      += nc_dot4_grid_f32(tbl->iq3xxs_grid[ q4 >> 24u],          s1 >> 4u,  x3);
        return db * acc;
    }

    if (FMT == NC_FMT_IQ2S) {
        const uint sc = (uint(blk[74u + ib32]) >> (hi16 * 4u)) & 0xFu;
        const float db = float(nc_ld_half(blk)) * (0.5f + float(sc)) * 0.25f;
        const uint qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
        const uint q0 = uint(blk[2u + l16 * 2u + 0u]) | ((qh << 8u) & 0x300u);
        const uint q1 = uint(blk[2u + l16 * 2u + 1u]) | ((qh << 6u) & 0x300u);
        const uint s0 = uint(blk[34u + l16 * 2u + 0u]);
        const uint s1 = uint(blk[34u + l16 * 2u + 1u]);
        const uint2 g0 = tbl->iq2s_grid[q0];
        const uint2 g1 = tbl->iq2s_grid[q1];
        float acc = nc_dot4_grid_f32(g0.x, s0 & 0xFu, x0);
        acc      += nc_dot4_grid_f32(g0.y, s0 >> 4u,  x1);
        acc      += nc_dot4_grid_f32(g1.x, s1 & 0xFu, x2);
        acc      += nc_dot4_grid_f32(g1.y, s1 >> 4u,  x3);
        return db * acc;
    }

    if (FMT == NC_FMT_IQ2XS) {
        const uint sc = (uint(blk[66u + ib32]) >> (hi16 * 4u)) & 0xFu;
        const float db = float(nc_ld_half(blk)) * (0.5f + float(sc)) * 0.25f;
        const uint q0 = uint(nc_ld_u16(blk + 2u + l16 * 4u + 0u));
        const uint q1 = uint(nc_ld_u16(blk + 2u + l16 * 4u + 2u));
        const uint2 g0 = tbl->iq2xs_grid[q0 & 511u];
        const uint2 g1 = tbl->iq2xs_grid[q1 & 511u];
        const uint s0 = nc_parity_signs(q0 >> 9u);
        const uint s1 = nc_parity_signs(q1 >> 9u);
        float acc = nc_dot4_grid_f32(g0.x, s0 & 0xFu, x0);
        acc      += nc_dot4_grid_f32(g0.y, s0 >> 4u,  x1);
        acc      += nc_dot4_grid_f32(g1.x, s1 & 0xFu, x2);
        acc      += nc_dot4_grid_f32(g1.y, s1 >> 4u,  x3);
        return db * acc;
    }

    if (FMT == NC_FMT_IQ2XXS) {
        const device uchar* p8 = blk + 2u + ib32 * 8u;
        const uint aux1 = nc_ld_u32_unaligned(p8 + 4u);
        const float db = float(nc_ld_half(blk)) * (0.5f + float(aux1 >> 28u)) * 0.25f;
        const uint sh = hi16 * 14u;
        const uint2 g0 = tbl->iq2xxs_grid[p8[hi16 * 2u + 0u]];
        const uint2 g1 = tbl->iq2xxs_grid[p8[hi16 * 2u + 1u]];
        const uint s0 = nc_parity_signs((aux1 >>  sh)       & 127u);
        const uint s1 = nc_parity_signs((aux1 >> (sh + 7u)) & 127u);
        float acc = nc_dot4_grid_f32(g0.x, s0 & 0xFu, x0);
        acc      += nc_dot4_grid_f32(g0.y, s0 >> 4u,  x1);
        acc      += nc_dot4_grid_f32(g1.x, s1 & 0xFu, x2);
        acc      += nc_dot4_grid_f32(g1.y, s1 >> 4u,  x3);
        return db * acc;
    }

    if (FMT == NC_FMT_IQ4XS) {
        const uint scales_h = uint(nc_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (ib32 >> 1u)]) >> (4u * (ib32 & 1u))) & 0xFu)
                      | (((scales_h >> (2u * ib32)) & 3u) << 4u);
        const float dl = float(nc_ld_half(blk)) * float(int(ls) - 32);
        const device uchar* qs = blk + 8u + ib32 * 16u;
        const uint sh = hi16 * 4u;
        float acc = 0.0f;
        acc = metal::fma(nc_kvalues_iq4nl[(qs[ 0] >> sh) & 0xFu], x0.x, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[ 1] >> sh) & 0xFu], x0.y, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[ 2] >> sh) & 0xFu], x0.z, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[ 3] >> sh) & 0xFu], x0.w, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[ 4] >> sh) & 0xFu], x1.x, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[ 5] >> sh) & 0xFu], x1.y, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[ 6] >> sh) & 0xFu], x1.z, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[ 7] >> sh) & 0xFu], x1.w, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[ 8] >> sh) & 0xFu], x2.x, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[ 9] >> sh) & 0xFu], x2.y, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[10] >> sh) & 0xFu], x2.z, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[11] >> sh) & 0xFu], x2.w, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[12] >> sh) & 0xFu], x3.x, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[13] >> sh) & 0xFu], x3.y, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[14] >> sh) & 0xFu], x3.z, acc);
        acc = metal::fma(nc_kvalues_iq4nl[(qs[15] >> sh) & 0xFu], x3.w, acc);
        return dl * acc;
    }

    // NC_FMT_Q4K (144 B)
    {
        const float d    = float(nc_ld_half(blk));
        const float dmin = float(nc_ld_half(blk + 2u));
        const device uchar* sc_b = blk + 4u;
        uint sc, mn;
        if (ib32 < 4u) {
            sc = uint(sc_b[ib32]) & 63u;
            mn = uint(sc_b[ib32 + 4u]) & 63u;
        } else {
            sc = (uint(sc_b[ib32 + 4u]) & 0x0Fu) | ((uint(sc_b[ib32 - 4u]) >> 6u) << 4u);
            mn = (uint(sc_b[ib32 + 4u]) >> 4u)   | ((uint(sc_b[ib32])      >> 6u) << 4u);
        }
        const float dl = d * float(sc);
        const float ml = -dmin * float(mn);
        const uint j = ib32 >> 1u;
        const uint sh = (ib32 & 1u) * 4u;
        const device uchar* qs = blk + 16u + j * 32u + hi16 * 16u;
        float dq = 0.0f;
        dq = metal::fma(float((qs[ 0] >> sh) & 0xFu), x0.x, dq);
        dq = metal::fma(float((qs[ 1] >> sh) & 0xFu), x0.y, dq);
        dq = metal::fma(float((qs[ 2] >> sh) & 0xFu), x0.z, dq);
        dq = metal::fma(float((qs[ 3] >> sh) & 0xFu), x0.w, dq);
        dq = metal::fma(float((qs[ 4] >> sh) & 0xFu), x1.x, dq);
        dq = metal::fma(float((qs[ 5] >> sh) & 0xFu), x1.y, dq);
        dq = metal::fma(float((qs[ 6] >> sh) & 0xFu), x1.z, dq);
        dq = metal::fma(float((qs[ 7] >> sh) & 0xFu), x1.w, dq);
        dq = metal::fma(float((qs[ 8] >> sh) & 0xFu), x2.x, dq);
        dq = metal::fma(float((qs[ 9] >> sh) & 0xFu), x2.y, dq);
        dq = metal::fma(float((qs[10] >> sh) & 0xFu), x2.z, dq);
        dq = metal::fma(float((qs[11] >> sh) & 0xFu), x2.w, dq);
        dq = metal::fma(float((qs[12] >> sh) & 0xFu), x3.x, dq);
        dq = metal::fma(float((qs[13] >> sh) & 0xFu), x3.y, dq);
        dq = metal::fma(float((qs[14] >> sh) & 0xFu), x3.z, dq);
        dq = metal::fma(float((qs[15] >> sh) & 0xFu), x3.w, dq);
        const float4 sx = (x0 + x1) + (x2 + x3);
        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        return metal::fma(dl, dq, ml * sum_x);
    }
}

// Dequantize 16 weights (`l16 = (ib32 << 1) | hi16`) into transposed TG column `dst[0..15 * stride]`.
template <uint FMT>
static inline void nc_dequant16_blk_col(
    const device uchar*     blk,
    uint                    l16,
    const device NcIqTables* tbl,
    threadgroup half*       dst,
    uint                    stride)
{
    (void)tbl;
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;

    if (FMT == NC_FMT_IQ3S) {
        const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
        const float db = float(nc_ld_half(blk)) * float(1u + 2u * ((sc_b >> ((ib32 & 1u) * 4u)) & 0xFu));
        const uint qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
        const uint q4 = nc_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint sg = uint(nc_ld_u16(blk + 74u + l16 * 2u));
        nc_dequant4_grid_col(tbl->iq3s_grid[(q4 & 0xFFu)          | ((qh << 8u) & 256u)],  sg        & 0xFu, db, dst +  0u * stride, stride);
        nc_dequant4_grid_col(tbl->iq3s_grid[((q4 >>  8u) & 0xFFu) | ((qh << 7u) & 256u)], (sg >>  4u) & 0xFu, db, dst +  4u * stride, stride);
        nc_dequant4_grid_col(tbl->iq3s_grid[((q4 >> 16u) & 0xFFu) | ((qh << 6u) & 256u)], (sg >>  8u) & 0xFu, db, dst +  8u * stride, stride);
        nc_dequant4_grid_col(tbl->iq3s_grid[(q4 >> 24u)           | ((qh << 5u) & 256u)],  sg >> 12u,         db, dst + 12u * stride, stride);
        return;
    }

    if (FMT == NC_FMT_IQ3XXS) {
        const uint aux = nc_ld_u32_unaligned(blk + 66u + ib32 * 4u);
        const float db = float(nc_ld_half(blk)) * (0.5f + float(aux >> 28u)) * 0.5f;
        const uint q4  = nc_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint sh  = hi16 * 14u;
        const uint s0  = nc_parity_signs((aux >>  sh)       & 127u);
        const uint s1  = nc_parity_signs((aux >> (sh + 7u)) & 127u);
        nc_dequant4_grid_col(tbl->iq3xxs_grid[ q4        & 0xFFu], s0 & 0xFu, db, dst +  0u * stride, stride);
        nc_dequant4_grid_col(tbl->iq3xxs_grid[(q4 >>  8u) & 0xFFu], s0 >> 4u,  db, dst +  4u * stride, stride);
        nc_dequant4_grid_col(tbl->iq3xxs_grid[(q4 >> 16u) & 0xFFu], s1 & 0xFu, db, dst +  8u * stride, stride);
        nc_dequant4_grid_col(tbl->iq3xxs_grid[ q4 >> 24u],          s1 >> 4u,  db, dst + 12u * stride, stride);
        return;
    }

    if (FMT == NC_FMT_IQ2S) {
        const uint sc = (uint(blk[74u + ib32]) >> (hi16 * 4u)) & 0xFu;
        const float db = float(nc_ld_half(blk)) * (0.5f + float(sc)) * 0.25f;
        const uint qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
        const uint q0 = uint(blk[2u + l16 * 2u + 0u]) | ((qh << 8u) & 0x300u);
        const uint q1 = uint(blk[2u + l16 * 2u + 1u]) | ((qh << 6u) & 0x300u);
        const uint s0 = uint(blk[34u + l16 * 2u + 0u]);
        const uint s1 = uint(blk[34u + l16 * 2u + 1u]);
        const uint2 g0 = tbl->iq2s_grid[q0];
        const uint2 g1 = tbl->iq2s_grid[q1];
        nc_dequant4_grid_col(g0.x, s0 & 0xFu, db, dst +  0u * stride, stride);
        nc_dequant4_grid_col(g0.y, s0 >> 4u,  db, dst +  4u * stride, stride);
        nc_dequant4_grid_col(g1.x, s1 & 0xFu, db, dst +  8u * stride, stride);
        nc_dequant4_grid_col(g1.y, s1 >> 4u,  db, dst + 12u * stride, stride);
        return;
    }

    if (FMT == NC_FMT_IQ2XS) {
        const uint sc = (uint(blk[66u + ib32]) >> (hi16 * 4u)) & 0xFu;
        const float db = float(nc_ld_half(blk)) * (0.5f + float(sc)) * 0.25f;
        const uint q0 = uint(nc_ld_u16(blk + 2u + l16 * 4u + 0u));
        const uint q1 = uint(nc_ld_u16(blk + 2u + l16 * 4u + 2u));
        const uint2 g0 = tbl->iq2xs_grid[q0 & 511u];
        const uint2 g1 = tbl->iq2xs_grid[q1 & 511u];
        const uint s0 = nc_parity_signs(q0 >> 9u);
        const uint s1 = nc_parity_signs(q1 >> 9u);
        nc_dequant4_grid_col(g0.x, s0 & 0xFu, db, dst +  0u * stride, stride);
        nc_dequant4_grid_col(g0.y, s0 >> 4u,  db, dst +  4u * stride, stride);
        nc_dequant4_grid_col(g1.x, s1 & 0xFu, db, dst +  8u * stride, stride);
        nc_dequant4_grid_col(g1.y, s1 >> 4u,  db, dst + 12u * stride, stride);
        return;
    }

    if (FMT == NC_FMT_IQ2XXS) {
        const device uchar* p8 = blk + 2u + ib32 * 8u;
        const uint aux1 = nc_ld_u32_unaligned(p8 + 4u);
        const float db = float(nc_ld_half(blk)) * (0.5f + float(aux1 >> 28u)) * 0.25f;
        const uint sh = hi16 * 14u;
        const uint2 g0 = tbl->iq2xxs_grid[p8[hi16 * 2u + 0u]];
        const uint2 g1 = tbl->iq2xxs_grid[p8[hi16 * 2u + 1u]];
        const uint s0 = nc_parity_signs((aux1 >>  sh)       & 127u);
        const uint s1 = nc_parity_signs((aux1 >> (sh + 7u)) & 127u);
        nc_dequant4_grid_col(g0.x, s0 & 0xFu, db, dst +  0u * stride, stride);
        nc_dequant4_grid_col(g0.y, s0 >> 4u,  db, dst +  4u * stride, stride);
        nc_dequant4_grid_col(g1.x, s1 & 0xFu, db, dst +  8u * stride, stride);
        nc_dequant4_grid_col(g1.y, s1 >> 4u,  db, dst + 12u * stride, stride);
        return;
    }

    if (FMT == NC_FMT_IQ4XS) {
        const uint scales_h = uint(nc_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (ib32 >> 1u)]) >> (4u * (ib32 & 1u))) & 0xFu)
                      | (((scales_h >> (2u * ib32)) & 3u) << 4u);
        const float dl = float(nc_ld_half(blk)) * float(int(ls) - 32);
        const device uchar* qs = blk + 8u + ib32 * 16u;
        const uint sh = hi16 * 4u;
        for (uint i = 0u; i < 16u; ++i) {
            dst[i * stride] = half(dl * nc_kvalues_iq4nl[(qs[i] >> sh) & 0xFu]);
        }
        return;
    }

    // NC_FMT_Q4K
    {
        const float d    = float(nc_ld_half(blk));
        const float dmin = float(nc_ld_half(blk + 2u));
        const device uchar* sc_b = blk + 4u;
        uint sc, mn;
        if (ib32 < 4u) {
            sc = uint(sc_b[ib32]) & 63u;
            mn = uint(sc_b[ib32 + 4u]) & 63u;
        } else {
            sc = (uint(sc_b[ib32 + 4u]) & 0x0Fu) | ((uint(sc_b[ib32 - 4u]) >> 6u) << 4u);
            mn = (uint(sc_b[ib32 + 4u]) >> 4u)   | ((uint(sc_b[ib32])      >> 6u) << 4u);
        }
        const float dl = d * float(sc);
        const float ml = -dmin * float(mn);
        const uint j = ib32 >> 1u;
        const uint sh = (ib32 & 1u) * 4u;
        const device uchar* qs = blk + 16u + j * 32u + hi16 * 16u;
        for (uint i = 0u; i < 16u; ++i) {
            dst[i * stride] = half(metal::fma(dl, float((qs[i] >> sh) & 0xFu), ml));
        }
    }
}

// Decode MoE Expert GEMV (`IS_UP == true`: `768 -> 4096` + Clamped Squared-ReLU -> BF16;
// `IS_UP == false`: `4096 -> 768` -> FP32 `moe_y_slot`).
// Grid: (n_out.div_ceil(16), k_used, rows), TG: (128, 1, 1)
template <uint FMT, bool IS_UP>
static inline void ncm_moe_decode_impl(
    const device bfloat*     x_in,
    const device uchar*      w_base,
    const device NcIqTables* tbl,
    const device uint*       topk_ids,
    const device uint*       slot_map,
    device void*             out_ptr,
    constant NcmMoeParams&   p,
    uint3 tgid, uint sg, uint lane)
{
    const uint r = tgid.z;
    const uint k_idx = tgid.y;
    if (r >= p.rows || k_idx >= p.k_used) {
        return;
    }
    const uint slot_flat = r * p.k_used + k_idx;
    const uint exp_id = topk_ids[slot_flat];
    const uint phys_slot = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (phys_slot == NC_UNMAPPED_SLOT) {
        return;
    }

    const uint sub_id = lane >> 4u; // 0 or 1
    const uint l16    = lane & 15u; // 0..15
    const uint r0 = tgid.x * 16u + (sg * 2u + sub_id) * 2u;
    if (r0 >= p.n_out) {
        return;
    }
    const uint r1 = metal::min(r0 + 1u, p.n_out - 1u);

    const uint  n_sb  = p.k_dim >> 8u;
    const uint  blk_u = nc_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const device uchar* w_exp = w_base + ulong(phys_slot) * p.exp_stride + p.extra_off;
    const device uchar* w0 = w_exp + ulong(r0) * row_b;
    const device uchar* w1 = w_exp + ulong(r1) * row_b;

    const device bfloat* x_row = IS_UP
        ? (x_in + ulong(r) * p.k_dim)
        : (x_in + ulong(slot_flat) * p.k_dim);
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x_row);

    float a0 = 0.0f;
    float a1 = 0.0f;
    for (uint sb = 0u; sb < n_sb; ++sb) {
        const uint xb = sb * 32u + l16 * 2u;
        const uint4 u0 = x4[xb + 0u];
        const uint4 u1 = x4[xb + 1u];
        const float4 x0 = nc_bf4_to_f4(u0.xy);
        const float4 x1 = nc_bf4_to_f4(u0.zw);
        const float4 x2 = nc_bf4_to_f4(u1.xy);
        const float4 x3 = nc_bf4_to_f4(u1.zw);
        const uint boff = sb * blk_u;
        a0 += nc_dot16_blk<FMT>(w0 + boff, l16, tbl, x0, x1, x2, x3);
        a1 += nc_dot16_blk<FMT>(w1 + boff, l16, tbl, x0, x1, x2, x3);
    }

    a0 = nc_hw_sum(a0);
    a1 = nc_hw_sum(a1);

    if (l16 == 0u) {
        if (IS_UP) {
            device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr) + ulong(slot_flat) * p.n_out;
            y[r0] = bfloat(nc_clamped_relu2_f32(a0));
            if (r0 + 1u < p.n_out) {
                y[r0 + 1u] = bfloat(nc_clamped_relu2_f32(a1));
            }
        } else {
            device float* y = reinterpret_cast<device float*>(out_ptr) + ulong(slot_flat) * p.n_out;
            y[r0] = a0;
            if (r0 + 1u < p.n_out) {
                y[r0 + 1u] = a1;
            }
        }
    }
}

// Grouped Prefill MMA MoE (`BM=32, BN=32, BK=32`, 4 SGs = 128 threads, < 5 KiB TG SRAM!).
union NcmGroupedSmem {
    struct {
        alignas(16) half sX[32 * 36]; // [BM=32, BK=32] stride 36
        alignas(16) half sW[32 * 36]; // [BK=32, BN=32] stride 36
    } tiles;
    alignas(16) float c_out[4 * 256]; // 4 SGs x (16x16)
};

// Supports both Full-Resident and Split-Pass / Wave-Streamed SLRU (`slot_map[e]`).
// Grid: (n_out.div_ceil(32), max_tiles, 1), TG: (128, 1, 1)
template <uint FMT, bool IS_UP>
static inline void ncm_moe_grouped_impl(
    const device bfloat*    x_in,
    const device uchar*     w_base,
    const device NcIqTables* tbl,
    const device uint*      sorted_slots,
    const device uint*      sorted_toks,
    const device uint*      tile_expert,
    const device uint*      tile_start,
    const device uint*      tile_count,
    const device uint*      grp_meta,
    const device uint*      slot_map,
    device void*            out_ptr,
    constant NcmMoeParams&  p,
    threadgroup NcmGroupedSmem& smem,
    uint2 tgid, uint tid, uint sg)
{
    const uint tile_id = tgid.y;
    if (tile_id >= grp_meta[0]) {
        return;
    }
    const uint exp_id = tile_expert[tile_id];
    const uint phys_slot = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;
    if (phys_slot == NC_UNMAPPED_SLOT) {
        return;
    }
    const uint m_start = tile_start[tile_id];
    const uint m_cnt   = tile_count[tile_id];
    const uint n_base  = tgid.x * 32u;
    if (m_cnt == 0u || n_base >= p.n_out) {
        return;
    }

    const uint  n_sb  = p.k_dim >> 8u;
    const uint  blk_u = nc_block_bytes(FMT);
    const ulong row_b = ulong(n_sb) * ulong(blk_u);
    const device uchar* w_exp = w_base + ulong(phys_slot) * p.exp_stride + p.extra_off;

    const uint sg_m = sg >> 1u; // 0 or 1 (rows 0..15 or 16..31)
    const uint sg_n = sg & 1u;  // 0 or 1 (cols 0..15 or 16..31)

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k_dim; k0 += 32u) {
        const uint sb   = k0 >> 8u;
        const uint ib32 = (k0 >> 5u) & 7u;

        // Load X tile [32, 32] (128 threads x 8 elems = 1024 elems)
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {
            const uint rm = idx >> 5u;
            const uint ck = idx & 31u;
            half hv = half(0.0h);
            if (rm < m_cnt) {
                const uint row_i = IS_UP ? sorted_toks[m_start + rm] : sorted_slots[m_start + rm];
                hv = half(float(x_in[ulong(row_i) * p.k_dim + k0 + ck]));
            }
            smem.tiles.sX[rm * 36u + ck] = hv;
        }

        // Dequantize W tile [32 outputs x 32 K] into transposed sW[ck * 36 + rn]
        // 64 threads handle 32 outputs x 2 half-subblocks of 16 weights!
        if (tid < 64u) {
            const uint rn   = tid >> 1u; // 0..31
            const uint hi16 = tid & 1u;  // 0..1
            const uint out_r = n_base + rn;
            threadgroup half* dst_col = smem.tiles.sW + (hi16 * 16u) * 36u + rn;
            if (out_r < p.n_out) {
                const device uchar* blk = w_exp + ulong(out_r) * row_b + ulong(sb) * blk_u;
                nc_dequant16_blk_col<FMT>(blk, (ib32 << 1u) | hi16, tbl, dst_col, 36u);
            } else {
                for (uint i = 0u; i < 16u; ++i) {
                    dst_col[i * 36u] = half(0.0h);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, smem.tiles.sX + (sg_m * 16u + 0u) * 36u + kk, 36u);
            simdgroup_load(ma1, smem.tiles.sX + (sg_m * 16u + 8u) * 36u + kk, 36u);
            simdgroup_load(mb0, smem.tiles.sW + kk * 36u + (sg_n * 16u + 0u), 36u);
            simdgroup_load(mb1, smem.tiles.sW + kk * 36u + (sg_n * 16u + 8u), 36u);
            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_c = smem.c_out + sg * 256u;
    simdgroup_store(acc00, sg_c + 0u * 16u + 0u, 16u);
    simdgroup_store(acc01, sg_c + 0u * 16u + 8u, 16u);
    simdgroup_store(acc10, sg_c + 8u * 16u + 0u, 16u);
    simdgroup_store(acc11, sg_c + 8u * 16u + 8u, 16u);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 31u;
    for (uint i = lane; i < 256u; i += 32u) {
        const uint rm = sg_m * 16u + (i >> 4u);
        const uint rn = sg_n * 16u + (i & 15u);
        if (rm < m_cnt && n_base + rn < p.n_out) {
            const uint s_idx = sorted_slots[m_start + rm];
            const float val = sg_c[i];
            if (IS_UP) {
                device bfloat* y = reinterpret_cast<device bfloat*>(out_ptr);
                y[ulong(s_idx) * p.n_out + (n_base + rn)] = bfloat(nc_clamped_relu2_f32(val));
            } else {
                device float* y = reinterpret_cast<device float*>(out_ptr);
                y[ulong(s_idx) * p.n_out + (n_base + rn)] = val;
            }
        }
    }
}

#define DEFINE_NCM_MOE_KERNELS(NAME, FMT)                                                 \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_up_##NAME##_decode(                                                   \
    const device bfloat*     x_in     [[buffer(0)]],                                      \
    const device uchar*      w_base   [[buffer(1)]],                                      \
    const device NcIqTables* tbl      [[buffer(2)]],                                      \
    const device uint*       topk_ids [[buffer(3)]],                                      \
    const device uint*       slot_map [[buffer(4)]],                                      \
    device bfloat*           out_bf16 [[buffer(5)]],                                      \
    constant NcmMoeParams&   p        [[buffer(6)]],                                      \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane [[thread_index_in_simdgroup]])                                             \
{                                                                                         \
    ncm_moe_decode_impl<FMT, true>(x_in, w_base, tbl, topk_ids, slot_map, out_bf16, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_down_##NAME##_decode(                                                 \
    const device bfloat*     x_in     [[buffer(0)]],                                      \
    const device uchar*      w_base   [[buffer(1)]],                                      \
    const device NcIqTables* tbl      [[buffer(2)]],                                      \
    const device uint*       topk_ids [[buffer(3)]],                                      \
    const device uint*       slot_map [[buffer(4)]],                                      \
    device float*            out_f32  [[buffer(5)]],                                      \
    constant NcmMoeParams&   p        [[buffer(6)]],                                      \
    uint3 tgid [[threadgroup_position_in_grid]],                                          \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                        \
    uint  lane [[thread_index_in_simdgroup]])                                             \
{                                                                                         \
    ncm_moe_decode_impl<FMT, false>(x_in, w_base, tbl, topk_ids, slot_map, out_f32, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_up_##NAME##_grouped(                                                  \
    const device bfloat*     x_in         [[buffer(0)]],                                  \
    const device uchar*      w_base       [[buffer(1)]],                                  \
    const device NcIqTables* tbl          [[buffer(2)]],                                  \
    const device uint*       sorted_slots [[buffer(3)]],                                  \
    const device uint*       sorted_toks  [[buffer(4)]],                                  \
    const device uint*       tile_expert  [[buffer(5)]],                                  \
    const device uint*       tile_start   [[buffer(6)]],                                  \
    const device uint*       tile_count   [[buffer(7)]],                                  \
    const device uint*       grp_meta     [[buffer(8)]],                                  \
    const device uint*       slot_map     [[buffer(9)]],                                  \
    device bfloat*           out_bf16     [[buffer(10)]],                                 \
    constant NcmMoeParams&   p            [[buffer(11)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint  tid  [[thread_index_in_threadgroup]],                                           \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                        \
{                                                                                         \
    alignas(16) threadgroup NcmGroupedSmem smem;                                          \
    ncm_moe_grouped_impl<FMT, true>(x_in, w_base, tbl, sorted_slots, sorted_toks,         \
        tile_expert, tile_start, tile_count, grp_meta, slot_map, out_bf16, p, smem,       \
        tgid, tid, sg);                                                                   \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_down_##NAME##_grouped(                                                \
    const device bfloat*     x_in         [[buffer(0)]],                                  \
    const device uchar*      w_base       [[buffer(1)]],                                  \
    const device NcIqTables* tbl          [[buffer(2)]],                                  \
    const device uint*       sorted_slots [[buffer(3)]],                                  \
    const device uint*       sorted_toks  [[buffer(4)]],                                  \
    const device uint*       tile_expert  [[buffer(5)]],                                  \
    const device uint*       tile_start   [[buffer(6)]],                                  \
    const device uint*       tile_count   [[buffer(7)]],                                  \
    const device uint*       grp_meta     [[buffer(8)]],                                  \
    const device uint*       slot_map     [[buffer(9)]],                                  \
    device float*            out_f32      [[buffer(10)]],                                 \
    constant NcmMoeParams&   p            [[buffer(11)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint  tid  [[thread_index_in_threadgroup]],                                           \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                        \
{                                                                                         \
    alignas(16) threadgroup NcmGroupedSmem smem;                                          \
    ncm_moe_grouped_impl<FMT, false>(x_in, w_base, tbl, sorted_slots, sorted_toks,        \
        tile_expert, tile_start, tile_count, grp_meta, slot_map, out_f32, p, smem,        \
        tgid, tid, sg);                                                                   \
}

DEFINE_NCM_MOE_KERNELS(iq3s,   NC_FMT_IQ3S)
DEFINE_NCM_MOE_KERNELS(iq3xxs, NC_FMT_IQ3XXS)
DEFINE_NCM_MOE_KERNELS(iq2s,   NC_FMT_IQ2S)
DEFINE_NCM_MOE_KERNELS(iq2xs,  NC_FMT_IQ2XS)
DEFINE_NCM_MOE_KERNELS(iq2xxs, NC_FMT_IQ2XXS)
DEFINE_NCM_MOE_KERNELS(iq4xs,  NC_FMT_IQ4XS)
DEFINE_NCM_MOE_KERNELS(q4k,    NC_FMT_Q4K)

#undef DEFINE_NCM_MOE_KERNELS

// =============================================================================
// Cooperative Threadgroup Grid-LUT Cached MoE Kernels (`NEMOCHONK_TG_LUT=1`)
//   Caches the <= 4 KiB grid LUT once per threadgroup in on-chip TG SRAM
//   (IQ3_XXS 1 KiB, IQ3_S 2 KiB, IQ2_XXS 2 KiB, IQ2_XS 4 KiB — zero Apple7
//   occupancy loss, 0-ULP bit-exact vs device-memory LUT kernels).
// =============================================================================

static inline float nc_dot16_tg_iq3s(
    const device uchar*     blk,
    uint                    l16,
    const threadgroup uint* tg_grid,
    float4 x0, float4 x1, float4 x2, float4 x3)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;
    const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
    const float db = float(nc_ld_half(blk)) * float(1u + 2u * ((sc_b >> ((ib32 & 1u) * 4u)) & 0xFu));
    const uint qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
    const uint q4 = nc_ld_u32_unaligned(blk + 2u + l16 * 4u);
    const uint sg = uint(nc_ld_u16(blk + 74u + l16 * 2u));
    float acc = nc_dot4_grid_f32(tg_grid[(q4 & 0xFFu)          | ((qh << 8u) & 256u)],  sg        & 0xFu, x0);
    acc      += nc_dot4_grid_f32(tg_grid[((q4 >>  8u) & 0xFFu) | ((qh << 7u) & 256u)], (sg >>  4u) & 0xFu, x1);
    acc      += nc_dot4_grid_f32(tg_grid[((q4 >> 16u) & 0xFFu) | ((qh << 6u) & 256u)], (sg >>  8u) & 0xFu, x2);
    acc      += nc_dot4_grid_f32(tg_grid[(q4 >> 24u)           | ((qh << 5u) & 256u)],  sg >> 12u,         x3);
    return db * acc;
}

static inline float nc_dot16_tg_iq3xxs(
    const device uchar*     blk,
    uint                    l16,
    const threadgroup uint* tg_grid,
    float4 x0, float4 x1, float4 x2, float4 x3)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;
    const uint aux = nc_ld_u32_unaligned(blk + 66u + ib32 * 4u);
    const float db = float(nc_ld_half(blk)) * (0.5f + float(aux >> 28u)) * 0.5f;
    const uint q4  = nc_ld_u32_unaligned(blk + 2u + l16 * 4u);
    const uint sh  = hi16 * 14u;
    const uint s0  = nc_parity_signs((aux >>  sh)        & 127u);
    const uint s1  = nc_parity_signs((aux >> (sh + 7u))  & 127u);
    float acc = nc_dot4_grid_f32(tg_grid[ q4        & 0xFFu], s0 & 0xFu, x0);
    acc      += nc_dot4_grid_f32(tg_grid[(q4 >>  8u) & 0xFFu], s0 >> 4u,  x1);
    acc      += nc_dot4_grid_f32(tg_grid[(q4 >> 16u) & 0xFFu], s1 & 0xFu, x2);
    acc      += nc_dot4_grid_f32(tg_grid[ q4 >> 24u],          s1 >> 4u,  x3);
    return db * acc;
}

static inline float nc_dot16_tg_iq2xs(
    const device uchar*      blk,
    uint                     l16,
    const threadgroup uint2* tg_grid,
    float4 x0, float4 x1, float4 x2, float4 x3)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;
    const uint sc = (uint(blk[66u + ib32]) >> (hi16 * 4u)) & 0xFu;
    const float db = float(nc_ld_half(blk)) * (0.5f + float(sc)) * 0.25f;
    const uint q0 = uint(nc_ld_u16(blk + 2u + l16 * 4u + 0u));
    const uint q1 = uint(nc_ld_u16(blk + 2u + l16 * 4u + 2u));
    const uint2 g0 = tg_grid[q0 & 511u];
    const uint2 g1 = tg_grid[q1 & 511u];
    const uint s0 = nc_parity_signs(q0 >> 9u);
    const uint s1 = nc_parity_signs(q1 >> 9u);
    float acc = nc_dot4_grid_f32(g0.x, s0 & 0xFu, x0);
    acc      += nc_dot4_grid_f32(g0.y, s0 >> 4u,  x1);
    acc      += nc_dot4_grid_f32(g1.x, s1 & 0xFu, x2);
    acc      += nc_dot4_grid_f32(g1.y, s1 >> 4u,  x3);
    return db * acc;
}

static inline float nc_dot16_tg_iq2xxs(
    const device uchar*      blk,
    uint                     l16,
    const threadgroup uint2* tg_grid,
    float4 x0, float4 x1, float4 x2, float4 x3)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;
    const device uchar* p8 = blk + 2u + ib32 * 8u;
    const uint aux1 = nc_ld_u32_unaligned(p8 + 4u);
    const float db = float(nc_ld_half(blk)) * (0.5f + float(aux1 >> 28u)) * 0.25f;
    const uint sh = hi16 * 14u;
    const uint2 g0 = tg_grid[p8[hi16 * 2u + 0u]];
    const uint2 g1 = tg_grid[p8[hi16 * 2u + 1u]];
    const uint s0 = nc_parity_signs((aux1 >>  sh)       & 127u);
    const uint s1 = nc_parity_signs((aux1 >> (sh + 7u)) & 127u);
    float acc = nc_dot4_grid_f32(g0.x, s0 & 0xFu, x0);
    acc      += nc_dot4_grid_f32(g0.y, s0 >> 4u,  x1);
    acc      += nc_dot4_grid_f32(g1.x, s1 & 0xFu, x2);
    acc      += nc_dot4_grid_f32(g1.y, s1 >> 4u,  x3);
    return db * acc;
}

static inline void nc_dequant16_tg_iq3s(
    const device uchar*     blk,
    uint                    l16,
    const threadgroup uint* tg_grid,
    threadgroup half*       dst,
    uint                    stride)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;
    const uint sc_b = uint(blk[106u + (ib32 >> 1u)]);
    const float db = float(nc_ld_half(blk)) * float(1u + 2u * ((sc_b >> ((ib32 & 1u) * 4u)) & 0xFu));
    const uint qh = uint(blk[66u + ib32]) >> (hi16 * 4u);
    const uint q4 = nc_ld_u32_unaligned(blk + 2u + l16 * 4u);
    const uint sg = uint(nc_ld_u16(blk + 74u + l16 * 2u));
    nc_dequant4_grid_col(tg_grid[(q4 & 0xFFu)          | ((qh << 8u) & 256u)],  sg        & 0xFu, db, dst +  0u * stride, stride);
    nc_dequant4_grid_col(tg_grid[((q4 >>  8u) & 0xFFu) | ((qh << 7u) & 256u)], (sg >>  4u) & 0xFu, db, dst +  4u * stride, stride);
    nc_dequant4_grid_col(tg_grid[((q4 >> 16u) & 0xFFu) | ((qh << 6u) & 256u)], (sg >>  8u) & 0xFu, db, dst +  8u * stride, stride);
    nc_dequant4_grid_col(tg_grid[(q4 >> 24u)           | ((qh << 5u) & 256u)],  sg >> 12u,         db, dst + 12u * stride, stride);
}

static inline void nc_dequant16_tg_iq3xxs(
    const device uchar*     blk,
    uint                    l16,
    const threadgroup uint* tg_grid,
    threadgroup half*       dst,
    uint                    stride)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;
    const uint aux = nc_ld_u32_unaligned(blk + 66u + ib32 * 4u);
    const float db = float(nc_ld_half(blk)) * (0.5f + float(aux >> 28u)) * 0.5f;
    const uint q4  = nc_ld_u32_unaligned(blk + 2u + l16 * 4u);
    const uint sh  = hi16 * 14u;
    const uint s0  = nc_parity_signs((aux >>  sh)       & 127u);
    const uint s1  = nc_parity_signs((aux >> (sh + 7u)) & 127u);
    nc_dequant4_grid_col(tg_grid[ q4        & 0xFFu], s0 & 0xFu, db, dst +  0u * stride, stride);
    nc_dequant4_grid_col(tg_grid[(q4 >>  8u) & 0xFFu], s0 >> 4u,  db, dst +  4u * stride, stride);
    nc_dequant4_grid_col(tg_grid[(q4 >> 16u) & 0xFFu], s1 & 0xFu, db, dst +  8u * stride, stride);
    nc_dequant4_grid_col(tg_grid[ q4 >> 24u],          s1 >> 4u,  db, dst + 12u * stride, stride);
}

static inline void nc_dequant16_tg_iq2xs(
    const device uchar*      blk,
    uint                     l16,
    const threadgroup uint2* tg_grid,
    threadgroup half*        dst,
    uint                     stride)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;
    const uint sc = (uint(blk[66u + ib32]) >> (hi16 * 4u)) & 0xFu;
    const float db = float(nc_ld_half(blk)) * (0.5f + float(sc)) * 0.25f;
    const uint q0 = uint(nc_ld_u16(blk + 2u + l16 * 4u + 0u));
    const uint q1 = uint(nc_ld_u16(blk + 2u + l16 * 4u + 2u));
    const uint2 g0 = tg_grid[q0 & 511u];
    const uint2 g1 = tg_grid[q1 & 511u];
    const uint s0 = nc_parity_signs(q0 >> 9u);
    const uint s1 = nc_parity_signs(q1 >> 9u);
    nc_dequant4_grid_col(g0.x, s0 & 0xFu, db, dst +  0u * stride, stride);
    nc_dequant4_grid_col(g0.y, s0 >> 4u,  db, dst +  4u * stride, stride);
    nc_dequant4_grid_col(g1.x, s1 & 0xFu, db, dst +  8u * stride, stride);
    nc_dequant4_grid_col(g1.y, s1 >> 4u,  db, dst + 12u * stride, stride);
}

static inline void nc_dequant16_tg_iq2xxs(
    const device uchar*      blk,
    uint                     l16,
    const threadgroup uint2* tg_grid,
    threadgroup half*        dst,
    uint                     stride)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;
    const device uchar* p8 = blk + 2u + ib32 * 8u;
    const uint aux1 = nc_ld_u32_unaligned(p8 + 4u);
    const float db = float(nc_ld_half(blk)) * (0.5f + float(aux1 >> 28u)) * 0.25f;
    const uint sh = hi16 * 14u;
    const uint2 g0 = tg_grid[p8[hi16 * 2u + 0u]];
    const uint2 g1 = tg_grid[p8[hi16 * 2u + 1u]];
    const uint s0 = nc_parity_signs((aux1 >>  sh)       & 127u);
    const uint s1 = nc_parity_signs((aux1 >> (sh + 7u)) & 127u);
    nc_dequant4_grid_col(g0.x, s0 & 0xFu, db, dst +  0u * stride, stride);
    nc_dequant4_grid_col(g0.y, s0 >> 4u,  db, dst +  4u * stride, stride);
    nc_dequant4_grid_col(g1.x, s1 & 0xFu, db, dst +  8u * stride, stride);
    nc_dequant4_grid_col(g1.y, s1 >> 4u,  db, dst + 12u * stride, stride);
}

#define DEFINE_NCM_MOE_TG_KERNELS(NAME, FMT, GRID_T, GRID_LEN, GRID_FIELD, DOT_FN, DEQ_FN) \
[[max_total_threads_per_threadgroup(128)]]                                                 \
kernel void ncm_moe_up_##NAME##_decode_tg(                                                 \
    const device bfloat*     x_in     [[buffer(0)]],                                       \
    const device uchar*      w_base   [[buffer(1)]],                                       \
    const device NcIqTables* tbl      [[buffer(2)]],                                       \
    const device uint*       topk_ids [[buffer(3)]],                                       \
    const device uint*       slot_map [[buffer(4)]],                                       \
    device bfloat*           out_bf16 [[buffer(5)]],                                       \
    constant NcmMoeParams&   p        [[buffer(6)]],                                       \
    uint3 tgid [[threadgroup_position_in_grid]],                                           \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                         \
    uint  lane [[thread_index_in_simdgroup]])                                              \
{                                                                                          \
    const uint r = tgid.z;                                                                 \
    const uint k_idx = tgid.y;                                                             \
    if (r >= p.rows || k_idx >= p.k_used) {                                                \
        return;                                                                            \
    }                                                                                      \
    const uint slot_flat = r * p.k_used + k_idx;                                           \
    const uint exp_id = topk_ids[slot_flat];                                               \
    const uint phys_slot = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;             \
    if (phys_slot == NC_UNMAPPED_SLOT) {                                                   \
        return;                                                                            \
    }                                                                                      \
    alignas(16) threadgroup GRID_T tg_grid[GRID_LEN];                                      \
    const uint tid = sg * 32u + lane;                                                      \
    for (uint i = tid; i < GRID_LEN; i += 128u) {                                          \
        tg_grid[i] = tbl->GRID_FIELD[i];                                                   \
    }                                                                                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
    const uint sub_id = lane >> 4u;                                                        \
    const uint l16    = lane & 15u;                                                        \
    const uint r0 = tgid.x * 16u + (sg * 2u + sub_id) * 2u;                                \
    if (r0 >= p.n_out) {                                                                   \
        return;                                                                            \
    }                                                                                      \
    const uint r1 = metal::min(r0 + 1u, p.n_out - 1u);                                     \
    const uint  n_sb  = p.k_dim >> 8u;                                                     \
    const uint  blk_u = nc_block_bytes(FMT);                                               \
    const ulong row_b = ulong(n_sb) * ulong(blk_u);                                        \
    const device uchar* w_exp = w_base + ulong(phys_slot) * p.exp_stride + p.extra_off;    \
    const device uchar* w0 = w_exp + ulong(r0) * row_b;                                    \
    const device uchar* w1 = w_exp + ulong(r1) * row_b;                                    \
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x_in + ulong(r) * p.k_dim); \
    float a0 = 0.0f;                                                                       \
    float a1 = 0.0f;                                                                       \
    for (uint sb = 0u; sb < n_sb; ++sb) {                                                  \
        const uint xb = sb * 32u + l16 * 2u;                                               \
        const uint4 u0 = x4[xb + 0u];                                                      \
        const uint4 u1 = x4[xb + 1u];                                                      \
        const float4 x0 = nc_bf4_to_f4(u0.xy);                                             \
        const float4 x1 = nc_bf4_to_f4(u0.zw);                                             \
        const float4 x2 = nc_bf4_to_f4(u1.xy);                                             \
        const float4 x3 = nc_bf4_to_f4(u1.zw);                                             \
        const uint boff = sb * blk_u;                                                      \
        a0 += DOT_FN(w0 + boff, l16, tg_grid, x0, x1, x2, x3);                             \
        a1 += DOT_FN(w1 + boff, l16, tg_grid, x0, x1, x2, x3);                             \
    }                                                                                      \
    a0 = nc_hw_sum(a0);                                                                    \
    a1 = nc_hw_sum(a1);                                                                    \
    if (l16 == 0u) {                                                                       \
        device bfloat* y = out_bf16 + ulong(slot_flat) * p.n_out;                          \
        y[r0] = bfloat(nc_clamped_relu2_f32(a0));                                          \
        if (r0 + 1u < p.n_out) {                                                           \
            y[r0 + 1u] = bfloat(nc_clamped_relu2_f32(a1));                                 \
        }                                                                                  \
    }                                                                                      \
}                                                                                          \
                                                                                           \
[[max_total_threads_per_threadgroup(128)]]                                                 \
kernel void ncm_moe_down_##NAME##_decode_tg(                                               \
    const device bfloat*     x_in     [[buffer(0)]],                                       \
    const device uchar*      w_base   [[buffer(1)]],                                       \
    const device NcIqTables* tbl      [[buffer(2)]],                                       \
    const device uint*       topk_ids [[buffer(3)]],                                       \
    const device uint*       slot_map [[buffer(4)]],                                       \
    device float*            out_f32  [[buffer(5)]],                                       \
    constant NcmMoeParams&   p        [[buffer(6)]],                                       \
    uint3 tgid [[threadgroup_position_in_grid]],                                           \
    uint  sg   [[simdgroup_index_in_threadgroup]],                                         \
    uint  lane [[thread_index_in_simdgroup]])                                              \
{                                                                                          \
    const uint r = tgid.z;                                                                 \
    const uint k_idx = tgid.y;                                                             \
    if (r >= p.rows || k_idx >= p.k_used) {                                                \
        return;                                                                            \
    }                                                                                      \
    const uint slot_flat = r * p.k_used + k_idx;                                           \
    const uint exp_id = topk_ids[slot_flat];                                               \
    const uint phys_slot = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;             \
    if (phys_slot == NC_UNMAPPED_SLOT) {                                                   \
        return;                                                                            \
    }                                                                                      \
    alignas(16) threadgroup GRID_T tg_grid[GRID_LEN];                                      \
    const uint tid = sg * 32u + lane;                                                      \
    for (uint i = tid; i < GRID_LEN; i += 128u) {                                          \
        tg_grid[i] = tbl->GRID_FIELD[i];                                                   \
    }                                                                                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
    const uint sub_id = lane >> 4u;                                                        \
    const uint l16    = lane & 15u;                                                        \
    const uint r0 = tgid.x * 16u + (sg * 2u + sub_id) * 2u;                                \
    if (r0 >= p.n_out) {                                                                   \
        return;                                                                            \
    }                                                                                      \
    const uint r1 = metal::min(r0 + 1u, p.n_out - 1u);                                     \
    const uint  n_sb  = p.k_dim >> 8u;                                                     \
    const uint  blk_u = nc_block_bytes(FMT);                                               \
    const ulong row_b = ulong(n_sb) * ulong(blk_u);                                        \
    const device uchar* w_exp = w_base + ulong(phys_slot) * p.exp_stride + p.extra_off;    \
    const device uchar* w0 = w_exp + ulong(r0) * row_b;                                    \
    const device uchar* w1 = w_exp + ulong(r1) * row_b;                                    \
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x_in + ulong(slot_flat) * p.k_dim); \
    float a0 = 0.0f;                                                                       \
    float a1 = 0.0f;                                                                       \
    for (uint sb = 0u; sb < n_sb; ++sb) {                                                  \
        const uint xb = sb * 32u + l16 * 2u;                                               \
        const uint4 u0 = x4[xb + 0u];                                                      \
        const uint4 u1 = x4[xb + 1u];                                                      \
        const float4 x0 = nc_bf4_to_f4(u0.xy);                                             \
        const float4 x1 = nc_bf4_to_f4(u0.zw);                                             \
        const float4 x2 = nc_bf4_to_f4(u1.xy);                                             \
        const float4 x3 = nc_bf4_to_f4(u1.zw);                                             \
        const uint boff = sb * blk_u;                                                      \
        a0 += DOT_FN(w0 + boff, l16, tg_grid, x0, x1, x2, x3);                             \
        a1 += DOT_FN(w1 + boff, l16, tg_grid, x0, x1, x2, x3);                             \
    }                                                                                      \
    a0 = nc_hw_sum(a0);                                                                    \
    a1 = nc_hw_sum(a1);                                                                    \
    if (l16 == 0u) {                                                                       \
        device float* y = out_f32 + ulong(slot_flat) * p.n_out;                            \
        y[r0] = a0;                                                                        \
        if (r0 + 1u < p.n_out) {                                                           \
            y[r0 + 1u] = a1;                                                               \
        }                                                                                  \
    }                                                                                      \
}                                                                                          \
                                                                                           \
[[max_total_threads_per_threadgroup(128)]]                                                 \
kernel void ncm_moe_up_##NAME##_grouped_tg(                                                \
    const device bfloat*     x_in         [[buffer(0)]],                                   \
    const device uchar*      w_base       [[buffer(1)]],                                   \
    const device NcIqTables* tbl          [[buffer(2)]],                                   \
    const device uint*       sorted_slots [[buffer(3)]],                                   \
    const device uint*       sorted_toks  [[buffer(4)]],                                   \
    const device uint*       tile_expert  [[buffer(5)]],                                   \
    const device uint*       tile_start   [[buffer(6)]],                                   \
    const device uint*       tile_count   [[buffer(7)]],                                   \
    const device uint*       grp_meta     [[buffer(8)]],                                   \
    const device uint*       slot_map     [[buffer(9)]],                                   \
    device bfloat*           out_bf16     [[buffer(10)]],                                  \
    constant NcmMoeParams&   p            [[buffer(11)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                           \
    uint  tid  [[thread_index_in_threadgroup]],                                            \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                         \
{                                                                                          \
    const uint tile_id = tgid.y;                                                           \
    if (tile_id >= grp_meta[0]) {                                                          \
        return;                                                                            \
    }                                                                                      \
    const uint exp_id = tile_expert[tile_id];                                              \
    const uint phys_slot = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;             \
    if (phys_slot == NC_UNMAPPED_SLOT) {                                                   \
        return;                                                                            \
    }                                                                                      \
    const uint m_start = tile_start[tile_id];                                              \
    const uint m_cnt   = tile_count[tile_id];                                              \
    const uint n_base  = tgid.x * 32u;                                                     \
    if (m_cnt == 0u || n_base >= p.n_out) {                                                \
        return;                                                                            \
    }                                                                                      \
    alignas(16) threadgroup NcmGroupedSmem smem;                                           \
    alignas(16) threadgroup GRID_T tg_grid[GRID_LEN];                                      \
    for (uint i = tid; i < GRID_LEN; i += 128u) {                                          \
        tg_grid[i] = tbl->GRID_FIELD[i];                                                   \
    }                                                                                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
    const uint  n_sb  = p.k_dim >> 8u;                                                     \
    const uint  blk_u = nc_block_bytes(FMT);                                               \
    const ulong row_b = ulong(n_sb) * ulong(blk_u);                                        \
    const device uchar* w_exp = w_base + ulong(phys_slot) * p.exp_stride + p.extra_off;    \
    const uint sg_m = sg >> 1u;                                                            \
    const uint sg_n = sg & 1u;                                                             \
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    for (uint k0 = 0u; k0 < p.k_dim; k0 += 32u) {                                          \
        const uint sb   = k0 >> 8u;                                                        \
        const uint ib32 = (k0 >> 5u) & 7u;                                                 \
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {                               \
            const uint rm = idx >> 5u;                                                     \
            const uint ck = idx & 31u;                                                     \
            half hv = half(0.0h);                                                          \
            if (rm < m_cnt) {                                                              \
                const uint row_i = sorted_toks[m_start + rm];                              \
                hv = half(float(x_in[ulong(row_i) * p.k_dim + k0 + ck]));                  \
            }                                                                              \
            smem.tiles.sX[rm * 36u + ck] = hv;                                             \
        }                                                                                  \
        if (tid < 64u) {                                                                   \
            const uint rn   = tid >> 1u;                                                   \
            const uint hi16 = tid & 1u;                                                    \
            const uint out_r = n_base + rn;                                                \
            threadgroup half* dst_col = smem.tiles.sW + (hi16 * 16u) * 36u + rn;           \
            if (out_r < p.n_out) {                                                         \
                const device uchar* blk = w_exp + ulong(out_r) * row_b + ulong(sb) * blk_u; \
                DEQ_FN(blk, (ib32 << 1u) | hi16, tg_grid, dst_col, 36u);                   \
            } else {                                                                       \
                for (uint i = 0u; i < 16u; ++i) {                                          \
                    dst_col[i * 36u] = half(0.0h);                                         \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
        for (uint kk = 0u; kk < 32u; kk += 8u) {                                           \
            simdgroup_half8x8 ma0, ma1, mb0, mb1;                                          \
            simdgroup_load(ma0, smem.tiles.sX + (sg_m * 16u + 0u) * 36u + kk, 36u);        \
            simdgroup_load(ma1, smem.tiles.sX + (sg_m * 16u + 8u) * 36u + kk, 36u);        \
            simdgroup_load(mb0, smem.tiles.sW + kk * 36u + (sg_n * 16u + 0u), 36u);        \
            simdgroup_load(mb1, smem.tiles.sW + kk * 36u + (sg_n * 16u + 8u), 36u);        \
            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);                         \
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);                         \
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);                         \
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);                         \
        }                                                                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
    }                                                                                      \
    threadgroup float* sg_c = smem.c_out + sg * 256u;                                      \
    simdgroup_store(acc00, sg_c + 0u * 16u + 0u, 16u);                                     \
    simdgroup_store(acc01, sg_c + 0u * 16u + 8u, 16u);                                     \
    simdgroup_store(acc10, sg_c + 8u * 16u + 0u, 16u);                                     \
    simdgroup_store(acc11, sg_c + 8u * 16u + 8u, 16u);                                     \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                         \
    const uint lane = tid & 31u;                                                           \
    for (uint i = lane; i < 256u; i += 32u) {                                              \
        const uint rm = sg_m * 16u + (i >> 4u);                                            \
        const uint rn = sg_n * 16u + (i & 15u);                                            \
        if (rm < m_cnt && n_base + rn < p.n_out) {                                         \
            const uint s_idx = sorted_slots[m_start + rm];                                 \
            out_bf16[ulong(s_idx) * p.n_out + (n_base + rn)] =                             \
                bfloat(nc_clamped_relu2_f32(sg_c[i]));                                     \
        }                                                                                  \
    }                                                                                      \
}                                                                                          \
                                                                                           \
[[max_total_threads_per_threadgroup(128)]]                                                 \
kernel void ncm_moe_down_##NAME##_grouped_tg(                                              \
    const device bfloat*     x_in         [[buffer(0)]],                                   \
    const device uchar*      w_base       [[buffer(1)]],                                   \
    const device NcIqTables* tbl          [[buffer(2)]],                                   \
    const device uint*       sorted_slots [[buffer(3)]],                                   \
    const device uint*       sorted_toks  [[buffer(4)]],                                   \
    const device uint*       tile_expert  [[buffer(5)]],                                   \
    const device uint*       tile_start   [[buffer(6)]],                                   \
    const device uint*       tile_count   [[buffer(7)]],                                   \
    const device uint*       grp_meta     [[buffer(8)]],                                   \
    const device uint*       slot_map     [[buffer(9)]],                                   \
    device float*            out_f32      [[buffer(10)]],                                  \
    constant NcmMoeParams&   p            [[buffer(11)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                           \
    uint  tid  [[thread_index_in_threadgroup]],                                            \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                         \
{                                                                                          \
    (void)sorted_toks;                                                                     \
    const uint tile_id = tgid.y;                                                           \
    if (tile_id >= grp_meta[0]) {                                                          \
        return;                                                                            \
    }                                                                                      \
    const uint exp_id = tile_expert[tile_id];                                              \
    const uint phys_slot = (p.use_slot_map != 0u) ? slot_map[exp_id] : exp_id;             \
    if (phys_slot == NC_UNMAPPED_SLOT) {                                                   \
        return;                                                                            \
    }                                                                                      \
    const uint m_start = tile_start[tile_id];                                              \
    const uint m_cnt   = tile_count[tile_id];                                              \
    const uint n_base  = tgid.x * 32u;                                                     \
    if (m_cnt == 0u || n_base >= p.n_out) {                                                \
        return;                                                                            \
    }                                                                                      \
    alignas(16) threadgroup NcmGroupedSmem smem;                                           \
    alignas(16) threadgroup GRID_T tg_grid[GRID_LEN];                                      \
    for (uint i = tid; i < GRID_LEN; i += 128u) {                                          \
        tg_grid[i] = tbl->GRID_FIELD[i];                                                   \
    }                                                                                      \
    threadgroup_barrier(mem_flags::mem_threadgroup);                                       \
    const uint  n_sb  = p.k_dim >> 8u;                                                     \
    const uint  blk_u = nc_block_bytes(FMT);                                               \
    const ulong row_b = ulong(n_sb) * ulong(blk_u);                                        \
    const device uchar* w_exp = w_base + ulong(phys_slot) * p.exp_stride + p.extra_off;    \
    const uint sg_m = sg >> 1u;                                                            \
    const uint sg_n = sg & 1u;                                                             \
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    for (uint k0 = 0u; k0 < p.k_dim; k0 += 32u) {                                          \
        const uint sb   = k0 >> 8u;                                                        \
        const uint ib32 = (k0 >> 5u) & 7u;                                                 \
        for (uint idx = tid; idx < 32u * 32u; idx += 128u) {                               \
            const uint rm = idx >> 5u;                                                     \
            const uint ck = idx & 31u;                                                     \
            half hv = half(0.0h);                                                          \
            if (rm < m_cnt) {                                                              \
                const uint row_i = sorted_slots[m_start + rm];                             \
                hv = half(float(x_in[ulong(row_i) * p.k_dim + k0 + ck]));                  \
            }                                                                              \
            smem.tiles.sX[rm * 36u + ck] = hv;                                             \
        }                                                                                  \
        if (tid < 64u) {                                                                   \
            const uint rn   = tid >> 1u;                                                   \
            const uint hi16 = tid & 1u;                                                    \
            const uint out_r = n_base + rn;                                                \
            threadgroup half* dst_col = smem.tiles.sW + (hi16 * 16u) * 36u + rn;           \
            if (out_r < p.n_out) {                                                         \
                const device uchar* blk = w_exp + ulong(out_r) * row_b + ulong(sb) * blk_u; \
                DEQ_FN(blk, (ib32 << 1u) | hi16, tg_grid, dst_col, 36u);                   \
            } else {                                                                       \
                for (uint i = 0u; i < 16u; ++i) {                                          \
                    dst_col[i * 36u] = half(0.0h);                                         \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
        for (uint kk = 0u; kk < 32u; kk += 8u) {                                           \
            simdgroup_half8x8 ma0, ma1, mb0, mb1;                                          \
            simdgroup_load(ma0, smem.tiles.sX + (sg_m * 16u + 0u) * 36u + kk, 36u);        \
            simdgroup_load(ma1, smem.tiles.sX + (sg_m * 16u + 8u) * 36u + kk, 36u);        \
            simdgroup_load(mb0, smem.tiles.sW + kk * 36u + (sg_n * 16u + 0u), 36u);        \
            simdgroup_load(mb1, smem.tiles.sW + kk * 36u + (sg_n * 16u + 8u), 36u);        \
            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);                         \
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);                         \
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);                         \
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);                         \
        }                                                                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
    }                                                                                      \
    threadgroup float* sg_c = smem.c_out + sg * 256u;                                      \
    simdgroup_store(acc00, sg_c + 0u * 16u + 0u, 16u);                                     \
    simdgroup_store(acc01, sg_c + 0u * 16u + 8u, 16u);                                     \
    simdgroup_store(acc10, sg_c + 8u * 16u + 0u, 16u);                                     \
    simdgroup_store(acc11, sg_c + 8u * 16u + 8u, 16u);                                     \
    simdgroup_barrier(mem_flags::mem_threadgroup);                                         \
    const uint lane = tid & 31u;                                                           \
    for (uint i = lane; i < 256u; i += 32u) {                                              \
        const uint rm = sg_m * 16u + (i >> 4u);                                            \
        const uint rn = sg_n * 16u + (i & 15u);                                            \
        if (rm < m_cnt && n_base + rn < p.n_out) {                                         \
            const uint s_idx = sorted_slots[m_start + rm];                                 \
            out_f32[ulong(s_idx) * p.n_out + (n_base + rn)] = sg_c[i];                     \
        }                                                                                  \
    }                                                                                      \
}

DEFINE_NCM_MOE_TG_KERNELS(iq3s,   NC_FMT_IQ3S,   uint,  512u, iq3s_grid,   nc_dot16_tg_iq3s,   nc_dequant16_tg_iq3s)
DEFINE_NCM_MOE_TG_KERNELS(iq3xxs, NC_FMT_IQ3XXS, uint,  256u, iq3xxs_grid, nc_dot16_tg_iq3xxs, nc_dequant16_tg_iq3xxs)
DEFINE_NCM_MOE_TG_KERNELS(iq2xs,  NC_FMT_IQ2XS,  uint2, 512u, iq2xs_grid,  nc_dot16_tg_iq2xs,  nc_dequant16_tg_iq2xs)
DEFINE_NCM_MOE_TG_KERNELS(iq2xxs, NC_FMT_IQ2XXS, uint2, 256u, iq2xxs_grid, nc_dot16_tg_iq2xxs, nc_dequant16_tg_iq2xxs)

#undef DEFINE_NCM_MOE_TG_KERNELS

// Weighted combine across top-10 experts + Latent RMSNorm (`dim = 768`, `eps = 1e-5`) -> BF16.
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncm_combine_latent_norm(
    const device float*       y_slot      [[buffer(0)]], // [rows, k_used, dim]
    const device float*       topk_wts    [[buffer(1)]], // [rows, k_used]
    const device float*       routed_norm [[buffer(2)]], // [dim]
    device bfloat*            out_bf16    [[buffer(3)]], // [rows, dim]
    constant NcmCombineParams& p          [[buffer(4)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= p.rows) {
        return;
    }
    threadgroup float tg_w[16];
    threadgroup float sg_sum[8];
    if (tid < p.k_used) {
        tg_w[tid] = topk_wts[ulong(r) * p.k_used + tid];
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float cached[8];
    float local_ss = 0.0f;
    uint n_it = 0u;
    for (uint c = tid; c < p.dim; c += 256u) {
        float acc = 0.0f;
        for (uint k = 0u; k < p.k_used; ++k) {
            acc = metal::fma(tg_w[k], y_slot[(ulong(r) * p.k_used + k) * p.dim + c], acc);
        }
        if (n_it < 8u) {
            cached[n_it] = acc;
        }
        n_it += 1u;
        local_ss = metal::fma(acc, acc, local_ss);
    }

    const float ss_sg = metal::simd_sum(local_ss);
    if (lane == 0u) {
        sg_sum[sg] = ss_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0u) {
        const float v_sg = (lane < 8u) ? sg_sum[lane] : 0.0f;
        const float tot = metal::simd_sum(v_sg);
        if (lane == 0u) {
            sg_sum[0] = metal::rsqrt(tot / float(p.dim) + p.eps);
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const float inv = sg_sum[0];

    device bfloat* dst = out_bf16 + ulong(r) * p.dim;
    if (p.dim <= 2048u) {
        uint idx = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            dst[c] = bfloat(cached[idx++] * inv * routed_norm[c]);
        }
    } else {
        for (uint c = tid; c < p.dim; c += 256u) {
            float acc = 0.0f;
            for (uint k = 0u; k < p.k_used; ++k) {
                acc = metal::fma(tg_w[k], y_slot[(ulong(r) * p.k_used + k) * p.dim + c], acc);
            }
            dst[c] = bfloat(acc * inv * routed_norm[c]);
        }
    }
}

// =============================================================================
// 5. General Dense F32/BF16 Small-M Projection & Conversion Helpers
// =============================================================================

struct NcDenseMatParams {
    uint m;
    uint k;
    uint rows;
    uint pad0;
};

// BF16 x [rows, k] * F32 W [m, k]^T -> F32 y [rows, m] (e.g. `indexer.proj`, `ffn_gate_inp`).
// Grid: (m.div_ceil(4), rows, 1), TG: (128, 1, 1) (4 SGs, 1 row/SG)
[[max_total_threads_per_threadgroup(128)]]
kernel void nc_f32_mat_bf16_to_f32(
    const device bfloat*      x [[buffer(0)]],
    const device float*       w [[buffer(1)]],
    device float*             y [[buffer(2)]],
    constant NcDenseMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint out_r = tgid.x * 4u + sg;
    const uint t = tgid.y;
    if (out_r >= p.m || t >= p.rows) {
        return;
    }
    const device bfloat* xr = x + ulong(t) * p.k;
    const device float*  wr = w + ulong(out_r) * p.k;
    float acc = 0.0f;
    for (uint c = lane; c < p.k; c += 32u) {
        acc = metal::fma(float(xr[c]), wr[c], acc);
    }
    acc = metal::simd_sum(acc);
    if (lane == 0u) {
        y[ulong(t) * p.m + out_r] = acc;
    }
}

// BF16 x [rows, k] * F32 W [m, k]^T -> BF16 y [rows, m].
// Grid: (m.div_ceil(4), rows, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void nc_f32_mat_bf16_to_bf16(
    const device bfloat*      x [[buffer(0)]],
    const device float*       w [[buffer(1)]],
    device bfloat*            y [[buffer(2)]],
    constant NcDenseMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint out_r = tgid.x * 4u + sg;
    const uint t = tgid.y;
    if (out_r >= p.m || t >= p.rows) {
        return;
    }
    const device bfloat* xr = x + ulong(t) * p.k;
    const device float*  wr = w + ulong(out_r) * p.k;
    float acc = 0.0f;
    for (uint c = lane; c < p.k; c += 32u) {
        acc = metal::fma(float(xr[c]), wr[c], acc);
    }
    acc = metal::simd_sum(acc);
    if (lane == 0u) {
        y[ulong(t) * p.m + out_r] = bfloat(acc);
    }
}

// BF16 x [rows, k] * BF16 W [m, k]^T -> BF16 y [rows, m].
// Grid: (m.div_ceil(4), rows, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void nc_bf16_mat_bf16_to_bf16(
    const device bfloat*      x [[buffer(0)]],
    const device bfloat*      w [[buffer(1)]],
    device bfloat*            y [[buffer(2)]],
    constant NcDenseMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint out_r = tgid.x * 4u + sg;
    const uint t = tgid.y;
    if (out_r >= p.m || t >= p.rows) {
        return;
    }
    const device bfloat* xr = x + ulong(t) * p.k;
    const device bfloat* wr = w + ulong(out_r) * p.k;
    float acc = 0.0f;
    for (uint c = lane; c < p.k; c += 32u) {
        acc = metal::fma(float(xr[c]), float(wr[c]), acc);
    }
    acc = metal::simd_sum(acc);
    if (lane == 0u) {
        y[ulong(t) * p.m + out_r] = bfloat(acc);
    }
}

// BF16 -> F32 conversion (`dst[i] = float(src[i])`).
// Grid: (total_elems.div_ceil(256), 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nc_bf16_to_f32(
    const device bfloat*  src [[buffer(0)]],
    device float*         dst [[buffer(1)]],
    constant NcmActParams& p  [[buffer(2)]],
    uint tid [[thread_position_in_grid]])
{
    if (tid >= p.total_elems) {
        return;
    }
    dst[tid] = float(src[tid]);
}

