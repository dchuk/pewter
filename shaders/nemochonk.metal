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

struct NcrWriteReadParams {
    uint  rows;
    uint  dim;
    float eps;
    uint  pad0;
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

struct NcgFusedStep1Params {
    uint  n_heads;  // 24
    uint  dk;       // 128
    uint  dv;       // 64
    uint  j_order;  // 3
    uint  q_dim;    // 3072
    uint  k_dim;    // 9216
    uint  c_total;  // 16896
    float l2_eps;   // 1e-6
    float rms_eps;  // 1e-5
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

struct NcCauchyParams {
    uint vocab_size;
    uint dim;
    uint k_seed;
    uint n_blocks;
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
    uint  k_dim;             // 768 (up) or 4096 (down)
    uint  n_out;             // 4096 (up) or 768 (down)
    uint  k_used;            // 10
    uint  use_slot_map;      // 0 = direct expert ID; 1 = indirect slot_map[e] (skip 0xFFFFFFFF)
    uint  use_active_tiles;  // 0 = direct tgid.y; 1 = indirect active_tiles[tgid.y]
    ulong exp_stride;        // bytes between consecutive experts/slots
    ulong extra_off;         // byte offset inside each slot (0 for up, up_exp_bytes for SLRU down)
    uint  active_tile_count; // active tile count when use_active_tiles != 0
    uint  fast_stage;        // bit 0: parallel sX || sW; bit 1: legacy ternary signs; bit 2: trim8 ragged MMA skip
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

// Register-only IQ4_NL 16-entry LUT (`ora-vllm` bit-table, 0-ULP bit-exact vs kvalues_iq4nl,
// eliminates constant-cache serialization on Apple7).
static inline uint nc_iq4nl_u8_biased(uint q) {
    // Biased by +128: {-127,-104,-83,-65, -49,-35,-22,-10, 1,13,25,38, 53,69,89,113} + 128
    const uint w_lo = metal::select(0x3F2D1801u, 0x766A5D4Fu, (q & 4u) != 0u);
    const uint w_hi = metal::select(0xA6998D81u, 0xF1D9C5B5u, (q & 4u) != 0u);
    const uint w    = metal::select(w_lo, w_hi, (q & 8u) != 0u);
    return (w >> ((q & 3u) << 3u)) & 0xFFu;
}

static inline float nc_iq4nl_f32(uint q) {
    return float(int(nc_iq4nl_u8_biased(q)) - 128);
}

static inline half4 nc_iq4nl_reg_lut_h4(uint q4) {
    const uint u0 = nc_iq4nl_u8_biased( q4        & 0xFu);
    const uint u1 = nc_iq4nl_u8_biased((q4 >>  8u) & 0xFu);
    const uint u2 = nc_iq4nl_u8_biased((q4 >> 16u) & 0xFu);
    const uint u3 = nc_iq4nl_u8_biased( q4 >> 24u);
    const half2 bias = half2(1152.0h); // 1024.0h + 128.0h
    const half2 v02 = as_type<half2>(u0 | (u2 << 16u) | 0x64006400u) - bias;
    const half2 v13 = as_type<half2>(u1 | (u3 << 16u) | 0x64006400u) - bias;
    return half4(v02.x, v13.x, v02.y, v13.y);
}

static inline float nc_dot4_h4f4(
    half4 w0, float4 x0, half4 w1, float4 x1,
    half4 w2, float4 x2, half4 w3, float4 x3)
{
    float4 acc = float4(w0) * x0;
    acc = metal::fma(float4(w1), x1, acc);
    acc = metal::fma(float4(w2), x2, acc);
    acc = metal::fma(float4(w3), x3, acc);
    return (acc.x + acc.y) + (acc.z + acc.w);
}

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

// Long-memory GDP exp(g) degree-5 compensated Horner Taylor for |g| < 2^-5 (`hamb1y/nimblechonk gdp.h`):
// prevents long-context ULP drift near g = 0 at zero performance cost.
static inline float nc_exp_gdp_f32(float g) {
    if (metal::fabs(g) < 0.03125f) {
        return metal::fma(g,
               metal::fma(g,
               metal::fma(g,
               metal::fma(g,
               metal::fma(g, 1.0f / 120.0f, 1.0f / 24.0f),
               1.0f / 6.0f),
               0.5f),
               1.0f),
               1.0f);
    }
    return metal::precise::exp(g);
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

template <bool NONTEMP>
static inline uchar nc_ld_u8_nt(const device uchar* p) {
    if (NONTEMP) {
        return __builtin_nontemporal_load(p);
    }
    return *p;
}

template <bool NONTEMP>
static inline ushort nc_ld_u16_nt(const device uchar* p) {
    if (NONTEMP) {
        return __builtin_nontemporal_load(reinterpret_cast<const device ushort*>(p));
    }
    return *(reinterpret_cast<const device ushort*>(p));
}

template <bool NONTEMP>
static inline half nc_ld_half_nt(const device uchar* p) {
    return as_type<half>(nc_ld_u16_nt<NONTEMP>(p));
}

template <bool NONTEMP>
static inline uint nc_ld_u32_unaligned_nt(const device uchar* p) {
    if (NONTEMP) {
        const ushort lo = nc_ld_u16_nt<true>(p);
        const ushort hi = nc_ld_u16_nt<true>(p + 2u);
        return uint(lo) | (uint(hi) << 16u);
    }
    return nc_ld_u32_unaligned(p);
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

static inline float nc_ordered_u32_to_float(uint o) {
    const uint mask = ((o & 0x80000000u) != 0u) ? 0x80000000u : 0xFFFFFFFFu;
    return as_type<float>(o ^ mask);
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

// Fused Wide-Residual Write + Next-Sublayer Read & RMSNorm (`NEMOCHONK_FUSE_WIDE_RES`):
// Updates `dst_streams` (supports in-place `src_streams == dst_streams`) in registers,
// stores updated streams once to DRAM, and immediately computes `hc_next_read` + RMSNorm -> `norm_out`.
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncr_write_bf16_read_norm(
    const device float*        src_streams  [[buffer(0)]],
    const device bfloat*       upd_bf16     [[buffer(1)]],
    const device float*        hc_mix       [[buffer(2)]],
    const device float*        hc_write     [[buffer(3)]],
    device float*              dst_streams  [[buffer(4)]],
    const device float*        hc_next_read [[buffer(5)]],
    const device float*        next_norm_w  [[buffer(6)]],
    device bfloat*             norm_out     [[buffer(7)]],
    constant NcrWriteReadParams& p          [[buffer(8)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= p.rows) {
        return;
    }
    const float m0  = hc_mix[0];
    const float m1  = hc_mix[4];
    const float m2  = hc_mix[8];
    const float w0  = hc_write[0];
    const float w1  = hc_write[1];
    const float w2  = hc_write[2];
    const float rw0 = hc_next_read[0];
    const float rw1 = hc_next_read[1];
    const float rw2 = hc_next_read[2];

    const ulong s_base = ulong(r) * 3ul * p.dim;
    const device float* s0_src = src_streams + s_base + 0ul * p.dim;
    const device float* s1_src = src_streams + s_base + 1ul * p.dim;
    const device float* s2_src = src_streams + s_base + 2ul * p.dim;
    device float* s0_dst = dst_streams + s_base + 0ul * p.dim;
    device float* s1_dst = dst_streams + s_base + 1ul * p.dim;
    device float* s2_dst = dst_streams + s_base + 2ul * p.dim;
    const device bfloat* upd = upd_bf16 + ulong(r) * p.dim;
    device bfloat* dst_norm  = norm_out + ulong(r) * p.dim;

    threadgroup float sg_sum[8];
    float local_ss = 0.0f;

    if (p.dim <= 4096u) {
        float cached[16];
        uint n_it = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            const float u   = float(upd[c]);
            const float nv0 = metal::fma(w0, u, m0 * s0_src[c]);
            const float nv1 = metal::fma(w1, u, m1 * s1_src[c]);
            const float nv2 = metal::fma(w2, u, m2 * s2_src[c]);
            s0_dst[c] = nv0;
            s1_dst[c] = nv1;
            s2_dst[c] = nv2;
            const float v = metal::fma(rw2, nv2, metal::fma(rw1, nv1, rw0 * nv0));
            cached[n_it++] = v;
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
        uint idx = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            dst_norm[c] = bfloat(cached[idx++] * inv * next_norm_w[c]);
        }
    } else {
        for (uint c = tid; c < p.dim; c += 256u) {
            const float u   = float(upd[c]);
            const float nv0 = metal::fma(w0, u, m0 * s0_src[c]);
            const float nv1 = metal::fma(w1, u, m1 * s1_src[c]);
            const float nv2 = metal::fma(w2, u, m2 * s2_src[c]);
            s0_dst[c] = nv0;
            s1_dst[c] = nv1;
            s2_dst[c] = nv2;
            const float v = metal::fma(rw2, nv2, metal::fma(rw1, nv1, rw0 * nv0));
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
            const float v = metal::fma(rw2, s2_dst[c], metal::fma(rw1, s1_dst[c], rw0 * s0_dst[c]));
            dst_norm[c] = bfloat(v * inv * next_norm_w[c]);
        }
    }
}

// Fused MoE Merge (`routed + shared`) + Wide-Residual Write + Next-Sublayer Read & RMSNorm.
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncr_write_sum_bf16_read_norm(
    const device float*        src_streams  [[buffer(0)]],
    const device bfloat*       routed_bf16  [[buffer(1)]],
    const device bfloat*       shared_bf16  [[buffer(2)]],
    const device float*        hc_mix       [[buffer(3)]],
    const device float*        hc_write     [[buffer(4)]],
    device float*              dst_streams  [[buffer(5)]],
    const device float*        hc_next_read [[buffer(6)]],
    const device float*        next_norm_w  [[buffer(7)]],
    device bfloat*             norm_out     [[buffer(8)]],
    constant NcrWriteReadParams& p          [[buffer(9)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= p.rows) {
        return;
    }
    const float m0  = hc_mix[0];
    const float m1  = hc_mix[4];
    const float m2  = hc_mix[8];
    const float w0  = hc_write[0];
    const float w1  = hc_write[1];
    const float w2  = hc_write[2];
    const float rw0 = hc_next_read[0];
    const float rw1 = hc_next_read[1];
    const float rw2 = hc_next_read[2];

    const ulong s_base = ulong(r) * 3ul * p.dim;
    const device float* s0_src = src_streams + s_base + 0ul * p.dim;
    const device float* s1_src = src_streams + s_base + 1ul * p.dim;
    const device float* s2_src = src_streams + s_base + 2ul * p.dim;
    device float* s0_dst = dst_streams + s_base + 0ul * p.dim;
    device float* s1_dst = dst_streams + s_base + 1ul * p.dim;
    device float* s2_dst = dst_streams + s_base + 2ul * p.dim;
    const device bfloat* r_row = routed_bf16 + ulong(r) * p.dim;
    const device bfloat* s_row = shared_bf16 + ulong(r) * p.dim;
    device bfloat* dst_norm    = norm_out + ulong(r) * p.dim;

    threadgroup float sg_sum[8];
    float local_ss = 0.0f;

    if (p.dim <= 4096u) {
        float cached[16];
        uint n_it = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            const float u   = float(r_row[c]) + float(s_row[c]);
            const float nv0 = metal::fma(w0, u, m0 * s0_src[c]);
            const float nv1 = metal::fma(w1, u, m1 * s1_src[c]);
            const float nv2 = metal::fma(w2, u, m2 * s2_src[c]);
            s0_dst[c] = nv0;
            s1_dst[c] = nv1;
            s2_dst[c] = nv2;
            const float v = metal::fma(rw2, nv2, metal::fma(rw1, nv1, rw0 * nv0));
            cached[n_it++] = v;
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
        uint idx = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            dst_norm[c] = bfloat(cached[idx++] * inv * next_norm_w[c]);
        }
    } else {
        for (uint c = tid; c < p.dim; c += 256u) {
            const float u   = float(r_row[c]) + float(s_row[c]);
            const float nv0 = metal::fma(w0, u, m0 * s0_src[c]);
            const float nv1 = metal::fma(w1, u, m1 * s1_src[c]);
            const float nv2 = metal::fma(w2, u, m2 * s2_src[c]);
            s0_dst[c] = nv0;
            s1_dst[c] = nv1;
            s2_dst[c] = nv2;
            const float v = metal::fma(rw2, nv2, metal::fma(rw1, nv1, rw0 * nv0));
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
            const float v = metal::fma(rw2, s2_dst[c], metal::fma(rw1, s1_dst[c], rw0 * s0_dst[c]));
            dst_norm[c] = bfloat(v * inv * next_norm_w[c]);
        }
    }
}

// =============================================================================
// 2. GDP — Gated DeltaProduct (H=24, Dk=128, Dv=64, J=3, K=4)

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
                tg_decay = nc_exp_gdp_f32(a_neg * nc_softplus_f32(alpha_v + dt_b));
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

// Chunk-8 WY Block-Parallel FP32 Gated DeltaProduct Prefill (`NEMOCHONK_GDP_WY8=1`).
// Uses hardware `simdgroup_float8x8` MMA for `S_0 K^T`, `S_0 Q^T`, and `S <- d*S + U_dec * K`,
// with exact 24x24 unit lower-triangular WY inversion per 8-token chunk (H=24, Dk=128, Dv=64, J=3).
// Grid: (n_heads, 1, 1), TG: (256, 1, 1) (8 SGs x 8 v-rows/SG, full Dk=128 in 16 FP32 MMA tiles/SG)
[[max_total_threads_per_threadgroup(256)]]
kernel void ncg_recurrence_wy8(
    const device float*    qkv_conv [[buffer(0)]], // [rows, 16896]
    const device bfloat*   alpha_in [[buffer(1)]], // [rows, H]
    const device bfloat*   beta_in  [[buffer(2)]], // [rows, J*H] in (j, h) order
    const device float*    ssm_a    [[buffer(3)]], // [H] (negative: -exp(A_log))
    const device float*    dt_bias  [[buffer(4)]], // [H]
    device float*          state_s  [[buffer(5)]], // [H, 64, 128] FP32
    device float*          y_out    [[buffer(6)]], // [rows, H * 64] FP32
    constant NcgStepParams& p       [[buffer(7)]],
    uint h    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (h >= p.n_heads) {
        return;
    }

    alignas(16) threadgroup float sK[24 * 128]; // 12,288 B
    alignas(16) threadgroup float sQ[8 * 128];  //  4,096 B
    alignas(16) threadgroup float sU[64 * 24];  //  6,144 B
    alignas(16) threadgroup float sA[24 * 24];  //  2,304 B
    alignas(16) threadgroup float sM[8 * 24];   //    768 B
    alignas(16) threadgroup float sY[64 * 8];   //  2,048 B
    alignas(16) threadgroup float sDiag[64];    //    256 B
    threadgroup float sBeta[24];
    threadgroup float sLogG[8];
    threadgroup float sCumLogG[9];

    device float* s_head = state_s + ulong(h) * 64ul * 128ul;
    simdgroup_float8x8 s_tile[16];
    for (uint ki = 0u; ki < 16u; ++ki) {
        simdgroup_load(s_tile[ki], s_head + ulong(sg * 8u) * 128ul + ulong(ki * 8u), 128ul);
    }

    const float a_neg       = ssm_a[h];
    const float dt_b        = dt_bias[h];
    const float inv_sqrt_dk = metal::rsqrt(128.0f);
    const uint  k_base_c    = p.n_heads * 128u;
    const uint  v_base_c    = k_base_c * 4u;

    threadgroup float* sg_u = sU + sg * 8u * 24u;
    threadgroup float* sg_y = sY + sg * 8u * 8u;

    for (uint r0 = 0u; r0 < p.rows; r0 += 8u) {
        const uint nc = metal::min(8u, p.rows - r0);

        // 1. Each SG (0..7) loads & normalizes Q and K[0..2] for token t = sg in this chunk.
        const uint t = sg;
        if (t < nc) {
            const uint r = r0 + t;
            const device float* row_qkv = qkv_conv + ulong(r) * p.c_total;
            const device float* qp = row_qkv + ulong(h) * 128ul;
            const float q0 = qp[lane +  0u];
            const float q1 = qp[lane + 32u];
            const float q2 = qp[lane + 64u];
            const float q3 = qp[lane + 96u];
            const float q_sc = metal::rsqrt(metal::simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3) + p.l2_eps) * inv_sqrt_dk;
            sQ[t * 128u + lane +  0u] = q0 * q_sc;
            sQ[t * 128u + lane + 32u] = q1 * q_sc;
            sQ[t * 128u + lane + 64u] = q2 * q_sc;
            sQ[t * 128u + lane + 96u] = q3 * q_sc;

            for (uint j = 0u; j < 3u; ++j) {
                const device float* kp = row_qkv + ulong(k_base_c) + ulong(j * p.n_heads + h) * 128ul;
                const float k0 = kp[lane +  0u];
                const float k1 = kp[lane + 32u];
                const float k2 = kp[lane + 64u];
                const float k3 = kp[lane + 96u];
                const float k_sc = metal::rsqrt(metal::simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3) + p.l2_eps);
                const uint p_row = t * 3u + j;
                sK[p_row * 128u + lane +  0u] = k0 * k_sc;
                sK[p_row * 128u + lane + 32u] = k1 * k_sc;
                sK[p_row * 128u + lane + 64u] = k2 * k_sc;
                sK[p_row * 128u + lane + 96u] = k3 * k_sc;
            }
            if (lane == 0u) {
                const float alpha_v = float(alpha_in[ulong(r) * p.n_heads + h]);
                sLogG[t] = a_neg * nc_softplus_f32(alpha_v + dt_b);
            }
            if (lane < 3u) {
                const float b_raw = float(beta_in[ulong(r) * (3u * p.n_heads) + lane * p.n_heads + h]);
                sBeta[t * 3u + lane] = nc_sigmoid_f32(b_raw);
            }
        } else {
            sQ[t * 128u + lane +  0u] = 0.0f;
            sQ[t * 128u + lane + 32u] = 0.0f;
            sQ[t * 128u + lane + 64u] = 0.0f;
            sQ[t * 128u + lane + 96u] = 0.0f;
            for (uint j = 0u; j < 3u; ++j) {
                const uint p_row = t * 3u + j;
                sK[p_row * 128u + lane +  0u] = 0.0f;
                sK[p_row * 128u + lane + 32u] = 0.0f;
                sK[p_row * 128u + lane + 64u] = 0.0f;
                sK[p_row * 128u + lane + 96u] = 0.0f;
            }
            if (lane == 0u) {
                sLogG[t] = 0.0f;
            }
            if (lane < 3u) {
                sBeta[t * 3u + lane] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (tid == 0u) {
            float acc = 0.0f;
            sCumLogG[0] = 0.0f;
            for (uint ti = 0u; ti < 8u; ++ti) {
                acc += sLogG[ti];
                sCumLogG[ti + 1u] = acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 2. Build 24x24 unit lower-triangular T in sA, 8x24 intra-chunk M in sM, and dec_chunk * I_8 in sDiag.
        for (uint idx = tid; idx < 24u * 24u; idx += 256u) {
            const uint p_i = idx / 24u;
            const uint q_i = idx % 24u;
            float val = 0.0f;
            if (p_i == q_i) {
                val = 1.0f;
            } else if (q_i < p_i) {
                const uint tp = p_i / 3u;
                const uint tq = q_i / 3u;
                const threadgroup float* kp = sK + p_i * 128u;
                const threadgroup float* kq = sK + q_i * 128u;
                float dot = 0.0f;
                for (uint d = 0u; d < 128u; ++d) {
                    dot = metal::fma(kp[d], kq[d], dot);
                }
                const float dec = nc_exp_gdp_f32(sCumLogG[tp + 1u] - sCumLogG[tq + 1u]);
                val = sBeta[p_i] * dec * dot;
            }
            sA[idx] = val;
        }
        if (tid < 8u * 24u) {
            const uint t_i = tid / 24u;
            const uint q_i = tid % 24u;
            const uint tq  = q_i / 3u;
            float val = 0.0f;
            if (tq <= t_i) {
                const threadgroup float* qt = sQ + t_i * 128u;
                const threadgroup float* kq = sK + q_i * 128u;
                float dot = 0.0f;
                for (uint d = 0u; d < 128u; ++d) {
                    dot = metal::fma(qt[d], kq[d], dot);
                }
                const float dec = nc_exp_gdp_f32(sCumLogG[t_i + 1u] - sCumLogG[tq + 1u]);
                val = dec * dot;
            }
            sM[tid] = val;
        }
        if (tid < 64u) {
            const float dec_chunk = nc_exp_gdp_f32(sCumLogG[nc]);
            sDiag[tid] = ((tid >> 3u) == (tid & 7u)) ? dec_chunk : 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 3. Invert T -> A = T^{-1} (24 threads, 1 column each, race-free via register staging).
        float a_col[24];
        if (tid < 24u) {
            const uint c = tid;
            for (uint r = 0u; r < 24u; ++r) {
                a_col[r] = 0.0f;
            }
            a_col[c] = 1.0f;
            for (uint r = c + 1u; r < 24u; ++r) {
                float sum = 0.0f;
                for (uint k = c; k < r; ++k) {
                    sum = metal::fma(sA[r * 24u + k], a_col[k], sum);
                }
                a_col[r] = -sum;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid < 24u) {
            const uint c = tid;
            for (uint r = 0u; r < 24u; ++r) {
                sA[r * 24u + c] = a_col[r];
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // 4. Hardware FP32 MMA: P = S_0 K^T ([8, 24]/SG) and Y_inter = S_0 Q^T ([8, 8]/SG).
        simdgroup_float8x8 p0    = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 p1    = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 p2    = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 y_acc = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint ki = 0u; ki < 16u; ++ki) {
            simdgroup_float8x8 mk0, mk1, mk2, mq;
            simdgroup_load(mk0, sK +  0u * 128u + ki * 8u, 128ul, ulong2(0), true);
            simdgroup_load(mk1, sK +  8u * 128u + ki * 8u, 128ul, ulong2(0), true);
            simdgroup_load(mk2, sK + 16u * 128u + ki * 8u, 128ul, ulong2(0), true);
            simdgroup_load(mq,  sQ +  0u * 128u + ki * 8u, 128ul, ulong2(0), true);
            simdgroup_multiply_accumulate(p0,    s_tile[ki], mk0, p0);
            simdgroup_multiply_accumulate(p1,    s_tile[ki], mk1, p1);
            simdgroup_multiply_accumulate(p2,    s_tile[ki], mk2, p2);
            simdgroup_multiply_accumulate(y_acc, s_tile[ki], mq,  y_acc);
        }
        simdgroup_store(p0,    sg_u +  0u, 24ul);
        simdgroup_store(p1,    sg_u +  8u, 24ul);
        simdgroup_store(p2,    sg_u + 16u, 24ul);
        simdgroup_store(y_acc, sg_y,        8ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 5. Form RHS = beta * (V - D(t,-1) * P), solve U = RHS * A^T, emit y_out, and scale U for state update.
        for (uint idx = lane; idx < 8u * 24u; idx += 32u) {
            const uint vl  = idx / 24u;
            const uint p_i = idx % 24u;
            const uint tp  = p_i / 3u;
            const uint j   = p_i % 3u;
            float v_val = 0.0f;
            if (tp < nc) {
                const device float* row_qkv = qkv_conv + ulong(r0 + tp) * p.c_total;
                v_val = row_qkv[ulong(v_base_c) + ulong(j * p.n_heads + h) * 64ul + (sg * 8u + vl)];
            }
            const float dec_p = nc_exp_gdp_f32(sCumLogG[tp + 1u]);
            sg_u[idx] = sBeta[p_i] * (v_val - dec_p * sg_u[idx]);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        float u_reg[6];
        for (uint k_it = 0u; k_it < 6u; ++k_it) {
            const uint idx = k_it * 32u + lane;
            const uint vl  = idx / 24u;
            const uint p_i = idx % 24u;
            const threadgroup float* rhs_row = sg_u + vl * 24u;
            const threadgroup float* a_row   = sA + p_i * 24u;
            float acc = 0.0f;
            for (uint q_i = 0u; q_i <= p_i; ++q_i) {
                acc = metal::fma(rhs_row[q_i], a_row[q_i], acc);
            }
            u_reg[k_it] = acc;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k_it = 0u; k_it < 6u; ++k_it) {
            sg_u[k_it * 32u + lane] = u_reg[k_it];
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lane; idx < 8u * 8u; idx += 32u) {
            const uint vl  = idx >> 3u;
            const uint t_i = idx & 7u;
            if (t_i < nc) {
                const float dec_t = nc_exp_gdp_f32(sCumLogG[t_i + 1u]);
                float y_val = dec_t * sg_y[idx];
                const threadgroup float* u_row = sg_u + vl * 24u;
                const threadgroup float* m_row = sM + t_i * 24u;
                const uint q_end = t_i * 3u + 3u;
                for (uint q_i = 0u; q_i < q_end; ++q_i) {
                    y_val = metal::fma(u_row[q_i], m_row[q_i], y_val);
                }
                y_out[ulong(r0 + t_i) * (p.n_heads * 64ul) + ulong(h) * 64ul + (sg * 8u + vl)] = y_val;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        for (uint idx = lane; idx < 8u * 24u; idx += 32u) {
            const uint q_i = idx % 24u;
            const uint tq  = q_i / 3u;
            const float dec_end = (tq < nc)
                ? nc_exp_gdp_f32(sCumLogG[nc] - sCumLogG[tq + 1u])
                : 0.0f;
            sg_u[idx] *= dec_end;
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        // 6. Hardware FP32 MMA State Update: S <- dec_chunk * S + U_dec * K.
        simdgroup_float8x8 m_dec, mu0, mu1, mu2;
        simdgroup_load(m_dec, sDiag,       8ul);
        simdgroup_load(mu0,   sg_u +  0u, 24ul);
        simdgroup_load(mu1,   sg_u +  8u, 24ul);
        simdgroup_load(mu2,   sg_u + 16u, 24ul);
        for (uint ki = 0u; ki < 16u; ++ki) {
            simdgroup_multiply(s_tile[ki], s_tile[ki], m_dec);
            simdgroup_float8x8 mk0, mk1, mk2;
            simdgroup_load(mk0, sK +  0u * 128u + ki * 8u, 128ul);
            simdgroup_load(mk1, sK +  8u * 128u + ki * 8u, 128ul);
            simdgroup_load(mk2, sK + 16u * 128u + ki * 8u, 128ul);
            simdgroup_multiply_accumulate(s_tile[ki], mu0, mk0, s_tile[ki]);
            simdgroup_multiply_accumulate(s_tile[ki], mu1, mk1, s_tile[ki]);
            simdgroup_multiply_accumulate(s_tile[ki], mu2, mk2, s_tile[ki]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint ki = 0u; ki < 16u; ++ki) {
        simdgroup_store(s_tile[ki], s_head + ulong(sg * 8u) * 128ul + ulong(ki * 8u), 128ul);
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

// Single-channel K=4 causal depthwise conv1d + in-place state update + SiLU for T=1 decode.
static inline float ncg_conv1_update_silu(
    bfloat bx,
    uint c,
    uint c_total,
    const device float* conv_w,
    device bfloat* conv_state)
{
    const ulong w_off = ulong(c) * 4ul;
    const float w0 = conv_w[w_off + 0ul];
    const float w1 = conv_w[w_off + 1ul];
    const float w2 = conv_w[w_off + 2ul];
    const float w3 = conv_w[w_off + 3ul];

    const bfloat b0 = conv_state[0ul * c_total + c];
    const bfloat b1 = conv_state[1ul * c_total + c];
    const bfloat b2 = conv_state[2ul * c_total + c];
    conv_state[0ul * c_total + c] = b1;
    conv_state[1ul * c_total + c] = b2;
    conv_state[2ul * c_total + c] = bx;

    const float acc = metal::fma(w3, float(bx),
                      metal::fma(w2, float(b2),
                      metal::fma(w1, float(b1), w0 * float(b0))));
    return nc_silu_f32(acc);
}

// Fused 1-Dispatch T=1 GDP (`ncg_conv_silu` + `ncg_recurrence` + `ncg_gate_norm`):
// Eliminates 2 dispatches, 2 barriers, and 73 KB DRAM round-trip (`gdp_qkv_conv` + `gdp_y`)
// per GDP layer (32 layers -> 64 fewer dispatches & barriers per token!).
// Grid: (n_heads, 1, 1), TG: (512, 1, 1) (16 SGs x 4 v-rows/SG = 64 v-rows)
[[max_total_threads_per_threadgroup(512)]]
kernel void ncg_fused_step_1(
    const device bfloat*         q_in       [[buffer(0)]],  // [q_dim]
    const device bfloat*         k_in       [[buffer(1)]],  // [k_dim]
    const device bfloat*         v_in       [[buffer(2)]],  // [v_dim]
    const device bfloat*         z_in       [[buffer(3)]],  // [H * Dv]
    const device bfloat*         alpha_in   [[buffer(4)]],  // [H]
    const device bfloat*         beta_in    [[buffer(5)]],  // [J * H] in (j, h) order
    const device float*          conv_w     [[buffer(6)]],  // [c_total, 4]
    const device float*          ssm_a      [[buffer(7)]],  // [H]
    const device float*          dt_bias    [[buffer(8)]],  // [H]
    const device float*          ssm_norm   [[buffer(9)]],  // [H * Dv]
    device bfloat*               conv_state [[buffer(10)]], // [3, c_total]
    device float*                state_s    [[buffer(11)]], // [H, Dv, Dk] FP32
    device bfloat*               out_bf16   [[buffer(12)]], // [H * Dv]
    constant NcgFusedStep1Params& p         [[buffer(13)]],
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
    threadgroup float tg_y[64];
    threadgroup float tg_beta[3];
    threadgroup float tg_decay;

    const float inv_sqrt_dk = metal::rsqrt(float(p.dk));
    const uint  v_base_c    = p.q_dim + p.k_dim;

    // Stage 1: Fused K=4 Conv1D + conv_state update + SiLU + L2 norm directly into TG SRAM!
    // Every channel in [0, c_total) is owned by exactly one (head h, sg, lane) -> zero races.
    if (sg == 0u) {
        const uint q_off = h * p.dk;
        const float q0 = ncg_conv1_update_silu(q_in[q_off + lane +  0u], q_off + lane +  0u, p.c_total, conv_w, conv_state);
        const float q1 = ncg_conv1_update_silu(q_in[q_off + lane + 32u], q_off + lane + 32u, p.c_total, conv_w, conv_state);
        const float q2 = ncg_conv1_update_silu(q_in[q_off + lane + 64u], q_off + lane + 64u, p.c_total, conv_w, conv_state);
        const float q3 = ncg_conv1_update_silu(q_in[q_off + lane + 96u], q_off + lane + 96u, p.c_total, conv_w, conv_state);
        const float ss = metal::simd_sum(q0 * q0 + q1 * q1 + q2 * q2 + q3 * q3);
        const float sc = metal::rsqrt(ss + p.l2_eps) * inv_sqrt_dk;
        tg_q[lane +  0u] = q0 * sc;
        tg_q[lane + 32u] = q1 * sc;
        tg_q[lane + 64u] = q2 * sc;
        tg_q[lane + 96u] = q3 * sc;
    } else if (sg >= 1u && sg <= p.j_order) {
        const uint j = sg - 1u;
        const uint k_off = (j * p.n_heads + h) * p.dk;
        const uint c_off = p.q_dim + k_off;
        const float k0 = ncg_conv1_update_silu(k_in[k_off + lane +  0u], c_off + lane +  0u, p.c_total, conv_w, conv_state);
        const float k1 = ncg_conv1_update_silu(k_in[k_off + lane + 32u], c_off + lane + 32u, p.c_total, conv_w, conv_state);
        const float k2 = ncg_conv1_update_silu(k_in[k_off + lane + 64u], c_off + lane + 64u, p.c_total, conv_w, conv_state);
        const float k3 = ncg_conv1_update_silu(k_in[k_off + lane + 96u], c_off + lane + 96u, p.c_total, conv_w, conv_state);
        const float ss = metal::simd_sum(k0 * k0 + k1 * k1 + k2 * k2 + k3 * k3);
        const float sc = metal::rsqrt(ss + p.l2_eps);
        tg_k[j][lane +  0u] = k0 * sc;
        tg_k[j][lane + 32u] = k1 * sc;
        tg_k[j][lane + 64u] = k2 * sc;
        tg_k[j][lane + 96u] = k3 * sc;
    } else if (sg >= 4u && sg < 4u + p.j_order) {
        const uint j = sg - 4u;
        const uint v_off = (j * p.n_heads + h) * p.dv;
        const uint c_off = v_base_c + v_off;
        tg_v[j][lane]       = ncg_conv1_update_silu(v_in[v_off + lane],       c_off + lane,       p.c_total, conv_w, conv_state);
        tg_v[j][lane + 32u] = ncg_conv1_update_silu(v_in[v_off + lane + 32u], c_off + lane + 32u, p.c_total, conv_w, conv_state);
        if (j == 0u) {
            if (lane == 0u) {
                const float alpha_v = float(alpha_in[h]);
                tg_decay = nc_exp_gdp_f32(ssm_a[h] * nc_softplus_f32(alpha_v + dt_bias[h]));
            }
            if (lane < p.j_order) {
                const float b_raw = float(beta_in[lane * p.n_heads + h]);
                tg_beta[lane] = nc_sigmoid_f32(b_raw);
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 2: Register-resident J=3 Householder recurrence + in-place S writeback.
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
            tg_y[v_row] = y_val;
        }

        device float4* s4 = reinterpret_cast<device float4*>(s_row);
        s4[0] = float4(s_reg[ 0], s_reg[ 1], s_reg[ 2], s_reg[ 3]);
        s4[1] = float4(s_reg[ 4], s_reg[ 5], s_reg[ 6], s_reg[ 7]);
        s4[2] = float4(s_reg[ 8], s_reg[ 9], s_reg[10], s_reg[11]);
        s4[3] = float4(s_reg[12], s_reg[13], s_reg[14], s_reg[15]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Stage 3: Mamba2 Gated Grouped RMSNorm directly from tg_y[64] -> out_bf16 (zero gdp_y DRAM I/O!).
    if (sg == 0u) {
        const uint w0 = h * p.dv + lane;
        const uint w1 = w0 + 32u;
        const float u0 = tg_y[lane]       * nc_silu_f32(float(z_in[w0]));
        const float u1 = tg_y[lane + 32u] * nc_silu_f32(float(z_in[w1]));
        const float ss = metal::simd_sum(u0 * u0 + u1 * u1);
        const float inv = metal::rsqrt(ss / float(p.dv) + p.rms_eps);
        out_bf16[w0] = bfloat(u0 * inv * ssm_norm[w0]);
        out_bf16[w1] = bfloat(u1 * inv * ssm_norm[w1]);
    }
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

// 12 KiB 2-TG/core H4 FP32 `simdgroup_float8x8` Tiled Lightning Indexer (`NEMOCHONK_FAST_DSA`):
//   - Upper-triangular causal early-out skips 100% of future `(r_base, k_base)` tiles.
//   - 7.6 KiB TG SRAM (`<= 12 KiB` -> 2+ TGs/core on Apple7/8) via union aliasing and BK=16 chunking.
//   - Pure FP32 `simdgroup_float8x8` MMA across all 4 indexer heads simultaneously (reuses sK 4x!).
// Grid: (kv_len.div_ceil(32), rows.div_ceil(16), 1), TG: (128, 1, 1)
union NcaIdxH4Smem {
    struct {
        alignas(16) float sQ[4 * 16 * 20]; // 5,120 B: [4 heads, 16 rows, 16 ch] stride 20
        alignas(16) float sK[16 * 36];     // 2,304 B: [16 ch, 32 keys] stride 36
    } mma;
    alignas(16) float sDot[16 * 32];       // 2,048 B: epilogue scratch
};

[[max_total_threads_per_threadgroup(128)]]
kernel void nca_index_score_tiled_h4(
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

    // Upper-triangular causal early-out: if the first key in this tile is beyond the last
    // query row's causal horizon, fill -INFINITY directly with zero FP8 unpacks or MMAs!
    const uint r_end = metal::min(p.rows, r_base + 16u);
    const uint max_causal_k = p.pos0 + (r_end - 1u);
    if (k_base > max_causal_k) {
        for (uint idx = tid; idx < 16u * 32u; idx += 128u) {
            const uint rm = idx >> 5u;
            const uint j  = idx & 31u;
            const uint r  = r_base + rm;
            const uint l  = k_base + j;
            if (r < p.rows && l < p.kv_len) {
                scores[ulong(r) * p.kv_len + l] = as_type<float>(0xFF800000u);
            }
        }
        return;
    }

    alignas(16) threadgroup NcaIdxH4Smem smem;
    threadgroup float tg_iks[32];
    threadgroup float tg_iw[64]; // [16 rows, 4 heads]

    if (tid < 32u) {
        const uint l = k_base + tid;
        tg_iks[tid] = (l < p.kv_len) ? iks[l] : 0.0f;
    }
    if (tid < 64u) {
        const uint rm = tid >> 2u;
        const uint h  = tid & 3u;
        const uint r  = r_base + rm;
        tg_iw[tid] = (r < p.rows) ? (iw[ulong(r) * 4ul + h] * p.iscale) : 0.0f;
    }

    const uint sg_m = sg >> 1u; // 0 or 1 (rows 0..7 or 8..15)
    const uint sg_n = sg & 1u;  // 0 or 1 (keys 0..15 or 16..31)

    simdgroup_float8x8 acc0[4];
    simdgroup_float8x8 acc1[4];
    for (uint h = 0u; h < 4u; ++h) {
        acc0[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        acc1[h] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint q_row_idx = tid >> 1u;       // 0..63
    const uint q_half    = tid & 1u;        // 0 or 1 (8 elems/thread)
    const uint q_h       = q_row_idx >> 4u; // 0..3
    const uint q_rm      = q_row_idx & 15u; // 0..15
    const uint q_r       = r_base + q_rm;

    const uint kj  = tid & 31u;             // 0..31 (key j)
    const uint kd4 = (tid >> 5u) * 4u;      // 0, 4, 8, 12
    const uint kl  = k_base + kj;

    for (uint k0 = 0u; k0 < 128u; k0 += 16u) {
        // Cooperatively load all 4 heads x 16 rows x 16 ch of BF16 Q -> FP32 sQ (1 uint4/thread)
        threadgroup float* sq_dst = smem.mma.sQ + q_h * (16u * 20u) + q_rm * 20u + q_half * 8u;
        if (q_r < p.rows) {
            const device uint4* qp4 = reinterpret_cast<const device uint4*>(
                iq + (ulong(q_r) * 4ul + q_h) * 128ul + k0 + q_half * 8u);
            const uint4 u = qp4[0];
            const float4 f0 = nc_bf4_to_f4(u.xy);
            const float4 f1 = nc_bf4_to_f4(u.zw);
            sq_dst[0] = f0.x; sq_dst[1] = f0.y; sq_dst[2] = f0.z; sq_dst[3] = f0.w;
            sq_dst[4] = f1.x; sq_dst[5] = f1.y; sq_dst[6] = f1.z; sq_dst[7] = f1.w;
        } else {
            for (uint i = 0u; i < 8u; ++i) {
                sq_dst[i] = 0.0f;
            }
        }

        // Cooperatively unpack 32 keys x 16 ch of FP8 E4M3 -> FP32 sK (1 uint/thread, 0 bank conflicts)
        if (kl < p.kv_len) {
            const device uchar* kp = ik_fp8 + ulong(kl) * 128ul + k0 + kd4;
            const uint packed = *(reinterpret_cast<const device uint*>(kp));
            smem.mma.sK[(kd4 + 0u) * 36u + kj] = nc_fp8_e4m3_to_f32(uchar( packed        & 0xFFu));
            smem.mma.sK[(kd4 + 1u) * 36u + kj] = nc_fp8_e4m3_to_f32(uchar((packed >>  8u) & 0xFFu));
            smem.mma.sK[(kd4 + 2u) * 36u + kj] = nc_fp8_e4m3_to_f32(uchar((packed >> 16u) & 0xFFu));
            smem.mma.sK[(kd4 + 3u) * 36u + kj] = nc_fp8_e4m3_to_f32(uchar( packed >> 24u));
        } else {
            smem.mma.sK[(kd4 + 0u) * 36u + kj] = 0.0f;
            smem.mma.sK[(kd4 + 1u) * 36u + kj] = 0.0f;
            smem.mma.sK[(kd4 + 2u) * 36u + kj] = 0.0f;
            smem.mma.sK[(kd4 + 3u) * 36u + kj] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware FP32 MMA: load mb0/mb1 once per kk and reuse across all 4 heads!
        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 mb0, mb1;
            simdgroup_load(mb0, smem.mma.sK + kk * 36u + (sg_n * 16u + 0u), 36ul);
            simdgroup_load(mb1, smem.mma.sK + kk * 36u + (sg_n * 16u + 8u), 36ul);
            for (uint h = 0u; h < 4u; ++h) {
                simdgroup_float8x8 ma;
                simdgroup_load(ma, smem.mma.sQ + h * (16u * 20u) + (sg_m * 8u) * 20u + kk, 20ul);
                simdgroup_multiply_accumulate(acc0[h], ma, mb0, acc0[h]);
                simdgroup_multiply_accumulate(acc1[h], ma, mb1, acc1[h]);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Epilogue: accumulate weighted ReLU across all 4 heads in registers via aliased sDot[16 * 32].
    float acc_reg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (uint h = 0u; h < 4u; ++h) {
        simdgroup_store(acc0[h], smem.sDot + (sg_m * 8u) * 32u + (sg_n * 16u + 0u), 32ul);
        simdgroup_store(acc1[h], smem.sDot + (sg_m * 8u) * 32u + (sg_n * 16u + 8u), 32ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint k = 0u; k < 4u; ++k) {
            const uint idx = tid + k * 128u;
            const uint rm  = idx >> 5u;
            const uint j   = idx & 31u;
            const float v  = metal::max(smem.sDot[idx] * tg_iks[j], 0.0f);
            acc_reg[k] = metal::fma(tg_iw[rm * 4u + h], v, acc_reg[k]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint k = 0u; k < 4u; ++k) {
        const uint idx = tid + k * 128u;
        const uint rm  = idx >> 5u;
        const uint j   = idx & 31u;
        const uint r   = r_base + rm;
        const uint l   = k_base + j;
        if (r < p.rows && l < p.kv_len) {
            scores[ulong(r) * p.kv_len + l] = (l <= p.pos0 + r) ? acc_reg[k] : as_type<float>(0xFF800000u);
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

// Fast 16-Head-per-TG FP32 MMA Prefill MQA-16 Attention (`NEMOCHONK_FAST_DSA`, `rows > 1`):
//   - Shares 1 KV head across all 16 Q heads in 1 TG (`16x` fewer KV DRAM reads than per-head!)
//   - Uses hardware FP32 `simdgroup_float8x8` MMA for both `Q @ K^T` and `P @ V` (100% FP32!).
//   - 10.2 KiB TG SRAM (2+ TGs/core on Apple7/8), supports both dense and indexed sparse (`topk`).
// Grid: (rows, 1, 1), TG: (128, 1, 1) (4 SGs: sg_h in 0..1 x 8 heads, sg_d in 0..1 x 128 ch)
[[max_total_threads_per_threadgroup(128)]]
kernel void nca_attend_mqa16_tiled(
    const device bfloat*    q_in     [[buffer(0)]], // [rows, 16, 256]
    const device bfloat*    k_cache  [[buffer(1)]], // [max_seq, 256]
    const device bfloat*    v_cache  [[buffer(2)]], // [max_seq, 256]
    const device uint*      topk_idx [[buffer(3)]], // [rows, topk] (used when is_sparse != 0)
    device bfloat*          out_bf16 [[buffer(4)]], // [rows, 16, 256]
    constant NcaAttnParams& p        [[buffer(5)]],
    uint r   [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]],
    uint sg  [[simdgroup_index_in_threadgroup]])
{
    if (r >= p.rows) {
        return;
    }
    const uint sg_h = sg >> 1u; // 0 (heads 0..7) or 1 (heads 8..15)
    const uint sg_d = sg & 1u;  // 0 (ch 0..127) or 1 (ch 128..255)

    alignas(16) threadgroup float sKV[8 * 256];    // 8,192 B
    alignas(16) threadgroup float sS[2 * 16 * 8];  // 1,024 B
    alignas(16) threadgroup float sP[16 * 8];      //   512 B
    alignas(16) threadgroup float sDiag[2 * 64];   //   512 B
    threadgroup uint  sValid[8];                   //    32 B
    threadgroup float sMax[16];                    //    64 B
    threadgroup float sSum[16];                    //    64 B

    if (tid < 16u) {
        sMax[tid] = -3.4028234e38f;
        sSum[tid] = 0.0f;
    }

    const uint ld_row = tid >> 4u;          // 0..7
    const uint ld_c16 = (tid & 15u) * 16u;  // 0, 16, ..., 240

    // Stage Q[16, 256] * scale into FP32 `simdgroup_float8x8` registers (`q_tile[16]` per SG)
    simdgroup_float8x8 q_tile[16];
    simdgroup_float8x8 o_tile[16];
    const device bfloat* q_base = q_in + ulong(r) * 16ul * 256ul;

    for (uint hg = 0u; hg < 2u; ++hg) {
        const device uint4* qp4 = reinterpret_cast<const device uint4*>(
            q_base + ulong(hg * 8u + ld_row) * 256ul + ld_c16);
        const uint4 u0 = qp4[0];
        const uint4 u1 = qp4[1];
        const float4 f0 = nc_bf4_to_f4(u0.xy) * p.scale;
        const float4 f1 = nc_bf4_to_f4(u0.zw) * p.scale;
        const float4 f2 = nc_bf4_to_f4(u1.xy) * p.scale;
        const float4 f3 = nc_bf4_to_f4(u1.zw) * p.scale;
        threadgroup float* qd = sKV + ld_row * 256u + ld_c16;
        qd[ 0] = f0.x; qd[ 1] = f0.y; qd[ 2] = f0.z; qd[ 3] = f0.w;
        qd[ 4] = f1.x; qd[ 5] = f1.y; qd[ 6] = f1.z; qd[ 7] = f1.w;
        qd[ 8] = f2.x; qd[ 9] = f2.y; qd[10] = f2.z; qd[11] = f2.w;
        qd[12] = f3.x; qd[13] = f3.y; qd[14] = f3.z; qd[15] = f3.w;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg_h == hg) {
            for (uint di = 0u; di < 16u; ++di) {
                simdgroup_load(q_tile[di], sKV + ulong(sg_d * 128u + di * 8u), 256ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    for (uint di = 0u; di < 16u; ++di) {
        o_tile[di] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const uint total_items = (p.is_sparse != 0u) ? p.topk : metal::min(p.kv_len, p.pos0 + r + 1u);

    for (uint b0 = 0u; b0 < total_items; b0 += 8u) {
        const uint nb = metal::min(8u, total_items - b0);
        if (tid < 8u) {
            if (tid < nb) {
                const uint idx = b0 + tid;
                const uint pos = (p.is_sparse != 0u) ? topk_idx[ulong(r) * p.topk + idx] : idx;
                sValid[tid] = (pos < p.kv_len && pos <= p.pos0 + r) ? pos : 0xFFFFFFFFu;
            } else {
                sValid[tid] = 0xFFFFFFFFu;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        bool any_valid = false;
        for (uint b = 0u; b < nb; ++b) {
            if (sValid[b] != 0xFFFFFFFFu) {
                any_valid = true;
            }
        }
        if (!any_valid) {
            continue;
        }

        // Load BK=8 K vectors cooperatively into sKV[8, 256]
        const uint kpos = sValid[ld_row];
        threadgroup float* kv_dst = sKV + ld_row * 256u + ld_c16;
        if (kpos != 0xFFFFFFFFu) {
            const device uint4* kp4 = reinterpret_cast<const device uint4*>(
                k_cache + ulong(kpos) * 256ul + ld_c16);
            const uint4 u0 = kp4[0];
            const uint4 u1 = kp4[1];
            const float4 f0 = nc_bf4_to_f4(u0.xy);
            const float4 f1 = nc_bf4_to_f4(u0.zw);
            const float4 f2 = nc_bf4_to_f4(u1.xy);
            const float4 f3 = nc_bf4_to_f4(u1.zw);
            kv_dst[ 0] = f0.x; kv_dst[ 1] = f0.y; kv_dst[ 2] = f0.z; kv_dst[ 3] = f0.w;
            kv_dst[ 4] = f1.x; kv_dst[ 5] = f1.y; kv_dst[ 6] = f1.z; kv_dst[ 7] = f1.w;
            kv_dst[ 8] = f2.x; kv_dst[ 9] = f2.y; kv_dst[10] = f2.z; kv_dst[11] = f2.w;
            kv_dst[12] = f3.x; kv_dst[13] = f3.y; kv_dst[14] = f3.z; kv_dst[15] = f3.w;
        } else {
            for (uint i = 0u; i < 16u; ++i) {
                kv_dst[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware FP32 MMA: S_part[8, 8] = Q[8, 128] @ K[8, 128]^T
        simdgroup_float8x8 s_part = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        for (uint di = 0u; di < 16u; ++di) {
            simdgroup_float8x8 mk;
            simdgroup_load(mk, sKV + ulong(sg_d * 128u + di * 8u), 256ul, ulong2(0), true);
            simdgroup_multiply_accumulate(s_part, q_tile[di], mk, s_part);
        }
        simdgroup_store(s_part, sS + (sg_d * 16u + sg_h * 8u) * 8u, 8ul);
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Online FP32 softmax across all 16 heads (threads 0..15) concurrently with V load!
        if (tid < 16u) {
            const uint h = tid;
            const float m_old = sMax[h];
            const float l_old = sSum[h];
            float m_blk = m_old;
            float sc[8];
            for (uint b = 0u; b < 8u; ++b) {
                if (b < nb && sValid[b] != 0xFFFFFFFFu) {
                    const float s = sS[h * 8u + b] + sS[(16u + h) * 8u + b];
                    sc[b] = s;
                    m_blk = metal::max(m_blk, s);
                } else {
                    sc[b] = -3.4028234e38f;
                }
            }
            const float alpha = (l_old > 0.0f) ? metal::precise::exp(m_old - m_blk) : 0.0f;
            float l_new = l_old * alpha;
            for (uint b = 0u; b < 8u; ++b) {
                float w = 0.0f;
                if (b < nb && sValid[b] != 0xFFFFFFFFu) {
                    w = metal::precise::exp(sc[b] - m_blk);
                    l_new += w;
                }
                sP[h * 8u + b] = w;
            }
            sMax[h] = m_blk;
            sSum[h] = l_new;
            const uint h_blk = h >> 3u;
            const uint hr    = h & 7u;
            threadgroup float* drow = sDiag + h_blk * 64u + hr * 8u;
            for (uint c = 0u; c < 8u; ++c) {
                drow[c] = (c == hr) ? alpha : 0.0f;
            }
        }

        // Load BK=8 V vectors cooperatively into sKV[8, 256]
        if (kpos != 0xFFFFFFFFu) {
            const device uint4* vp4 = reinterpret_cast<const device uint4*>(
                v_cache + ulong(kpos) * 256ul + ld_c16);
            const uint4 u0 = vp4[0];
            const uint4 u1 = vp4[1];
            const float4 f0 = nc_bf4_to_f4(u0.xy);
            const float4 f1 = nc_bf4_to_f4(u0.zw);
            const float4 f2 = nc_bf4_to_f4(u1.xy);
            const float4 f3 = nc_bf4_to_f4(u1.zw);
            kv_dst[ 0] = f0.x; kv_dst[ 1] = f0.y; kv_dst[ 2] = f0.z; kv_dst[ 3] = f0.w;
            kv_dst[ 4] = f1.x; kv_dst[ 5] = f1.y; kv_dst[ 6] = f1.z; kv_dst[ 7] = f1.w;
            kv_dst[ 8] = f2.x; kv_dst[ 9] = f2.y; kv_dst[10] = f2.z; kv_dst[11] = f2.w;
            kv_dst[12] = f3.x; kv_dst[13] = f3.y; kv_dst[14] = f3.z; kv_dst[15] = f3.w;
        } else {
            for (uint i = 0u; i < 16u; ++i) {
                kv_dst[i] = 0.0f;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Hardware FP32 MMA: O = diag(alpha) @ O + P[8, 8] @ V[8, 128]
        simdgroup_float8x8 m_alpha, mp;
        simdgroup_load(m_alpha, sDiag + sg_h * 64u, 8ul);
        simdgroup_load(mp,      sP + (sg_h * 8u) * 8u, 8ul);
        for (uint di = 0u; di < 16u; ++di) {
            simdgroup_multiply(o_tile[di], m_alpha, o_tile[di]);
            simdgroup_float8x8 mv;
            simdgroup_load(mv, sKV + ulong(sg_d * 128u + di * 8u), 256ul);
            simdgroup_multiply_accumulate(o_tile[di], mp, mv, o_tile[di]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // Final normalization O *= diag(1 / l_sum) and BF16 writeback
    if (tid < 16u) {
        const uint h = tid;
        const float inv_l = (sSum[h] > 0.0f) ? (1.0f / sSum[h]) : 0.0f;
        const uint h_blk = h >> 3u;
        const uint hr    = h & 7u;
        threadgroup float* drow = sDiag + h_blk * 64u + hr * 8u;
        for (uint c = 0u; c < 8u; ++c) {
            drow[c] = (c == hr) ? inv_l : 0.0f;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_float8x8 m_inv;
    simdgroup_load(m_inv, sDiag + sg_h * 64u, 8ul);
    for (uint di = 0u; di < 16u; ++di) {
        simdgroup_multiply(o_tile[di], m_inv, o_tile[di]);
    }

    device bfloat* out_base = out_bf16 + ulong(r) * 16ul * 256ul;
    for (uint hg = 0u; hg < 2u; ++hg) {
        if (sg_h == hg) {
            for (uint di = 0u; di < 16u; ++di) {
                simdgroup_store(o_tile[di], sKV + ulong(sg_d * 128u + di * 8u), 256ul);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        const threadgroup float* src = sKV + ld_row * 256u + ld_c16;
        device bfloat* dst = out_base + ulong(hg * 8u + ld_row) * 256ul + ld_c16;
        for (uint i = 0u; i < 16u; ++i) {
            dst[i] = bfloat(src[i]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// Fast 1-Head-per-TG Split-K Decode MQA-16 Attention (`NEMOCHONK_FAST_DSA`, `T = 1`):
//   - 1 SG (32 threads) per (split, head) -> ZERO threadgroup_barriers, 0 B TG SRAM,
//     coalesced 128-bit `uint4` KV loads (32 lanes x 8 BF16 = 256 head_dim), 100% FP32 accum!
//   - Directly compatible with `nca_attend_mqa16_reduce` when `n_splits > 1`.
// Grid: (n_splits, 16, 1), TG: (32, 1, 1)
[[max_total_threads_per_threadgroup(32)]]
kernel void nca_attend_mqa16_dec1h(
    const device bfloat*    q_in     [[buffer(0)]], // [1, 16, 256]
    const device bfloat*    k_cache  [[buffer(1)]], // [max_seq, 256]
    const device bfloat*    v_cache  [[buffer(2)]], // [max_seq, 256]
    const device uint*      topk_idx [[buffer(3)]], // [1, topk] (used when is_sparse != 0)
    device bfloat*          out_bf16 [[buffer(4)]], // [1, 16, 256] (used when n_splits == 1)
    device float*           part_o   [[buffer(5)]], // [1, 16, n_splits, 256] (when n_splits > 1)
    device float2*          part_ml  [[buffer(6)]], // [1, 16, n_splits] (m, l)
    constant NcaAttnParams& p        [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sp = tgid.x;
    const uint h  = tgid.y;
    if (h >= 16u || sp >= p.n_splits) {
        return;
    }

    const device uint4* q4 = reinterpret_cast<const device uint4*>(q_in + ulong(h) * 256ul);
    const uint4 qu = q4[lane];
    const float4 q0 = nc_bf4_to_f4(qu.xy) * p.scale;
    const float4 q1 = nc_bf4_to_f4(qu.zw) * p.scale;

    float4 o0 = float4(0.0f);
    float4 o1 = float4(0.0f);
    float m_max = -3.4028234e38f;
    float l_sum = 0.0f;

    const uint total_items = (p.is_sparse != 0u) ? p.topk : metal::min(p.kv_len, p.pos0 + 1u);
    const uint chunk = (total_items + p.n_splits - 1u) / p.n_splits;
    const uint i_start = sp * chunk;
    const uint i_end   = metal::min(total_items, i_start + chunk);

    for (uint idx = i_start; idx < i_end; ++idx) {
        const uint pos = (p.is_sparse != 0u) ? topk_idx[idx] : idx;
        if (pos >= p.kv_len || pos > p.pos0) {
            continue;
        }
        const device uint4* k4 = reinterpret_cast<const device uint4*>(k_cache + ulong(pos) * 256ul);
        const uint4 ku = k4[lane];
        const float4 k0 = nc_bf4_to_f4(ku.xy);
        const float4 k1 = nc_bf4_to_f4(ku.zw);
        float d = metal::fma(q0.x, k0.x, metal::fma(q0.y, k0.y, metal::fma(q0.z, k0.z, q0.w * k0.w)));
        d = metal::fma(q1.x, k1.x, metal::fma(q1.y, k1.y, metal::fma(q1.z, k1.z, metal::fma(q1.w, k1.w, d))));
        const float score = metal::simd_sum(d);
        const float new_m = metal::max(m_max, score);
        const float alpha = (l_sum > 0.0f) ? metal::precise::exp(m_max - new_m) : 0.0f;
        const float w     = metal::precise::exp(score - new_m);
        l_sum = metal::fma(l_sum, alpha, w);

        const device uint4* v4 = reinterpret_cast<const device uint4*>(v_cache + ulong(pos) * 256ul);
        const uint4 vu = v4[lane];
        o0 = metal::fma(o0, alpha, w * nc_bf4_to_f4(vu.xy));
        o1 = metal::fma(o1, alpha, w * nc_bf4_to_f4(vu.zw));
        m_max = new_m;
    }

    if (p.n_splits == 1u) {
        const float inv_l = (l_sum > 0.0f) ? (1.0f / l_sum) : 0.0f;
        const float4 r0 = o0 * inv_l;
        const float4 r1 = o1 * inv_l;
        device bfloat* dst = out_bf16 + ulong(h) * 256ul + lane * 8u;
        dst[0] = bfloat(r0.x); dst[1] = bfloat(r0.y); dst[2] = bfloat(r0.z); dst[3] = bfloat(r0.w);
        dst[4] = bfloat(r1.x); dst[5] = bfloat(r1.y); dst[6] = bfloat(r1.z); dst[7] = bfloat(r1.w);
    } else {
        const ulong po_base = (ulong(h) * p.n_splits + sp) * 256ul + lane * 8u;
        device float4* dst4 = reinterpret_cast<device float4*>(part_o + po_base);
        dst4[0] = o0;
        dst4[1] = o1;
        if (lane == 0u) {
            part_ml[ulong(h) * p.n_splits + sp] = float2(m_max, l_sum);
        }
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

template <bool BRANCHLESS = true>
static inline float nc_dot4_grid_f32(uint g, uint s4, float4 xv) {
    float w0, w1, w2, w3;
    if (BRANCHLESS) {
        w0 = as_type<float>(as_type<uint>(float( g        & 0xFFu)) ^ (( s4        & 1u) << 31u));
        w1 = as_type<float>(as_type<uint>(float((g >>  8u) & 0xFFu)) ^ (((s4 >> 1u) & 1u) << 31u));
        w2 = as_type<float>(as_type<uint>(float((g >> 16u) & 0xFFu)) ^ (((s4 >> 2u) & 1u) << 31u));
        w3 = as_type<float>(as_type<uint>(float( g >> 24u))          ^ (((s4 >> 3u) & 1u) << 31u));
    } else {
        w0 = float( g        & 0xFFu) * (((s4 & 1u) != 0u) ? -1.0f : 1.0f);
        w1 = float((g >>  8u) & 0xFFu) * (((s4 & 2u) != 0u) ? -1.0f : 1.0f);
        w2 = float((g >> 16u) & 0xFFu) * (((s4 & 4u) != 0u) ? -1.0f : 1.0f);
        w3 = float( g >> 24u)          * (((s4 & 8u) != 0u) ? -1.0f : 1.0f);
    }
    return metal::fma(w3, xv.w, metal::fma(w2, xv.z, metal::fma(w1, xv.y, w0 * xv.x)));
}

// Apple7/8 register-tile `half4` + single-XOR sign IQ grid dot helper (`NEMOCHONK_IQ_REGTILE=1`):
// unpacks 4 grid bytes into `half4`, applies vectorized bit-15 sign XOR in 1 shift+and+xor,
// executes vectorized FP16 `wh * xh` on Apple Silicon's 2x-throughput FP16 ALUs, and reduces in FP32
// to avoid FP16 cancellation error.
static inline float nc_dot4_grid_h4(uint g, uint s4, half4 xh) {
    const uchar4 gb = as_type<uchar4>(g);
    const ushort4 signs = (ushort4(ushort(s4)) << ushort4(15u, 14u, 13u, 12u)) & ushort4(0x8000u);
    const half4 wh = as_type<half4>(as_type<ushort4>(half4(gb)) ^ signs);
    const float4 pf = float4(wh * xh);
    return (pf.x + pf.y) + (pf.z + pf.w);
}

template <bool BRANCHLESS = true, bool REGTILE = false>
static inline float nc_dot4_grid(uint g, uint s4, float4 xv) {
    if (REGTILE) {
        return nc_dot4_grid_h4(g, s4, half4(xv));
    }
    return nc_dot4_grid_f32<BRANCHLESS>(g, s4, xv);
}

template <bool BRANCHLESS = true>
static inline void nc_dequant4_grid_col(uint g, uint s4, float scale, threadgroup half* dst, uint stride) {
    if (BRANCHLESS) {
        const float w0 = as_type<float>(as_type<uint>(float( g        & 0xFFu)) ^ (( s4        & 1u) << 31u));
        const float w1 = as_type<float>(as_type<uint>(float((g >>  8u) & 0xFFu)) ^ (((s4 >> 1u) & 1u) << 31u));
        const float w2 = as_type<float>(as_type<uint>(float((g >> 16u) & 0xFFu)) ^ (((s4 >> 2u) & 1u) << 31u));
        const float w3 = as_type<float>(as_type<uint>(float( g >> 24u))          ^ (((s4 >> 3u) & 1u) << 31u));
        dst[0u * stride] = half(scale * w0);
        dst[1u * stride] = half(scale * w1);
        dst[2u * stride] = half(scale * w2);
        dst[3u * stride] = half(scale * w3);
    } else {
        dst[0u * stride] = half(scale * float( g        & 0xFFu) * (((s4 & 1u) != 0u) ? -1.0f : 1.0f));
        dst[1u * stride] = half(scale * float((g >>  8u) & 0xFFu) * (((s4 & 2u) != 0u) ? -1.0f : 1.0f));
        dst[2u * stride] = half(scale * float((g >> 16u) & 0xFFu) * (((s4 & 4u) != 0u) ? -1.0f : 1.0f));
        dst[3u * stride] = half(scale * float( g >> 24u)          * (((s4 & 8u) != 0u) ? -1.0f : 1.0f));
    }
}

template <uint FMT, bool BRANCHLESS = true, bool NONTEMP = false, bool SPARSE_W2 = false, bool REGTILE = false>
static inline float nc_dot16_blk(
    const device uchar*     blk,
    uint                    l16,
    const device NcIqTables* tbl,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float a_in = 0.0f,
    uint nz4 = 0xFu)
{
    (void)tbl;
    (void)nz4;
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;

    if (FMT == NC_FMT_IQ3S) {
        const uint sc_b = uint(nc_ld_u8_nt<NONTEMP>(blk + 106u + (ib32 >> 1u)));
        const float db = float(nc_ld_half_nt<NONTEMP>(blk)) * float(1u + 2u * ((sc_b >> ((ib32 & 1u) * 4u)) & 0xFu));
        const uint qh = uint(nc_ld_u8_nt<NONTEMP>(blk + 66u + ib32)) >> (hi16 * 4u);
        const uint q4 = nc_ld_u32_unaligned_nt<NONTEMP>(blk + 2u + l16 * 4u);
        const uint sg = uint(nc_ld_u16_nt<NONTEMP>(blk + 74u + l16 * 2u));
        const float d0 = (!SPARSE_W2 || (nz4 & 1u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(tbl->iq3s_grid[(q4 & 0xFFu)          | ((qh << 8u) & 256u)],  sg        & 0xFu, x0) : 0.0f;
        const float d1 = (!SPARSE_W2 || (nz4 & 2u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(tbl->iq3s_grid[((q4 >>  8u) & 0xFFu) | ((qh << 7u) & 256u)], (sg >>  4u) & 0xFu, x1) : 0.0f;
        const float d2 = (!SPARSE_W2 || (nz4 & 4u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(tbl->iq3s_grid[((q4 >> 16u) & 0xFFu) | ((qh << 6u) & 256u)], (sg >>  8u) & 0xFu, x2) : 0.0f;
        const float d3 = (!SPARSE_W2 || (nz4 & 8u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(tbl->iq3s_grid[(q4 >> 24u)           | ((qh << 5u) & 256u)],  sg >> 12u,         x3) : 0.0f;
        return metal::fma(db, (d0 + d1) + (d2 + d3), a_in);
    }

    if (FMT == NC_FMT_IQ3XXS) {
        const uint aux = nc_ld_u32_unaligned_nt<NONTEMP>(blk + 66u + ib32 * 4u);
        const float db = float(nc_ld_half_nt<NONTEMP>(blk)) * (0.5f + float(aux >> 28u)) * 0.5f;
        const uint q4  = nc_ld_u32_unaligned_nt<NONTEMP>(blk + 2u + l16 * 4u);
        const uint sh  = hi16 * 14u;
        float a01 = 0.0f;
        if (!SPARSE_W2 || (nz4 & 3u) != 0u) {
            const uint s0 = nc_parity_signs((aux >> sh) & 127u);
            const float d0 = (!SPARSE_W2 || (nz4 & 1u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(tbl->iq3xxs_grid[ q4        & 0xFFu], s0 & 0xFu, x0) : 0.0f;
            const float d1 = (!SPARSE_W2 || (nz4 & 2u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(tbl->iq3xxs_grid[(q4 >>  8u) & 0xFFu], s0 >> 4u,  x1) : 0.0f;
            a01 = d0 + d1;
        }
        float a23 = 0.0f;
        if (!SPARSE_W2 || (nz4 & 12u) != 0u) {
            const uint s1 = nc_parity_signs((aux >> (sh + 7u)) & 127u);
            const float d2 = (!SPARSE_W2 || (nz4 & 4u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(tbl->iq3xxs_grid[(q4 >> 16u) & 0xFFu], s1 & 0xFu, x2) : 0.0f;
            const float d3 = (!SPARSE_W2 || (nz4 & 8u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(tbl->iq3xxs_grid[ q4 >> 24u],          s1 >> 4u,  x3) : 0.0f;
            a23 = d2 + d3;
        }
        return metal::fma(db, a01 + a23, a_in);
    }

    if (FMT == NC_FMT_IQ2S) {
        const uint sc = (uint(nc_ld_u8_nt<NONTEMP>(blk + 74u + ib32)) >> (hi16 * 4u)) & 0xFu;
        const float db = float(nc_ld_half_nt<NONTEMP>(blk)) * (0.5f + float(sc)) * 0.25f;
        const uint qh = uint(nc_ld_u8_nt<NONTEMP>(blk + 66u + ib32)) >> (hi16 * 4u);
        float a01 = 0.0f;
        if (!SPARSE_W2 || (nz4 & 3u) != 0u) {
            const uint q0 = uint(nc_ld_u8_nt<NONTEMP>(blk + 2u + l16 * 2u + 0u)) | ((qh << 8u) & 0x300u);
            const uint s0 = uint(nc_ld_u8_nt<NONTEMP>(blk + 34u + l16 * 2u + 0u));
            const uint2 g0 = tbl->iq2s_grid[q0];
            const float d0 = (!SPARSE_W2 || (nz4 & 1u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g0.x, s0 & 0xFu, x0) : 0.0f;
            const float d1 = (!SPARSE_W2 || (nz4 & 2u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g0.y, s0 >> 4u,  x1) : 0.0f;
            a01 = d0 + d1;
        }
        float a23 = 0.0f;
        if (!SPARSE_W2 || (nz4 & 12u) != 0u) {
            const uint q1 = uint(nc_ld_u8_nt<NONTEMP>(blk + 2u + l16 * 2u + 1u)) | ((qh << 6u) & 0x300u);
            const uint s1 = uint(nc_ld_u8_nt<NONTEMP>(blk + 34u + l16 * 2u + 1u));
            const uint2 g1 = tbl->iq2s_grid[q1];
            const float d2 = (!SPARSE_W2 || (nz4 & 4u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g1.x, s1 & 0xFu, x2) : 0.0f;
            const float d3 = (!SPARSE_W2 || (nz4 & 8u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g1.y, s1 >> 4u,  x3) : 0.0f;
            a23 = d2 + d3;
        }
        return metal::fma(db, a01 + a23, a_in);
    }

    if (FMT == NC_FMT_IQ2XS) {
        const uint sc = (uint(nc_ld_u8_nt<NONTEMP>(blk + 66u + ib32)) >> (hi16 * 4u)) & 0xFu;
        const float db = float(nc_ld_half_nt<NONTEMP>(blk)) * (0.5f + float(sc)) * 0.25f;
        float a01 = 0.0f;
        if (!SPARSE_W2 || (nz4 & 3u) != 0u) {
            const uint q0 = uint(nc_ld_u16_nt<NONTEMP>(blk + 2u + l16 * 4u + 0u));
            const uint2 g0 = tbl->iq2xs_grid[q0 & 511u];
            const uint s0 = nc_parity_signs(q0 >> 9u);
            const float d0 = (!SPARSE_W2 || (nz4 & 1u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g0.x, s0 & 0xFu, x0) : 0.0f;
            const float d1 = (!SPARSE_W2 || (nz4 & 2u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g0.y, s0 >> 4u,  x1) : 0.0f;
            a01 = d0 + d1;
        }
        float a23 = 0.0f;
        if (!SPARSE_W2 || (nz4 & 12u) != 0u) {
            const uint q1 = uint(nc_ld_u16_nt<NONTEMP>(blk + 2u + l16 * 4u + 2u));
            const uint2 g1 = tbl->iq2xs_grid[q1 & 511u];
            const uint s1 = nc_parity_signs(q1 >> 9u);
            const float d2 = (!SPARSE_W2 || (nz4 & 4u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g1.x, s1 & 0xFu, x2) : 0.0f;
            const float d3 = (!SPARSE_W2 || (nz4 & 8u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g1.y, s1 >> 4u,  x3) : 0.0f;
            a23 = d2 + d3;
        }
        return metal::fma(db, a01 + a23, a_in);
    }

    if (FMT == NC_FMT_IQ2XXS) {
        const device uchar* p8 = blk + 2u + ib32 * 8u;
        const uint aux1 = nc_ld_u32_unaligned_nt<NONTEMP>(p8 + 4u);
        const float db = float(nc_ld_half_nt<NONTEMP>(blk)) * (0.5f + float(aux1 >> 28u)) * 0.25f;
        const uint sh = hi16 * 14u;
        float a01 = 0.0f;
        if (!SPARSE_W2 || (nz4 & 3u) != 0u) {
            const uint2 g0 = tbl->iq2xxs_grid[nc_ld_u8_nt<NONTEMP>(p8 + hi16 * 2u + 0u)];
            const uint s0 = nc_parity_signs((aux1 >> sh) & 127u);
            const float d0 = (!SPARSE_W2 || (nz4 & 1u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g0.x, s0 & 0xFu, x0) : 0.0f;
            const float d1 = (!SPARSE_W2 || (nz4 & 2u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g0.y, s0 >> 4u,  x1) : 0.0f;
            a01 = d0 + d1;
        }
        float a23 = 0.0f;
        if (!SPARSE_W2 || (nz4 & 12u) != 0u) {
            const uint2 g1 = tbl->iq2xxs_grid[nc_ld_u8_nt<NONTEMP>(p8 + hi16 * 2u + 1u)];
            const uint s1 = nc_parity_signs((aux1 >> (sh + 7u)) & 127u);
            const float d2 = (!SPARSE_W2 || (nz4 & 4u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g1.x, s1 & 0xFu, x2) : 0.0f;
            const float d3 = (!SPARSE_W2 || (nz4 & 8u) != 0u) ? nc_dot4_grid<BRANCHLESS, REGTILE>(g1.y, s1 >> 4u,  x3) : 0.0f;
            a23 = d2 + d3;
        }
        return metal::fma(db, a01 + a23, a_in);
    }

    if (FMT == NC_FMT_IQ4XS) {
        const uint scales_h = uint(nc_ld_u16_nt<NONTEMP>(blk + 2u));
        const uint ls = ((uint(nc_ld_u8_nt<NONTEMP>(blk + 4u + (ib32 >> 1u))) >> (4u * (ib32 & 1u))) & 0xFu)
                      | (((scales_h >> (2u * ib32)) & 3u) << 4u);
        const float dl = float(nc_ld_half_nt<NONTEMP>(blk)) * float(int(ls) - 32);
        const device uchar* qs = blk + 8u + ib32 * 16u;
        const uint sh = hi16 * 4u;
        if (SPARSE_W2) {
            float4 acc = float4(0.0f);
            if ((nz4 & 1u) != 0u) {
                const uint q0 = (nc_ld_u32_unaligned_nt<NONTEMP>(qs +  0u) >> sh) & 0x0F0F0F0Fu;
                acc = metal::fma(float4(nc_iq4nl_reg_lut_h4(q0)), x0, acc);
            }
            if ((nz4 & 2u) != 0u) {
                const uint q1 = (nc_ld_u32_unaligned_nt<NONTEMP>(qs +  4u) >> sh) & 0x0F0F0F0Fu;
                acc = metal::fma(float4(nc_iq4nl_reg_lut_h4(q1)), x1, acc);
            }
            if ((nz4 & 4u) != 0u) {
                const uint q2 = (nc_ld_u32_unaligned_nt<NONTEMP>(qs +  8u) >> sh) & 0x0F0F0F0Fu;
                acc = metal::fma(float4(nc_iq4nl_reg_lut_h4(q2)), x2, acc);
            }
            if ((nz4 & 8u) != 0u) {
                const uint q3 = (nc_ld_u32_unaligned_nt<NONTEMP>(qs + 12u) >> sh) & 0x0F0F0F0Fu;
                acc = metal::fma(float4(nc_iq4nl_reg_lut_h4(q3)), x3, acc);
            }
            return metal::fma(dl, (acc.x + acc.y) + (acc.z + acc.w), a_in);
        }
        const uint q0 = (nc_ld_u32_unaligned_nt<NONTEMP>(qs +  0u) >> sh) & 0x0F0F0F0Fu;
        const uint q1 = (nc_ld_u32_unaligned_nt<NONTEMP>(qs +  4u) >> sh) & 0x0F0F0F0Fu;
        const uint q2 = (nc_ld_u32_unaligned_nt<NONTEMP>(qs +  8u) >> sh) & 0x0F0F0F0Fu;
        const uint q3 = (nc_ld_u32_unaligned_nt<NONTEMP>(qs + 12u) >> sh) & 0x0F0F0F0Fu;
        const half4 w0 = nc_iq4nl_reg_lut_h4(q0);
        const half4 w1 = nc_iq4nl_reg_lut_h4(q1);
        const half4 w2 = nc_iq4nl_reg_lut_h4(q2);
        const half4 w3 = nc_iq4nl_reg_lut_h4(q3);
        return metal::fma(dl, nc_dot4_h4f4(w0, x0, w1, x1, w2, x2, w3, x3), a_in);
    }

    // NC_FMT_Q4K (144 B)
    {
        const float d    = float(nc_ld_half_nt<NONTEMP>(blk));
        const float dmin = float(nc_ld_half_nt<NONTEMP>(blk + 2u));
        const device uchar* sc_b = blk + 4u;
        uint sc, mn;
        if (ib32 < 4u) {
            sc = uint(nc_ld_u8_nt<NONTEMP>(sc_b + ib32)) & 63u;
            mn = uint(nc_ld_u8_nt<NONTEMP>(sc_b + ib32 + 4u)) & 63u;
        } else {
            sc = (uint(nc_ld_u8_nt<NONTEMP>(sc_b + ib32 + 4u)) & 0x0Fu) | ((uint(nc_ld_u8_nt<NONTEMP>(sc_b + ib32 - 4u)) >> 6u) << 4u);
            mn = (uint(nc_ld_u8_nt<NONTEMP>(sc_b + ib32 + 4u)) >> 4u)   | ((uint(nc_ld_u8_nt<NONTEMP>(sc_b + ib32))      >> 6u) << 4u);
        }
        const float dl = d * float(sc);
        const float ml = -dmin * float(mn);
        const uint j = ib32 >> 1u;
        const uint sh = (ib32 & 1u) * 4u;
        const device uchar* qs = blk + 16u + j * 32u + hi16 * 16u;
        float dq = 0.0f;
        if (!SPARSE_W2 || (nz4 & 1u) != 0u) {
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs +  0u) >> sh) & 0xFu), x0.x, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs +  1u) >> sh) & 0xFu), x0.y, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs +  2u) >> sh) & 0xFu), x0.z, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs +  3u) >> sh) & 0xFu), x0.w, dq);
        }
        if (!SPARSE_W2 || (nz4 & 2u) != 0u) {
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs +  4u) >> sh) & 0xFu), x1.x, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs +  5u) >> sh) & 0xFu), x1.y, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs +  6u) >> sh) & 0xFu), x1.z, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs +  7u) >> sh) & 0xFu), x1.w, dq);
        }
        if (!SPARSE_W2 || (nz4 & 4u) != 0u) {
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs +  8u) >> sh) & 0xFu), x2.x, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs +  9u) >> sh) & 0xFu), x2.y, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs + 10u) >> sh) & 0xFu), x2.z, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs + 11u) >> sh) & 0xFu), x2.w, dq);
        }
        if (!SPARSE_W2 || (nz4 & 8u) != 0u) {
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs + 12u) >> sh) & 0xFu), x3.x, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs + 13u) >> sh) & 0xFu), x3.y, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs + 14u) >> sh) & 0xFu), x3.z, dq);
            dq = metal::fma(float((nc_ld_u8_nt<NONTEMP>(qs + 15u) >> sh) & 0xFu), x3.w, dq);
        }
        const float4 sx = (x0 + x1) + (x2 + x3);
        const float sum_x = (sx.x + sx.y) + (sx.z + sx.w);
        return a_in + metal::fma(dl, dq, ml * sum_x);
    }
}

// Dequantize 16 weights (`l16 = (ib32 << 1) | hi16`) into transposed TG column `dst[0..15 * stride]`.
template <uint FMT, bool BRANCHLESS = true>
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
        nc_dequant4_grid_col<BRANCHLESS>(tbl->iq3s_grid[(q4 & 0xFFu)          | ((qh << 8u) & 256u)],  sg        & 0xFu, db, dst +  0u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(tbl->iq3s_grid[((q4 >>  8u) & 0xFFu) | ((qh << 7u) & 256u)], (sg >>  4u) & 0xFu, db, dst +  4u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(tbl->iq3s_grid[((q4 >> 16u) & 0xFFu) | ((qh << 6u) & 256u)], (sg >>  8u) & 0xFu, db, dst +  8u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(tbl->iq3s_grid[(q4 >> 24u)           | ((qh << 5u) & 256u)],  sg >> 12u,         db, dst + 12u * stride, stride);
        return;
    }

    if (FMT == NC_FMT_IQ3XXS) {
        const uint aux = nc_ld_u32_unaligned(blk + 66u + ib32 * 4u);
        const float db = float(nc_ld_half(blk)) * (0.5f + float(aux >> 28u)) * 0.5f;
        const uint q4  = nc_ld_u32_unaligned(blk + 2u + l16 * 4u);
        const uint sh  = hi16 * 14u;
        const uint s0  = nc_parity_signs((aux >>  sh)       & 127u);
        const uint s1  = nc_parity_signs((aux >> (sh + 7u)) & 127u);
        nc_dequant4_grid_col<BRANCHLESS>(tbl->iq3xxs_grid[ q4        & 0xFFu], s0 & 0xFu, db, dst +  0u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(tbl->iq3xxs_grid[(q4 >>  8u) & 0xFFu], s0 >> 4u,  db, dst +  4u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(tbl->iq3xxs_grid[(q4 >> 16u) & 0xFFu], s1 & 0xFu, db, dst +  8u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(tbl->iq3xxs_grid[ q4 >> 24u],          s1 >> 4u,  db, dst + 12u * stride, stride);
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
        nc_dequant4_grid_col<BRANCHLESS>(g0.x, s0 & 0xFu, db, dst +  0u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(g0.y, s0 >> 4u,  db, dst +  4u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(g1.x, s1 & 0xFu, db, dst +  8u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(g1.y, s1 >> 4u,  db, dst + 12u * stride, stride);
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
        nc_dequant4_grid_col<BRANCHLESS>(g0.x, s0 & 0xFu, db, dst +  0u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(g0.y, s0 >> 4u,  db, dst +  4u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(g1.x, s1 & 0xFu, db, dst +  8u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(g1.y, s1 >> 4u,  db, dst + 12u * stride, stride);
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
        nc_dequant4_grid_col<BRANCHLESS>(g0.x, s0 & 0xFu, db, dst +  0u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(g0.y, s0 >> 4u,  db, dst +  4u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(g1.x, s1 & 0xFu, db, dst +  8u * stride, stride);
        nc_dequant4_grid_col<BRANCHLESS>(g1.y, s1 >> 4u,  db, dst + 12u * stride, stride);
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
            dst[i * stride] = half(dl * nc_iq4nl_f32((qs[i] >> sh) & 0xFu));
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
template <uint FMT, bool IS_UP, bool BRANCHLESS = true, bool NONTEMP = false, bool SPARSE_W2 = false, bool REGTILE = false>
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
        uint nz4 = 0xFu;
        if (SPARSE_W2) {
            const uint m01 = (u0.x | u0.y) & 0x7FFF7FFFu;
            const uint m23 = (u0.z | u0.w) & 0x7FFF7FFFu;
            const uint m45 = (u1.x | u1.y) & 0x7FFF7FFFu;
            const uint m67 = (u1.z | u1.w) & 0x7FFF7FFFu;
            if ((m01 | m23 | m45 | m67) == 0u) {
                continue;
            }
            nz4 = ((m01 != 0u) ? 1u : 0u)
                | ((m23 != 0u) ? 2u : 0u)
                | ((m45 != 0u) ? 4u : 0u)
                | ((m67 != 0u) ? 8u : 0u);
        }
        const float4 x0 = nc_bf4_to_f4(u0.xy);
        const float4 x1 = nc_bf4_to_f4(u0.zw);
        const float4 x2 = nc_bf4_to_f4(u1.xy);
        const float4 x3 = nc_bf4_to_f4(u1.zw);
        const uint boff = sb * blk_u;
        a0 = nc_dot16_blk<FMT, BRANCHLESS, NONTEMP, SPARSE_W2, REGTILE>(w0 + boff, l16, tbl, x0, x1, x2, x3, a0, nz4);
        a1 = nc_dot16_blk<FMT, BRANCHLESS, NONTEMP, SPARSE_W2, REGTILE>(w1 + boff, l16, tbl, x0, x1, x2, x3, a1, nz4);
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

// Supports both Full-Resident and Split-Pass / Wave-Streamed SLRU (`slot_map[e]`),
// optional compact active-tile indirection (`active_tiles`), and parallel `sX || sW` staging.
// Grid: (n_out.div_ceil(32), active_or_max_tiles, 1), TG: (128, 1, 1)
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
    const device uint*      active_tiles,
    constant NcmMoeParams&  p,
    threadgroup NcmGroupedSmem& smem,
    uint2 tgid, uint tid, uint sg)
{
    uint tile_id;
    if (p.use_active_tiles != 0u) {
        if (tgid.y >= p.active_tile_count) {
            return;
        }
        tile_id = active_tiles[tgid.y];
    } else {
        tile_id = tgid.y;
    }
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

    const device bfloat* my_x_ptr = nullptr;
    const device uchar*  my_w_row = nullptr;
    const bool use_fast_stage   = (p.fast_stage & 1u) != 0u;
    const bool use_legacy_signs = (p.fast_stage & 2u) != 0u;
    const bool use_trim8        = (p.fast_stage & 4u) != 0u;
    if (use_fast_stage) {
        if (tid >= 64u) {
            const uint tid_x = tid - 64u;
            const uint rm = tid_x >> 1u;
            if (rm < m_cnt) {
                const uint row_i = IS_UP ? sorted_toks[m_start + rm] : sorted_slots[m_start + rm];
                my_x_ptr = x_in + ulong(row_i) * p.k_dim + ulong((tid_x & 1u) * 16u);
            }
        } else {
            const uint out_r = n_base + (tid >> 1u);
            if (out_r < p.n_out) {
                my_w_row = w_exp + ulong(out_r) * row_b;
            }
        }
    }

    const uint sg_m    = sg >> 1u; // 0 or 1 (rows 0..15 or 16..31)
    const uint sg_n    = sg & 1u;  // 0 or 1 (cols 0..15 or 16..31)
    const uint sg_row0 = sg_m * 16u;
    const bool run_top8 = !use_trim8 || (m_cnt > sg_row0);
    const bool run_bot8 = !use_trim8 || (m_cnt > sg_row0 + 8u);

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k_dim; k0 += 32u) {
        const uint sb   = k0 >> 8u;
        const uint ib32 = (k0 >> 5u) & 7u;

        if (use_fast_stage) {
            // Parallel staging: SGs 0..1 (tid < 64) dequantize sW while SGs 2..3 (tid >= 64)
            // vector-load sX (2x uint4 -> 4x half4 per thread, hoisted row pointers).
            if (tid < 64u) {
                const uint rn   = tid >> 1u;
                const uint hi16 = tid & 1u;
                threadgroup half* dst_col = smem.tiles.sW + (hi16 * 16u) * 36u + rn;
                if (my_w_row != nullptr) {
                    if (use_legacy_signs) {
                        nc_dequant16_blk_col<FMT, false>(my_w_row + ulong(sb) * blk_u, (ib32 << 1u) | hi16, tbl, dst_col, 36u);
                    } else {
                        nc_dequant16_blk_col<FMT, true>(my_w_row + ulong(sb) * blk_u, (ib32 << 1u) | hi16, tbl, dst_col, 36u);
                    }
                } else {
                    for (uint i = 0u; i < 16u; ++i) {
                        dst_col[i * 36u] = half(0.0h);
                    }
                }
            } else {
                const uint tid_x  = tid - 64u;
                const uint rm     = tid_x >> 1u;
                const uint half_k = tid_x & 1u;
                threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(
                    smem.tiles.sX + rm * 36u + half_k * 16u);
                if (my_x_ptr != nullptr) {
                    const device uint4* x4 = reinterpret_cast<const device uint4*>(my_x_ptr + k0);
                    const uint4 u0 = x4[0];
                    const uint4 u1 = x4[1];
                    dst4[0] = half4(nc_bf4_to_f4(u0.xy));
                    dst4[1] = half4(nc_bf4_to_f4(u0.zw));
                    dst4[2] = half4(nc_bf4_to_f4(u1.xy));
                    dst4[3] = half4(nc_bf4_to_f4(u1.zw));
                } else {
                    const half4 z = half4(0.0h);
                    dst4[0] = z;
                    dst4[1] = z;
                    dst4[2] = z;
                    dst4[3] = z;
                }
            }
        } else {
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
                    if (use_legacy_signs) {
                        nc_dequant16_blk_col<FMT, false>(blk, (ib32 << 1u) | hi16, tbl, dst_col, 36u);
                    } else {
                        nc_dequant16_blk_col<FMT, true>(blk, (ib32 << 1u) | hi16, tbl, dst_col, 36u);
                    }
                } else {
                    for (uint i = 0u; i < 16u; ++i) {
                        dst_col[i * 36u] = half(0.0h);
                    }
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (run_top8) {
            for (uint kk = 0u; kk < 32u; kk += 8u) {
                simdgroup_half8x8 ma0, mb0, mb1;
                simdgroup_load(ma0, smem.tiles.sX + (sg_row0 + 0u) * 36u + kk, 36u);
                simdgroup_load(mb0, smem.tiles.sW + kk * 36u + (sg_n * 16u + 0u), 36u);
                simdgroup_load(mb1, smem.tiles.sW + kk * 36u + (sg_n * 16u + 8u), 36u);
                simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
                simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
                if (run_bot8) {
                    simdgroup_half8x8 ma1;
                    simdgroup_load(ma1, smem.tiles.sX + (sg_row0 + 8u) * 36u + kk, 36u);
                    simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
                    simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (run_top8) {
        threadgroup float* sg_c = smem.c_out + sg * 256u;
        simdgroup_store(acc00, sg_c + 0u * 16u + 0u, 16u);
        simdgroup_store(acc01, sg_c + 0u * 16u + 8u, 16u);
        if (run_bot8) {
            simdgroup_store(acc10, sg_c + 8u * 16u + 0u, 16u);
            simdgroup_store(acc11, sg_c + 8u * 16u + 8u, 16u);
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);

        const uint lane = tid & 31u;
        const uint lim = run_bot8 ? 256u : 128u;
        for (uint i = lane; i < lim; i += 32u) {
            const uint rm = sg_row0 + (i >> 4u);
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
kernel void ncm_moe_down_##NAME##_decode_sp(                                              \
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
    ncm_moe_decode_impl<FMT, false, true, false, true, false>(x_in, w_base, tbl, topk_ids, slot_map, out_f32, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_up_##NAME##_decode_nt(                                                \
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
    ncm_moe_decode_impl<FMT, true, true, true, false, false>(x_in, w_base, tbl, topk_ids, slot_map, out_bf16, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_down_##NAME##_decode_nt(                                              \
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
    ncm_moe_decode_impl<FMT, false, true, true, false, false>(x_in, w_base, tbl, topk_ids, slot_map, out_f32, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_down_##NAME##_decode_nt_sp(                                           \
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
    ncm_moe_decode_impl<FMT, false, true, true, true, false>(x_in, w_base, tbl, topk_ids, slot_map, out_f32, p, tgid, sg, lane); \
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
    const device uint*       active_tiles [[buffer(11)]],                                 \
    constant NcmMoeParams&   p            [[buffer(12)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint  tid  [[thread_index_in_threadgroup]],                                           \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                        \
{                                                                                         \
    alignas(16) threadgroup NcmGroupedSmem smem;                                          \
    ncm_moe_grouped_impl<FMT, true>(x_in, w_base, tbl, sorted_slots, sorted_toks,         \
        tile_expert, tile_start, tile_count, grp_meta, slot_map, out_bf16, active_tiles,  \
        p, smem, tgid, tid, sg);                                                          \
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
    const device uint*       active_tiles [[buffer(11)]],                                 \
    constant NcmMoeParams&   p            [[buffer(12)]],                                 \
    uint2 tgid [[threadgroup_position_in_grid]],                                          \
    uint  tid  [[thread_index_in_threadgroup]],                                           \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                        \
{                                                                                         \
    alignas(16) threadgroup NcmGroupedSmem smem;                                          \
    ncm_moe_grouped_impl<FMT, false>(x_in, w_base, tbl, sorted_slots, sorted_toks,        \
        tile_expert, tile_start, tile_count, grp_meta, slot_map, out_f32, active_tiles,   \
        p, smem, tgid, tid, sg);                                                          \
}

DEFINE_NCM_MOE_KERNELS(iq3s,   NC_FMT_IQ3S)
DEFINE_NCM_MOE_KERNELS(iq3xxs, NC_FMT_IQ3XXS)
DEFINE_NCM_MOE_KERNELS(iq2s,   NC_FMT_IQ2S)
DEFINE_NCM_MOE_KERNELS(iq2xs,  NC_FMT_IQ2XS)
DEFINE_NCM_MOE_KERNELS(iq2xxs, NC_FMT_IQ2XXS)
DEFINE_NCM_MOE_KERNELS(iq4xs,  NC_FMT_IQ4XS)
DEFINE_NCM_MOE_KERNELS(q4k,    NC_FMT_Q4K)

#undef DEFINE_NCM_MOE_KERNELS

// Legacy ternary-sign variants for paired A/B testing (`NEMOCHONK_BRANCHLESS_SIGNS=0`).
#define DEFINE_NCM_MOE_LEGACY_SIGN_KERNELS(NAME, FMT)                                     \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_up_##NAME##_decode_ls(                                                \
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
    ncm_moe_decode_impl<FMT, true, false, false>(x_in, w_base, tbl, topk_ids, slot_map, out_bf16, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_down_##NAME##_decode_ls(                                              \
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
    ncm_moe_decode_impl<FMT, false, false, false>(x_in, w_base, tbl, topk_ids, slot_map, out_f32, p, tgid, sg, lane); \
}

DEFINE_NCM_MOE_LEGACY_SIGN_KERNELS(iq3s,   NC_FMT_IQ3S)
DEFINE_NCM_MOE_LEGACY_SIGN_KERNELS(iq3xxs, NC_FMT_IQ3XXS)
DEFINE_NCM_MOE_LEGACY_SIGN_KERNELS(iq2s,   NC_FMT_IQ2S)
DEFINE_NCM_MOE_LEGACY_SIGN_KERNELS(iq2xs,  NC_FMT_IQ2XS)
DEFINE_NCM_MOE_LEGACY_SIGN_KERNELS(iq2xxs, NC_FMT_IQ2XXS)

#undef DEFINE_NCM_MOE_LEGACY_SIGN_KERNELS

// Opt-in Apple7/8 FP16 `half4` register-tile + single-XOR sign IQ decode kernels (`NEMOCHONK_IQ_REGTILE=1`).
#define DEFINE_NCM_MOE_REGTILE_KERNELS(NAME, FMT)                                         \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_up_##NAME##_decode_rt(                                                \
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
    ncm_moe_decode_impl<FMT, true, true, false, false, true>(x_in, w_base, tbl, topk_ids, slot_map, out_bf16, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_down_##NAME##_decode_rt(                                              \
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
    ncm_moe_decode_impl<FMT, false, true, false, false, true>(x_in, w_base, tbl, topk_ids, slot_map, out_f32, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_down_##NAME##_decode_rt_sp(                                           \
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
    ncm_moe_decode_impl<FMT, false, true, false, true, true>(x_in, w_base, tbl, topk_ids, slot_map, out_f32, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_up_##NAME##_decode_nt_rt(                                             \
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
    ncm_moe_decode_impl<FMT, true, true, true, false, true>(x_in, w_base, tbl, topk_ids, slot_map, out_bf16, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_down_##NAME##_decode_nt_rt(                                           \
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
    ncm_moe_decode_impl<FMT, false, true, true, false, true>(x_in, w_base, tbl, topk_ids, slot_map, out_f32, p, tgid, sg, lane); \
}                                                                                         \
                                                                                          \
[[max_total_threads_per_threadgroup(128)]]                                                \
kernel void ncm_moe_down_##NAME##_decode_nt_rt_sp(                                        \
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
    ncm_moe_decode_impl<FMT, false, true, true, true, true>(x_in, w_base, tbl, topk_ids, slot_map, out_f32, p, tgid, sg, lane); \
}

DEFINE_NCM_MOE_REGTILE_KERNELS(iq3s,   NC_FMT_IQ3S)
DEFINE_NCM_MOE_REGTILE_KERNELS(iq3xxs, NC_FMT_IQ3XXS)
DEFINE_NCM_MOE_REGTILE_KERNELS(iq2s,   NC_FMT_IQ2S)
DEFINE_NCM_MOE_REGTILE_KERNELS(iq2xs,  NC_FMT_IQ2XS)
DEFINE_NCM_MOE_REGTILE_KERNELS(iq2xxs, NC_FMT_IQ2XXS)

#undef DEFINE_NCM_MOE_REGTILE_KERNELS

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
    const device uint*       active_tiles [[buffer(11)]],                                  \
    constant NcmMoeParams&   p            [[buffer(12)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                           \
    uint  tid  [[thread_index_in_threadgroup]],                                            \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                         \
{                                                                                          \
    uint tile_id;                                                                          \
    if (p.use_active_tiles != 0u) {                                                        \
        if (tgid.y >= p.active_tile_count) {                                               \
            return;                                                                        \
        }                                                                                  \
        tile_id = active_tiles[tgid.y];                                                    \
    } else {                                                                               \
        tile_id = tgid.y;                                                                  \
    }                                                                                      \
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
    const device bfloat* my_x_ptr = nullptr;                                               \
    const device uchar*  my_w_row = nullptr;                                               \
    const bool use_fast_stage = (p.fast_stage & 1u) != 0u;                                 \
    const bool use_trim8      = (p.fast_stage & 4u) != 0u;                                 \
    if (use_fast_stage) {                                                                  \
        if (tid >= 64u) {                                                                  \
            const uint tid_x = tid - 64u;                                                  \
            const uint rm = tid_x >> 1u;                                                   \
            if (rm < m_cnt) {                                                              \
                const uint row_i = sorted_toks[m_start + rm];                              \
                my_x_ptr = x_in + ulong(row_i) * p.k_dim + ulong((tid_x & 1u) * 16u);      \
            }                                                                              \
        } else {                                                                           \
            const uint out_r = n_base + (tid >> 1u);                                       \
            if (out_r < p.n_out) {                                                         \
                my_w_row = w_exp + ulong(out_r) * row_b;                                   \
            }                                                                              \
        }                                                                                  \
    }                                                                                      \
    const uint sg_m     = sg >> 1u;                                                        \
    const uint sg_n     = sg & 1u;                                                         \
    const uint sg_row0  = sg_m * 16u;                                                      \
    const bool run_top8 = !use_trim8 || (m_cnt > sg_row0);                                 \
    const bool run_bot8 = !use_trim8 || (m_cnt > sg_row0 + 8u);                            \
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    for (uint k0 = 0u; k0 < p.k_dim; k0 += 32u) {                                          \
        const uint sb   = k0 >> 8u;                                                        \
        const uint ib32 = (k0 >> 5u) & 7u;                                                 \
        if (use_fast_stage) {                                                              \
            if (tid < 64u) {                                                               \
                const uint rn   = tid >> 1u;                                               \
                const uint hi16 = tid & 1u;                                                \
                threadgroup half* dst_col = smem.tiles.sW + (hi16 * 16u) * 36u + rn;       \
                if (my_w_row != nullptr) {                                                 \
                    DEQ_FN(my_w_row + ulong(sb) * blk_u, (ib32 << 1u) | hi16, tg_grid, dst_col, 36u); \
                } else {                                                                   \
                    for (uint i = 0u; i < 16u; ++i) {                                      \
                        dst_col[i * 36u] = half(0.0h);                                     \
                    }                                                                      \
                }                                                                          \
            } else {                                                                       \
                const uint tid_x  = tid - 64u;                                             \
                const uint rm     = tid_x >> 1u;                                           \
                const uint half_k = tid_x & 1u;                                            \
                threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(            \
                    smem.tiles.sX + rm * 36u + half_k * 16u);                              \
                if (my_x_ptr != nullptr) {                                                 \
                    const device uint4* x4 = reinterpret_cast<const device uint4*>(my_x_ptr + k0); \
                    const uint4 u0 = x4[0];                                                \
                    const uint4 u1 = x4[1];                                                \
                    dst4[0] = half4(nc_bf4_to_f4(u0.xy));                                  \
                    dst4[1] = half4(nc_bf4_to_f4(u0.zw));                                  \
                    dst4[2] = half4(nc_bf4_to_f4(u1.xy));                                  \
                    dst4[3] = half4(nc_bf4_to_f4(u1.zw));                                  \
                } else {                                                                   \
                    const half4 z = half4(0.0h);                                           \
                    dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;                    \
                }                                                                          \
            }                                                                              \
        } else {                                                                           \
            for (uint idx = tid; idx < 32u * 32u; idx += 128u) {                           \
                const uint rm = idx >> 5u;                                                 \
                const uint ck = idx & 31u;                                                 \
                half hv = half(0.0h);                                                      \
                if (rm < m_cnt) {                                                          \
                    const uint row_i = sorted_toks[m_start + rm];                          \
                    hv = half(float(x_in[ulong(row_i) * p.k_dim + k0 + ck]));              \
                }                                                                          \
                smem.tiles.sX[rm * 36u + ck] = hv;                                         \
            }                                                                              \
            if (tid < 64u) {                                                               \
                const uint rn   = tid >> 1u;                                               \
                const uint hi16 = tid & 1u;                                                \
                const uint out_r = n_base + rn;                                            \
                threadgroup half* dst_col = smem.tiles.sW + (hi16 * 16u) * 36u + rn;       \
                if (out_r < p.n_out) {                                                     \
                    const device uchar* blk = w_exp + ulong(out_r) * row_b + ulong(sb) * blk_u; \
                    DEQ_FN(blk, (ib32 << 1u) | hi16, tg_grid, dst_col, 36u);               \
                } else {                                                                   \
                    for (uint i = 0u; i < 16u; ++i) {                                      \
                        dst_col[i * 36u] = half(0.0h);                                     \
                    }                                                                      \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
        if (run_top8) {                                                                    \
            for (uint kk = 0u; kk < 32u; kk += 8u) {                                       \
                simdgroup_half8x8 ma0, mb0, mb1;                                           \
                simdgroup_load(ma0, smem.tiles.sX + (sg_row0 + 0u) * 36u + kk, 36u);       \
                simdgroup_load(mb0, smem.tiles.sW + kk * 36u + (sg_n * 16u + 0u), 36u);    \
                simdgroup_load(mb1, smem.tiles.sW + kk * 36u + (sg_n * 16u + 8u), 36u);    \
                simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);                     \
                simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);                     \
                if (run_bot8) {                                                            \
                    simdgroup_half8x8 ma1;                                                 \
                    simdgroup_load(ma1, smem.tiles.sX + (sg_row0 + 8u) * 36u + kk, 36u);   \
                    simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);                 \
                    simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);                 \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
    }                                                                                      \
    if (run_top8) {                                                                        \
        threadgroup float* sg_c = smem.c_out + sg * 256u;                                  \
        simdgroup_store(acc00, sg_c + 0u * 16u + 0u, 16u);                                 \
        simdgroup_store(acc01, sg_c + 0u * 16u + 8u, 16u);                                 \
        if (run_bot8) {                                                                    \
            simdgroup_store(acc10, sg_c + 8u * 16u + 0u, 16u);                             \
            simdgroup_store(acc11, sg_c + 8u * 16u + 8u, 16u);                             \
        }                                                                                  \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                     \
        const uint lane = tid & 31u;                                                       \
        const uint lim  = run_bot8 ? 256u : 128u;                                          \
        for (uint i = lane; i < lim; i += 32u) {                                           \
            const uint rm = sg_row0 + (i >> 4u);                                           \
            const uint rn = sg_n * 16u + (i & 15u);                                        \
            if (rm < m_cnt && n_base + rn < p.n_out) {                                     \
                const uint s_idx = sorted_slots[m_start + rm];                             \
                out_bf16[ulong(s_idx) * p.n_out + (n_base + rn)] =                         \
                    bfloat(nc_clamped_relu2_f32(sg_c[i]));                                 \
            }                                                                              \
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
    const device uint*       active_tiles [[buffer(11)]],                                  \
    constant NcmMoeParams&   p            [[buffer(12)]],                                  \
    uint2 tgid [[threadgroup_position_in_grid]],                                           \
    uint  tid  [[thread_index_in_threadgroup]],                                            \
    uint  sg   [[simdgroup_index_in_threadgroup]])                                         \
{                                                                                          \
    (void)sorted_toks;                                                                     \
    uint tile_id;                                                                          \
    if (p.use_active_tiles != 0u) {                                                        \
        if (tgid.y >= p.active_tile_count) {                                               \
            return;                                                                        \
        }                                                                                  \
        tile_id = active_tiles[tgid.y];                                                    \
    } else {                                                                               \
        tile_id = tgid.y;                                                                  \
    }                                                                                      \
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
    const device bfloat* my_x_ptr = nullptr;                                               \
    const device uchar*  my_w_row = nullptr;                                               \
    const bool use_fast_stage = (p.fast_stage & 1u) != 0u;                                 \
    const bool use_trim8      = (p.fast_stage & 4u) != 0u;                                 \
    if (use_fast_stage) {                                                                  \
        if (tid >= 64u) {                                                                  \
            const uint tid_x = tid - 64u;                                                  \
            const uint rm = tid_x >> 1u;                                                   \
            if (rm < m_cnt) {                                                              \
                const uint row_i = sorted_slots[m_start + rm];                             \
                my_x_ptr = x_in + ulong(row_i) * p.k_dim + ulong((tid_x & 1u) * 16u);      \
            }                                                                              \
        } else {                                                                           \
            const uint out_r = n_base + (tid >> 1u);                                       \
            if (out_r < p.n_out) {                                                         \
                my_w_row = w_exp + ulong(out_r) * row_b;                                   \
            }                                                                              \
        }                                                                                  \
    }                                                                                      \
    const uint sg_m     = sg >> 1u;                                                        \
    const uint sg_n     = sg & 1u;                                                         \
    const uint sg_row0  = sg_m * 16u;                                                      \
    const bool run_top8 = !use_trim8 || (m_cnt > sg_row0);                                 \
    const bool run_bot8 = !use_trim8 || (m_cnt > sg_row0 + 8u);                            \
    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);            \
    for (uint k0 = 0u; k0 < p.k_dim; k0 += 32u) {                                          \
        const uint sb   = k0 >> 8u;                                                        \
        const uint ib32 = (k0 >> 5u) & 7u;                                                 \
        if (use_fast_stage) {                                                              \
            if (tid < 64u) {                                                               \
                const uint rn   = tid >> 1u;                                               \
                const uint hi16 = tid & 1u;                                                \
                threadgroup half* dst_col = smem.tiles.sW + (hi16 * 16u) * 36u + rn;       \
                if (my_w_row != nullptr) {                                                 \
                    DEQ_FN(my_w_row + ulong(sb) * blk_u, (ib32 << 1u) | hi16, tg_grid, dst_col, 36u); \
                } else {                                                                   \
                    for (uint i = 0u; i < 16u; ++i) {                                      \
                        dst_col[i * 36u] = half(0.0h);                                     \
                    }                                                                      \
                }                                                                          \
            } else {                                                                       \
                const uint tid_x  = tid - 64u;                                             \
                const uint rm     = tid_x >> 1u;                                           \
                const uint half_k = tid_x & 1u;                                            \
                threadgroup half4* dst4 = reinterpret_cast<threadgroup half4*>(            \
                    smem.tiles.sX + rm * 36u + half_k * 16u);                              \
                if (my_x_ptr != nullptr) {                                                 \
                    const device uint4* x4 = reinterpret_cast<const device uint4*>(my_x_ptr + k0); \
                    const uint4 u0 = x4[0];                                                \
                    const uint4 u1 = x4[1];                                                \
                    dst4[0] = half4(nc_bf4_to_f4(u0.xy));                                  \
                    dst4[1] = half4(nc_bf4_to_f4(u0.zw));                                  \
                    dst4[2] = half4(nc_bf4_to_f4(u1.xy));                                  \
                    dst4[3] = half4(nc_bf4_to_f4(u1.zw));                                  \
                } else {                                                                   \
                    const half4 z = half4(0.0h);                                           \
                    dst4[0] = z; dst4[1] = z; dst4[2] = z; dst4[3] = z;                    \
                }                                                                          \
            }                                                                              \
        } else {                                                                           \
            for (uint idx = tid; idx < 32u * 32u; idx += 128u) {                           \
                const uint rm = idx >> 5u;                                                 \
                const uint ck = idx & 31u;                                                 \
                half hv = half(0.0h);                                                      \
                if (rm < m_cnt) {                                                          \
                    const uint row_i = sorted_slots[m_start + rm];                         \
                    hv = half(float(x_in[ulong(row_i) * p.k_dim + k0 + ck]));              \
                }                                                                          \
                smem.tiles.sX[rm * 36u + ck] = hv;                                         \
            }                                                                              \
            if (tid < 64u) {                                                               \
                const uint rn   = tid >> 1u;                                               \
                const uint hi16 = tid & 1u;                                                \
                const uint out_r = n_base + rn;                                            \
                threadgroup half* dst_col = smem.tiles.sW + (hi16 * 16u) * 36u + rn;       \
                if (out_r < p.n_out) {                                                     \
                    const device uchar* blk = w_exp + ulong(out_r) * row_b + ulong(sb) * blk_u; \
                    DEQ_FN(blk, (ib32 << 1u) | hi16, tg_grid, dst_col, 36u);               \
                } else {                                                                   \
                    for (uint i = 0u; i < 16u; ++i) {                                      \
                        dst_col[i * 36u] = half(0.0h);                                     \
                    }                                                                      \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
        if (run_top8) {                                                                    \
            for (uint kk = 0u; kk < 32u; kk += 8u) {                                       \
                simdgroup_half8x8 ma0, mb0, mb1;                                           \
                simdgroup_load(ma0, smem.tiles.sX + (sg_row0 + 0u) * 36u + kk, 36u);       \
                simdgroup_load(mb0, smem.tiles.sW + kk * 36u + (sg_n * 16u + 0u), 36u);    \
                simdgroup_load(mb1, smem.tiles.sW + kk * 36u + (sg_n * 16u + 8u), 36u);    \
                simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);                     \
                simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);                     \
                if (run_bot8) {                                                            \
                    simdgroup_half8x8 ma1;                                                 \
                    simdgroup_load(ma1, smem.tiles.sX + (sg_row0 + 8u) * 36u + kk, 36u);   \
                    simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);                 \
                    simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);                 \
                }                                                                          \
            }                                                                              \
        }                                                                                  \
        threadgroup_barrier(mem_flags::mem_threadgroup);                                   \
    }                                                                                      \
    if (run_top8) {                                                                        \
        threadgroup float* sg_c = smem.c_out + sg * 256u;                                  \
        simdgroup_store(acc00, sg_c + 0u * 16u + 0u, 16u);                                 \
        simdgroup_store(acc01, sg_c + 0u * 16u + 8u, 16u);                                 \
        if (run_bot8) {                                                                    \
            simdgroup_store(acc10, sg_c + 8u * 16u + 0u, 16u);                             \
            simdgroup_store(acc11, sg_c + 8u * 16u + 8u, 16u);                             \
        }                                                                                  \
        simdgroup_barrier(mem_flags::mem_threadgroup);                                     \
        const uint lane = tid & 31u;                                                       \
        const uint lim  = run_bot8 ? 256u : 128u;                                          \
        for (uint i = lane; i < lim; i += 32u) {                                           \
            const uint rm = sg_row0 + (i >> 4u);                                           \
            const uint rn = sg_n * 16u + (i & 15u);                                        \
            if (rm < m_cnt && n_base + rn < p.n_out) {                                     \
                const uint s_idx = sorted_slots[m_start + rm];                             \
                out_f32[ulong(s_idx) * p.n_out + (n_base + rn)] = sg_c[i];                 \
            }                                                                              \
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

// Tiled FP32xFP32->FP32 MMA Prefill GEMM (`BM=32, BN=32, BK=16`, 4 SGs = 128 threads, ~4.8 KiB TG SRAM).
// Preserves full FP32 precision for F32 router weights (`ffn_gate_inp`) and small projections (`m=4, 24, 72`).
union NcF32MmaSmem {
    struct {
        alignas(16) float sX[32 * 20]; // [BM=32, BK=16] stride 20 (2560 B)
        alignas(16) float sW[16 * 36]; // [BK=16, BN=32] stride 36 (2304 B)
    } tiles;
    alignas(16) float c_out[4 * 256];  // 4 SGs x (16x16) (4096 B)
};

template <bool OUT_F32>
static inline void nc_f32_mat_bf16_mma_impl(
    const device bfloat*      x,
    const device float*       w,
    device void*              y,
    constant NcDenseMatParams& p,
    threadgroup NcF32MmaSmem& smem,
    uint2 tgid, uint tid, uint sg)
{
    const uint n_base = tgid.x * 32u;
    const uint r_base = tgid.y * 32u;
    if (n_base >= p.m || r_base >= p.rows) {
        return;
    }

    const uint sg_m  = sg >> 1u;
    const uint sg_n  = sg & 1u;
    const uint rm_ld = tid >> 2u;         // 0..31
    const uint ck4   = (tid & 3u) * 4u;   // 0, 4, 8, 12
    const uint gr_ld = r_base + rm_ld;
    const uint gn_ld = n_base + rm_ld;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += 16u) {
        threadgroup float* dst_x = smem.tiles.sX + rm_ld * 20u + ck4;
        if (gr_ld < p.rows) {
            const device bfloat* xr = x + ulong(gr_ld) * p.k + k0 + ck4;
            if (k0 + ck4 + 4u <= p.k) {
                dst_x[0] = float(xr[0]);
                dst_x[1] = float(xr[1]);
                dst_x[2] = float(xr[2]);
                dst_x[3] = float(xr[3]);
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    dst_x[i] = (k0 + ck4 + i < p.k) ? float(xr[i]) : 0.0f;
                }
            }
        } else {
            dst_x[0] = 0.0f;
            dst_x[1] = 0.0f;
            dst_x[2] = 0.0f;
            dst_x[3] = 0.0f;
        }

        threadgroup float* dst_w = smem.tiles.sW + ck4 * 36u + rm_ld;
        if (gn_ld < p.m) {
            const device float* wr = w + ulong(gn_ld) * p.k + k0 + ck4;
            if (k0 + ck4 + 4u <= p.k) {
                dst_w[0u * 36u] = wr[0];
                dst_w[1u * 36u] = wr[1];
                dst_w[2u * 36u] = wr[2];
                dst_w[3u * 36u] = wr[3];
            } else {
                for (uint i = 0u; i < 4u; ++i) {
                    dst_w[i * 36u] = (k0 + ck4 + i < p.k) ? wr[i] : 0.0f;
                }
            }
        } else {
            dst_w[0u * 36u] = 0.0f;
            dst_w[1u * 36u] = 0.0f;
            dst_w[2u * 36u] = 0.0f;
            dst_w[3u * 36u] = 0.0f;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 16u; kk += 8u) {
            simdgroup_float8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, smem.tiles.sX + (sg_m * 16u + 0u) * 20u + kk, 20ul);
            simdgroup_load(ma1, smem.tiles.sX + (sg_m * 16u + 8u) * 20u + kk, 20ul);
            simdgroup_load(mb0, smem.tiles.sW + kk * 36u + (sg_n * 16u + 0u), 36ul);
            simdgroup_load(mb1, smem.tiles.sW + kk * 36u + (sg_n * 16u + 8u), 36ul);
            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_c = smem.c_out + sg * 256u;
    simdgroup_store(acc00, sg_c + 0u * 16u + 0u, 16ul);
    simdgroup_store(acc01, sg_c + 0u * 16u + 8u, 16ul);
    simdgroup_store(acc10, sg_c + 8u * 16u + 0u, 16ul);
    simdgroup_store(acc11, sg_c + 8u * 16u + 8u, 16ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 31u;
    for (uint i = lane; i < 256u; i += 32u) {
        const uint gr = r_base + sg_m * 16u + (i >> 4u);
        const uint gn = n_base + sg_n * 16u + (i & 15u);
        if (gr < p.rows && gn < p.m) {
            if (OUT_F32) {
                reinterpret_cast<device float*>(y)[ulong(gr) * p.m + gn] = sg_c[i];
            } else {
                reinterpret_cast<device bfloat*>(y)[ulong(gr) * p.m + gn] = bfloat(sg_c[i]);
            }
        }
    }
}

// Grid: (m.div_ceil(32), rows.div_ceil(32), 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void nc_f32_mat_bf16_to_f32_mma(
    const device bfloat*      x [[buffer(0)]],
    const device float*       w [[buffer(1)]],
    device float*             y [[buffer(2)]],
    constant NcDenseMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    alignas(16) threadgroup NcF32MmaSmem smem;
    nc_f32_mat_bf16_mma_impl<true>(x, w, y, p, smem, tgid, tid, sg);
}

// Grid: (m.div_ceil(32), rows.div_ceil(32), 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void nc_f32_mat_bf16_to_bf16_mma(
    const device bfloat*      x [[buffer(0)]],
    const device float*       w [[buffer(1)]],
    device bfloat*            y [[buffer(2)]],
    constant NcDenseMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    alignas(16) threadgroup NcF32MmaSmem smem;
    nc_f32_mat_bf16_mma_impl<false>(x, w, y, p, smem, tgid, tid, sg);
}

// Tiled FP16xFP16->FP32 MMA Prefill GEMM for BF16 dense matrices (`BM=32, BN=32, BK=32`, 4 SGs = 128 threads).
// Grid: (m.div_ceil(32), rows.div_ceil(32), 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void nc_bf16_mat_bf16_to_bf16_mma(
    const device bfloat*      x [[buffer(0)]],
    const device bfloat*      w [[buffer(1)]],
    device bfloat*            y [[buffer(2)]],
    constant NcDenseMatParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]])
{
    const uint n_base = tgid.x * 32u;
    const uint r_base = tgid.y * 32u;
    if (n_base >= p.m || r_base >= p.rows) {
        return;
    }

    alignas(16) threadgroup NcmGroupedSmem smem;
    const uint sg_m  = sg >> 1u;
    const uint sg_n  = sg & 1u;
    const uint rm_ld = tid >> 2u;         // 0..31
    const uint ck8   = (tid & 3u) * 8u;   // 0, 8, 16, 24
    const uint gr_ld = r_base + rm_ld;
    const uint gn_ld = n_base + rm_ld;

    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint k0 = 0u; k0 < p.k; k0 += 32u) {
        threadgroup half* dst_x = smem.tiles.sX + rm_ld * 36u + ck8;
        if (gr_ld < p.rows) {
            const device bfloat* xr = x + ulong(gr_ld) * p.k + k0 + ck8;
            if (k0 + ck8 + 8u <= p.k) {
                for (uint i = 0u; i < 8u; ++i) {
                    dst_x[i] = half(float(xr[i]));
                }
            } else {
                for (uint i = 0u; i < 8u; ++i) {
                    dst_x[i] = (k0 + ck8 + i < p.k) ? half(float(xr[i])) : half(0.0h);
                }
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) {
                dst_x[i] = half(0.0h);
            }
        }

        threadgroup half* dst_w = smem.tiles.sW + ck8 * 36u + rm_ld;
        if (gn_ld < p.m) {
            const device bfloat* wr = w + ulong(gn_ld) * p.k + k0 + ck8;
            if (k0 + ck8 + 8u <= p.k) {
                for (uint i = 0u; i < 8u; ++i) {
                    dst_w[i * 36u] = half(float(wr[i]));
                }
            } else {
                for (uint i = 0u; i < 8u; ++i) {
                    dst_w[i * 36u] = (k0 + ck8 + i < p.k) ? half(float(wr[i])) : half(0.0h);
                }
            }
        } else {
            for (uint i = 0u; i < 8u; ++i) {
                dst_w[i * 36u] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint kk = 0u; kk < 32u; kk += 8u) {
            simdgroup_half8x8 ma0, ma1, mb0, mb1;
            simdgroup_load(ma0, smem.tiles.sX + (sg_m * 16u + 0u) * 36u + kk, 36ul);
            simdgroup_load(ma1, smem.tiles.sX + (sg_m * 16u + 8u) * 36u + kk, 36ul);
            simdgroup_load(mb0, smem.tiles.sW + kk * 36u + (sg_n * 16u + 0u), 36ul);
            simdgroup_load(mb1, smem.tiles.sW + kk * 36u + (sg_n * 16u + 8u), 36ul);
            simdgroup_multiply_accumulate(acc00, ma0, mb0, acc00);
            simdgroup_multiply_accumulate(acc01, ma0, mb1, acc01);
            simdgroup_multiply_accumulate(acc10, ma1, mb0, acc10);
            simdgroup_multiply_accumulate(acc11, ma1, mb1, acc11);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* sg_c = smem.c_out + sg * 256u;
    simdgroup_store(acc00, sg_c + 0u * 16u + 0u, 16ul);
    simdgroup_store(acc01, sg_c + 0u * 16u + 8u, 16ul);
    simdgroup_store(acc10, sg_c + 8u * 16u + 0u, 16ul);
    simdgroup_store(acc11, sg_c + 8u * 16u + 8u, 16ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint lane = tid & 31u;
    for (uint i = lane; i < 256u; i += 32u) {
        const uint gr = r_base + sg_m * 16u + (i >> 4u);
        const uint gn = n_base + sg_n * 16u + (i & 15u);
        if (gr < p.rows && gn < p.m) {
            y[ulong(gr) * p.m + gn] = bfloat(sg_c[i]);
        }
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

// =============================================================================
// 6. Two-Phase S=16 Sorted 0-ULP Cauchy-Schwarz Pruned IQ4_XS LM Head (`T = 1`)
//    (`NEMOCHONK_CAUCHY_LM_HEAD`, default ON)
// =============================================================================

static inline float nc_iq4xs_dot16_exact(
    const device uchar* blk,
    uint l16,
    float4 x0, float4 x1, float4 x2, float4 x3)
{
    const uint ib32 = l16 >> 1u;
    const uint hi16 = l16 & 1u;
    const uint scales_h = uint(nc_ld_u16(blk + 2u));
    const uint ls = ((uint(blk[4u + (ib32 >> 1u)]) >> (4u * (ib32 & 1u))) & 0xFu)
                  | (((scales_h >> (2u * ib32)) & 3u) << 4u);
    const float dl = float(nc_ld_half(blk)) * float(int(ls) - 32);
    const uint sh = hi16 * 4u;
    const device uint* qs = reinterpret_cast<const device uint*>(blk + 8u + ib32 * 16u);
    const half4 w0 = nc_iq4nl_reg_lut_h4((qs[0] >> sh) & 0x0F0F0F0Fu);
    const half4 w1 = nc_iq4nl_reg_lut_h4((qs[1] >> sh) & 0x0F0F0F0Fu);
    const half4 w2 = nc_iq4nl_reg_lut_h4((qs[2] >> sh) & 0x0F0F0F0Fu);
    const half4 w3 = nc_iq4nl_reg_lut_h4((qs[3] >> sh) & 0x0F0F0F0Fu);
    return dl * nc_dot4_h4f4(w0, x0, w1, x1, w2, x2, w3, x3);
}

static inline bool nc_cauchy_better(float cur_v, uint cur_i, float best_v, uint best_i) {
    if (metal::isnan(cur_v)) {
        return false;
    }
    if (metal::isnan(best_v)) {
        return true;
    }
    return (cur_v > best_v) || ((cur_v == best_v) && (cur_i < best_i));
}

constant uint NC_CAUCHY_MAX_CANDS = 4096u;

// Prep: compute exact FP32 ||x||_2 from BF16 `norm_x` and reset GPU state buffer:
//   state_u32[0] (`atomic_uint`) = running max `ordered_u32(best_val)`
//   state_u32[1] (`atomic_uint`) = candidate count in `cand_pairs`
//   state_f32[2] (`float`)       = `x_norm` (or INFINITY if x contains NaN/Inf)
//   cand_pairs[0..4096] (`uint2` starting at byte offset 16) = `(ordered_u32(val), orig_row)`
// Grid: (1, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nc_iq4xs_lm_head_cauchy_prep(
    const device bfloat*   x         [[buffer(0)]],
    device uint*           state_u32 [[buffer(1)]],
    device float*          state_f32 [[buffer(2)]],
    device uint2*          cands     [[buffer(3)]], // bound at offset 16
    constant NcCauchyParams& p       [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    threadgroup float sg_ss[8];
    threadgroup uint  tg_bad;
    if (tid == 0u) {
        tg_bad = 0u;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    float ss = 0.0f;
    bool bad = false;
    for (uint c = tid; c < p.dim; c += 256u) {
        const float v = float(x[c]);
        if (!metal::isfinite(v)) {
            bad = true;
        }
        ss = metal::fma(v, v, ss);
    }
    if (bad) {
        tg_bad = 1u;
    }
    const float s_sg = metal::simd_sum(ss);
    if (lane == 0u) {
        sg_ss[sg] = s_sg;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u) {
        const float v_sg = (lane < 8u) ? sg_ss[lane] : 0.0f;
        const float tot = metal::simd_sum(v_sg);
        if (lane == 0u) {
            const float nrm = metal::sqrt(tot);
            if (tg_bad == 0u && tot == 0.0f) {
                const uint z_ord = nc_float_to_ordered_u32(0.0f);
                state_u32[0] = z_ord;
                state_u32[1] = 1u;
                state_f32[2] = 0.0f;
                state_u32[3] = 0u;
                cands[0]     = uint2(z_ord, 0u);
            } else {
                state_u32[0] = 0u;
                state_u32[1] = 0u;
                state_f32[2] = (tg_bad != 0u || !metal::isfinite(nrm)) ? INFINITY : nrm;
                state_u32[3] = 0u;
            }
        }
    }
}

// Phase 1: Evaluate top `k_seed` highest-norm sorted rows using the EXACT same 4-row/half-warp
// IQ4_XS dot product as `iq_iq4xs_lm_head_t1` (`TG = 64` = 16 rows/TG) and seed `(best_val, best_idx)`.
// Uses 100% Apple7-native 32-bit `atomic_uint` (zero 64-bit atomics, zero spinlocks!).
// Grid: (k_seed.div_ceil(16), 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void nc_iq4xs_lm_head_cauchy_p1(
    const device bfloat*   x         [[buffer(0)]],
    const device uchar*    w         [[buffer(1)]],
    const device uint*     perm_ids  [[buffer(2)]],
    device atomic_uint*    state_u32 [[buffer(3)]],
    device uint2*          cands     [[buffer(4)]], // bound at offset 16
    constant NcCauchyParams& p       [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint hw_id  = sg * 2u + sub_id; // 0..3
    const uint limit  = metal::min(p.k_seed, p.vocab_size);
    const uint s0     = tg_id * 16u + hw_id * 4u;

    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];

    if (s0 >= limit) {
        if (l16 == 0u) {
            tg_v[hw_id] = -INFINITY;
            tg_i[hw_id] = 0xFFFFFFFFu;
        }
    } else {
        const uint s1 = metal::min(s0 + 1u, limit - 1u);
        const uint s2 = metal::min(s0 + 2u, limit - 1u);
        const uint s3 = metal::min(s0 + 3u, limit - 1u);
        const uint r0 = perm_ids[s0];
        const uint r1 = perm_ids[s1];
        const uint r2 = perm_ids[s2];
        const uint r3 = perm_ids[s3];

        const uint  n_sb  = p.dim >> 8u;
        const ulong row_b = ulong(n_sb) * 136ul;
        const device uchar* w0 = w + ulong(r0) * row_b;
        const device uchar* w1 = w + ulong(r1) * row_b;
        const device uchar* w2 = w + ulong(r2) * row_b;
        const device uchar* w3 = w + ulong(r3) * row_b;
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint sb = 0u; sb < n_sb; ++sb) {
            const uint xb = sb * 32u + l16 * 2u;
            const uint4 u0 = x4[xb + 0u];
            const uint4 u1 = x4[xb + 1u];
            const float4 x0 = nc_bf4_to_f4(u0.xy);
            const float4 x1 = nc_bf4_to_f4(u0.zw);
            const float4 x2 = nc_bf4_to_f4(u1.xy);
            const float4 x3 = nc_bf4_to_f4(u1.zw);
            const uint boff = sb * 136u;
            a0 += nc_iq4xs_dot16_exact(w0 + boff, l16, x0, x1, x2, x3);
            a1 += nc_iq4xs_dot16_exact(w1 + boff, l16, x0, x1, x2, x3);
            a2 += nc_iq4xs_dot16_exact(w2 + boff, l16, x0, x1, x2, x3);
            a3 += nc_iq4xs_dot16_exact(w3 + boff, l16, x0, x1, x2, x3);
        }

        a0 = nc_hw_sum(a0);
        a1 = nc_hw_sum(a1);
        a2 = nc_hw_sum(a2);
        a3 = nc_hw_sum(a3);

        if (l16 == 0u) {
            float bv = a0;
            uint  bi = r0;
            if (s0 + 1u < limit && nc_cauchy_better(a1, r1, bv, bi)) { bv = a1; bi = r1; }
            if (s0 + 2u < limit && nc_cauchy_better(a2, r2, bv, bi)) { bv = a2; bi = r2; }
            if (s0 + 3u < limit && nc_cauchy_better(a3, r3, bv, bi)) { bv = a3; bi = r3; }
            tg_v[hw_id] = bv;
            tg_i[hw_id] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0xFFFFFFFFu;
        for (uint h = 0u; h < 4u; ++h) {
            if (tg_i[h] != 0xFFFFFFFFu && nc_cauchy_better(tg_v[h], tg_i[h], bv, bi)) {
                bv = tg_v[h];
                bi = tg_i[h];
            }
        }
        if (bi != 0xFFFFFFFFu && !metal::isnan(bv)) {
            const uint ord_v = nc_float_to_ordered_u32(bv);
            const uint prev = atomic_fetch_max_explicit(&state_u32[0], ord_v, memory_order_relaxed);
            if (ord_v >= prev) {
                const uint slot = atomic_fetch_add_explicit(&state_u32[1], 1u, memory_order_relaxed);
                if (slot < NC_CAUCHY_MAX_CANDS) {
                    cands[slot] = uint2(ord_v, bi);
                }
            }
        }
    }
}

// Phase 2: Sorted 16-row TG Cauchy-Schwarz pruned sweep (`TG = 64` = 16 rows/TG).
// Whole-TG early exit (`block_max_norm[blk_idx] * x_norm + margin < cur_best`) skips ALL weight
// reads for pruned blocks; half-warp early exit skips pruned 4-row sub-blocks inside boundary TGs.
// Grid: ((vocab_size - k_seed).div_ceil(16), 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void nc_iq4xs_lm_head_cauchy_p2(
    const device bfloat*   x              [[buffer(0)]],
    const device uchar*    w              [[buffer(1)]],
    const device uint*     perm_ids       [[buffer(2)]],
    const device float*    sorted_norms   [[buffer(3)]],
    const device float*    block_max_norm [[buffer(4)]],
    device atomic_uint*    state_u32      [[buffer(5)]],
    const device float*    state_f32      [[buffer(6)]],
    device uint2*          cands          [[buffer(7)]], // bound at offset 16
    constant NcCauchyParams& p            [[buffer(8)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sorted_base = p.k_seed + tg_id * 16u;
    if (sorted_base >= p.vocab_size) {
        return;
    }

    const float x_norm = state_f32[2];
    const uint cur_best_u32 = atomic_load_explicit(&state_u32[0], memory_order_relaxed);
    const bool can_prune = (cur_best_u32 != 0u) && metal::isfinite(x_norm);
    const float cur_best = can_prune ? nc_ordered_u32_to_float(cur_best_u32) : -INFINITY;

    if (can_prune) {
        const uint blk_idx = sorted_base >> 4u;
        const float b_norm = (blk_idx < p.n_blocks) ? block_max_norm[blk_idx] : sorted_norms[sorted_base];
        const float ub = b_norm * x_norm;
        const float margin = 1e-3f + metal::fabs(ub) * 1e-4f;
        if (ub + margin < cur_best) {
            return;
        }
    }

    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint hw_id  = sg * 2u + sub_id;
    const uint s0     = sorted_base + hw_id * 4u;

    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];

    bool hw_active = (s0 < p.vocab_size);
    if (hw_active && can_prune) {
        const float hw_ub = sorted_norms[s0] * x_norm;
        const float hw_margin = 1e-3f + metal::fabs(hw_ub) * 1e-4f;
        if (hw_ub + hw_margin < cur_best) {
            hw_active = false;
        }
    }

    if (!hw_active) {
        if (l16 == 0u) {
            tg_v[hw_id] = -INFINITY;
            tg_i[hw_id] = 0xFFFFFFFFu;
        }
    } else {
        const uint s1 = metal::min(s0 + 1u, p.vocab_size - 1u);
        const uint s2 = metal::min(s0 + 2u, p.vocab_size - 1u);
        const uint s3 = metal::min(s0 + 3u, p.vocab_size - 1u);
        const uint r0 = perm_ids[s0];
        const uint r1 = perm_ids[s1];
        const uint r2 = perm_ids[s2];
        const uint r3 = perm_ids[s3];

        const uint  n_sb  = p.dim >> 8u;
        const ulong row_b = ulong(n_sb) * 136ul;
        const device uchar* w0 = w + ulong(r0) * row_b;
        const device uchar* w1 = w + ulong(r1) * row_b;
        const device uchar* w2 = w + ulong(r2) * row_b;
        const device uchar* w3 = w + ulong(r3) * row_b;
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint sb = 0u; sb < n_sb; ++sb) {
            const uint xb = sb * 32u + l16 * 2u;
            const uint4 u0 = x4[xb + 0u];
            const uint4 u1 = x4[xb + 1u];
            const float4 x0 = nc_bf4_to_f4(u0.xy);
            const float4 x1 = nc_bf4_to_f4(u0.zw);
            const float4 x2 = nc_bf4_to_f4(u1.xy);
            const float4 x3 = nc_bf4_to_f4(u1.zw);
            const uint boff = sb * 136u;
            a0 += nc_iq4xs_dot16_exact(w0 + boff, l16, x0, x1, x2, x3);
            a1 += nc_iq4xs_dot16_exact(w1 + boff, l16, x0, x1, x2, x3);
            a2 += nc_iq4xs_dot16_exact(w2 + boff, l16, x0, x1, x2, x3);
            a3 += nc_iq4xs_dot16_exact(w3 + boff, l16, x0, x1, x2, x3);
        }

        a0 = nc_hw_sum(a0);
        a1 = nc_hw_sum(a1);
        a2 = nc_hw_sum(a2);
        a3 = nc_hw_sum(a3);

        if (l16 == 0u) {
            float bv = a0;
            uint  bi = r0;
            if (s0 + 1u < p.vocab_size && nc_cauchy_better(a1, r1, bv, bi)) { bv = a1; bi = r1; }
            if (s0 + 2u < p.vocab_size && nc_cauchy_better(a2, r2, bv, bi)) { bv = a2; bi = r2; }
            if (s0 + 3u < p.vocab_size && nc_cauchy_better(a3, r3, bv, bi)) { bv = a3; bi = r3; }
            tg_v[hw_id] = bv;
            tg_i[hw_id] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0xFFFFFFFFu;
        for (uint h = 0u; h < 4u; ++h) {
            if (tg_i[h] != 0xFFFFFFFFu && nc_cauchy_better(tg_v[h], tg_i[h], bv, bi)) {
                bv = tg_v[h];
                bi = tg_i[h];
            }
        }
        if (bi != 0xFFFFFFFFu && !metal::isnan(bv)) {
            const uint ord_v = nc_float_to_ordered_u32(bv);
            const uint live_u = atomic_load_explicit(&state_u32[0], memory_order_relaxed);
            if (ord_v >= live_u) {
                const uint prev = atomic_fetch_max_explicit(&state_u32[0], ord_v, memory_order_relaxed);
                if (ord_v >= prev) {
                    const uint slot = atomic_fetch_add_explicit(&state_u32[1], 1u, memory_order_relaxed);
                    if (slot < NC_CAUCHY_MAX_CANDS) {
                        cands[slot] = uint2(ord_v, bi);
                    }
                }
            }
        }
    }
}

// =============================================================================
// 7. QuarkStar MTP `blk.40` Single-Stream Kernels & 1-Bit Draft LM Head Screen
//    (`NEMOCHONK_MTP=1`, `NEMOCHONK_MTP_1BIT_SCREEN`)
// =============================================================================

struct NktNormParams {
    uint  rows;
    uint  dim;
    float eps;
    uint  pad0;
};

struct NktLm1bParams {
    uint vocab_size;
    uint dim;
    uint n_words;   // dim / 32
    uint n_blocks;  // (vocab_size + 255) / 256
    uint k_thresh;  // guaranteed top-K block-max threshold (e.g. 64)
    uint max_cands; // max candidates passed to exact IQ4_XS rerank (e.g. 2048)
    uint pad0;
    uint pad1;
};

// Single-stream BF16 RMSNorm (`out = bfloat(RMSNorm(float(x), norm_w, eps))`).
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nkt_rmsnorm_bf16(
    const device bfloat*    x_bf16   [[buffer(0)]],
    const device float*     norm_w   [[buffer(1)]],
    device bfloat*          out_bf16 [[buffer(2)]],
    constant NktNormParams& p        [[buffer(3)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= p.rows) {
        return;
    }
    const device bfloat* src = x_bf16 + ulong(r) * p.dim;
    device bfloat*       dst = out_bf16 + ulong(r) * p.dim;

    threadgroup float sg_sum[8];
    float local_ss = 0.0f;

    if (p.dim <= 4096u) {
        float cached[16];
        uint n_it = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            const float v = float(src[c]);
            cached[n_it++] = v;
            local_ss = metal::fma(v, v, local_ss);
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
        uint idx = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            dst[c] = bfloat(cached[idx++] * inv * norm_w[c]);
        }
    } else {
        for (uint c = tid; c < p.dim; c += 256u) {
            const float v = float(src[c]);
            local_ss = metal::fma(v, v, local_ss);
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
        for (uint c = tid; c < p.dim; c += 256u) {
            dst[c] = bfloat(float(src[c]) * inv * norm_w[c]);
        }
    }
}

// MTP input fusion (`nkt_join`):
//   joined[r, 0..dim]     = RMSNorm(embed[r], enorm_w, eps)
//   joined[r, dim..2*dim] = RMSNorm(hidden[r], hnorm_w, eps)
// Grid: (rows, 2, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nkt_join(
    const device bfloat*    embed_bf16  [[buffer(0)]],
    const device bfloat*    hidden_bf16 [[buffer(1)]],
    const device float*     enorm_w     [[buffer(2)]],
    const device float*     hnorm_w     [[buffer(3)]],
    device bfloat*          joined_bf16 [[buffer(4)]],
    constant NktNormParams& p           [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint r = tgid.x;
    const uint half_id = tgid.y; // 0 = embed+enorm, 1 = hidden+hnorm
    if (r >= p.rows || half_id >= 2u) {
        return;
    }
    const device bfloat* src = (half_id == 0u ? embed_bf16 : hidden_bf16) + ulong(r) * p.dim;
    const device float*  nw  = (half_id == 0u) ? enorm_w : hnorm_w;
    device bfloat*       dst = joined_bf16 + (ulong(r) * 2ul + ulong(half_id)) * p.dim;

    threadgroup float sg_sum[8];
    float local_ss = 0.0f;

    if (p.dim <= 4096u) {
        float cached[16];
        uint n_it = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            const float v = float(src[c]);
            cached[n_it++] = v;
            local_ss = metal::fma(v, v, local_ss);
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
        uint idx = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            dst[c] = bfloat(cached[idx++] * inv * nw[c]);
        }
    } else {
        for (uint c = tid; c < p.dim; c += 256u) {
            const float v = float(src[c]);
            local_ss = metal::fma(v, v, local_ss);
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
        for (uint c = tid; c < p.dim; c += 256u) {
            dst[c] = bfloat(float(src[c]) * inv * nw[c]);
        }
    }
}

// MTP Shortcut-MoE single-stream residual & dual RMSNorm (`nkt_residual`):
//   tgid.y == 0: shortcut_f32 = float(x), norm_moe = RMSNorm(shortcut_f32, pre_exp_norm_w, eps)
//   tgid.y == 1: residual_f32 = float(x) + float(attn_out), norm_ffn = RMSNorm(residual_f32, ffn_norm_w, eps)
// Grid: (rows, 2, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nkt_residual(
    const device bfloat*    x_bf16         [[buffer(0)]],
    const device bfloat*    attn_out_bf16  [[buffer(1)]],
    const device float*     pre_exp_norm_w [[buffer(2)]],
    const device float*     ffn_norm_w     [[buffer(3)]],
    device float*           residual_f32   [[buffer(4)]],
    device bfloat*          norm_moe_bf16  [[buffer(5)]],
    device bfloat*          norm_ffn_bf16  [[buffer(6)]],
    constant NktNormParams& p              [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint r = tgid.x;
    const uint branch = tgid.y; // 0 = shortcut -> norm_moe, 1 = x + attn_out -> residual_f32 & norm_ffn
    if (r >= p.rows || branch >= 2u) {
        return;
    }
    const ulong base = ulong(r) * p.dim;
    const device bfloat* x_row = x_bf16 + base;
    const device bfloat* a_row = attn_out_bf16 + base;
    const device float*  nw    = (branch == 0u) ? pre_exp_norm_w : ffn_norm_w;
    device bfloat*       dst   = (branch == 0u ? norm_moe_bf16 : norm_ffn_bf16) + base;
    device float*        res_o = residual_f32 + base;

    threadgroup float sg_sum[8];
    float local_ss = 0.0f;

    if (p.dim <= 4096u) {
        float cached[16];
        uint n_it = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            const float v = (branch == 0u)
                ? float(x_row[c])
                : (float(x_row[c]) + float(a_row[c]));
            if (branch == 1u) {
                res_o[c] = v;
            }
            cached[n_it++] = v;
            local_ss = metal::fma(v, v, local_ss);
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
        uint idx = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            dst[c] = bfloat(cached[idx++] * inv * nw[c]);
        }
    } else {
        for (uint c = tid; c < p.dim; c += 256u) {
            const float v = (branch == 0u)
                ? float(x_row[c])
                : (float(x_row[c]) + float(a_row[c]));
            if (branch == 1u) {
                res_o[c] = v;
            }
            local_ss = metal::fma(v, v, local_ss);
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
        for (uint c = tid; c < p.dim; c += 256u) {
            const float v = (branch == 0u) ? float(x_row[c]) : res_o[c];
            dst[c] = bfloat(v * inv * nw[c]);
        }
    }
}

// MTP final residual merge + shared_head_norm (`nkt_finish`):
//   h = residual_f32 + float(shared_out) + float(routed_out)
//   next_hidden_bf16 = bfloat(h)   (chained into MTP depth 2 & 3!)
//   head_in_bf16     = bfloat(RMSNorm(h, shared_head_norm_w, eps))
// Grid: (rows, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nkt_finish(
    const device float*     residual_f32       [[buffer(0)]],
    const device bfloat*    shared_out_bf16    [[buffer(1)]],
    const device bfloat*    routed_out_bf16    [[buffer(2)]],
    const device float*     shared_head_norm_w [[buffer(3)]],
    device bfloat*          next_hidden_bf16   [[buffer(4)]],
    device bfloat*          head_in_bf16       [[buffer(5)]],
    constant NktNormParams& p                  [[buffer(6)]],
    uint r    [[threadgroup_position_in_grid]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (r >= p.rows) {
        return;
    }
    const ulong base = ulong(r) * p.dim;
    const device float*  res_row = residual_f32 + base;
    const device bfloat* sh_row  = shared_out_bf16 + base;
    const device bfloat* rt_row  = routed_out_bf16 + base;
    device bfloat*       nh_dst  = next_hidden_bf16 + base;
    device bfloat*       hi_dst  = head_in_bf16 + base;

    threadgroup float sg_sum[8];
    float local_ss = 0.0f;

    if (p.dim <= 4096u) {
        float cached[16];
        uint n_it = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            const float h = res_row[c] + float(sh_row[c]) + float(rt_row[c]);
            nh_dst[c] = bfloat(h);
            cached[n_it++] = h;
            local_ss = metal::fma(h, h, local_ss);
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
        uint idx = 0u;
        for (uint c = tid; c < p.dim; c += 256u) {
            hi_dst[c] = bfloat(cached[idx++] * inv * shared_head_norm_w[c]);
        }
    } else {
        for (uint c = tid; c < p.dim; c += 256u) {
            const float h = res_row[c] + float(sh_row[c]) + float(rt_row[c]);
            nh_dst[c] = bfloat(h);
            local_ss = metal::fma(h, h, local_ss);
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
        for (uint c = tid; c < p.dim; c += 256u) {
            const float h = res_row[c] + float(sh_row[c]) + float(rt_row[c]);
            hi_dst[c] = bfloat(h * inv * shared_head_norm_w[c]);
        }
    }
}

// -----------------------------------------------------------------------------
// 1-Bit Sign-Packed Draft `lm_head` Screen (`4.25x` lower DRAM bandwidth for MTP)
//   Stage 1: `nkt_lm1b_prep`       — symmetry-folded 4-bit nibble LUT (12 KiB for D=3072)
//   Stage 2: `nkt_lm1b_screen`     — 1-bit sign dot * row_scale across 262K vocab + block max
//   Stage 3: `nkt_lm1b_threshold`  — exact 32-bit radix k_thresh-th block-max threshold
//   Stage 4: `nkt_lm1b_gather`     — block-pruned candidate gather (guaranteed 100% top-K)
//   Stage 5: `nkt_lm1b_rerank_iq4xs` + `nkt_lm1b_rerank_reduce` — exact IQ4_XS rerank argmax
// -----------------------------------------------------------------------------

static inline float nkt_lut_eval_tg(const threadgroup half* lut_base, uint nib) {
    const uint idx = ((nib & 8u) != 0u) ? ((~nib) & 7u) : (nib & 7u);
    const float v = float(lut_base[idx]);
    return ((nib & 8u) != 0u) ? -v : v;
}

static inline float nkt_lut_eval_dev(const device half* lut_base, uint nib) {
    const uint idx = ((nib & 8u) != 0u) ? ((~nib) & 7u) : (nib & 7u);
    const float v = float(lut_base[idx]);
    return ((nib & 8u) != 0u) ? -v : v;
}

// Stage 1: Build symmetry-folded 8-entry nibble LUT for every 4 elements of `x_bf16`.
// Grid: ((dim / 4).div_ceil(256), 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nkt_lm1b_prep(
    const device bfloat*    x_bf16 [[buffer(0)]],
    device half*            x_lut  [[buffer(1)]],
    constant NktLm1bParams& p      [[buffer(2)]],
    uint gid [[thread_position_in_grid]])
{
    const uint n_groups = p.dim >> 2u;
    if (gid >= n_groups) {
        return;
    }
    const uint c0 = gid << 2u;
    const float x0 = float(x_bf16[c0 + 0u]);
    const float x1 = float(x_bf16[c0 + 1u]);
    const float x2 = float(x_bf16[c0 + 2u]);
    const float x3 = float(x_bf16[c0 + 3u]);

    device half* dst = x_lut + ulong(gid) * 8ul;
    for (uint idx = 0u; idx < 8u; ++idx) {
        const float s0 = ((idx & 1u) != 0u) ? x0 : -x0;
        const float s1 = ((idx & 2u) != 0u) ? x1 : -x1;
        const float s2 = ((idx & 4u) != 0u) ? x2 : -x2;
        dst[idx] = half((s0 + s1) + (s2 - x3));
    }
}

// Stage 2: Score 256 vocab rows per TG using 1-bit sign weights + symmetry-folded 12 KiB LUT.
// Grid: (n_blocks, 1, 1), TG: (128, 1, 1) (4 SGs x 64 rows/SG = 256 rows/TG)
[[max_total_threads_per_threadgroup(128)]]
kernel void nkt_lm1b_screen(
    const device uint*      sign_bits  [[buffer(0)]], // [vocab_size, n_words]
    const device half*      row_scales [[buffer(1)]], // [vocab_size]
    const device half*      x_lut      [[buffer(2)]], // [dim / 4 * 8]
    device float*           scores     [[buffer(3)]], // [vocab_size]
    device float*           tg_max     [[buffer(4)]], // [n_blocks]
    constant NktLm1bParams& p          [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint blk_base = tg_id * 256u;
    if (blk_base >= p.vocab_size) {
        return;
    }

    const uint n_groups = p.dim >> 2u;
    const bool use_tg = (n_groups <= 768u);
    threadgroup half  tg_lut[768u * 8u]; // 12 KiB
    threadgroup float sg_max_arr[4];

    if (use_tg) {
        const uint total_lut = n_groups * 8u;
        for (uint i = tid; i < total_lut; i += 128u) {
            tg_lut[i] = x_lut[i];
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    float sg_best = -INFINITY;
    const uint sg_row_start = blk_base + sg * 64u;
    const uint sg_row_end   = metal::min(sg_row_start + 64u, p.vocab_size);

    for (uint r = sg_row_start; r < sg_row_end; ++r) {
        const device uint* w_row = sign_bits + ulong(r) * p.n_words;
        float acc = 0.0f;
        if (use_tg) {
            for (uint wi = lane; wi < p.n_words; wi += 32u) {
                const uint w32 = w_row[wi];
                const uint gb = wi * 64u; // (wi * 8) * 8
                acc += nkt_lut_eval_tg(tg_lut + gb +  0u,  w32         & 15u);
                acc += nkt_lut_eval_tg(tg_lut + gb +  8u, (w32 >>  4u) & 15u);
                acc += nkt_lut_eval_tg(tg_lut + gb + 16u, (w32 >>  8u) & 15u);
                acc += nkt_lut_eval_tg(tg_lut + gb + 24u, (w32 >> 12u) & 15u);
                acc += nkt_lut_eval_tg(tg_lut + gb + 32u, (w32 >> 16u) & 15u);
                acc += nkt_lut_eval_tg(tg_lut + gb + 40u, (w32 >> 20u) & 15u);
                acc += nkt_lut_eval_tg(tg_lut + gb + 48u, (w32 >> 24u) & 15u);
                acc += nkt_lut_eval_tg(tg_lut + gb + 56u,  w32 >> 28u);
            }
        } else {
            for (uint wi = lane; wi < p.n_words; wi += 32u) {
                const uint w32 = w_row[wi];
                const ulong gb = ulong(wi) * 64ul;
                acc += nkt_lut_eval_dev(x_lut + gb +  0ul,  w32         & 15u);
                acc += nkt_lut_eval_dev(x_lut + gb +  8ul, (w32 >>  4u) & 15u);
                acc += nkt_lut_eval_dev(x_lut + gb + 16ul, (w32 >>  8u) & 15u);
                acc += nkt_lut_eval_dev(x_lut + gb + 24ul, (w32 >> 12u) & 15u);
                acc += nkt_lut_eval_dev(x_lut + gb + 32ul, (w32 >> 16u) & 15u);
                acc += nkt_lut_eval_dev(x_lut + gb + 40ul, (w32 >> 20u) & 15u);
                acc += nkt_lut_eval_dev(x_lut + gb + 48ul, (w32 >> 24u) & 15u);
                acc += nkt_lut_eval_dev(x_lut + gb + 56ul,  w32 >> 28u);
            }
        }
        const float dot = metal::simd_sum(acc);
        if (lane == 0u) {
            const float sc = dot * float(row_scales[r]);
            scores[r] = sc;
            if (sc > sg_best) {
                sg_best = sc;
            }
        }
    }

    if (lane == 0u) {
        sg_max_arr[sg] = sg_best;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float bm = sg_max_arr[0];
        bm = metal::max(bm, sg_max_arr[1]);
        bm = metal::max(bm, sg_max_arr[2]);
        bm = metal::max(bm, sg_max_arr[3]);
        tg_max[tg_id] = bm;
    }
}

// Stage 3: Exact 32-bit radix selection of the `k_thresh`-th largest block-max in `tg_max`.
// Guarantees 100% recall of the global top-`k_thresh` scores even under worst-case clustering!
// Grid: (1, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nkt_lm1b_threshold(
    const device float*     tg_max     [[buffer(0)]],
    device float*           thresh_f32 [[buffer(1)]],
    device uint*            meta_u32   [[buffer(2)]], // [0] = cand_count
    constant NktLm1bParams& p          [[buffer(3)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    if (tid == 0u) {
        meta_u32[0] = 0u;
    }
    if (p.n_blocks <= p.k_thresh) {
        if (tid == 0u) {
            thresh_f32[0] = -INFINITY;
        }
        return;
    }

    threadgroup uint sg_cnt[8];
    threadgroup uint tg_tot;
    uint thresh_ord = 0u;

    for (int bit = 31; bit >= 0; --bit) {
        const uint cand = thresh_ord | (1u << uint(bit));
        uint local_c = 0u;
        for (uint i = tid; i < p.n_blocks; i += 256u) {
            const float v = tg_max[i];
            const uint ord = metal::isnan(v) ? 0u : nc_float_to_ordered_u32(v);
            if (ord >= cand) {
                local_c += 1u;
            }
        }
        const uint s_c = metal::simd_sum(local_c);
        if (lane == 0u) {
            sg_cnt[sg] = s_c;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (sg == 0u) {
            const uint v_sg = (lane < 8u) ? sg_cnt[lane] : 0u;
            const uint tot = metal::simd_sum(v_sg);
            if (lane == 0u) {
                tg_tot = tot;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tg_tot >= p.k_thresh) {
            thresh_ord = cand;
        }
    }

    if (tid == 0u) {
        thresh_f32[0] = nc_ordered_u32_to_float(thresh_ord);
    }
}

// Stage 4: Block-pruned candidate gather (`tg_max[tg] < thresh` exits in 1 instruction).
// Grid: (n_blocks, 1, 1), TG: (256, 1, 1)
[[max_total_threads_per_threadgroup(256)]]
kernel void nkt_lm1b_gather(
    const device float*     scores     [[buffer(0)]],
    const device float*     tg_max     [[buffer(1)]],
    const device float*     thresh_f32 [[buffer(2)]],
    device atomic_uint*     meta_u32   [[buffer(3)]],
    device uint*            cand_ids   [[buffer(4)]],
    constant NktLm1bParams& p          [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint tid   [[thread_index_in_threadgroup]])
{
    if (tg_id >= p.n_blocks) {
        return;
    }
    const float th = thresh_f32[0];
    if (tg_max[tg_id] < th) {
        return;
    }
    const uint r = tg_id * 256u + tid;
    if (r < p.vocab_size && scores[r] >= th) {
        const uint slot = atomic_fetch_add_explicit(&meta_u32[0], 1u, memory_order_relaxed);
        if (slot < p.max_cands) {
            cand_ids[slot] = r;
        }
    }
}

// Stage 5a: Exact `IQ4_XS` dot-product rerank over gathered candidates (16 rows/TG, TG=64).
// Grid: (max_cands.div_ceil(16), 1, 1), TG: (64, 1, 1)
[[max_total_threads_per_threadgroup(64)]]
kernel void nkt_lm1b_rerank_iq4xs(
    const device bfloat*    x           [[buffer(0)]],
    const device uchar*     w           [[buffer(1)]],
    const device uint*      meta_u32    [[buffer(2)]],
    const device uint*      cand_ids    [[buffer(3)]],
    device float*           tg_best_val [[buffer(4)]],
    device uint*            tg_best_id  [[buffer(5)]],
    constant NktLm1bParams& p           [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint n_cands = metal::min(meta_u32[0], p.max_cands);
    const uint c_base  = tg_id * 16u;
    if (c_base >= n_cands) {
        return;
    }

    const uint sub_id = lane >> 4u;
    const uint l16    = lane & 15u;
    const uint hw_id  = sg * 2u + sub_id; // 0..3
    const uint c0     = c_base + hw_id * 4u;

    threadgroup float tg_v[4];
    threadgroup uint  tg_i[4];

    if (c0 >= n_cands) {
        if (l16 == 0u) {
            tg_v[hw_id] = -INFINITY;
            tg_i[hw_id] = 0xFFFFFFFFu;
        }
    } else {
        const uint c1 = metal::min(c0 + 1u, n_cands - 1u);
        const uint c2 = metal::min(c0 + 2u, n_cands - 1u);
        const uint c3 = metal::min(c0 + 3u, n_cands - 1u);
        const uint r0 = cand_ids[c0];
        const uint r1 = cand_ids[c1];
        const uint r2 = cand_ids[c2];
        const uint r3 = cand_ids[c3];

        const uint  n_sb  = p.dim >> 8u;
        const ulong row_b = ulong(n_sb) * 136ul;
        const device uchar* w0 = w + ulong(r0) * row_b;
        const device uchar* w1 = w + ulong(r1) * row_b;
        const device uchar* w2 = w + ulong(r2) * row_b;
        const device uchar* w3 = w + ulong(r3) * row_b;
        const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        for (uint sb = 0u; sb < n_sb; ++sb) {
            const uint xb = sb * 32u + l16 * 2u;
            const uint4 u0 = x4[xb + 0u];
            const uint4 u1 = x4[xb + 1u];
            const float4 x0 = nc_bf4_to_f4(u0.xy);
            const float4 x1 = nc_bf4_to_f4(u0.zw);
            const float4 x2 = nc_bf4_to_f4(u1.xy);
            const float4 x3 = nc_bf4_to_f4(u1.zw);
            const uint boff = sb * 136u;
            a0 += nc_iq4xs_dot16_exact(w0 + boff, l16, x0, x1, x2, x3);
            a1 += nc_iq4xs_dot16_exact(w1 + boff, l16, x0, x1, x2, x3);
            a2 += nc_iq4xs_dot16_exact(w2 + boff, l16, x0, x1, x2, x3);
            a3 += nc_iq4xs_dot16_exact(w3 + boff, l16, x0, x1, x2, x3);
        }

        a0 = nc_hw_sum(a0);
        a1 = nc_hw_sum(a1);
        a2 = nc_hw_sum(a2);
        a3 = nc_hw_sum(a3);

        if (l16 == 0u) {
            float bv = a0;
            uint  bi = r0;
            if (c0 + 1u < n_cands && nc_cauchy_better(a1, r1, bv, bi)) { bv = a1; bi = r1; }
            if (c0 + 2u < n_cands && nc_cauchy_better(a2, r2, bv, bi)) { bv = a2; bi = r2; }
            if (c0 + 3u < n_cands && nc_cauchy_better(a3, r3, bv, bi)) { bv = a3; bi = r3; }
            tg_v[hw_id] = bv;
            tg_i[hw_id] = bi;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (sg == 0u && lane == 0u) {
        float bv = -INFINITY;
        uint  bi = 0xFFFFFFFFu;
        for (uint h = 0u; h < 4u; ++h) {
            if (tg_i[h] != 0xFFFFFFFFu && nc_cauchy_better(tg_v[h], tg_i[h], bv, bi)) {
                bv = tg_v[h];
                bi = tg_i[h];
            }
        }
        tg_best_val[tg_id] = bv;
        tg_best_id[tg_id]  = bi;
    }
}

// Stage 5b: Final single-TG argmax reduction over reranked TG winners -> `argmax_id[0]`.
// Grid: (1, 1, 1), TG: (128, 1, 1)
[[max_total_threads_per_threadgroup(128)]]
kernel void nkt_lm1b_rerank_reduce(
    const device uint*      meta_u32    [[buffer(0)]],
    const device float*     tg_best_val [[buffer(1)]],
    const device uint*      tg_best_id  [[buffer(2)]],
    device uint*            argmax_id   [[buffer(3)]],
    constant NktLm1bParams& p           [[buffer(4)]],
    uint tid  [[thread_index_in_threadgroup]],
    uint sg   [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]])
{
    const uint n_cands = metal::min(meta_u32[0], p.max_cands);
    const uint n_tgs   = (n_cands + 15u) >> 4u;

    float bv = -INFINITY;
    uint  bi = 0xFFFFFFFFu;
    for (uint i = tid; i < n_tgs; i += 128u) {
        const uint id = tg_best_id[i];
        const float v = tg_best_val[i];
        if (id != 0xFFFFFFFFu && nc_cauchy_better(v, id, bv, bi)) {
            bv = v;
            bi = id;
        }
    }

    for (ushort off = 16u; off >= 1u; off >>= 1u) {
        const float ov = metal::simd_shuffle_xor(bv, off);
        const uint  oi = metal::simd_shuffle_xor(bi, off);
        if (oi != 0xFFFFFFFFu && (bi == 0xFFFFFFFFu || nc_cauchy_better(ov, oi, bv, bi))) {
            bv = ov;
            bi = oi;
        }
    }

    threadgroup float sg_v[4];
    threadgroup uint  sg_i[4];
    if (lane == 0u) {
        sg_v[sg] = bv;
        sg_i[sg] = bi;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (tid == 0u) {
        float gv = -INFINITY;
        uint  gi = 0xFFFFFFFFu;
        for (uint s = 0u; s < 4u; ++s) {
            if (sg_i[s] != 0xFFFFFFFFu && (gi == 0xFFFFFFFFu || nc_cauchy_better(sg_v[s], sg_i[s], gv, gi))) {
                gv = sg_v[s];
                gi = sg_i[s];
            }
        }
        argmax_id[0] = (gi == 0xFFFFFFFFu) ? 0u : gi;
    }
}


