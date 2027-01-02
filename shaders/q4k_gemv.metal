// =============================================================================
// q4k_gemv.metal — High-Bandwidth Apple G13 Q4_K Compute Shader Suite
// Format: GGML block_q4_K (QK_K = 256, 144 bytes/superblock = 9 x uint4):
//   - bytes[0..2]:    half d          (super-block scale for quantized scales)
//   - bytes[2..4]:    half dmin       (super-block scale for quantized mins)
//   - bytes[4..16]:   uchar scales[12] (8 x 6-bit scales + 8 x 6-bit mins)
//   - bytes[16..144]: uchar qs[128]   (4 chunks x 32B: lo nibbles = 32w, hi = 32w)
//   - w = (d * sc) * nibble - (dmin * m)
// Target: Apple Silicon Metal 3.1 / 3.2 (M1 Pro G13 roofline-tuned)
// Self-contained: all helpers prefixed q4k_ for zero symbol collisions.
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Parameter Structs (32 bytes each, 16-byte aligned)
// =============================================================================

struct Q4kGemvParams {
    uint  M;           // output rows
    uint  N;           // input cols (must be a multiple of 256)
    uint  B;           // batch / tokens
    uint  out_f32;     // optional flag (ignored by typed kernels)
    float logit_scale; // applied when != 0.0f && != 1.0f (lm_head kernels)
    float softcap;     // applied when > 0.0f: softcap * tanh(val / softcap)
    uint  pad0;
    uint  pad1;
};

struct Q4kShortlistParams {
    uint  B;           // batch / tokens (1..16)
    uint  N;           // input cols (must be a multiple of 256)
    uint  m_active;    // number of 16-row tiles in tile_ids
    uint  valid_vocab; // valid vocab entries (rows >= valid_vocab emit -INFINITY)
    float logit_scale; // applied when != 0.0f && != 1.0f
    float softcap;     // applied when > 0.0f: softcap * tanh(val / softcap)
    uint  pad0;
    uint  pad1;
};

// =============================================================================
// Self-Contained q4k_ Helpers (SWAR 0x64006400u FP16 Unpack, 0 int->float!)
// =============================================================================

static inline float q4k_silu_f32(float x) {
    const float s = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return x * ((x < 0.0f) ? s : (1.0f - s));
}

static inline float q4k_apply_logit_post(float val, float logit_scale, float softcap) {
    if (logit_scale != 0.0f && logit_scale != 1.0f) {
        val *= logit_scale;
    }
    if (softcap > 0.0f) {
        val = softcap * metal::precise::tanh(metal::clamp(val / softcap, -20.0f, 20.0f));
    }
    return val;
}

static inline float4 q4k_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

static inline half4 q4k_bf4_u2_to_half4_fast(uint2 u2) {
    return half4(
        half(as_type<float>(u2.x << 16)),
        half(as_type<float>(u2.x & 0xFFFF0000u)),
        half(as_type<float>(u2.y << 16)),
        half(as_type<float>(u2.y & 0xFFFF0000u))
    );
}

// Unpack chunk j (hi_half = j >= 2, sc_shift = (j & 1) * 16) scales & mins as FP32.
static inline void q4k_unpack_hdr_f32(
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
    // Subnormal FP16 scale fold (`paperniuk/splash` PR #201): `q4k_dot_u32_f32` unpacks
    // low nibbles as `q * 2^-24` (`0x000F000Fu`) and high nibbles as `q * 2^-20` (`0x00F000F0u`)
    // with zero bias/sub and zero `>> 4`/`>> 12` shifts; exact powers of two restore the scale.
    sc_lo = 16777216.0f * float((sc_w >> sc_shift) & 0xFFu);
    sc_hi =  1048576.0f * float((sc_w >> (sc_shift + 8u)) & 0xFFu);
    m_lo  = float((m_w  >> sc_shift) & 0xFFu);
    m_hi  = float((m_w  >> (sc_shift + 8u)) & 0xFFu);
}

// Unpack chunk j scales & mins to half2 with FP32 intermediate (subnormal-safe!).
static inline void q4k_unpack_hdr_chunk_h2(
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

// Subnormal FP16 nibble unpack + mixed-precision FP16->FP32 dot of 4 lo + 4 hi nibbles
// (`paperniuk/splash` PR #201): zero `| 0x64006400u`, zero `- 1024.0h`, zero `>> 4`/`>> 12` shifts!
static inline void q4k_dot_u32_f32(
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

// SWAR dequant of 4 low nibbles from `uint w` into strided transposed TG column dst[0..3 * stride].
static inline void q4k_dequant_lo4_col(uint w, half2 sc2, half2 neg_dm2, threadgroup half* dst, uint stride) {
    const half2 bias = half2(1024.0h);
    const half2 v02 = metal::fma(as_type<half2>(( w       & 0x000F000Fu) | 0x64006400u) - bias, sc2, neg_dm2);
    const half2 v13 = metal::fma(as_type<half2>(((w >> 8) & 0x000F000Fu) | 0x64006400u) - bias, sc2, neg_dm2);
    dst[0u * stride] = v02.x;
    dst[1u * stride] = v13.x;
    dst[2u * stride] = v02.y;
    dst[3u * stride] = v13.y;
}

// SWAR dequant of 4 high nibbles from `uint w` into strided transposed TG column dst[0..3 * stride].
// When `USE_UZU_HI == true` (`trymirai/uzu` 12debca3): branchless IEEE-754 half high-nibble unpack
// `(w & 0x00F000F0u) | 0x54005400u` = `64.0h + hi_nibble` (0-ULP bit-exact, zero `>> 4` / `>> 12` shifts!).
template <bool USE_UZU_HI>
static inline void q4k_dequant_hi4_col_t(uint w, half2 sc2, half2 neg_dm2, threadgroup half* dst, uint stride) {
    if (USE_UZU_HI) {
        const half2 bias = half2(64.0h);
        const half2 v02 = metal::fma(as_type<half2>(( w       & 0x00F000F0u) | 0x54005400u) - bias, sc2, neg_dm2);
        const half2 v13 = metal::fma(as_type<half2>(((w >> 8) & 0x00F000F0u) | 0x54005400u) - bias, sc2, neg_dm2);
        dst[0u * stride] = v02.x;
        dst[1u * stride] = v13.x;
        dst[2u * stride] = v02.y;
        dst[3u * stride] = v13.y;
    } else {
        const half2 bias = half2(1024.0h);
        const half2 v02 = metal::fma(as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u) - bias, sc2, neg_dm2);
        const half2 v13 = metal::fma(as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u) - bias, sc2, neg_dm2);
        dst[0u * stride] = v02.x;
        dst[1u * stride] = v13.x;
        dst[2u * stride] = v02.y;
        dst[3u * stride] = v13.y;
    }
}

static inline void q4k_dequant_hi4_col(uint w, half2 sc2, half2 neg_dm2, threadgroup half* dst, uint stride) {
    q4k_dequant_hi4_col_t<false>(w, sc2, neg_dm2, dst, stride);
}

// Retained Q4_K superblock header (`antirez/ds4` header/nibble register reuse across all 8 32-weight groups).
struct Q4kBlockHdr {
    float d;
    float ndmin;
    uint  sc_lo4;
    uint  sc_hi4;
    uint  m_lo4;
    uint  m_hi4;
};

static inline Q4kBlockHdr q4k_unpack_block_hdr(uint4 hdr) {
    Q4kBlockHdr h;
    const half2 dm = as_type<half2>(hdr.x);
    h.d     =  float(dm.x);
    h.ndmin = -float(dm.y);
    const uint s0 = hdr.y;
    const uint s1 = hdr.z;
    const uint s2 = hdr.w;
    h.sc_lo4 = s0 & 0x3F3F3F3Fu;
    h.sc_hi4 = (s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2);
    h.m_lo4  = s1 & 0x3F3F3F3Fu;
    h.m_hi4  = ((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2);
    return h;
}

static inline void q4k_hdr_chunk_h2(
    Q4kBlockHdr h, uint j,
    thread half2& sc_lo2, thread half2& dm_lo2,
    thread half2& sc_hi2, thread half2& dm_hi2)
{
    const uint sc_w = (j >= 2u) ? h.sc_hi4 : h.sc_lo4;
    const uint m_w  = (j >= 2u) ? h.m_hi4  : h.m_lo4;
    const uint sh   = (j & 1u) * 16u;
    sc_lo2 = half2(half(h.d     * float((sc_w >> sh) & 0xFFu)));
    dm_lo2 = half2(half(h.ndmin * float((m_w  >> sh) & 0xFFu)));
    sc_hi2 = half2(half(h.d     * float((sc_w >> (sh + 8u)) & 0xFFu)));
    dm_hi2 = half2(half(h.ndmin * float((m_w  >> (sh + 8u)) & 0xFFu)));
}

// =============================================================================
// 1. High-Bandwidth B = 1 Q4_K GEMV -> BF16 (Zero-Barrier, 0 TG SRAM)
//    8 lanes/superblock (8 x uint4 = 128B exact coalesced qs burst!),
//    4 sub-warps/SG x NR0 = 2 rows/sub-warp = 8 rows/SG, NSG = 2 (TG = 64, 16 rows/TG).
//    Precomputes sum_xlo / sum_xhi once across NR0 rows (~176-184 GB/s on M1 Pro!).
// =============================================================================
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (64, 1, 1)

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_gemv_t1(
    const device bfloat*    x [[buffer(0)]],
    const device uchar*     w [[buffer(1)]],
    device bfloat*          y [[buffer(2)]],
    constant Q4kGemvParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3; // 0..3
    const uint sub_l  = lane & 7u; // 0..7 (8 lanes x 16B uint4 = 128B qs)
    const uint row0   = ((tg_id * 2u + sg) * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint  n_blocks = p.N >> 8;
    const ulong row_u4   = ulong(n_blocks) * 9ul;
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
    const device uint4* w0 = w4 + ulong(row0) * row_u4;
    const device uint4* w1 = w4 + ulong(r1)   * row_u4;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint j        = sub_l >> 1;      // 0..3 (chunk of 64 weights)
    const uint h        = sub_l & 1u;      // 0..1 (16 lo + 16 hi weights)
    const bool hi_half  = (j >= 2u);
    const uint sc_shift = (j & 1u) * 16u;
    const uint q_u4_off = 1u + sub_l;      // 1..8 inside 9-uint4 superblock
    const uint x_lo_u4  = j * 8u + h * 2u; // uint4 offset inside 256-elem block

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = 0u; b < n_blocks; ++b) {
        const uint bu4 = b * 9u;
        const uint xb  = b * 32u + x_lo_u4;

        const uint4 xla = x4[xb + 0u], xlb = x4[xb + 1u];
        const uint4 xha = x4[xb + 4u], xhb = x4[xb + 5u];
        const float4 xl0 = q4k_bf4_to_f4(xla.xy), xl1 = q4k_bf4_to_f4(xla.zw);
        const float4 xl2 = q4k_bf4_to_f4(xlb.xy), xl3 = q4k_bf4_to_f4(xlb.zw);
        const float4 xh0 = q4k_bf4_to_f4(xha.xy), xh1 = q4k_bf4_to_f4(xha.zw);
        const float4 xh2 = q4k_bf4_to_f4(xhb.xy), xh3 = q4k_bf4_to_f4(xhb.zw);

        const float4 sl = (xl0 + xl1) + (xl2 + xl3);
        const float4 sh = (xh0 + xh1) + (xh2 + xh3);
        const float sum_xlo = (sl.x + sl.y) + (sl.z + sl.w);
        const float sum_xhi = (sh.x + sh.y) + (sh.z + sh.w);

        const uint4 h0 = w0[bu4],            h1 = w1[bu4];
        const uint4 q0 = w0[bu4 + q_u4_off], q1 = w1[bu4 + q_u4_off];

        {
            float d, dmin, sc_lo, sc_hi, m_lo, m_hi;
            q4k_unpack_hdr_f32(h0, hi_half, sc_shift, d, dmin, sc_lo, sc_hi, m_lo, m_hi);
            float dlo = 0.0f, dhi = 0.0f;
            q4k_dot_u32_f32(q0.x, xl0, xh0, dlo, dhi);
            q4k_dot_u32_f32(q0.y, xl1, xh1, dlo, dhi);
            q4k_dot_u32_f32(q0.z, xl2, xh2, dlo, dhi);
            q4k_dot_u32_f32(q0.w, xl3, xh3, dlo, dhi);
            acc0 = metal::fma(d, metal::fma(sc_lo, dlo, sc_hi * dhi),
                              metal::fma(-dmin, metal::fma(m_lo, sum_xlo, m_hi * sum_xhi), acc0));
        }
        {
            float d, dmin, sc_lo, sc_hi, m_lo, m_hi;
            q4k_unpack_hdr_f32(h1, hi_half, sc_shift, d, dmin, sc_lo, sc_hi, m_lo, m_hi);
            float dlo = 0.0f, dhi = 0.0f;
            q4k_dot_u32_f32(q1.x, xl0, xh0, dlo, dhi);
            q4k_dot_u32_f32(q1.y, xl1, xh1, dlo, dhi);
            q4k_dot_u32_f32(q1.z, xl2, xh2, dlo, dhi);
            q4k_dot_u32_f32(q1.w, xl3, xh3, dlo, dhi);
            acc1 = metal::fma(d, metal::fma(sc_lo, dlo, sc_hi * dhi),
                              metal::fma(-dmin, metal::fma(m_lo, sum_xlo, m_hi * sum_xhi), acc1));
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(4));

    if (sub_l == 0u) {
        y[row0] = bfloat(acc0);
        if (row0 + 1u < p.M) {
            y[row0 + 1u] = bfloat(acc1);
        }
    }
}

// =============================================================================
// 2. Fused B = 1 Q4_K SwiGLU Pair -> BF16 (Zero-Barrier, 0 TG SRAM)
//    y[r] = silu(W_gate[r] . x) * (W_up[r] . x), reading x ONCE.
//    8 lanes/superblock, 4 sub-warps/SG x 1 output row (2 weight rows: gate + up),
//    NSG = 2 (TG = 64, 8 output rows/TG).
// =============================================================================
// Grid:  threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (64, 1, 1)

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_swiglu_pair_t1(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w_gate [[buffer(1)]],
    const device uchar*     w_up   [[buffer(2)]],
    device bfloat*          y      [[buffer(3)]],
    constant Q4kGemvParams& p      [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row    = (tg_id * 2u + sg) * 4u + sub_id;
    if (row >= p.M) {
        return;
    }

    const uint  n_blocks = p.N >> 8;
    const ulong row_u4   = ulong(n_blocks) * 9ul;
    const device uint4* wg = reinterpret_cast<const device uint4*>(w_gate) + ulong(row) * row_u4;
    const device uint4* wu = reinterpret_cast<const device uint4*>(w_up)   + ulong(row) * row_u4;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint j        = sub_l >> 1;
    const uint h        = sub_l & 1u;
    const bool hi_half  = (j >= 2u);
    const uint sc_shift = (j & 1u) * 16u;
    const uint q_u4_off = 1u + sub_l;
    const uint x_lo_u4  = j * 8u + h * 2u;

    float acc_g = 0.0f;
    float acc_u = 0.0f;

    for (uint b = 0u; b < n_blocks; ++b) {
        const uint bu4 = b * 9u;
        const uint xb  = b * 32u + x_lo_u4;

        const uint4 xla = x4[xb + 0u], xlb = x4[xb + 1u];
        const uint4 xha = x4[xb + 4u], xhb = x4[xb + 5u];
        const float4 xl0 = q4k_bf4_to_f4(xla.xy), xl1 = q4k_bf4_to_f4(xla.zw);
        const float4 xl2 = q4k_bf4_to_f4(xlb.xy), xl3 = q4k_bf4_to_f4(xlb.zw);
        const float4 xh0 = q4k_bf4_to_f4(xha.xy), xh1 = q4k_bf4_to_f4(xha.zw);
        const float4 xh2 = q4k_bf4_to_f4(xhb.xy), xh3 = q4k_bf4_to_f4(xhb.zw);

        const float4 sl = (xl0 + xl1) + (xl2 + xl3);
        const float4 sh = (xh0 + xh1) + (xh2 + xh3);
        const float sum_xlo = (sl.x + sl.y) + (sl.z + sl.w);
        const float sum_xhi = (sh.x + sh.y) + (sh.z + sh.w);

        const uint4 hg = wg[bu4],            hu = wu[bu4];
        const uint4 qg = wg[bu4 + q_u4_off], qu = wu[bu4 + q_u4_off];

        {
            float d, dmin, sc_lo, sc_hi, m_lo, m_hi;
            q4k_unpack_hdr_f32(hg, hi_half, sc_shift, d, dmin, sc_lo, sc_hi, m_lo, m_hi);
            float dlo = 0.0f, dhi = 0.0f;
            q4k_dot_u32_f32(qg.x, xl0, xh0, dlo, dhi);
            q4k_dot_u32_f32(qg.y, xl1, xh1, dlo, dhi);
            q4k_dot_u32_f32(qg.z, xl2, xh2, dlo, dhi);
            q4k_dot_u32_f32(qg.w, xl3, xh3, dlo, dhi);
            acc_g = metal::fma(d, metal::fma(sc_lo, dlo, sc_hi * dhi),
                               metal::fma(-dmin, metal::fma(m_lo, sum_xlo, m_hi * sum_xhi), acc_g));
        }
        {
            float d, dmin, sc_lo, sc_hi, m_lo, m_hi;
            q4k_unpack_hdr_f32(hu, hi_half, sc_shift, d, dmin, sc_lo, sc_hi, m_lo, m_hi);
            float dlo = 0.0f, dhi = 0.0f;
            q4k_dot_u32_f32(qu.x, xl0, xh0, dlo, dhi);
            q4k_dot_u32_f32(qu.y, xl1, xh1, dlo, dhi);
            q4k_dot_u32_f32(qu.z, xl2, xh2, dlo, dhi);
            q4k_dot_u32_f32(qu.w, xl3, xh3, dlo, dhi);
            acc_u = metal::fma(d, metal::fma(sc_lo, dlo, sc_hi * dhi),
                               metal::fma(-dmin, metal::fma(m_lo, sum_xlo, m_hi * sum_xhi), acc_u));
        }
    }

    acc_g += metal::simd_shuffle_xor(acc_g, ushort(1));
    acc_g += metal::simd_shuffle_xor(acc_g, ushort(2));
    acc_g += metal::simd_shuffle_xor(acc_g, ushort(4));
    acc_u += metal::simd_shuffle_xor(acc_u, ushort(1));
    acc_u += metal::simd_shuffle_xor(acc_u, ushort(2));
    acc_u += metal::simd_shuffle_xor(acc_u, ushort(4));

    if (sub_l == 0u) {
        y[row] = bfloat(q4k_silu_f32(acc_g) * acc_u);
    }
}

// =============================================================================
// 2b. Fused Decode B = 1 Q4_K Down-Projection with Inline SwiGLU Input Staging
//     (`ashhart/TensorFold` 157f8bde/96f3d587, `GLIMMER_FUSED_EPILOGUE=1`):
//     Computes `bf16(silu(x_gate[k]) * x_up[k])` inline while staging x for down_proj,
//     eliminating the separate `glimmer_swiglu` dispatch, `mlp_mid` DRAM roundtrip, and
//     barrier on non-paired MLP paths (0-ULP bit-exact with separate SwiGLU + q4k_gemv_t1!).
// =============================================================================
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (64, 1, 1)

static inline float4 q4k_fused_swiglu_bf4(uint2 g2, uint2 u2) {
    const float4 gf = q4k_bf4_to_f4(g2);
    const float4 uf = q4k_bf4_to_f4(u2);
    return float4(
        float(bfloat(q4k_silu_f32(gf.x) * uf.x)),
        float(bfloat(q4k_silu_f32(gf.y) * uf.y)),
        float(bfloat(q4k_silu_f32(gf.z) * uf.z)),
        float(bfloat(q4k_silu_f32(gf.w) * uf.w))
    );
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_down_swiglu_t1(
    const device bfloat*    x_gate [[buffer(0)]],
    const device bfloat*    x_up   [[buffer(1)]],
    const device uchar*     w      [[buffer(2)]],
    device bfloat*          y      [[buffer(3)]],
    constant Q4kGemvParams& p      [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3; // 0..3
    const uint sub_l  = lane & 7u; // 0..7 (8 lanes x 16B uint4 = 128B qs)
    const uint row0   = ((tg_id * 2u + sg) * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint  n_blocks = p.N >> 8;
    const ulong row_u4   = ulong(n_blocks) * 9ul;
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
    const device uint4* w0 = w4 + ulong(row0) * row_u4;
    const device uint4* w1 = w4 + ulong(r1)   * row_u4;
    const device uint4* g4 = reinterpret_cast<const device uint4*>(x_gate);
    const device uint4* u4 = reinterpret_cast<const device uint4*>(x_up);

    const uint j        = sub_l >> 1;      // 0..3 (chunk of 64 weights)
    const uint h        = sub_l & 1u;      // 0..1 (16 lo + 16 hi weights)
    const bool hi_half  = (j >= 2u);
    const uint sc_shift = (j & 1u) * 16u;
    const uint q_u4_off = 1u + sub_l;      // 1..8 inside 9-uint4 superblock
    const uint x_lo_u4  = j * 8u + h * 2u; // uint4 offset inside 256-elem block

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = 0u; b < n_blocks; ++b) {
        const uint bu4 = b * 9u;
        const uint xb  = b * 32u + x_lo_u4;

        const uint4 gla = g4[xb + 0u], glb = g4[xb + 1u];
        const uint4 gha = g4[xb + 4u], ghb = g4[xb + 5u];
        const uint4 ula = u4[xb + 0u], ulb = u4[xb + 1u];
        const uint4 uha = u4[xb + 4u], uhb = u4[xb + 5u];

        const float4 xl0 = q4k_fused_swiglu_bf4(gla.xy, ula.xy);
        const float4 xl1 = q4k_fused_swiglu_bf4(gla.zw, ula.zw);
        const float4 xl2 = q4k_fused_swiglu_bf4(glb.xy, ulb.xy);
        const float4 xl3 = q4k_fused_swiglu_bf4(glb.zw, ulb.zw);
        const float4 xh0 = q4k_fused_swiglu_bf4(gha.xy, uha.xy);
        const float4 xh1 = q4k_fused_swiglu_bf4(gha.zw, uha.zw);
        const float4 xh2 = q4k_fused_swiglu_bf4(ghb.xy, uhb.xy);
        const float4 xh3 = q4k_fused_swiglu_bf4(ghb.zw, uhb.zw);

        const float4 sl = (xl0 + xl1) + (xl2 + xl3);
        const float4 sh = (xh0 + xh1) + (xh2 + xh3);
        const float sum_xlo = (sl.x + sl.y) + (sl.z + sl.w);
        const float sum_xhi = (sh.x + sh.y) + (sh.z + sh.w);

        const uint4 h0 = w0[bu4],            h1 = w1[bu4];
        const uint4 q0 = w0[bu4 + q_u4_off], q1 = w1[bu4 + q_u4_off];

        {
            float d, dmin, sc_lo, sc_hi, m_lo, m_hi;
            q4k_unpack_hdr_f32(h0, hi_half, sc_shift, d, dmin, sc_lo, sc_hi, m_lo, m_hi);
            float dlo = 0.0f, dhi = 0.0f;
            q4k_dot_u32_f32(q0.x, xl0, xh0, dlo, dhi);
            q4k_dot_u32_f32(q0.y, xl1, xh1, dlo, dhi);
            q4k_dot_u32_f32(q0.z, xl2, xh2, dlo, dhi);
            q4k_dot_u32_f32(q0.w, xl3, xh3, dlo, dhi);
            acc0 = metal::fma(d, metal::fma(sc_lo, dlo, sc_hi * dhi),
                              metal::fma(-dmin, metal::fma(m_lo, sum_xlo, m_hi * sum_xhi), acc0));
        }
        {
            float d, dmin, sc_lo, sc_hi, m_lo, m_hi;
            q4k_unpack_hdr_f32(h1, hi_half, sc_shift, d, dmin, sc_lo, sc_hi, m_lo, m_hi);
            float dlo = 0.0f, dhi = 0.0f;
            q4k_dot_u32_f32(q1.x, xl0, xh0, dlo, dhi);
            q4k_dot_u32_f32(q1.y, xl1, xh1, dlo, dhi);
            q4k_dot_u32_f32(q1.z, xl2, xh2, dlo, dhi);
            q4k_dot_u32_f32(q1.w, xl3, xh3, dlo, dhi);
            acc1 = metal::fma(d, metal::fma(sc_lo, dlo, sc_hi * dhi),
                              metal::fma(-dmin, metal::fma(m_lo, sum_xlo, m_hi * sum_xhi), acc1));
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(4));

    if (sub_l == 0u) {
        y[row0] = bfloat(acc0);
        if (row0 + 1u < p.M) {
            y[row0 + 1u] = bfloat(acc1);
        }
    }
}

// =============================================================================
// 3. Small-Batch (1 <= B <= 16, or chunks of 16) Q4_K MMA GEMV -> BF16
//    Single-SG (TG = 32, ZERO threadgroup_barrier -> simdgroup_barrier ONLY!),
//    BN = 32 rows/TG, BK = 32, 3.45 KB TG SRAM (9 TGs/core on M1 Pro!).
//    Reads each 32-byte Q4_K chunk ONCE for ALL B <= 16 tokens:
//      - B <= 8:     C[1][4] (4 independent MMA tiles per ks step)
//      - 9 <= B <= 16: C[2][4] (8 independent MMA tiles per ks step, ~2.73 TFLOPS!)
// =============================================================================
// Grid:  threadgroups = ((M + 31) / 32, 1, 1), threadsPerThreadgroup = (32, 1, 1)

template <bool REG_REUSE, bool USE_UZU_HI>
static inline void q4k_gemv_smallb_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device bfloat*          y,
    constant Q4kGemvParams& p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint tg_id,
    uint lane)
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    const uint  n_blocks   = p.N >> 8;
    const uint  n_chunks64 = p.N >> 6;
    const ulong row_u4     = ulong(n_blocks) * 9ul;
    const ulong x_row_u4   = ulong(p.N >> 3);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
    const uint w_row = metal::min(r0 + lane, p.M - 1u);
    const device uint4* w4_row = w4 + ulong(w_row) * row_u4;
    threadgroup half* sw_col = sW + lane;

    // 32 lanes load 8 tokens x 4 uint4s (32 K) = 32 lanes!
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

        #define Q4K_SB_B8_STEP(CH_EXPR, Q0_EXPR, Q1_EXPR) \
            { \
                const uint4 xv = x4_lo[(CH_EXPR) * 8u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw); \
            } \
            q4k_dequant_lo4_col((Q0_EXPR).x, scl, dml, sw_col +  0u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).y, scl, dml, sw_col +  4u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).z, scl, dml, sw_col +  8u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).w, scl, dml, sw_col + 12u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).x, scl, dml, sw_col + 16u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).y, scl, dml, sw_col + 20u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).z, scl, dml, sw_col + 24u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).w, scl, dml, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, B0, B1, B2, B3; \
                simdgroup_load(A0, sX + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C0, A0, B0, C0); \
                simdgroup_multiply_accumulate(C1, A0, B1, C1); \
                simdgroup_multiply_accumulate(C2, A0, B2, C2); \
                simdgroup_multiply_accumulate(C3, A0, B3, C3); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            { \
                const uint4 xv = x4_lo[(CH_EXPR) * 8u + 4u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw); \
            } \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).x, sch, dmh, sw_col +  0u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).y, sch, dmh, sw_col +  4u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).z, sch, dmh, sw_col +  8u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).w, sch, dmh, sw_col + 12u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).x, sch, dmh, sw_col + 16u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).y, sch, dmh, sw_col + 20u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).z, sch, dmh, sw_col + 24u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).w, sch, dmh, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, B0, B1, B2, B3; \
                simdgroup_load(A0, sX + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C0, A0, B0, C0); \
                simdgroup_multiply_accumulate(C1, A0, B1, C1); \
                simdgroup_multiply_accumulate(C2, A0, B2, C2); \
                simdgroup_multiply_accumulate(C3, A0, B3, C3); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup);

        if (REG_REUSE) {
            for (uint blk = 0u; blk < n_blocks; ++blk) {
                const device uint4* bp = w4_row + blk * 9u;
                const Q4kBlockHdr bh = q4k_unpack_block_hdr(bp[0]);
                for (uint j = 0u; j < 4u; ++j) {
                    half2 scl, dml, sch, dmh;
                    q4k_hdr_chunk_h2(bh, j, scl, dml, sch, dmh);
                    const uint4 q0 = bp[1u + j * 2u];
                    const uint4 q1 = bp[2u + j * 2u];
                    const uint ch = blk * 4u + j;
                    Q4K_SB_B8_STEP(ch, q0, q1)
                }
            }
        } else {
            for (uint ch = 0u; ch < n_chunks64; ++ch) {
                const uint blk = ch >> 2;
                const uint j   = ch & 3u;
                const device uint4* bp = w4_row + blk * 9u;
                half2 scl, dml, sch, dmh;
                q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
                const uint4 q0 = bp[1u + j * 2u];
                const uint4 q1 = bp[2u + j * 2u];
                Q4K_SB_B8_STEP(ch, q0, q1)
            }
        }
        #undef Q4K_SB_B8_STEP

        threadgroup float* myC = c_out;
        simdgroup_store(C0, myC +  0u, 32ul);
        simdgroup_store(C1, myC +  8u, 32ul);
        simdgroup_store(C2, myC + 16u, 32ul);
        simdgroup_store(C3, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < B && (r0 + lane) < p.M) {
                y[ulong(r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane]);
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

        #define Q4K_SB_B16_STEP(CH_EXPR, Q0_EXPR, Q1_EXPR) \
            { \
                const uint4 x0 = x4_lo[(CH_EXPR) * 8u]; \
                const uint4 x1 = x4_hi[(CH_EXPR) * 8u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw); \
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy); \
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw); \
            } \
            q4k_dequant_lo4_col((Q0_EXPR).x, scl, dml, sw_col +  0u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).y, scl, dml, sw_col +  4u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).z, scl, dml, sw_col +  8u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).w, scl, dml, sw_col + 12u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).x, scl, dml, sw_col + 16u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).y, scl, dml, sw_col + 20u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).z, scl, dml, sw_col + 24u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).w, scl, dml, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, A1, B0, B1; \
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul); \
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_multiply_accumulate(C00, A0, B0, C00); \
                simdgroup_multiply_accumulate(C01, A0, B1, C01); \
                simdgroup_multiply_accumulate(C10, A1, B0, C10); \
                simdgroup_multiply_accumulate(C11, A1, B1, C11); \
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C02, A0, B0, C02); \
                simdgroup_multiply_accumulate(C03, A0, B1, C03); \
                simdgroup_multiply_accumulate(C12, A1, B0, C12); \
                simdgroup_multiply_accumulate(C13, A1, B1, C13); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            { \
                const uint4 x0 = x4_lo[(CH_EXPR) * 8u + 4u]; \
                const uint4 x1 = x4_hi[(CH_EXPR) * 8u + 4u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw); \
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy); \
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw); \
            } \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).x, sch, dmh, sw_col +  0u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).y, sch, dmh, sw_col +  4u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).z, sch, dmh, sw_col +  8u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).w, sch, dmh, sw_col + 12u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).x, sch, dmh, sw_col + 16u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).y, sch, dmh, sw_col + 20u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).z, sch, dmh, sw_col + 24u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).w, sch, dmh, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, A1, B0, B1; \
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul); \
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_multiply_accumulate(C00, A0, B0, C00); \
                simdgroup_multiply_accumulate(C01, A0, B1, C01); \
                simdgroup_multiply_accumulate(C10, A1, B0, C10); \
                simdgroup_multiply_accumulate(C11, A1, B1, C11); \
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C02, A0, B0, C02); \
                simdgroup_multiply_accumulate(C03, A0, B1, C03); \
                simdgroup_multiply_accumulate(C12, A1, B0, C12); \
                simdgroup_multiply_accumulate(C13, A1, B1, C13); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup);

        if (REG_REUSE) {
            for (uint blk = 0u; blk < n_blocks; ++blk) {
                const device uint4* bp = w4_row + blk * 9u;
                const Q4kBlockHdr bh = q4k_unpack_block_hdr(bp[0]);
                for (uint j = 0u; j < 4u; ++j) {
                    half2 scl, dml, sch, dmh;
                    q4k_hdr_chunk_h2(bh, j, scl, dml, sch, dmh);
                    const uint4 q0 = bp[1u + j * 2u];
                    const uint4 q1 = bp[2u + j * 2u];
                    const uint ch = blk * 4u + j;
                    Q4K_SB_B16_STEP(ch, q0, q1)
                }
            }
        } else {
            for (uint ch = 0u; ch < n_chunks64; ++ch) {
                const uint blk = ch >> 2;
                const uint j   = ch & 3u;
                const device uint4* bp = w4_row + blk * 9u;
                half2 scl, dml, sch, dmh;
                q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
                const uint4 q0 = bp[1u + j * 2u];
                const uint4 q1 = bp[2u + j * 2u];
                Q4K_SB_B16_STEP(ch, q0, q1)
            }
        }
        #undef Q4K_SB_B16_STEP

        threadgroup float* myC = c_out;
        simdgroup_store(C00, myC +  0u, 32ul);
        simdgroup_store(C01, myC +  8u, 32ul);
        simdgroup_store(C02, myC + 16u, 32ul);
        simdgroup_store(C03, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < nb && (r0 + lane) < p.M) {
                y[ulong(b0 + r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane]);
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
                y[ulong(b0 + 8u + r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane]);
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define DEFINE_Q4K_SMALLB_KERNEL(NAME, REG_REUSE_V, UZU_HI_V) \
[[max_total_threads_per_threadgroup(32)]] \
kernel void NAME( \
    const device bfloat*    x [[buffer(0)]], \
    const device uchar*     w [[buffer(1)]], \
    device bfloat*          y [[buffer(2)]], \
    constant Q4kGemvParams& p [[buffer(3)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint lane  [[thread_index_in_simdgroup]]) \
{ \
    alignas(16) threadgroup union { \
        struct { \
            alignas(16) half sX[16 * 36]; \
            alignas(16) half sW[32 * 36]; \
        } tiles; \
        alignas(16) float c_out[8 * 32]; \
    } smem; \
    q4k_gemv_smallb_impl<REG_REUSE_V, UZU_HI_V>(x, w, y, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}

DEFINE_Q4K_SMALLB_KERNEL(q4k_gemv_smallb,              false, false)
DEFINE_Q4K_SMALLB_KERNEL(q4k_gemv_smallb_ora,          false, true)
DEFINE_Q4K_SMALLB_KERNEL(q4k_gemv_smallb_regreuse,     true,  false)
DEFINE_Q4K_SMALLB_KERNEL(q4k_gemv_smallb_ora_regreuse, true,  true)
#undef DEFINE_Q4K_SMALLB_KERNEL

// =============================================================================
// 4. High-Throughput Prefill Q4_K MMA GEMM (BM = 32, BN = 64, BK = 32)
//    2D L2 panel swizzle (GROUP_N = 4), 6.9 KB TG SRAM, flat sub-block loop ->
//    maxTG = 1024, ~3.27 TFLOPS on Apple M1 Pro!
// =============================================================================
// Grid:  threadgroups = ((M + 63) / 64, (B + 31) / 32, 1), threadsPerThreadgroup = (128, 1, 1)

template <bool REG_REUSE, bool USE_UZU_HI>
static inline void q4k_gemm_prefill_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device bfloat*          y,
    constant Q4kGemvParams& p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint2 tgid,
    uint2 ntg,
    uint  tid,
    uint  sg,
    uint  lane)
{
    // 2D L2 panel swizzle (GROUP_N = 4): all token blocks share 256 weight rows in L2.
    const uint linear     = tgid.y * ntg.x + tgid.x;
    const uint panel_size = 4u * ntg.y;
    const uint panel      = linear / panel_size;
    const uint in_panel   = linear % panel_size;
    const uint n_start    = panel * 4u;
    const uint group_w    = metal::min(4u, ntg.x - n_start);
    const uint m_blk      = in_panel / group_w;
    const uint n_blk      = n_start + (in_panel % group_w);

    const uint t0 = m_blk * 32u;
    const uint r0 = n_blk * 64u;
    if (t0 >= p.B || r0 >= p.M) {
        return;
    }

    // Partial prefill tile trimming (`oxinfer` fbaf1517, `GLIMMER_PARTIAL_TILE_TRIM`):
    // trim final partial BM=32 tile to its useful 8-row MMA extent (`n_m8 in 1..4`, TG-uniform, 0-ULP exact).
    const bool trim     = (p.pad1 & 1u) != 0u;
    const uint rem_rows = metal::min(32u, p.B - t0);
    const uint n_m8     = trim ? ((rem_rows + 7u) >> 3) : 4u;
    const uint x_lim    = n_m8 * 8u;

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint  n_blocks = p.N >> 8;
    const uint  n_sub32  = p.N >> 5;
    const ulong row_u4   = ulong(n_blocks) * 9ul;

    const uint x_tok     = tid >> 2;
    const uint x_qtr     = tid & 3u;
    const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row_idx) * ulong(p.N >> 3) + ulong(x_qtr);
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    const uint w_loc     = tid >> 1;
    const uint w_hlf     = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uint4* w4_row = reinterpret_cast<const device uint4*>(w)
        + ulong(w_row_idx) * row_u4;
    threadgroup half* sw_col = sW + (w_hlf * 16u) * 72u + w_loc;

    #define Q4K_PREFILL_MMA() \
        _Pragma("unroll") \
        for (uint ks = 0u; ks < 32u; ks += 8u) { \
            simdgroup_half8x8 B0, B1, A0, A1; \
            simdgroup_load(B0, sW + ks * 72u + sg * 16u + 0u, 72ul); \
            simdgroup_load(B1, sW + ks * 72u + sg * 16u + 8u, 72ul); \
            simdgroup_load(A0, sX +  0u * 36u + ks, 36ul); \
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]); \
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]); \
            if (n_m8 > 1u) { \
                simdgroup_load(A1, sX +  8u * 36u + ks, 36ul); \
                simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]); \
                simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]); \
            } \
            if (n_m8 > 2u) { \
                simdgroup_load(A0, sX + 16u * 36u + ks, 36ul); \
                simdgroup_multiply_accumulate(C[2][0], A0, B0, C[2][0]); \
                simdgroup_multiply_accumulate(C[2][1], A0, B1, C[2][1]); \
            } \
            if (n_m8 > 3u) { \
                simdgroup_load(A1, sX + 24u * 36u + ks, 36ul); \
                simdgroup_multiply_accumulate(C[3][0], A1, B0, C[3][0]); \
                simdgroup_multiply_accumulate(C[3][1], A1, B1, C[3][1]); \
            } \
        }

    if (REG_REUSE) {
        // `antirez/ds4` header & nibble register reuse:
        // retain superblock header across all 8 32-weight groups (8x fewer header loads/unpacks)
        // and reuse loaded quant uint4 across low/high nibble pairs (2x fewer quant loads!).
        for (uint blk = 0u; blk < n_blocks; ++blk) {
            const device uint4* bp = w4_row + blk * 9u;
            const Q4kBlockHdr bh = q4k_unpack_block_hdr(bp[0]);
            for (uint j = 0u; j < 4u; ++j) {
                half2 scl, dml, sch, dmh;
                q4k_hdr_chunk_h2(bh, j, scl, dml, sch, dmh);
                const uint4 qv = bp[1u + j * 2u + w_hlf];
                const uint sub0 = blk * 8u + j * 2u;

                // Sub-step 0: low nibbles (32 K)
                if (!trim || x_tok < x_lim) {
                    const uint4 xv = x4_row[sub0 * 4u];
                    sx_dst4[0] = q4k_bf4_u2_to_half4_fast(xv.xy);
                    sx_dst4[1] = q4k_bf4_u2_to_half4_fast(xv.zw);
                }
                q4k_dequant_lo4_col(qv.x, scl, dml, sw_col +  0u * 72u, 72u);
                q4k_dequant_lo4_col(qv.y, scl, dml, sw_col +  4u * 72u, 72u);
                q4k_dequant_lo4_col(qv.z, scl, dml, sw_col +  8u * 72u, 72u);
                q4k_dequant_lo4_col(qv.w, scl, dml, sw_col + 12u * 72u, 72u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                Q4K_PREFILL_MMA()
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Sub-step 1: high nibbles (32 K, qv already in registers!)
                if (!trim || x_tok < x_lim) {
                    const uint4 xv = x4_row[(sub0 + 1u) * 4u];
                    sx_dst4[0] = q4k_bf4_u2_to_half4_fast(xv.xy);
                    sx_dst4[1] = q4k_bf4_u2_to_half4_fast(xv.zw);
                }
                q4k_dequant_hi4_col_t<USE_UZU_HI>(qv.x, sch, dmh, sw_col +  0u * 72u, 72u);
                q4k_dequant_hi4_col_t<USE_UZU_HI>(qv.y, sch, dmh, sw_col +  4u * 72u, 72u);
                q4k_dequant_hi4_col_t<USE_UZU_HI>(qv.z, sch, dmh, sw_col +  8u * 72u, 72u);
                q4k_dequant_hi4_col_t<USE_UZU_HI>(qv.w, sch, dmh, sw_col + 12u * 72u, 72u);
                threadgroup_barrier(mem_flags::mem_threadgroup);
                Q4K_PREFILL_MMA()
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint sub = 0u; sub < n_sub32; ++sub) {
            if (!trim || x_tok < x_lim) {
                const uint4 xv = x4_row[sub * 4u];
                sx_dst4[0] = q4k_bf4_u2_to_half4_fast(xv.xy);
                sx_dst4[1] = q4k_bf4_u2_to_half4_fast(xv.zw);
            }
            {
                const uint blk   = sub >> 3;
                const uint j     = (sub >> 1) & 3u;
                const uint is_hi = sub & 1u;
                const device uint4* bp = w4_row + blk * 9u;
                const uint4 hdr = bp[0];
                const uint4 qv  = bp[1u + j * 2u + w_hlf];

                const half2 dm = as_type<half2>(hdr.x);
                const uint s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
                const uint sc_w = (j >= 2u)
                    ? ((s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2))
                    : (s0 & 0x3F3F3F3Fu);
                const uint m_w  = (j >= 2u)
                    ? (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2))
                    : (s1 & 0x3F3F3F3Fu);
                const uint sh   = ((j & 1u) * 16u) + is_hi * 8u;
                const half2 sc2 = half2(half(float(dm.x)  * float((sc_w >> sh) & 0xFFu)));
                const half2 dm2 = half2(half(-float(dm.y) * float((m_w  >> sh) & 0xFFu)));

                if (USE_UZU_HI) {
                    if (is_hi != 0u) {
                        q4k_dequant_hi4_col_t<true>(qv.x, sc2, dm2, sw_col +  0u * 72u, 72u);
                        q4k_dequant_hi4_col_t<true>(qv.y, sc2, dm2, sw_col +  4u * 72u, 72u);
                        q4k_dequant_hi4_col_t<true>(qv.z, sc2, dm2, sw_col +  8u * 72u, 72u);
                        q4k_dequant_hi4_col_t<true>(qv.w, sc2, dm2, sw_col + 12u * 72u, 72u);
                    } else {
                        q4k_dequant_lo4_col(qv.x, sc2, dm2, sw_col +  0u * 72u, 72u);
                        q4k_dequant_lo4_col(qv.y, sc2, dm2, sw_col +  4u * 72u, 72u);
                        q4k_dequant_lo4_col(qv.z, sc2, dm2, sw_col +  8u * 72u, 72u);
                        q4k_dequant_lo4_col(qv.w, sc2, dm2, sw_col + 12u * 72u, 72u);
                    }
                } else {
                    const uint4 qs = (is_hi != 0u) ? (qv >> 4) : qv;
                    q4k_dequant_lo4_col(qs.x, sc2, dm2, sw_col +  0u * 72u, 72u);
                    q4k_dequant_lo4_col(qs.y, sc2, dm2, sw_col +  4u * 72u, 72u);
                    q4k_dequant_lo4_col(qs.z, sc2, dm2, sw_col +  8u * 72u, 72u);
                    q4k_dequant_lo4_col(qs.w, sc2, dm2, sw_col + 12u * 72u, 72u);
                }
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            Q4K_PREFILL_MMA()
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #undef Q4K_PREFILL_MMA

    const uint y_stride = (p.pad0 != 0u) ? p.pad0 : p.M;
    threadgroup float* myC = c_out + sg * 128u;
    const uint cb = r0 + sg * 16u;
    for (uint bi = 0u; bi < n_m8; ++bi) {
        const uint t_base = t0 + bi * 8u;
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

#define DEFINE_Q4K_PREFILL_KERNEL(NAME, REG_REUSE_V, UZU_HI_V) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME( \
    const device bfloat*    x [[buffer(0)]], \
    const device uchar*     w [[buffer(1)]], \
    device bfloat*          y [[buffer(2)]], \
    constant Q4kGemvParams& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 ntg  [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    alignas(16) threadgroup union { \
        struct { \
            alignas(16) half sX[32 * 36]; \
            alignas(16) half sW[32 * 72]; \
        } tiles; \
        alignas(16) float c_out[4 * 128]; \
    } smem; \
    q4k_gemm_prefill_impl<REG_REUSE_V, UZU_HI_V>(x, w, y, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tgid, ntg, tid, sg, lane); \
}

DEFINE_Q4K_PREFILL_KERNEL(q4k_gemm_prefill,              false, false)
DEFINE_Q4K_PREFILL_KERNEL(q4k_gemm_prefill_ora,          false, true)
DEFINE_Q4K_PREFILL_KERNEL(q4k_gemm_prefill_regreuse,     true,  false)
DEFINE_Q4K_PREFILL_KERNEL(q4k_gemm_prefill_ora_regreuse, true,  true)
#undef DEFINE_Q4K_PREFILL_KERNEL

// =============================================================================
// 4b. High-Throughput Prefill Q4_K MMA GEMM (BM = 64, BN = 32, BK = 32)
//     Halves Q4_K header + nibble dequantization ALU for T >= 48 (2x token reuse
//     per weight tile) at identical 6.9 KB TG SRAM (0 extra RAM, 4 TGs/core)
//     and identical K-reduction order (0-ULP bit-exact with BM=32, BN=64).
// =============================================================================
// Grid:  threadgroups = ((M + 31) / 32, (B + 63) / 64, 1), threadsPerThreadgroup = (128, 1, 1)

template <bool REG_REUSE, bool USE_UZU_HI>
static inline void q4k_gemm_prefill_bm64_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device bfloat*          y,
    constant Q4kGemvParams& p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint2 tgid,
    uint2 ntg,
    uint  tid,
    uint  sg,
    uint  lane)
{
    // 2D L2 panel swizzle (GROUP_N = 8 -> 256 weight rows/panel, matching 4*64).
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

    simdgroup_float8x8 C[4][2];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        #pragma unroll
        for (int j = 0; j < 2; ++j) {
            C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    }

    const uint  n_blocks = p.N >> 8;
    const uint  n_sub32  = p.N >> 5;
    const ulong row_u4   = ulong(n_blocks) * 9ul;
    const ulong x_row_u4 = ulong(p.N >> 3);

    // Warp-specialized cooperative tile load (100% simdgroup-uniform, zero divergence):
    //   sg 0..1 (tid  0..63): dequantize 32 weight rows x 32 K into sW[32 * 36]
    //   sg 2..3 (tid 64..127): load 64 token rows x 32 K (2x32 coalesced passes) into sX[64 * 36]
    const uint w_loc     = (tid & 63u) >> 1;
    const uint w_hlf     = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uint4* w4_row = reinterpret_cast<const device uint4*>(w)
        + ulong(w_row_idx) * row_u4;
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

    // Partial prefill tile trimming (`oxinfer` fbaf1517, `GLIMMER_PARTIAL_TILE_TRIM`):
    // trim each SG's 32-row slice to its useful 8-row MMA extent (`n_m8 in 0..4`, SG-uniform, 0-ULP exact).
    const bool trim     = (p.pad1 & 1u) != 0u;
    const uint tg_rem   = metal::min(64u, p.B - t0);
    const uint sg_t0    = t0 + sg_m * 32u;
    const uint sg_rem   = (sg_t0 < p.B) ? metal::min(32u, p.B - sg_t0) : 0u;
    const uint n_m8     = trim ? ((sg_rem + 7u) >> 3) : 4u;
    const uint x_lim_lo = trim ? (((metal::min(32u, tg_rem) + 7u) >> 3) * 8u) : 32u;
    const uint x_lim_hi = trim ? ((tg_rem > 32u) ? (((tg_rem - 32u + 7u) >> 3) * 8u) : 0u) : 32u;

    #define Q4K_BM64_LOAD_X(SOFF_EXPR) \
        { \
            const uint s_off = (SOFF_EXPR); \
            if (!trim || x_loc < x_lim_lo) { \
                const uint4 xv00 = x4_row0[s_off + 0u]; \
                const uint4 xv01 = x4_row0[s_off + 1u]; \
                sx_dst4_0[0] = q4k_bf4_u2_to_half4_fast(xv00.xy); \
                sx_dst4_0[1] = q4k_bf4_u2_to_half4_fast(xv00.zw); \
                sx_dst4_0[2] = q4k_bf4_u2_to_half4_fast(xv01.xy); \
                sx_dst4_0[3] = q4k_bf4_u2_to_half4_fast(xv01.zw); \
            } \
            if (x_lim_hi > 0u && (!trim || x_loc < x_lim_hi)) { \
                const uint4 xv10 = x4_row1[s_off + 0u]; \
                const uint4 xv11 = x4_row1[s_off + 1u]; \
                sx_dst4_1[0] = q4k_bf4_u2_to_half4_fast(xv10.xy); \
                sx_dst4_1[1] = q4k_bf4_u2_to_half4_fast(xv10.zw); \
                sx_dst4_1[2] = q4k_bf4_u2_to_half4_fast(xv11.xy); \
                sx_dst4_1[3] = q4k_bf4_u2_to_half4_fast(xv11.zw); \
            } \
        }

    #define Q4K_BM64_MMA() \
        if (n_m8 > 0u) { \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 B0, B1, A0, A1; \
                simdgroup_load(B0, sW + ks * 36u + w_sg_col + 0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u + w_sg_col + 8u, 36ul); \
                simdgroup_load(A0, sX + x_sg_base +  0u * 36u + ks, 36ul); \
                simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]); \
                simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]); \
                if (n_m8 > 1u) { \
                    simdgroup_load(A1, sX + x_sg_base +  8u * 36u + ks, 36ul); \
                    simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]); \
                    simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]); \
                } \
                if (n_m8 > 2u) { \
                    simdgroup_load(A0, sX + x_sg_base + 16u * 36u + ks, 36ul); \
                    simdgroup_multiply_accumulate(C[2][0], A0, B0, C[2][0]); \
                    simdgroup_multiply_accumulate(C[2][1], A0, B1, C[2][1]); \
                } \
                if (n_m8 > 3u) { \
                    simdgroup_load(A1, sX + x_sg_base + 24u * 36u + ks, 36ul); \
                    simdgroup_multiply_accumulate(C[3][0], A1, B0, C[3][0]); \
                    simdgroup_multiply_accumulate(C[3][1], A1, B1, C[3][1]); \
                } \
            } \
        }

    if (REG_REUSE) {
        for (uint blk = 0u; blk < n_blocks; ++blk) {
            const device uint4* bp = w4_row + blk * 9u;
            Q4kBlockHdr bh;
            if (sg < 2u) {
                bh = q4k_unpack_block_hdr(bp[0]);
            }
            for (uint j = 0u; j < 4u; ++j) {
                uint4 qv;
                half2 scl, dml, sch, dmh;
                const uint sub0 = blk * 8u + j * 2u;

                // Sub-step 0: low nibbles (32 K)
                if (sg < 2u) {
                    q4k_hdr_chunk_h2(bh, j, scl, dml, sch, dmh);
                    qv = bp[1u + j * 2u + w_hlf];
                    q4k_dequant_lo4_col(qv.x, scl, dml, sw_col +  0u * 36u, 36u);
                    q4k_dequant_lo4_col(qv.y, scl, dml, sw_col +  4u * 36u, 36u);
                    q4k_dequant_lo4_col(qv.z, scl, dml, sw_col +  8u * 36u, 36u);
                    q4k_dequant_lo4_col(qv.w, scl, dml, sw_col + 12u * 36u, 36u);
                } else {
                    Q4K_BM64_LOAD_X(sub0 * 4u)
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                Q4K_BM64_MMA()
                threadgroup_barrier(mem_flags::mem_threadgroup);

                // Sub-step 1: high nibbles (32 K, qv already in registers!)
                if (sg < 2u) {
                    q4k_dequant_hi4_col_t<USE_UZU_HI>(qv.x, sch, dmh, sw_col +  0u * 36u, 36u);
                    q4k_dequant_hi4_col_t<USE_UZU_HI>(qv.y, sch, dmh, sw_col +  4u * 36u, 36u);
                    q4k_dequant_hi4_col_t<USE_UZU_HI>(qv.z, sch, dmh, sw_col +  8u * 36u, 36u);
                    q4k_dequant_hi4_col_t<USE_UZU_HI>(qv.w, sch, dmh, sw_col + 12u * 36u, 36u);
                } else {
                    Q4K_BM64_LOAD_X((sub0 + 1u) * 4u)
                }
                threadgroup_barrier(mem_flags::mem_threadgroup);
                Q4K_BM64_MMA()
                threadgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    } else {
        for (uint sub = 0u; sub < n_sub32; ++sub) {
            if (sg < 2u) {
                const uint blk   = sub >> 3;
                const uint j     = (sub >> 1) & 3u;
                const uint is_hi = sub & 1u;
                const device uint4* bp = w4_row + blk * 9u;
                const uint4 hdr = bp[0];
                const uint4 qv  = bp[1u + j * 2u + w_hlf];

                const half2 dm = as_type<half2>(hdr.x);
                const uint s0 = hdr.y, s1 = hdr.z, s2 = hdr.w;
                const uint sc_w = (j >= 2u)
                    ? ((s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2))
                    : (s0 & 0x3F3F3F3Fu);
                const uint m_w  = (j >= 2u)
                    ? (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2))
                    : (s1 & 0x3F3F3F3Fu);
                const uint sh   = ((j & 1u) * 16u) + is_hi * 8u;
                const half2 sc2 = half2(half(float(dm.x)  * float((sc_w >> sh) & 0xFFu)));
                const half2 dm2 = half2(half(-float(dm.y) * float((m_w  >> sh) & 0xFFu)));

                if (USE_UZU_HI) {
                    if (is_hi != 0u) {
                        q4k_dequant_hi4_col_t<true>(qv.x, sc2, dm2, sw_col +  0u * 36u, 36u);
                        q4k_dequant_hi4_col_t<true>(qv.y, sc2, dm2, sw_col +  4u * 36u, 36u);
                        q4k_dequant_hi4_col_t<true>(qv.z, sc2, dm2, sw_col +  8u * 36u, 36u);
                        q4k_dequant_hi4_col_t<true>(qv.w, sc2, dm2, sw_col + 12u * 36u, 36u);
                    } else {
                        q4k_dequant_lo4_col(qv.x, sc2, dm2, sw_col +  0u * 36u, 36u);
                        q4k_dequant_lo4_col(qv.y, sc2, dm2, sw_col +  4u * 36u, 36u);
                        q4k_dequant_lo4_col(qv.z, sc2, dm2, sw_col +  8u * 36u, 36u);
                        q4k_dequant_lo4_col(qv.w, sc2, dm2, sw_col + 12u * 36u, 36u);
                    }
                } else {
                    const uint4 qs = (is_hi != 0u) ? (qv >> 4) : qv;
                    q4k_dequant_lo4_col(qs.x, sc2, dm2, sw_col +  0u * 36u, 36u);
                    q4k_dequant_lo4_col(qs.y, sc2, dm2, sw_col +  4u * 36u, 36u);
                    q4k_dequant_lo4_col(qs.z, sc2, dm2, sw_col +  8u * 36u, 36u);
                    q4k_dequant_lo4_col(qs.w, sc2, dm2, sw_col + 12u * 36u, 36u);
                }
            } else {
                Q4K_BM64_LOAD_X(sub * 4u)
            }
            threadgroup_barrier(mem_flags::mem_threadgroup);
            Q4K_BM64_MMA()
            threadgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
    #undef Q4K_BM64_LOAD_X
    #undef Q4K_BM64_MMA

    const uint y_stride = (p.pad0 != 0u) ? p.pad0 : p.M;
    threadgroup float* myC = c_out + sg * 128u;
    const uint cb = r0 + sg_n * 16u;
    for (uint bi = 0u; bi < n_m8; ++bi) {
        const uint t_base = t0 + sg_m * 32u + bi * 8u;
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

#define DEFINE_Q4K_BM64_KERNEL(NAME, REG_REUSE_V, UZU_HI_V) \
[[max_total_threads_per_threadgroup(128)]] \
kernel void NAME( \
    const device bfloat*    x [[buffer(0)]], \
    const device uchar*     w [[buffer(1)]], \
    device bfloat*          y [[buffer(2)]], \
    constant Q4kGemvParams& p [[buffer(3)]], \
    uint2 tgid [[threadgroup_position_in_grid]], \
    uint2 ntg  [[threadgroups_per_grid]], \
    uint  tid  [[thread_index_in_threadgroup]], \
    uint  sg   [[simdgroup_index_in_threadgroup]], \
    uint  lane [[thread_index_in_simdgroup]]) \
{ \
    alignas(16) threadgroup union { \
        struct { \
            alignas(16) half sX[64 * 36]; \
            alignas(16) half sW[32 * 36]; \
        } tiles; \
        alignas(16) float c_out[4 * 128]; \
    } smem; \
    q4k_gemm_prefill_bm64_impl<REG_REUSE_V, UZU_HI_V>(x, w, y, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tgid, ntg, tid, sg, lane); \
}

DEFINE_Q4K_BM64_KERNEL(q4k_gemm_prefill_bm64,              false, false)
DEFINE_Q4K_BM64_KERNEL(q4k_gemm_prefill_bm64_ora,          false, true)
DEFINE_Q4K_BM64_KERNEL(q4k_gemm_prefill_bm64_regreuse,     true,  false)
DEFINE_Q4K_BM64_KERNEL(q4k_gemm_prefill_bm64_ora_regreuse, true,  true)
#undef DEFINE_Q4K_BM64_KERNEL

// =============================================================================
// 5. Q4_K LM Head (FP32 Logits + Fused logit_scale & tanh softcap):
//    - q4k_lm_head_t1:        B == 1, Grid = ((M + 15) / 16, 1, 1),          TG = (64, 1, 1)
//    - q4k_lm_head_batch:     B <= 16, Grid = ((M + 31) / 32, 1, 1),         TG = (32, 1, 1)
//    - q4k_lm_head_shortlist: B <= 16, 16-row tiles (2 tiles/TG),
//                             Grid = ((m_active * 16 + 31) / 32, 1, 1),      TG = (32, 1, 1)
// =============================================================================

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_lm_head_t1(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w      [[buffer(1)]],
    device float*           logits [[buffer(2)]],
    constant Q4kGemvParams& p      [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row0   = ((tg_id * 2u + sg) * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint  n_blocks = p.N >> 8;
    const ulong row_u4   = ulong(n_blocks) * 9ul;
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
    const device uint4* w0 = w4 + ulong(row0) * row_u4;
    const device uint4* w1 = w4 + ulong(r1)   * row_u4;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint j        = sub_l >> 1;
    const uint h        = sub_l & 1u;
    const bool hi_half  = (j >= 2u);
    const uint sc_shift = (j & 1u) * 16u;
    const uint q_u4_off = 1u + sub_l;
    const uint x_lo_u4  = j * 8u + h * 2u;

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint b = 0u; b < n_blocks; ++b) {
        const uint bu4 = b * 9u;
        const uint xb  = b * 32u + x_lo_u4;

        const uint4 xla = x4[xb + 0u], xlb = x4[xb + 1u];
        const uint4 xha = x4[xb + 4u], xhb = x4[xb + 5u];
        const float4 xl0 = q4k_bf4_to_f4(xla.xy), xl1 = q4k_bf4_to_f4(xla.zw);
        const float4 xl2 = q4k_bf4_to_f4(xlb.xy), xl3 = q4k_bf4_to_f4(xlb.zw);
        const float4 xh0 = q4k_bf4_to_f4(xha.xy), xh1 = q4k_bf4_to_f4(xha.zw);
        const float4 xh2 = q4k_bf4_to_f4(xhb.xy), xh3 = q4k_bf4_to_f4(xhb.zw);

        const float4 sl = (xl0 + xl1) + (xl2 + xl3);
        const float4 sh = (xh0 + xh1) + (xh2 + xh3);
        const float sum_xlo = (sl.x + sl.y) + (sl.z + sl.w);
        const float sum_xhi = (sh.x + sh.y) + (sh.z + sh.w);

        const uint4 h0 = w0[bu4],            h1 = w1[bu4];
        const uint4 q0 = w0[bu4 + q_u4_off], q1 = w1[bu4 + q_u4_off];

        {
            float d, dmin, sc_lo, sc_hi, m_lo, m_hi;
            q4k_unpack_hdr_f32(h0, hi_half, sc_shift, d, dmin, sc_lo, sc_hi, m_lo, m_hi);
            float dlo = 0.0f, dhi = 0.0f;
            q4k_dot_u32_f32(q0.x, xl0, xh0, dlo, dhi);
            q4k_dot_u32_f32(q0.y, xl1, xh1, dlo, dhi);
            q4k_dot_u32_f32(q0.z, xl2, xh2, dlo, dhi);
            q4k_dot_u32_f32(q0.w, xl3, xh3, dlo, dhi);
            acc0 = metal::fma(d, metal::fma(sc_lo, dlo, sc_hi * dhi),
                              metal::fma(-dmin, metal::fma(m_lo, sum_xlo, m_hi * sum_xhi), acc0));
        }
        {
            float d, dmin, sc_lo, sc_hi, m_lo, m_hi;
            q4k_unpack_hdr_f32(h1, hi_half, sc_shift, d, dmin, sc_lo, sc_hi, m_lo, m_hi);
            float dlo = 0.0f, dhi = 0.0f;
            q4k_dot_u32_f32(q1.x, xl0, xh0, dlo, dhi);
            q4k_dot_u32_f32(q1.y, xl1, xh1, dlo, dhi);
            q4k_dot_u32_f32(q1.z, xl2, xh2, dlo, dhi);
            q4k_dot_u32_f32(q1.w, xl3, xh3, dlo, dhi);
            acc1 = metal::fma(d, metal::fma(sc_lo, dlo, sc_hi * dhi),
                              metal::fma(-dmin, metal::fma(m_lo, sum_xlo, m_hi * sum_xhi), acc1));
        }
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(4));

    if (sub_l == 0u) {
        logits[row0] = q4k_apply_logit_post(acc0, p.logit_scale, p.softcap);
        if (row0 + 1u < p.M) {
            logits[row0 + 1u] = q4k_apply_logit_post(acc1, p.logit_scale, p.softcap);
        }
    }
}

template <bool REG_REUSE, bool USE_UZU_HI>
static inline void q4k_lm_head_batch_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device float*           logits,
    constant Q4kGemvParams& p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint tg_id,
    uint lane)
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    const uint  n_blocks   = p.N >> 8;
    const uint  n_chunks64 = p.N >> 6;
    const ulong row_u4     = ulong(n_blocks) * 9ul;
    const ulong x_row_u4   = ulong(p.N >> 3);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
    const uint w_row = metal::min(r0 + lane, p.M - 1u);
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

        #define Q4K_LMB_B8_STEP(CH_EXPR, Q0_EXPR, Q1_EXPR) \
            { \
                const uint4 xv = x4_lo[(CH_EXPR) * 8u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw); \
            } \
            q4k_dequant_lo4_col((Q0_EXPR).x, scl, dml, sw_col +  0u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).y, scl, dml, sw_col +  4u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).z, scl, dml, sw_col +  8u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).w, scl, dml, sw_col + 12u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).x, scl, dml, sw_col + 16u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).y, scl, dml, sw_col + 20u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).z, scl, dml, sw_col + 24u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).w, scl, dml, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, B0, B1, B2, B3; \
                simdgroup_load(A0, sX + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C0, A0, B0, C0); \
                simdgroup_multiply_accumulate(C1, A0, B1, C1); \
                simdgroup_multiply_accumulate(C2, A0, B2, C2); \
                simdgroup_multiply_accumulate(C3, A0, B3, C3); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            { \
                const uint4 xv = x4_lo[(CH_EXPR) * 8u + 4u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw); \
            } \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).x, sch, dmh, sw_col +  0u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).y, sch, dmh, sw_col +  4u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).z, sch, dmh, sw_col +  8u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).w, sch, dmh, sw_col + 12u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).x, sch, dmh, sw_col + 16u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).y, sch, dmh, sw_col + 20u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).z, sch, dmh, sw_col + 24u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).w, sch, dmh, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, B0, B1, B2, B3; \
                simdgroup_load(A0, sX + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C0, A0, B0, C0); \
                simdgroup_multiply_accumulate(C1, A0, B1, C1); \
                simdgroup_multiply_accumulate(C2, A0, B2, C2); \
                simdgroup_multiply_accumulate(C3, A0, B3, C3); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup);

        if (REG_REUSE) {
            for (uint blk = 0u; blk < n_blocks; ++blk) {
                const device uint4* bp = w4_row + blk * 9u;
                const Q4kBlockHdr bh = q4k_unpack_block_hdr(bp[0]);
                for (uint j = 0u; j < 4u; ++j) {
                    half2 scl, dml, sch, dmh;
                    q4k_hdr_chunk_h2(bh, j, scl, dml, sch, dmh);
                    const uint4 q0 = bp[1u + j * 2u];
                    const uint4 q1 = bp[2u + j * 2u];
                    const uint ch = blk * 4u + j;
                    Q4K_LMB_B8_STEP(ch, q0, q1)
                }
            }
        } else {
            for (uint ch = 0u; ch < n_chunks64; ++ch) {
                const uint blk = ch >> 2;
                const uint j   = ch & 3u;
                const device uint4* bp = w4_row + blk * 9u;
                half2 scl, dml, sch, dmh;
                q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
                const uint4 q0 = bp[1u + j * 2u];
                const uint4 q1 = bp[2u + j * 2u];
                Q4K_LMB_B8_STEP(ch, q0, q1)
            }
        }
        #undef Q4K_LMB_B8_STEP

        threadgroup float* myC = c_out;
        simdgroup_store(C0, myC +  0u, 32ul);
        simdgroup_store(C1, myC +  8u, 32ul);
        simdgroup_store(C2, myC + 16u, 32ul);
        simdgroup_store(C3, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < B && (r0 + lane) < p.M) {
                logits[ulong(r) * ulong(p.M) + ulong(r0 + lane)] =
                    q4k_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap);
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

        #define Q4K_LMB_B16_STEP(CH_EXPR, Q0_EXPR, Q1_EXPR) \
            { \
                const uint4 x0 = x4_lo[(CH_EXPR) * 8u]; \
                const uint4 x1 = x4_hi[(CH_EXPR) * 8u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw); \
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy); \
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw); \
            } \
            q4k_dequant_lo4_col((Q0_EXPR).x, scl, dml, sw_col +  0u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).y, scl, dml, sw_col +  4u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).z, scl, dml, sw_col +  8u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).w, scl, dml, sw_col + 12u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).x, scl, dml, sw_col + 16u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).y, scl, dml, sw_col + 20u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).z, scl, dml, sw_col + 24u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).w, scl, dml, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, A1, B0, B1; \
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul); \
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_multiply_accumulate(C00, A0, B0, C00); \
                simdgroup_multiply_accumulate(C01, A0, B1, C01); \
                simdgroup_multiply_accumulate(C10, A1, B0, C10); \
                simdgroup_multiply_accumulate(C11, A1, B1, C11); \
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C02, A0, B0, C02); \
                simdgroup_multiply_accumulate(C03, A0, B1, C03); \
                simdgroup_multiply_accumulate(C12, A1, B0, C12); \
                simdgroup_multiply_accumulate(C13, A1, B1, C13); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            { \
                const uint4 x0 = x4_lo[(CH_EXPR) * 8u + 4u]; \
                const uint4 x1 = x4_hi[(CH_EXPR) * 8u + 4u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw); \
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy); \
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw); \
            } \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).x, sch, dmh, sw_col +  0u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).y, sch, dmh, sw_col +  4u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).z, sch, dmh, sw_col +  8u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).w, sch, dmh, sw_col + 12u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).x, sch, dmh, sw_col + 16u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).y, sch, dmh, sw_col + 20u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).z, sch, dmh, sw_col + 24u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).w, sch, dmh, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, A1, B0, B1; \
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul); \
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_multiply_accumulate(C00, A0, B0, C00); \
                simdgroup_multiply_accumulate(C01, A0, B1, C01); \
                simdgroup_multiply_accumulate(C10, A1, B0, C10); \
                simdgroup_multiply_accumulate(C11, A1, B1, C11); \
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C02, A0, B0, C02); \
                simdgroup_multiply_accumulate(C03, A0, B1, C03); \
                simdgroup_multiply_accumulate(C12, A1, B0, C12); \
                simdgroup_multiply_accumulate(C13, A1, B1, C13); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup);

        if (REG_REUSE) {
            for (uint blk = 0u; blk < n_blocks; ++blk) {
                const device uint4* bp = w4_row + blk * 9u;
                const Q4kBlockHdr bh = q4k_unpack_block_hdr(bp[0]);
                for (uint j = 0u; j < 4u; ++j) {
                    half2 scl, dml, sch, dmh;
                    q4k_hdr_chunk_h2(bh, j, scl, dml, sch, dmh);
                    const uint4 q0 = bp[1u + j * 2u];
                    const uint4 q1 = bp[2u + j * 2u];
                    const uint ch = blk * 4u + j;
                    Q4K_LMB_B16_STEP(ch, q0, q1)
                }
            }
        } else {
            for (uint ch = 0u; ch < n_chunks64; ++ch) {
                const uint blk = ch >> 2;
                const uint j   = ch & 3u;
                const device uint4* bp = w4_row + blk * 9u;
                half2 scl, dml, sch, dmh;
                q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
                const uint4 q0 = bp[1u + j * 2u];
                const uint4 q1 = bp[2u + j * 2u];
                Q4K_LMB_B16_STEP(ch, q0, q1)
            }
        }
        #undef Q4K_LMB_B16_STEP

        threadgroup float* myC = c_out;
        simdgroup_store(C00, myC +  0u, 32ul);
        simdgroup_store(C01, myC +  8u, 32ul);
        simdgroup_store(C02, myC + 16u, 32ul);
        simdgroup_store(C03, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < nb && (r0 + lane) < p.M) {
                logits[ulong(b0 + r) * ulong(p.M) + ulong(r0 + lane)] =
                    q4k_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap);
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
                    q4k_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap);
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define DEFINE_Q4K_LM_BATCH_KERNEL(NAME, REG_REUSE_V, UZU_HI_V) \
[[max_total_threads_per_threadgroup(32)]] \
kernel void NAME( \
    const device bfloat*    x      [[buffer(0)]], \
    const device uchar*     w      [[buffer(1)]], \
    device float*           logits [[buffer(2)]], \
    constant Q4kGemvParams& p      [[buffer(3)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint lane  [[thread_index_in_simdgroup]]) \
{ \
    alignas(16) threadgroup union { \
        struct { \
            alignas(16) half sX[16 * 36]; \
            alignas(16) half sW[32 * 36]; \
        } tiles; \
        alignas(16) float c_out[8 * 32]; \
    } smem; \
    q4k_lm_head_batch_impl<REG_REUSE_V, UZU_HI_V>(x, w, logits, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}

DEFINE_Q4K_LM_BATCH_KERNEL(q4k_lm_head_batch,              false, false)
DEFINE_Q4K_LM_BATCH_KERNEL(q4k_lm_head_batch_ora,          false, true)
DEFINE_Q4K_LM_BATCH_KERNEL(q4k_lm_head_batch_regreuse,     true,  false)
DEFINE_Q4K_LM_BATCH_KERNEL(q4k_lm_head_batch_ora_regreuse, true,  true)
#undef DEFINE_Q4K_LM_BATCH_KERNEL

template <bool REG_REUSE, bool USE_UZU_HI>
static inline void q4k_lm_head_shortlist_impl(
    const device bfloat*         x,
    const device uchar*          w,
    const device uint*           tile_ids,
    device float*                out,
    constant Q4kShortlistParams& p,
    threadgroup half*            sX,
    threadgroup half*            sW,
    threadgroup float*           c_out,
    uint tg_id,
    uint lane)
{
    const uint out_rows = p.m_active * 16u;
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || out_rows == 0u || r0 >= out_rows) {
        return;
    }

    const uint  n_blocks   = p.N >> 8;
    const uint  n_chunks64 = p.N >> 6;
    const ulong row_u4     = ulong(n_blocks) * 9ul;
    const ulong x_row_u4   = ulong(p.N >> 3);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);

    // 32 rows/TG = 2 exact 16-row shortlist tiles (lanes 0..15 = tile 0, lanes 16..31 = tile 1).
    const uint dst_r = r0 + lane;
    const uint src_r = (dst_r < out_rows)
        ? (tile_ids[dst_r >> 4] * 16u + (lane & 15u))
        : p.valid_vocab;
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

        #define Q4K_SL_B8_STEP(CH_EXPR, Q0_EXPR, Q1_EXPR) \
            { \
                const uint4 xv = x4_lo[(CH_EXPR) * 8u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw); \
            } \
            q4k_dequant_lo4_col((Q0_EXPR).x, scl, dml, sw_col +  0u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).y, scl, dml, sw_col +  4u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).z, scl, dml, sw_col +  8u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).w, scl, dml, sw_col + 12u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).x, scl, dml, sw_col + 16u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).y, scl, dml, sw_col + 20u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).z, scl, dml, sw_col + 24u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).w, scl, dml, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, B0, B1, B2, B3; \
                simdgroup_load(A0, sX + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C0, A0, B0, C0); \
                simdgroup_multiply_accumulate(C1, A0, B1, C1); \
                simdgroup_multiply_accumulate(C2, A0, B2, C2); \
                simdgroup_multiply_accumulate(C3, A0, B3, C3); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            { \
                const uint4 xv = x4_lo[(CH_EXPR) * 8u + 4u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw); \
            } \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).x, sch, dmh, sw_col +  0u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).y, sch, dmh, sw_col +  4u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).z, sch, dmh, sw_col +  8u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).w, sch, dmh, sw_col + 12u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).x, sch, dmh, sw_col + 16u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).y, sch, dmh, sw_col + 20u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).z, sch, dmh, sw_col + 24u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).w, sch, dmh, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, B0, B1, B2, B3; \
                simdgroup_load(A0, sX + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C0, A0, B0, C0); \
                simdgroup_multiply_accumulate(C1, A0, B1, C1); \
                simdgroup_multiply_accumulate(C2, A0, B2, C2); \
                simdgroup_multiply_accumulate(C3, A0, B3, C3); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup);

        if (REG_REUSE) {
            for (uint blk = 0u; blk < n_blocks; ++blk) {
                const device uint4* bp = w4_row + blk * 9u;
                const Q4kBlockHdr bh = q4k_unpack_block_hdr(bp[0]);
                for (uint j = 0u; j < 4u; ++j) {
                    half2 scl, dml, sch, dmh;
                    q4k_hdr_chunk_h2(bh, j, scl, dml, sch, dmh);
                    const uint4 q0 = bp[1u + j * 2u];
                    const uint4 q1 = bp[2u + j * 2u];
                    const uint ch = blk * 4u + j;
                    Q4K_SL_B8_STEP(ch, q0, q1)
                }
            }
        } else {
            for (uint ch = 0u; ch < n_chunks64; ++ch) {
                const uint blk = ch >> 2;
                const uint j   = ch & 3u;
                const device uint4* bp = w4_row + blk * 9u;
                half2 scl, dml, sch, dmh;
                q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
                const uint4 q0 = bp[1u + j * 2u];
                const uint4 q1 = bp[2u + j * 2u];
                Q4K_SL_B8_STEP(ch, q0, q1)
            }
        }
        #undef Q4K_SL_B8_STEP

        threadgroup float* myC = c_out;
        simdgroup_store(C0, myC +  0u, 32ul);
        simdgroup_store(C1, myC +  8u, 32ul);
        simdgroup_store(C2, myC + 16u, 32ul);
        simdgroup_store(C3, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < B && dst_r < out_rows) {
                const float val = valid_row
                    ? q4k_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap)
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

        #define Q4K_SL_B16_STEP(CH_EXPR, Q0_EXPR, Q1_EXPR) \
            { \
                const uint4 x0 = x4_lo[(CH_EXPR) * 8u]; \
                const uint4 x1 = x4_hi[(CH_EXPR) * 8u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw); \
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy); \
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw); \
            } \
            q4k_dequant_lo4_col((Q0_EXPR).x, scl, dml, sw_col +  0u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).y, scl, dml, sw_col +  4u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).z, scl, dml, sw_col +  8u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).w, scl, dml, sw_col + 12u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).x, scl, dml, sw_col + 16u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).y, scl, dml, sw_col + 20u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).z, scl, dml, sw_col + 24u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).w, scl, dml, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, A1, B0, B1; \
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul); \
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_multiply_accumulate(C00, A0, B0, C00); \
                simdgroup_multiply_accumulate(C01, A0, B1, C01); \
                simdgroup_multiply_accumulate(C10, A1, B0, C10); \
                simdgroup_multiply_accumulate(C11, A1, B1, C11); \
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C02, A0, B0, C02); \
                simdgroup_multiply_accumulate(C03, A0, B1, C03); \
                simdgroup_multiply_accumulate(C12, A1, B0, C12); \
                simdgroup_multiply_accumulate(C13, A1, B1, C13); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            { \
                const uint4 x0 = x4_lo[(CH_EXPR) * 8u + 4u]; \
                const uint4 x1 = x4_hi[(CH_EXPR) * 8u + 4u]; \
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy); \
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw); \
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy); \
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw); \
            } \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).x, sch, dmh, sw_col +  0u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).y, sch, dmh, sw_col +  4u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).z, sch, dmh, sw_col +  8u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).w, sch, dmh, sw_col + 12u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).x, sch, dmh, sw_col + 16u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).y, sch, dmh, sw_col + 20u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).z, sch, dmh, sw_col + 24u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).w, sch, dmh, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A0, A1, B0, B1; \
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul); \
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_multiply_accumulate(C00, A0, B0, C00); \
                simdgroup_multiply_accumulate(C01, A0, B1, C01); \
                simdgroup_multiply_accumulate(C10, A1, B0, C10); \
                simdgroup_multiply_accumulate(C11, A1, B1, C11); \
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C02, A0, B0, C02); \
                simdgroup_multiply_accumulate(C03, A0, B1, C03); \
                simdgroup_multiply_accumulate(C12, A1, B0, C12); \
                simdgroup_multiply_accumulate(C13, A1, B1, C13); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup);

        if (REG_REUSE) {
            for (uint blk = 0u; blk < n_blocks; ++blk) {
                const device uint4* bp = w4_row + blk * 9u;
                const Q4kBlockHdr bh = q4k_unpack_block_hdr(bp[0]);
                for (uint j = 0u; j < 4u; ++j) {
                    half2 scl, dml, sch, dmh;
                    q4k_hdr_chunk_h2(bh, j, scl, dml, sch, dmh);
                    const uint4 q0 = bp[1u + j * 2u];
                    const uint4 q1 = bp[2u + j * 2u];
                    const uint ch = blk * 4u + j;
                    Q4K_SL_B16_STEP(ch, q0, q1)
                }
            }
        } else {
            for (uint ch = 0u; ch < n_chunks64; ++ch) {
                const uint blk = ch >> 2;
                const uint j   = ch & 3u;
                const device uint4* bp = w4_row + blk * 9u;
                half2 scl, dml, sch, dmh;
                q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
                const uint4 q0 = bp[1u + j * 2u];
                const uint4 q1 = bp[2u + j * 2u];
                Q4K_SL_B16_STEP(ch, q0, q1)
            }
        }
        #undef Q4K_SL_B16_STEP

        threadgroup float* myC = c_out;
        simdgroup_store(C00, myC +  0u, 32ul);
        simdgroup_store(C01, myC +  8u, 32ul);
        simdgroup_store(C02, myC + 16u, 32ul);
        simdgroup_store(C03, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; ++r) {
            if (r < nb && dst_r < out_rows) {
                const float val = valid_row
                    ? q4k_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap)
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
                    ? q4k_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap)
                    : -INFINITY;
                out[ulong(b0 + 8u + r) * ulong(out_rows) + ulong(dst_r)] = val;
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

#define DEFINE_Q4K_SHORTLIST_KERNEL(NAME, REG_REUSE_V, UZU_HI_V) \
[[max_total_threads_per_threadgroup(32)]] \
kernel void NAME( \
    const device bfloat*         x        [[buffer(0)]], \
    const device uchar*          w        [[buffer(1)]], \
    const device uint*           tile_ids [[buffer(2)]], \
    device float*                out      [[buffer(3)]], \
    constant Q4kShortlistParams& p        [[buffer(4)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint lane  [[thread_index_in_simdgroup]]) \
{ \
    alignas(16) threadgroup union { \
        struct { \
            alignas(16) half sX[16 * 36]; \
            alignas(16) half sW[32 * 36]; \
        } tiles; \
        alignas(16) float c_out[8 * 32]; \
    } smem; \
    q4k_lm_head_shortlist_impl<REG_REUSE_V, UZU_HI_V>(x, w, tile_ids, out, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}

DEFINE_Q4K_SHORTLIST_KERNEL(q4k_lm_head_shortlist,              false, false)
DEFINE_Q4K_SHORTLIST_KERNEL(q4k_lm_head_shortlist_ora,          false, true)
DEFINE_Q4K_SHORTLIST_KERNEL(q4k_lm_head_shortlist_regreuse,     true,  false)
DEFINE_Q4K_SHORTLIST_KERNEL(q4k_lm_head_shortlist_ora_regreuse, true,  true)
#undef DEFINE_Q4K_SHORTLIST_KERNEL

// =============================================================================
// Pass 2 Helpers (Zero-Barrier Register-Unrolled B = 2..4 Kernels)
// =============================================================================

static inline void q4k_unpack_hdr_premul(
    uint4 hdr, bool hi_half, uint sc_shift,
    thread float& dsc_lo, thread float& dsc_hi,
    thread float& ndm_lo, thread float& ndm_hi)
{
    const half2 dm    = as_type<half2>(hdr.x);
    const float d     =  float(dm.x);
    const float ndmin = -float(dm.y);
    const uint s0 = hdr.y;
    const uint s1 = hdr.z;
    const uint s2 = hdr.w;
    const uint sc_w = hi_half
        ? ((s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2))
        : (s0 & 0x3F3F3F3Fu);
    const uint m_w  = hi_half
        ? (((s2 >> 4) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2))
        : (s1 & 0x3F3F3F3Fu);
    dsc_lo = (d * 16777216.0f) * float((sc_w >> sc_shift) & 0xFFu);
    dsc_hi = (d *  1048576.0f) * float((sc_w >> (sc_shift + 8u)) & 0xFFu);
    ndm_lo = ndmin * float((m_w  >> sc_shift) & 0xFFu);
    ndm_hi = ndmin * float((m_w  >> (sc_shift + 8u)) & 0xFFu);
}

// Subnormal FP16 nibble unpack (`paperniuk/splash` PR #201): 0x000F000Fu = q * 2^-24 (0 bias/sub).
static inline float4 q4k_unpack_lo4_f4(uint qv) {
    const half2 v02 = as_type<half2>( qv       & 0x000F000Fu);
    const half2 v13 = as_type<half2>((qv >> 8) & 0x000F000Fu);
    return float4(float(v02.x), float(v13.x), float(v02.y), float(v13.y));
}

// 0x00F000F0u = q_hi * 2^-20 (saves `>> 4` and `>> 12`, zero bias/sub).
static inline float4 q4k_unpack_hi4_f4(uint qv) {
    const half2 v02 = as_type<half2>( qv       & 0x00F000F0u);
    const half2 v13 = as_type<half2>((qv >> 8) & 0x00F000F0u);
    return float4(float(v02.x), float(v13.x), float(v02.y), float(v13.y));
}

// =============================================================================
// 8. High-Bandwidth B = 2..4 Q4_K GEMV -> BF16 (Zero-Barrier, 0 TG SRAM)
//    Reads each 144B block_q4_K ONCE from DRAM (8 lanes x uint4 = 128B qs),
//    accumulates B = 2, 3, or 4 tokens in FP32 registers (0 BF16 ULP parity).
//    NR0 = 2 rows/sub-warp x 4 sub-warps/SG x NSG = 2 => 16 rows/TG, TG = 64.
// =============================================================================
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (64, 1, 1)

template <uint B_STATIC>
static inline void q4k_gemv_t24_impl(
    const device bfloat* x, const device uchar* w, device bfloat* y,
    constant Q4kGemvParams& p, uint tg_id, uint sg, uint lane)
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row0   = ((tg_id * 2u + sg) * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint  n_blocks = p.N >> 8;
    const ulong row_u4   = ulong(n_blocks) * 9ul;
    const uint  x_row_u4 = p.N >> 3;
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
    const device uint4* w0 = w4 + ulong(row0) * row_u4;
    const device uint4* w1 = w4 + ulong(r1)   * row_u4;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint j        = sub_l >> 1;
    const uint h        = sub_l & 1u;
    const bool hi_half  = (j >= 2u);
    const uint sc_shift = (j & 1u) * 16u;
    const uint q_u4_off = 1u + sub_l;
    const uint x_lo_u4  = j * 8u + h * 2u;

    float acc0[B_STATIC], acc1[B_STATIC];
    #pragma unroll
    for (uint t = 0u; t < B_STATIC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (uint b = 0u; b < n_blocks; ++b) {
        const uint bu4 = b * 9u;
        const uint xb  = b * 32u + x_lo_u4;
        const uint4 h0  = w0[bu4],            h1 = w1[bu4];
        const uint4 q0  = w0[bu4 + q_u4_off], q1 = w1[bu4 + q_u4_off];

        float dsc_lo0, dsc_hi0, ndm_lo0, ndm_hi0;
        float dsc_lo1, dsc_hi1, ndm_lo1, ndm_hi1;
        q4k_unpack_hdr_premul(h0, hi_half, sc_shift, dsc_lo0, dsc_hi0, ndm_lo0, ndm_hi0);
        q4k_unpack_hdr_premul(h1, hi_half, sc_shift, dsc_lo1, dsc_hi1, ndm_lo1, ndm_hi1);

        float d0[B_STATIC], d1[B_STATIC], sx[B_STATIC];
        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            d0[t] = 0.0f;
            d1[t] = 0.0f;
            sx[t] = 0.0f;
        }

        #define Q4K_T24_XLO(W0A, W0B, W1A, W1B, OFF) { \
            uint4 xv[B_STATIC]; \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                xv[t] = x4[t * x_row_u4 + xb + OFF]; \
            } \
            { \
                const float4 wf0 = q4k_unpack_lo4_f4(W0A); \
                const float4 wf1 = q4k_unpack_lo4_f4(W1A); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].xy); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    d0[t] = metal::fma(wf0.x, xf.x, metal::fma(wf0.y, xf.y, metal::fma(wf0.z, xf.z, metal::fma(wf0.w, xf.w, d0[t])))); \
                    d1[t] = metal::fma(wf1.x, xf.x, metal::fma(wf1.y, xf.y, metal::fma(wf1.z, xf.z, metal::fma(wf1.w, xf.w, d1[t])))); \
                } \
            } \
            { \
                const float4 wf0 = q4k_unpack_lo4_f4(W0B); \
                const float4 wf1 = q4k_unpack_lo4_f4(W1B); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].zw); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    d0[t] = metal::fma(wf0.x, xf.x, metal::fma(wf0.y, xf.y, metal::fma(wf0.z, xf.z, metal::fma(wf0.w, xf.w, d0[t])))); \
                    d1[t] = metal::fma(wf1.x, xf.x, metal::fma(wf1.y, xf.y, metal::fma(wf1.z, xf.z, metal::fma(wf1.w, xf.w, d1[t])))); \
                } \
            } \
        }
        Q4K_T24_XLO(q0.x, q0.y, q1.x, q1.y, 0u);
        Q4K_T24_XLO(q0.z, q0.w, q1.z, q1.w, 1u);
        #undef Q4K_T24_XLO

        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            acc0[t] = metal::fma(dsc_lo0, d0[t], metal::fma(ndm_lo0, sx[t], acc0[t]));
            acc1[t] = metal::fma(dsc_lo1, d1[t], metal::fma(ndm_lo1, sx[t], acc1[t]));
            d0[t] = 0.0f;
            d1[t] = 0.0f;
            sx[t] = 0.0f;
        }

        #define Q4K_T24_XHI(W0A, W0B, W1A, W1B, OFF) { \
            uint4 xv[B_STATIC]; \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                xv[t] = x4[t * x_row_u4 + xb + OFF]; \
            } \
            { \
                const float4 wf0 = q4k_unpack_hi4_f4(W0A); \
                const float4 wf1 = q4k_unpack_hi4_f4(W1A); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].xy); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    d0[t] = metal::fma(wf0.x, xf.x, metal::fma(wf0.y, xf.y, metal::fma(wf0.z, xf.z, metal::fma(wf0.w, xf.w, d0[t])))); \
                    d1[t] = metal::fma(wf1.x, xf.x, metal::fma(wf1.y, xf.y, metal::fma(wf1.z, xf.z, metal::fma(wf1.w, xf.w, d1[t])))); \
                } \
            } \
            { \
                const float4 wf0 = q4k_unpack_hi4_f4(W0B); \
                const float4 wf1 = q4k_unpack_hi4_f4(W1B); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].zw); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    d0[t] = metal::fma(wf0.x, xf.x, metal::fma(wf0.y, xf.y, metal::fma(wf0.z, xf.z, metal::fma(wf0.w, xf.w, d0[t])))); \
                    d1[t] = metal::fma(wf1.x, xf.x, metal::fma(wf1.y, xf.y, metal::fma(wf1.z, xf.z, metal::fma(wf1.w, xf.w, d1[t])))); \
                } \
            } \
        }
        Q4K_T24_XHI(q0.x, q0.y, q1.x, q1.y, 4u);
        Q4K_T24_XHI(q0.z, q0.w, q1.z, q1.w, 5u);
        #undef Q4K_T24_XHI

        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            acc0[t] = metal::fma(dsc_hi0, d0[t], metal::fma(ndm_hi0, sx[t], acc0[t]));
            acc1[t] = metal::fma(dsc_hi1, d1[t], metal::fma(ndm_hi1, sx[t], acc1[t]));
        }
    }

    #pragma unroll
    for (uint t = 0u; t < B_STATIC; ++t) {
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(1));
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(2));
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(4));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(1));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(2));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(4));
    }

    if (sub_l == 0u) {
        const bool has_r1 = (row0 + 1u < p.M);
        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            y[ulong(t) * ulong(p.M) + ulong(row0)] = bfloat(acc0[t]);
            if (has_r1) {
                y[ulong(t) * ulong(p.M) + ulong(row0 + 1u)] = bfloat(acc1[t]);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_gemv_t2(
    const device bfloat*    x [[buffer(0)]],
    const device uchar*     w [[buffer(1)]],
    device bfloat*          y [[buffer(2)]],
    constant Q4kGemvParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    q4k_gemv_t24_impl<2u>(x, w, y, p, tg_id, sg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_gemv_t3(
    const device bfloat*    x [[buffer(0)]],
    const device uchar*     w [[buffer(1)]],
    device bfloat*          y [[buffer(2)]],
    constant Q4kGemvParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    q4k_gemv_t24_impl<3u>(x, w, y, p, tg_id, sg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_gemv_t4(
    const device bfloat*    x [[buffer(0)]],
    const device uchar*     w [[buffer(1)]],
    device bfloat*          y [[buffer(2)]],
    constant Q4kGemvParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    q4k_gemv_t24_impl<4u>(x, w, y, p, tg_id, sg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_gemv_t24(
    const device bfloat*    x [[buffer(0)]],
    const device uchar*     w [[buffer(1)]],
    device bfloat*          y [[buffer(2)]],
    constant Q4kGemvParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (p.B == 2u) {
        q4k_gemv_t24_impl<2u>(x, w, y, p, tg_id, sg, lane);
    } else if (p.B == 3u) {
        q4k_gemv_t24_impl<3u>(x, w, y, p, tg_id, sg, lane);
    } else if (p.B == 4u) {
        q4k_gemv_t24_impl<4u>(x, w, y, p, tg_id, sg, lane);
    }
}

// =============================================================================
// 9. Fused B = 2..4 Q4_K SwiGLU Pair -> BF16 (Zero-Barrier, 0 TG SRAM)
//    Computes y[t, row] = silu(dot(w_gate[row], x[t])) * dot(w_up[row], x[t])
//    in a single pass, reading x[0..B-1] ONCE and avoiding intermediate writes.
//    1 row/sub-warp x 4 sub-warps/SG x NSG = 2 => 8 rows/TG, TG = 64.
// =============================================================================
// Grid:  threadgroups = ((M + 7) / 8, 1, 1), threadsPerThreadgroup = (64, 1, 1)

template <uint B_STATIC>
static inline void q4k_swiglu_pair_t24_impl(
    const device bfloat* x, const device uchar* w_gate, const device uchar* w_up,
    device bfloat* y, constant Q4kGemvParams& p, uint tg_id, uint sg, uint lane)
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row    = (tg_id * 2u + sg) * 4u + sub_id;
    if (row >= p.M) {
        return;
    }

    const uint  n_blocks = p.N >> 8;
    const ulong row_u4   = ulong(n_blocks) * 9ul;
    const uint  x_row_u4 = p.N >> 3;
    const device uint4* wg = reinterpret_cast<const device uint4*>(w_gate) + ulong(row) * row_u4;
    const device uint4* wu = reinterpret_cast<const device uint4*>(w_up)   + ulong(row) * row_u4;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint j        = sub_l >> 1;
    const uint h        = sub_l & 1u;
    const bool hi_half  = (j >= 2u);
    const uint sc_shift = (j & 1u) * 16u;
    const uint q_u4_off = 1u + sub_l;
    const uint x_lo_u4  = j * 8u + h * 2u;

    float acc_g[B_STATIC], acc_u[B_STATIC];
    #pragma unroll
    for (uint t = 0u; t < B_STATIC; ++t) {
        acc_g[t] = 0.0f;
        acc_u[t] = 0.0f;
    }

    for (uint b = 0u; b < n_blocks; ++b) {
        const uint bu4 = b * 9u;
        const uint xb  = b * 32u + x_lo_u4;
        const uint4 hg  = wg[bu4],            hu = wu[bu4];
        const uint4 qg  = wg[bu4 + q_u4_off], qu = wu[bu4 + q_u4_off];

        float dsc_lo_g, dsc_hi_g, ndm_lo_g, ndm_hi_g;
        float dsc_lo_u, dsc_hi_u, ndm_lo_u, ndm_hi_u;
        q4k_unpack_hdr_premul(hg, hi_half, sc_shift, dsc_lo_g, dsc_hi_g, ndm_lo_g, ndm_hi_g);
        q4k_unpack_hdr_premul(hu, hi_half, sc_shift, dsc_lo_u, dsc_hi_u, ndm_lo_u, ndm_hi_u);

        float dg[B_STATIC], du[B_STATIC], sx[B_STATIC];
        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            dg[t] = 0.0f;
            du[t] = 0.0f;
            sx[t] = 0.0f;
        }

        #define Q4K_SW24_XLO(WGA, WGB, WUA, WUB, OFF) { \
            uint4 xv[B_STATIC]; \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                xv[t] = x4[t * x_row_u4 + xb + OFF]; \
            } \
            { \
                const float4 wfg = q4k_unpack_lo4_f4(WGA); \
                const float4 wfu = q4k_unpack_lo4_f4(WUA); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].xy); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    dg[t] = metal::fma(wfg.x, xf.x, metal::fma(wfg.y, xf.y, metal::fma(wfg.z, xf.z, metal::fma(wfg.w, xf.w, dg[t])))); \
                    du[t] = metal::fma(wfu.x, xf.x, metal::fma(wfu.y, xf.y, metal::fma(wfu.z, xf.z, metal::fma(wfu.w, xf.w, du[t])))); \
                } \
            } \
            { \
                const float4 wfg = q4k_unpack_lo4_f4(WGB); \
                const float4 wfu = q4k_unpack_lo4_f4(WUB); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].zw); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    dg[t] = metal::fma(wfg.x, xf.x, metal::fma(wfg.y, xf.y, metal::fma(wfg.z, xf.z, metal::fma(wfg.w, xf.w, dg[t])))); \
                    du[t] = metal::fma(wfu.x, xf.x, metal::fma(wfu.y, xf.y, metal::fma(wfu.z, xf.z, metal::fma(wfu.w, xf.w, du[t])))); \
                } \
            } \
        }
        Q4K_SW24_XLO(qg.x, qg.y, qu.x, qu.y, 0u);
        Q4K_SW24_XLO(qg.z, qg.w, qu.z, qu.w, 1u);
        #undef Q4K_SW24_XLO

        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            acc_g[t] = metal::fma(dsc_lo_g, dg[t], metal::fma(ndm_lo_g, sx[t], acc_g[t]));
            acc_u[t] = metal::fma(dsc_lo_u, du[t], metal::fma(ndm_lo_u, sx[t], acc_u[t]));
            dg[t] = 0.0f;
            du[t] = 0.0f;
            sx[t] = 0.0f;
        }

        #define Q4K_SW24_XHI(WGA, WGB, WUA, WUB, OFF) { \
            uint4 xv[B_STATIC]; \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                xv[t] = x4[t * x_row_u4 + xb + OFF]; \
            } \
            { \
                const float4 wfg = q4k_unpack_hi4_f4(WGA); \
                const float4 wfu = q4k_unpack_hi4_f4(WUA); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].xy); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    dg[t] = metal::fma(wfg.x, xf.x, metal::fma(wfg.y, xf.y, metal::fma(wfg.z, xf.z, metal::fma(wfg.w, xf.w, dg[t])))); \
                    du[t] = metal::fma(wfu.x, xf.x, metal::fma(wfu.y, xf.y, metal::fma(wfu.z, xf.z, metal::fma(wfu.w, xf.w, du[t])))); \
                } \
            } \
            { \
                const float4 wfg = q4k_unpack_hi4_f4(WGB); \
                const float4 wfu = q4k_unpack_hi4_f4(WUB); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].zw); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    dg[t] = metal::fma(wfg.x, xf.x, metal::fma(wfg.y, xf.y, metal::fma(wfg.z, xf.z, metal::fma(wfg.w, xf.w, dg[t])))); \
                    du[t] = metal::fma(wfu.x, xf.x, metal::fma(wfu.y, xf.y, metal::fma(wfu.z, xf.z, metal::fma(wfu.w, xf.w, du[t])))); \
                } \
            } \
        }
        Q4K_SW24_XHI(qg.x, qg.y, qu.x, qu.y, 4u);
        Q4K_SW24_XHI(qg.z, qg.w, qu.z, qu.w, 5u);
        #undef Q4K_SW24_XHI

        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            acc_g[t] = metal::fma(dsc_hi_g, dg[t], metal::fma(ndm_hi_g, sx[t], acc_g[t]));
            acc_u[t] = metal::fma(dsc_hi_u, du[t], metal::fma(ndm_hi_u, sx[t], acc_u[t]));
        }
    }

    #pragma unroll
    for (uint t = 0u; t < B_STATIC; ++t) {
        acc_g[t] += metal::simd_shuffle_xor(acc_g[t], ushort(1));
        acc_g[t] += metal::simd_shuffle_xor(acc_g[t], ushort(2));
        acc_g[t] += metal::simd_shuffle_xor(acc_g[t], ushort(4));
        acc_u[t] += metal::simd_shuffle_xor(acc_u[t], ushort(1));
        acc_u[t] += metal::simd_shuffle_xor(acc_u[t], ushort(2));
        acc_u[t] += metal::simd_shuffle_xor(acc_u[t], ushort(4));
    }

    if (sub_l == 0u) {
        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            y[ulong(t) * ulong(p.M) + ulong(row)] = bfloat(q4k_silu_f32(acc_g[t]) * acc_u[t]);
        }
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_swiglu_pair_t2(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w_gate [[buffer(1)]],
    const device uchar*     w_up   [[buffer(2)]],
    device bfloat*          y      [[buffer(3)]],
    constant Q4kGemvParams& p      [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    q4k_swiglu_pair_t24_impl<2u>(x, w_gate, w_up, y, p, tg_id, sg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_swiglu_pair_t3(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w_gate [[buffer(1)]],
    const device uchar*     w_up   [[buffer(2)]],
    device bfloat*          y      [[buffer(3)]],
    constant Q4kGemvParams& p      [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    q4k_swiglu_pair_t24_impl<3u>(x, w_gate, w_up, y, p, tg_id, sg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_swiglu_pair_t4(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w_gate [[buffer(1)]],
    const device uchar*     w_up   [[buffer(2)]],
    device bfloat*          y      [[buffer(3)]],
    constant Q4kGemvParams& p      [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    q4k_swiglu_pair_t24_impl<4u>(x, w_gate, w_up, y, p, tg_id, sg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_swiglu_pair_t24(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w_gate [[buffer(1)]],
    const device uchar*     w_up   [[buffer(2)]],
    device bfloat*          y      [[buffer(3)]],
    constant Q4kGemvParams& p      [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (p.B == 2u) {
        q4k_swiglu_pair_t24_impl<2u>(x, w_gate, w_up, y, p, tg_id, sg, lane);
    } else if (p.B == 3u) {
        q4k_swiglu_pair_t24_impl<3u>(x, w_gate, w_up, y, p, tg_id, sg, lane);
    } else if (p.B == 4u) {
        q4k_swiglu_pair_t24_impl<4u>(x, w_gate, w_up, y, p, tg_id, sg, lane);
    }
}

// =============================================================================
// 10. High-Bandwidth B = 2..4 Q4_K LM Head -> FP32 (Fused logit_scale + softcap)
//     Zero-barrier, 0 TG SRAM. Optimal for B = 2, 3 (use q4k_lm_head_batch_b8
//     for B = 4..8 and q4k_lm_head_batch for B = 9..16).
// =============================================================================
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (64, 1, 1)

template <uint B_STATIC>
static inline void q4k_lm_head_t24_impl(
    const device bfloat* x, const device uchar* w, device float* logits,
    constant Q4kGemvParams& p, uint tg_id, uint sg, uint lane)
{
    const uint sub_id = lane >> 3;
    const uint sub_l  = lane & 7u;
    const uint row0   = ((tg_id * 2u + sg) * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint  n_blocks = p.N >> 8;
    const ulong row_u4   = ulong(n_blocks) * 9ul;
    const uint  x_row_u4 = p.N >> 3;
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);
    const device uint4* w0 = w4 + ulong(row0) * row_u4;
    const device uint4* w1 = w4 + ulong(r1)   * row_u4;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint j        = sub_l >> 1;
    const uint h        = sub_l & 1u;
    const bool hi_half  = (j >= 2u);
    const uint sc_shift = (j & 1u) * 16u;
    const uint q_u4_off = 1u + sub_l;
    const uint x_lo_u4  = j * 8u + h * 2u;

    float acc0[B_STATIC], acc1[B_STATIC];
    #pragma unroll
    for (uint t = 0u; t < B_STATIC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (uint b = 0u; b < n_blocks; ++b) {
        const uint bu4 = b * 9u;
        const uint xb  = b * 32u + x_lo_u4;
        const uint4 h0  = w0[bu4],            h1 = w1[bu4];
        const uint4 q0  = w0[bu4 + q_u4_off], q1 = w1[bu4 + q_u4_off];

        float dsc_lo0, dsc_hi0, ndm_lo0, ndm_hi0;
        float dsc_lo1, dsc_hi1, ndm_lo1, ndm_hi1;
        q4k_unpack_hdr_premul(h0, hi_half, sc_shift, dsc_lo0, dsc_hi0, ndm_lo0, ndm_hi0);
        q4k_unpack_hdr_premul(h1, hi_half, sc_shift, dsc_lo1, dsc_hi1, ndm_lo1, ndm_hi1);

        float d0[B_STATIC], d1[B_STATIC], sx[B_STATIC];
        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            d0[t] = 0.0f;
            d1[t] = 0.0f;
            sx[t] = 0.0f;
        }

        #define Q4K_LM24_XLO(W0A, W0B, W1A, W1B, OFF) { \
            uint4 xv[B_STATIC]; \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                xv[t] = x4[t * x_row_u4 + xb + OFF]; \
            } \
            { \
                const float4 wf0 = q4k_unpack_lo4_f4(W0A); \
                const float4 wf1 = q4k_unpack_lo4_f4(W1A); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].xy); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    d0[t] = metal::fma(wf0.x, xf.x, metal::fma(wf0.y, xf.y, metal::fma(wf0.z, xf.z, metal::fma(wf0.w, xf.w, d0[t])))); \
                    d1[t] = metal::fma(wf1.x, xf.x, metal::fma(wf1.y, xf.y, metal::fma(wf1.z, xf.z, metal::fma(wf1.w, xf.w, d1[t])))); \
                } \
            } \
            { \
                const float4 wf0 = q4k_unpack_lo4_f4(W0B); \
                const float4 wf1 = q4k_unpack_lo4_f4(W1B); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].zw); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    d0[t] = metal::fma(wf0.x, xf.x, metal::fma(wf0.y, xf.y, metal::fma(wf0.z, xf.z, metal::fma(wf0.w, xf.w, d0[t])))); \
                    d1[t] = metal::fma(wf1.x, xf.x, metal::fma(wf1.y, xf.y, metal::fma(wf1.z, xf.z, metal::fma(wf1.w, xf.w, d1[t])))); \
                } \
            } \
        }
        Q4K_LM24_XLO(q0.x, q0.y, q1.x, q1.y, 0u);
        Q4K_LM24_XLO(q0.z, q0.w, q1.z, q1.w, 1u);
        #undef Q4K_LM24_XLO

        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            acc0[t] = metal::fma(dsc_lo0, d0[t], metal::fma(ndm_lo0, sx[t], acc0[t]));
            acc1[t] = metal::fma(dsc_lo1, d1[t], metal::fma(ndm_lo1, sx[t], acc1[t]));
            d0[t] = 0.0f;
            d1[t] = 0.0f;
            sx[t] = 0.0f;
        }

        #define Q4K_LM24_XHI(W0A, W0B, W1A, W1B, OFF) { \
            uint4 xv[B_STATIC]; \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                xv[t] = x4[t * x_row_u4 + xb + OFF]; \
            } \
            { \
                const float4 wf0 = q4k_unpack_hi4_f4(W0A); \
                const float4 wf1 = q4k_unpack_hi4_f4(W1A); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].xy); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    d0[t] = metal::fma(wf0.x, xf.x, metal::fma(wf0.y, xf.y, metal::fma(wf0.z, xf.z, metal::fma(wf0.w, xf.w, d0[t])))); \
                    d1[t] = metal::fma(wf1.x, xf.x, metal::fma(wf1.y, xf.y, metal::fma(wf1.z, xf.z, metal::fma(wf1.w, xf.w, d1[t])))); \
                } \
            } \
            { \
                const float4 wf0 = q4k_unpack_hi4_f4(W0B); \
                const float4 wf1 = q4k_unpack_hi4_f4(W1B); \
                _Pragma("unroll") \
                for (uint t = 0u; t < B_STATIC; ++t) { \
                    const float4 xf = q4k_bf4_to_f4(xv[t].zw); \
                    sx[t] += (xf.x + xf.y) + (xf.z + xf.w); \
                    d0[t] = metal::fma(wf0.x, xf.x, metal::fma(wf0.y, xf.y, metal::fma(wf0.z, xf.z, metal::fma(wf0.w, xf.w, d0[t])))); \
                    d1[t] = metal::fma(wf1.x, xf.x, metal::fma(wf1.y, xf.y, metal::fma(wf1.z, xf.z, metal::fma(wf1.w, xf.w, d1[t])))); \
                } \
            } \
        }
        Q4K_LM24_XHI(q0.x, q0.y, q1.x, q1.y, 4u);
        Q4K_LM24_XHI(q0.z, q0.w, q1.z, q1.w, 5u);
        #undef Q4K_LM24_XHI

        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            acc0[t] = metal::fma(dsc_hi0, d0[t], metal::fma(ndm_hi0, sx[t], acc0[t]));
            acc1[t] = metal::fma(dsc_hi1, d1[t], metal::fma(ndm_hi1, sx[t], acc1[t]));
        }
    }

    #pragma unroll
    for (uint t = 0u; t < B_STATIC; ++t) {
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(1));
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(2));
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(4));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(1));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(2));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(4));
    }

    if (sub_l == 0u) {
        const bool has_r1 = (row0 + 1u < p.M);
        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            logits[ulong(t) * ulong(p.M) + ulong(row0)] =
                q4k_apply_logit_post(acc0[t], p.logit_scale, p.softcap);
            if (has_r1) {
                logits[ulong(t) * ulong(p.M) + ulong(row0 + 1u)] =
                    q4k_apply_logit_post(acc1[t], p.logit_scale, p.softcap);
            }
        }
    }
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_lm_head_t2(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w      [[buffer(1)]],
    device float*           logits [[buffer(2)]],
    constant Q4kGemvParams& p      [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    q4k_lm_head_t24_impl<2u>(x, w, logits, p, tg_id, sg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_lm_head_t3(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w      [[buffer(1)]],
    device float*           logits [[buffer(2)]],
    constant Q4kGemvParams& p      [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    q4k_lm_head_t24_impl<3u>(x, w, logits, p, tg_id, sg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_lm_head_t4(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w      [[buffer(1)]],
    device float*           logits [[buffer(2)]],
    constant Q4kGemvParams& p      [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    q4k_lm_head_t24_impl<4u>(x, w, logits, p, tg_id, sg, lane);
}

[[max_total_threads_per_threadgroup(64)]]
kernel void q4k_lm_head_t24(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w      [[buffer(1)]],
    device float*           logits [[buffer(2)]],
    constant Q4kGemvParams& p      [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    if (p.B == 2u) {
        q4k_lm_head_t24_impl<2u>(x, w, logits, p, tg_id, sg, lane);
    } else if (p.B == 3u) {
        q4k_lm_head_t24_impl<3u>(x, w, logits, p, tg_id, sg, lane);
    } else if (p.B == 4u) {
        q4k_lm_head_t24_impl<4u>(x, w, logits, p, tg_id, sg, lane);
    }
}

// =============================================================================
// 11. High-Occupancy B <= 8 Q4_K Small-Batch MMA -> BF16 (1-SG, BN = 16, TG = 32)
//     Zero threadgroup_barrier (lockstep simdgroup_barrier only), 1,728 B TG SRAM,
//     maxTG = 1024. Strictly faster than q4k_gemv_smallb at B = 5..8 on
//     concurrent Q+K+V+Gate, attn_o, and ffn_down!
// =============================================================================
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (32, 1, 1)

template <bool REG_REUSE, bool USE_UZU_HI>
static inline void q4k_gemv_smallb_b8_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device bfloat*          y,
    constant Q4kGemvParams& p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint tg_id,
    uint lane)
{
    const uint B  = p.B;
    const uint r0 = tg_id * 16u;
    if (B == 0u || B > 8u || r0 >= p.M) {
        return;
    }

    const uint  n_blocks   = p.N >> 8;
    const uint  n_chunks64 = p.N >> 6;
    const ulong row_u4     = ulong(n_blocks) * 9ul;
    const ulong x_row_u4   = ulong(p.N >> 3);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);

    const uint my_row = lane & 15u;
    const uint my_h   = lane >> 4;
    const uint w_row  = metal::min(r0 + my_row, p.M - 1u);
    const device uint4* w4_row = w4 + ulong(w_row) * row_u4;
    threadgroup half* sw_col = sW + my_row;

    const uint xb = lane >> 2;
    const uint xk = lane & 3u;
    const device uint4* x4_row = x4 + ulong(metal::min(xb, B - 1u)) * x_row_u4 + ulong(xk);
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 36u + xk * 8u);

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    #define Q4K_B8_STEP(CH_EXPR, QV_EXPR) \
        { \
            const uint4 xv = x4_row[(CH_EXPR) * 8u]; \
            sx_dst[0] = q4k_bf4_u2_to_half4_fast(xv.xy); \
            sx_dst[1] = q4k_bf4_u2_to_half4_fast(xv.zw); \
            const uint base_k = my_h * 16u; \
            q4k_dequant_lo4_col((QV_EXPR).x, scl, dml, sw_col + (base_k +  0u) * 18u, 18u); \
            q4k_dequant_lo4_col((QV_EXPR).y, scl, dml, sw_col + (base_k +  4u) * 18u, 18u); \
            q4k_dequant_lo4_col((QV_EXPR).z, scl, dml, sw_col + (base_k +  8u) * 18u, 18u); \
            q4k_dequant_lo4_col((QV_EXPR).w, scl, dml, sw_col + (base_k + 12u) * 18u, 18u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A, B0, B1; \
                simdgroup_load(A,  sX + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 18u + 0u, 18ul); \
                simdgroup_load(B1, sW + ks * 18u + 8u, 18ul); \
                simdgroup_multiply_accumulate(C0, A, B0, C0); \
                simdgroup_multiply_accumulate(C1, A, B1, C1); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        { \
            const uint4 xv = x4_row[(CH_EXPR) * 8u + 4u]; \
            sx_dst[0] = q4k_bf4_u2_to_half4_fast(xv.xy); \
            sx_dst[1] = q4k_bf4_u2_to_half4_fast(xv.zw); \
            const uint base_k = my_h * 16u; \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((QV_EXPR).x, sch, dmh, sw_col + (base_k +  0u) * 18u, 18u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((QV_EXPR).y, sch, dmh, sw_col + (base_k +  4u) * 18u, 18u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((QV_EXPR).z, sch, dmh, sw_col + (base_k +  8u) * 18u, 18u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((QV_EXPR).w, sch, dmh, sw_col + (base_k + 12u) * 18u, 18u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A, B0, B1; \
                simdgroup_load(A,  sX + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 18u + 0u, 18ul); \
                simdgroup_load(B1, sW + ks * 18u + 8u, 18ul); \
                simdgroup_multiply_accumulate(C0, A, B0, C0); \
                simdgroup_multiply_accumulate(C1, A, B1, C1); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        }

    if (REG_REUSE) {
        for (uint blk = 0u; blk < n_blocks; ++blk) {
            const device uint4* bp = w4_row + blk * 9u;
            const Q4kBlockHdr bh = q4k_unpack_block_hdr(bp[0]);
            for (uint j = 0u; j < 4u; ++j) {
                half2 scl, dml, sch, dmh;
                q4k_hdr_chunk_h2(bh, j, scl, dml, sch, dmh);
                const uint4 qv = bp[1u + j * 2u + my_h];
                const uint ch = blk * 4u + j;
                Q4K_B8_STEP(ch, qv)
            }
        }
    } else {
        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint blk = ch >> 2;
            const uint j   = ch & 3u;
            const device uint4* bp = w4_row + blk * 9u;
            half2 scl, dml, sch, dmh;
            q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
            const uint4 qv = bp[1u + j * 2u + my_h];
            Q4K_B8_STEP(ch, qv)
        }
    }
    #undef Q4K_B8_STEP

    threadgroup float* sOut = c_out;
    simdgroup_store(C0, sOut + 0u, 16ul);
    simdgroup_store(C1, sOut + 8u, 16ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint bc = lane >> 4;
    const uint nr = lane & 15u;
    const uint gr = r0 + nr;
    if (gr < p.M) {
        for (uint br = bc; br < B; br += 2u) {
            y[ulong(br) * ulong(p.M) + ulong(gr)] = bfloat(sOut[br * 16u + nr]);
        }
    }
}

#define DEFINE_Q4K_SMALLB_B8_KERNEL(NAME, REG_REUSE_V, UZU_HI_V) \
[[max_total_threads_per_threadgroup(32)]] \
kernel void NAME( \
    const device bfloat*    x [[buffer(0)]], \
    const device uchar*     w [[buffer(1)]], \
    device bfloat*          y [[buffer(2)]], \
    constant Q4kGemvParams& p [[buffer(3)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint lane  [[thread_index_in_simdgroup]]) \
{ \
    alignas(16) threadgroup union { \
        struct { \
            alignas(16) half sX[8 * 36]; \
            alignas(16) half sW[32 * 18]; \
        } tiles; \
        alignas(16) float c_out[8 * 16]; \
    } smem; \
    q4k_gemv_smallb_b8_impl<REG_REUSE_V, UZU_HI_V>(x, w, y, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}

DEFINE_Q4K_SMALLB_B8_KERNEL(q4k_gemv_smallb_b8,              false, false)
DEFINE_Q4K_SMALLB_B8_KERNEL(q4k_gemv_smallb_b8_ora,          false, true)
DEFINE_Q4K_SMALLB_B8_KERNEL(q4k_gemv_smallb_b8_regreuse,     true,  false)
DEFINE_Q4K_SMALLB_B8_KERNEL(q4k_gemv_smallb_b8_ora_regreuse, true,  true)
#undef DEFINE_Q4K_SMALLB_B8_KERNEL

// =============================================================================
// 12. Dedicated B <= 8 Q4_K LM Head Batch -> FP32 (1-SG, BN = 32, TG = 32)
//     Zero threadgroup_barrier, 2,880 B TG SRAM, maxTG = 704 (vs 576 in the
//     B=1..16 kernel). Drop-in Grid/TG match for q4k_lm_head_batch at B = 4..8!
// =============================================================================
// Grid:  threadgroups = ((M + 31) / 32, 1, 1), threadsPerThreadgroup = (32, 1, 1)

template <bool REG_REUSE, bool USE_UZU_HI>
static inline void q4k_lm_head_batch_b8_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device float*           logits,
    constant Q4kGemvParams& p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint tg_id,
    uint lane)
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || B > 8u || r0 >= p.M) {
        return;
    }

    const uint  n_blocks   = p.N >> 8;
    const uint  n_chunks64 = p.N >> 6;
    const ulong row_u4     = ulong(n_blocks) * 9ul;
    const ulong x_row_u4   = ulong(p.N >> 3);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const device uint4* w4 = reinterpret_cast<const device uint4*>(w);

    const uint w_row = metal::min(r0 + lane, p.M - 1u);
    const device uint4* w4_row = w4 + ulong(w_row) * row_u4;
    threadgroup half* sw_col = sW + lane;

    const uint xb = lane >> 2;
    const uint xk = lane & 3u;
    const device uint4* x4_row = x4 + ulong(metal::min(xb, B - 1u)) * x_row_u4 + ulong(xk);
    threadgroup half4* sx_dst = reinterpret_cast<threadgroup half4*>(sX + xb * 36u + xk * 8u);

    simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    #define Q4K_LMB8_STEP(CH_EXPR, Q0_EXPR, Q1_EXPR) \
        { \
            const uint4 xv = x4_row[(CH_EXPR) * 8u]; \
            sx_dst[0] = q4k_bf4_u2_to_half4_fast(xv.xy); \
            sx_dst[1] = q4k_bf4_u2_to_half4_fast(xv.zw); \
            q4k_dequant_lo4_col((Q0_EXPR).x, scl, dml, sw_col +  0u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).y, scl, dml, sw_col +  4u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).z, scl, dml, sw_col +  8u * 36u, 36u); \
            q4k_dequant_lo4_col((Q0_EXPR).w, scl, dml, sw_col + 12u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).x, scl, dml, sw_col + 16u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).y, scl, dml, sw_col + 20u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).z, scl, dml, sw_col + 24u * 36u, 36u); \
            q4k_dequant_lo4_col((Q1_EXPR).w, scl, dml, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A, B0, B1, B2, B3; \
                simdgroup_load(A,  sX + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C0, A, B0, C0); \
                simdgroup_multiply_accumulate(C1, A, B1, C1); \
                simdgroup_multiply_accumulate(C2, A, B2, C2); \
                simdgroup_multiply_accumulate(C3, A, B3, C3); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        } \
        { \
            const uint4 xv = x4_row[(CH_EXPR) * 8u + 4u]; \
            sx_dst[0] = q4k_bf4_u2_to_half4_fast(xv.xy); \
            sx_dst[1] = q4k_bf4_u2_to_half4_fast(xv.zw); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).x, sch, dmh, sw_col +  0u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).y, sch, dmh, sw_col +  4u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).z, sch, dmh, sw_col +  8u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q0_EXPR).w, sch, dmh, sw_col + 12u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).x, sch, dmh, sw_col + 16u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).y, sch, dmh, sw_col + 20u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).z, sch, dmh, sw_col + 24u * 36u, 36u); \
            q4k_dequant_hi4_col_t<USE_UZU_HI>((Q1_EXPR).w, sch, dmh, sw_col + 28u * 36u, 36u); \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
            _Pragma("unroll") \
            for (uint ks = 0u; ks < 32u; ks += 8u) { \
                simdgroup_half8x8 A, B0, B1, B2, B3; \
                simdgroup_load(A,  sX + ks, 36ul); \
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul); \
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul); \
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul); \
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul); \
                simdgroup_multiply_accumulate(C0, A, B0, C0); \
                simdgroup_multiply_accumulate(C1, A, B1, C1); \
                simdgroup_multiply_accumulate(C2, A, B2, C2); \
                simdgroup_multiply_accumulate(C3, A, B3, C3); \
            } \
            simdgroup_barrier(mem_flags::mem_threadgroup); \
        }

    if (REG_REUSE) {
        for (uint blk = 0u; blk < n_blocks; ++blk) {
            const device uint4* bp = w4_row + blk * 9u;
            const Q4kBlockHdr bh = q4k_unpack_block_hdr(bp[0]);
            for (uint j = 0u; j < 4u; ++j) {
                half2 scl, dml, sch, dmh;
                q4k_hdr_chunk_h2(bh, j, scl, dml, sch, dmh);
                const uint4 q0 = bp[1u + j * 2u + 0u];
                const uint4 q1 = bp[1u + j * 2u + 1u];
                const uint ch = blk * 4u + j;
                Q4K_LMB8_STEP(ch, q0, q1)
            }
        }
    } else {
        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint blk = ch >> 2;
            const uint j   = ch & 3u;
            const device uint4* bp = w4_row + blk * 9u;
            half2 scl, dml, sch, dmh;
            q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
            const uint4 q0 = bp[1u + j * 2u + 0u];
            const uint4 q1 = bp[1u + j * 2u + 1u];
            Q4K_LMB8_STEP(ch, q0, q1)
        }
    }
    #undef Q4K_LMB8_STEP

    threadgroup float* sOut = c_out;
    simdgroup_store(C0, sOut +  0u, 32ul);
    simdgroup_store(C1, sOut +  8u, 32ul);
    simdgroup_store(C2, sOut + 16u, 32ul);
    simdgroup_store(C3, sOut + 24u, 32ul);
    simdgroup_barrier(mem_flags::mem_threadgroup);

    const uint gr = r0 + lane;
    if (gr < p.M) {
        for (uint br = 0u; br < B; ++br) {
            logits[ulong(br) * ulong(p.M) + ulong(gr)] =
                q4k_apply_logit_post(sOut[br * 32u + lane], p.logit_scale, p.softcap);
        }
    }
}

#define DEFINE_Q4K_LM_B8_KERNEL(NAME, REG_REUSE_V, UZU_HI_V) \
[[max_total_threads_per_threadgroup(32)]] \
kernel void NAME( \
    const device bfloat*    x      [[buffer(0)]], \
    const device uchar*     w      [[buffer(1)]], \
    device float*           logits [[buffer(2)]], \
    constant Q4kGemvParams& p      [[buffer(3)]], \
    uint tg_id [[threadgroup_position_in_grid]], \
    uint lane  [[thread_index_in_simdgroup]]) \
{ \
    alignas(16) threadgroup union { \
        struct { \
            alignas(16) half sX[8 * 36]; \
            alignas(16) half sW[32 * 36]; \
        } tiles; \
        alignas(16) float c_out[8 * 32]; \
    } smem; \
    q4k_lm_head_batch_b8_impl<REG_REUSE_V, UZU_HI_V>(x, w, logits, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}

DEFINE_Q4K_LM_B8_KERNEL(q4k_lm_head_batch_b8,              false, false)
DEFINE_Q4K_LM_B8_KERNEL(q4k_lm_head_batch_b8_ora,          false, true)
DEFINE_Q4K_LM_B8_KERNEL(q4k_lm_head_batch_b8_regreuse,     true,  false)
DEFINE_Q4K_LM_B8_KERNEL(q4k_lm_head_batch_b8_ora_regreuse, true,  true)
#undef DEFINE_Q4K_LM_B8_KERNEL
