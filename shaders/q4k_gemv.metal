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
    sc_lo = float((sc_w >> sc_shift) & 0xFFu);
    sc_hi = float((sc_w >> (sc_shift + 8u)) & 0xFFu);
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

// SWAR nibble unpack + mixed-precision FP16xFP32->FP32 dot of 4 lo + 4 hi nibbles.
static inline void q4k_dot_u32_f32(
    uint qv, float4 xlo, float4 xhi,
    thread float& dlo, thread float& dhi)
{
    const half2 bias = half2(1024.0h);
    const half2 lo02 = as_type<half2>(( qv        & 0x000F000Fu) | 0x64006400u) - bias;
    const half2 hi02 = as_type<half2>(((qv >>  4) & 0x000F000Fu) | 0x64006400u) - bias;
    const half2 lo13 = as_type<half2>(((qv >>  8) & 0x000F000Fu) | 0x64006400u) - bias;
    const half2 hi13 = as_type<half2>(((qv >> 12) & 0x000F000Fu) | 0x64006400u) - bias;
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
static inline void q4k_dequant_hi4_col(uint w, half2 sc2, half2 neg_dm2, threadgroup half* dst, uint stride) {
    const half2 bias = half2(1024.0h);
    const half2 v02 = metal::fma(as_type<half2>(((w >>  4) & 0x000F000Fu) | 0x64006400u) - bias, sc2, neg_dm2);
    const half2 v13 = metal::fma(as_type<half2>(((w >> 12) & 0x000F000Fu) | 0x64006400u) - bias, sc2, neg_dm2);
    dst[0u * stride] = v02.x;
    dst[1u * stride] = v13.x;
    dst[2u * stride] = v02.y;
    dst[3u * stride] = v13.y;
}

// =============================================================================
// 1. High-Bandwidth B = 1 Q4_K GEMV -> BF16 (Zero-Barrier, 0 TG SRAM)
//    8 lanes/superblock (8 x uint4 = 128B exact coalesced qs burst!),
//    4 sub-warps/SG x NR0 = 2 rows/sub-warp = 8 rows/SG, NSG = 2 (TG = 64, 16 rows/TG).
//    Precomputes sum_xlo / sum_xhi once across NR0 rows (~176-184 GB/s on M1 Pro!).
// =============================================================================
// Grid:  threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (64, 1, 1)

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
        const ulong bu4 = ulong(b) * 9ul;
        const ulong xb  = ulong(b) * 32ul + ulong(x_lo_u4);

        const uint4 xla = x4[xb + 0ul], xlb = x4[xb + 1ul];
        const uint4 xha = x4[xb + 4ul], xhb = x4[xb + 5ul];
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
        const ulong bu4 = ulong(b) * 9ul;
        const ulong xb  = ulong(b) * 32ul + ulong(x_lo_u4);

        const uint4 xla = x4[xb + 0ul], xlb = x4[xb + 1ul];
        const uint4 xha = x4[xb + 4ul], xhb = x4[xb + 5ul];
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
// 3. Small-Batch (1 <= B <= 16, or chunks of 16) Q4_K MMA GEMV -> BF16
//    Single-SG (TG = 32, ZERO threadgroup_barrier -> simdgroup_barrier ONLY!),
//    BN = 32 rows/TG, BK = 32, 3.45 KB TG SRAM (9 TGs/core on M1 Pro!).
//    Reads each 32-byte Q4_K chunk ONCE for ALL B <= 16 tokens:
//      - B <= 8:     C[1][4] (4 independent MMA tiles per ks step)
//      - 9 <= B <= 16: C[2][4] (8 independent MMA tiles per ks step, ~2.73 TFLOPS!)
// =============================================================================
// Grid:  threadgroups = ((M + 31) / 32, 1, 1), threadsPerThreadgroup = (32, 1, 1)

kernel void q4k_gemv_smallb(
    const device bfloat*    x [[buffer(0)]],
    const device uchar*     w [[buffer(1)]],
    device bfloat*          y [[buffer(2)]],
    constant Q4kGemvParams& p [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup half sX[16 * 36]; // 1,152 B (16 tokens x 32 K, stride 36)
    alignas(16) threadgroup half sW[32 * 36]; // 2,304 B (32 K x 32 N-rows, transposed, stride 36)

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

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint blk = ch >> 2;
            const uint j   = ch & 3u;
            const device uint4* bp = w4_row + ulong(blk) * 9ul;
            half2 scl, dml, sch, dmh;
            q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
            const uint4 q0 = bp[1u + j * 2u];
            const uint4 q1 = bp[2u + j * 2u];

            // --- Sub-step 0: low nibbles (32 K) ---
            {
                const uint4 xv = x4_lo[ulong(ch) * 8ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw);
            }
            q4k_dequant_lo4_col(q0.x, scl, dml, sw_col +  0u * 36u, 36u);
            q4k_dequant_lo4_col(q0.y, scl, dml, sw_col +  4u * 36u, 36u);
            q4k_dequant_lo4_col(q0.z, scl, dml, sw_col +  8u * 36u, 36u);
            q4k_dequant_lo4_col(q0.w, scl, dml, sw_col + 12u * 36u, 36u);
            q4k_dequant_lo4_col(q1.x, scl, dml, sw_col + 16u * 36u, 36u);
            q4k_dequant_lo4_col(q1.y, scl, dml, sw_col + 20u * 36u, 36u);
            q4k_dequant_lo4_col(q1.z, scl, dml, sw_col + 24u * 36u, 36u);
            q4k_dequant_lo4_col(q1.w, scl, dml, sw_col + 28u * 36u, 36u);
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

            // --- Sub-step 1: high nibbles (32 K, q0/q1 already in registers!) ---
            {
                const uint4 xv = x4_lo[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw);
            }
            q4k_dequant_hi4_col(q0.x, sch, dmh, sw_col +  0u * 36u, 36u);
            q4k_dequant_hi4_col(q0.y, sch, dmh, sw_col +  4u * 36u, 36u);
            q4k_dequant_hi4_col(q0.z, sch, dmh, sw_col +  8u * 36u, 36u);
            q4k_dequant_hi4_col(q0.w, sch, dmh, sw_col + 12u * 36u, 36u);
            q4k_dequant_hi4_col(q1.x, sch, dmh, sw_col + 16u * 36u, 36u);
            q4k_dequant_hi4_col(q1.y, sch, dmh, sw_col + 20u * 36u, 36u);
            q4k_dequant_hi4_col(q1.z, sch, dmh, sw_col + 24u * 36u, 36u);
            q4k_dequant_hi4_col(q1.w, sch, dmh, sw_col + 28u * 36u, 36u);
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

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW);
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

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint blk = ch >> 2;
            const uint j   = ch & 3u;
            const device uint4* bp = w4_row + ulong(blk) * 9ul;
            half2 scl, dml, sch, dmh;
            q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
            const uint4 q0 = bp[1u + j * 2u];
            const uint4 q1 = bp[2u + j * 2u];

            // --- Sub-step 0: low nibbles (32 K) ---
            {
                const uint4 x0 = x4_lo[ulong(ch) * 8ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw);
            }
            q4k_dequant_lo4_col(q0.x, scl, dml, sw_col +  0u * 36u, 36u);
            q4k_dequant_lo4_col(q0.y, scl, dml, sw_col +  4u * 36u, 36u);
            q4k_dequant_lo4_col(q0.z, scl, dml, sw_col +  8u * 36u, 36u);
            q4k_dequant_lo4_col(q0.w, scl, dml, sw_col + 12u * 36u, 36u);
            q4k_dequant_lo4_col(q1.x, scl, dml, sw_col + 16u * 36u, 36u);
            q4k_dequant_lo4_col(q1.y, scl, dml, sw_col + 20u * 36u, 36u);
            q4k_dequant_lo4_col(q1.z, scl, dml, sw_col + 24u * 36u, 36u);
            q4k_dequant_lo4_col(q1.w, scl, dml, sw_col + 28u * 36u, 36u);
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

            // --- Sub-step 1: high nibbles (32 K) ---
            {
                const uint4 x0 = x4_lo[ulong(ch) * 8ul + 4ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw);
            }
            q4k_dequant_hi4_col(q0.x, sch, dmh, sw_col +  0u * 36u, 36u);
            q4k_dequant_hi4_col(q0.y, sch, dmh, sw_col +  4u * 36u, 36u);
            q4k_dequant_hi4_col(q0.z, sch, dmh, sw_col +  8u * 36u, 36u);
            q4k_dequant_hi4_col(q0.w, sch, dmh, sw_col + 12u * 36u, 36u);
            q4k_dequant_hi4_col(q1.x, sch, dmh, sw_col + 16u * 36u, 36u);
            q4k_dequant_hi4_col(q1.y, sch, dmh, sw_col + 20u * 36u, 36u);
            q4k_dequant_hi4_col(q1.z, sch, dmh, sw_col + 24u * 36u, 36u);
            q4k_dequant_hi4_col(q1.w, sch, dmh, sw_col + 28u * 36u, 36u);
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

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW);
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

// =============================================================================
// 4. High-Throughput Prefill Q4_K MMA GEMM (BM = 32, BN = 64, BK = 32)
//    2D L2 panel swizzle (GROUP_N = 4), 6.9 KB TG SRAM, flat sub-block loop ->
//    maxTG = 1024, ~3.27 TFLOPS on Apple M1 Pro!
// =============================================================================
// Grid:  threadgroups = ((M + 63) / 64, (B + 31) / 32, 1), threadsPerThreadgroup = (128, 1, 1)

kernel void q4k_gemm_prefill(
    const device bfloat*    x [[buffer(0)]],
    const device uchar*     w [[buffer(1)]],
    device bfloat*          y [[buffer(2)]],
    constant Q4kGemvParams& p [[buffer(3)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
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

    alignas(16) threadgroup half sX[32 * 36]; // 2,304 B
    alignas(16) threadgroup half sW[32 * 72]; // 4,608 B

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

    for (uint sub = 0u; sub < n_sub32; ++sub) {
        {
            const uint4 xv = x4_row[ulong(sub) * 4ul];
            sx_dst4[0] = q4k_bf4_u2_to_half4_fast(xv.xy);
            sx_dst4[1] = q4k_bf4_u2_to_half4_fast(xv.zw);
        }
        {
            const uint blk   = sub >> 3;
            const uint j     = (sub >> 1) & 3u;
            const uint is_hi = sub & 1u;
            const device uint4* bp = w4_row + ulong(blk) * 9ul;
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

            const uint4 qs = (is_hi != 0u) ? (qv >> 4) : qv;
            q4k_dequant_lo4_col(qs.x, sc2, dm2, sw_col +  0u * 72u, 72u);
            q4k_dequant_lo4_col(qs.y, sc2, dm2, sw_col +  4u * 72u, 72u);
            q4k_dequant_lo4_col(qs.z, sc2, dm2, sw_col +  8u * 72u, 72u);
            q4k_dequant_lo4_col(qs.w, sc2, dm2, sw_col + 12u * 72u, 72u);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        #pragma unroll
        for (uint ks = 0u; ks < 32u; ks += 8u) {
            simdgroup_half8x8 B0, B1, A0, A1;
            simdgroup_load(B0, sW + ks * 72u + sg * 16u + 0u, 72ul);
            simdgroup_load(B1, sW + ks * 72u + sg * 16u + 8u, 72ul);
            simdgroup_load(A0, sX +  0u * 36u + ks, 36ul);
            simdgroup_load(A1, sX +  8u * 36u + ks, 36ul);
            simdgroup_multiply_accumulate(C[0][0], A0, B0, C[0][0]);
            simdgroup_multiply_accumulate(C[0][1], A0, B1, C[0][1]);
            simdgroup_multiply_accumulate(C[1][0], A1, B0, C[1][0]);
            simdgroup_multiply_accumulate(C[1][1], A1, B1, C[1][1]);
            simdgroup_load(A0, sX + 16u * 36u + ks, 36ul);
            simdgroup_load(A1, sX + 24u * 36u + ks, 36ul);
            simdgroup_multiply_accumulate(C[2][0], A0, B0, C[2][0]);
            simdgroup_multiply_accumulate(C[2][1], A0, B1, C[2][1]);
            simdgroup_multiply_accumulate(C[3][0], A1, B0, C[3][0]);
            simdgroup_multiply_accumulate(C[3][1], A1, B1, C[3][1]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW) + sg * 128u;
    const uint cb = r0 + sg * 16u;
    for (uint bi = 0u; bi < 4u; ++bi) {
        const uint t_base = t0 + bi * 8u;
        simdgroup_store(C[bi][0], myC + 0u, 16ul);
        simdgroup_store(C[bi][1], myC + 8u, 16ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        for (uint r = 0u; r < 8u; r += 2u) {
            const uint lr = r + (lane >> 4);
            const uint lc = lane & 15u;
            if ((t_base + lr) < p.B && (cb + lc) < p.M) {
                y[ulong(t_base + lr) * ulong(p.M) + ulong(cb + lc)] = bfloat(myC[lr * 16u + lc]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 5. Q4_K LM Head (FP32 Logits + Fused logit_scale & tanh softcap):
//    - q4k_lm_head_t1:        B == 1, Grid = ((M + 15) / 16, 1, 1),          TG = (64, 1, 1)
//    - q4k_lm_head_batch:     B <= 16, Grid = ((M + 31) / 32, 1, 1),         TG = (32, 1, 1)
//    - q4k_lm_head_shortlist: B <= 16, 16-row tiles (2 tiles/TG),
//                             Grid = ((m_active * 16 + 31) / 32, 1, 1),      TG = (32, 1, 1)
// =============================================================================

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
        const ulong bu4 = ulong(b) * 9ul;
        const ulong xb  = ulong(b) * 32ul + ulong(x_lo_u4);

        const uint4 xla = x4[xb + 0ul], xlb = x4[xb + 1ul];
        const uint4 xha = x4[xb + 4ul], xhb = x4[xb + 5ul];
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

kernel void q4k_lm_head_batch(
    const device bfloat*    x      [[buffer(0)]],
    const device uchar*     w      [[buffer(1)]],
    device float*           logits [[buffer(2)]],
    constant Q4kGemvParams& p      [[buffer(3)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup half sX[16 * 36]; // 1,152 B
    alignas(16) threadgroup half sW[32 * 36]; // 2,304 B -> 3,456 B (9 TGs/core!)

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

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint blk = ch >> 2;
            const uint j   = ch & 3u;
            const device uint4* bp = w4_row + ulong(blk) * 9ul;
            half2 scl, dml, sch, dmh;
            q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
            const uint4 q0 = bp[1u + j * 2u];
            const uint4 q1 = bp[2u + j * 2u];

            {
                const uint4 xv = x4_lo[ulong(ch) * 8ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw);
            }
            q4k_dequant_lo4_col(q0.x, scl, dml, sw_col +  0u * 36u, 36u);
            q4k_dequant_lo4_col(q0.y, scl, dml, sw_col +  4u * 36u, 36u);
            q4k_dequant_lo4_col(q0.z, scl, dml, sw_col +  8u * 36u, 36u);
            q4k_dequant_lo4_col(q0.w, scl, dml, sw_col + 12u * 36u, 36u);
            q4k_dequant_lo4_col(q1.x, scl, dml, sw_col + 16u * 36u, 36u);
            q4k_dequant_lo4_col(q1.y, scl, dml, sw_col + 20u * 36u, 36u);
            q4k_dequant_lo4_col(q1.z, scl, dml, sw_col + 24u * 36u, 36u);
            q4k_dequant_lo4_col(q1.w, scl, dml, sw_col + 28u * 36u, 36u);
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
                const uint4 xv = x4_lo[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw);
            }
            q4k_dequant_hi4_col(q0.x, sch, dmh, sw_col +  0u * 36u, 36u);
            q4k_dequant_hi4_col(q0.y, sch, dmh, sw_col +  4u * 36u, 36u);
            q4k_dequant_hi4_col(q0.z, sch, dmh, sw_col +  8u * 36u, 36u);
            q4k_dequant_hi4_col(q0.w, sch, dmh, sw_col + 12u * 36u, 36u);
            q4k_dequant_hi4_col(q1.x, sch, dmh, sw_col + 16u * 36u, 36u);
            q4k_dequant_hi4_col(q1.y, sch, dmh, sw_col + 20u * 36u, 36u);
            q4k_dequant_hi4_col(q1.z, sch, dmh, sw_col + 24u * 36u, 36u);
            q4k_dequant_hi4_col(q1.w, sch, dmh, sw_col + 28u * 36u, 36u);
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

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW);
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

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint blk = ch >> 2;
            const uint j   = ch & 3u;
            const device uint4* bp = w4_row + ulong(blk) * 9ul;
            half2 scl, dml, sch, dmh;
            q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
            const uint4 q0 = bp[1u + j * 2u];
            const uint4 q1 = bp[2u + j * 2u];

            {
                const uint4 x0 = x4_lo[ulong(ch) * 8ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw);
            }
            q4k_dequant_lo4_col(q0.x, scl, dml, sw_col +  0u * 36u, 36u);
            q4k_dequant_lo4_col(q0.y, scl, dml, sw_col +  4u * 36u, 36u);
            q4k_dequant_lo4_col(q0.z, scl, dml, sw_col +  8u * 36u, 36u);
            q4k_dequant_lo4_col(q0.w, scl, dml, sw_col + 12u * 36u, 36u);
            q4k_dequant_lo4_col(q1.x, scl, dml, sw_col + 16u * 36u, 36u);
            q4k_dequant_lo4_col(q1.y, scl, dml, sw_col + 20u * 36u, 36u);
            q4k_dequant_lo4_col(q1.z, scl, dml, sw_col + 24u * 36u, 36u);
            q4k_dequant_lo4_col(q1.w, scl, dml, sw_col + 28u * 36u, 36u);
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
                const uint4 x0 = x4_lo[ulong(ch) * 8ul + 4ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw);
            }
            q4k_dequant_hi4_col(q0.x, sch, dmh, sw_col +  0u * 36u, 36u);
            q4k_dequant_hi4_col(q0.y, sch, dmh, sw_col +  4u * 36u, 36u);
            q4k_dequant_hi4_col(q0.z, sch, dmh, sw_col +  8u * 36u, 36u);
            q4k_dequant_hi4_col(q0.w, sch, dmh, sw_col + 12u * 36u, 36u);
            q4k_dequant_hi4_col(q1.x, sch, dmh, sw_col + 16u * 36u, 36u);
            q4k_dequant_hi4_col(q1.y, sch, dmh, sw_col + 20u * 36u, 36u);
            q4k_dequant_hi4_col(q1.z, sch, dmh, sw_col + 24u * 36u, 36u);
            q4k_dequant_hi4_col(q1.w, sch, dmh, sw_col + 28u * 36u, 36u);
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

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW);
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

kernel void q4k_lm_head_shortlist(
    const device bfloat*         x        [[buffer(0)]],
    const device uchar*          w        [[buffer(1)]],
    const device uint*           tile_ids [[buffer(2)]],
    device float*                out      [[buffer(3)]],
    constant Q4kShortlistParams& p        [[buffer(4)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint out_rows = p.m_active * 16u;
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || out_rows == 0u || r0 >= out_rows) {
        return;
    }

    alignas(16) threadgroup half sX[16 * 36]; // 1,152 B
    alignas(16) threadgroup half sW[32 * 36]; // 2,304 B -> 3,456 B (9 TGs/core!)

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

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint blk = ch >> 2;
            const uint j   = ch & 3u;
            const device uint4* bp = w4_row + ulong(blk) * 9ul;
            half2 scl, dml, sch, dmh;
            q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
            const uint4 q0 = bp[1u + j * 2u];
            const uint4 q1 = bp[2u + j * 2u];

            {
                const uint4 xv = x4_lo[ulong(ch) * 8ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw);
            }
            q4k_dequant_lo4_col(q0.x, scl, dml, sw_col +  0u * 36u, 36u);
            q4k_dequant_lo4_col(q0.y, scl, dml, sw_col +  4u * 36u, 36u);
            q4k_dequant_lo4_col(q0.z, scl, dml, sw_col +  8u * 36u, 36u);
            q4k_dequant_lo4_col(q0.w, scl, dml, sw_col + 12u * 36u, 36u);
            q4k_dequant_lo4_col(q1.x, scl, dml, sw_col + 16u * 36u, 36u);
            q4k_dequant_lo4_col(q1.y, scl, dml, sw_col + 20u * 36u, 36u);
            q4k_dequant_lo4_col(q1.z, scl, dml, sw_col + 24u * 36u, 36u);
            q4k_dequant_lo4_col(q1.w, scl, dml, sw_col + 28u * 36u, 36u);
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
                const uint4 xv = x4_lo[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(xv.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(xv.zw);
            }
            q4k_dequant_hi4_col(q0.x, sch, dmh, sw_col +  0u * 36u, 36u);
            q4k_dequant_hi4_col(q0.y, sch, dmh, sw_col +  4u * 36u, 36u);
            q4k_dequant_hi4_col(q0.z, sch, dmh, sw_col +  8u * 36u, 36u);
            q4k_dequant_hi4_col(q0.w, sch, dmh, sw_col + 12u * 36u, 36u);
            q4k_dequant_hi4_col(q1.x, sch, dmh, sw_col + 16u * 36u, 36u);
            q4k_dequant_hi4_col(q1.y, sch, dmh, sw_col + 20u * 36u, 36u);
            q4k_dequant_hi4_col(q1.z, sch, dmh, sw_col + 24u * 36u, 36u);
            q4k_dequant_hi4_col(q1.w, sch, dmh, sw_col + 28u * 36u, 36u);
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

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW);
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

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint blk = ch >> 2;
            const uint j   = ch & 3u;
            const device uint4* bp = w4_row + ulong(blk) * 9ul;
            half2 scl, dml, sch, dmh;
            q4k_unpack_hdr_chunk_h2(bp[0], j, scl, dml, sch, dmh);
            const uint4 q0 = bp[1u + j * 2u];
            const uint4 q1 = bp[2u + j * 2u];

            {
                const uint4 x0 = x4_lo[ulong(ch) * 8ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw);
            }
            q4k_dequant_lo4_col(q0.x, scl, dml, sw_col +  0u * 36u, 36u);
            q4k_dequant_lo4_col(q0.y, scl, dml, sw_col +  4u * 36u, 36u);
            q4k_dequant_lo4_col(q0.z, scl, dml, sw_col +  8u * 36u, 36u);
            q4k_dequant_lo4_col(q0.w, scl, dml, sw_col + 12u * 36u, 36u);
            q4k_dequant_lo4_col(q1.x, scl, dml, sw_col + 16u * 36u, 36u);
            q4k_dequant_lo4_col(q1.y, scl, dml, sw_col + 20u * 36u, 36u);
            q4k_dequant_lo4_col(q1.z, scl, dml, sw_col + 24u * 36u, 36u);
            q4k_dequant_lo4_col(q1.w, scl, dml, sw_col + 28u * 36u, 36u);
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
                const uint4 x0 = x4_lo[ulong(ch) * 8ul + 4ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = q4k_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = q4k_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = q4k_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = q4k_bf4_u2_to_half4_fast(x1.zw);
            }
            q4k_dequant_hi4_col(q0.x, sch, dmh, sw_col +  0u * 36u, 36u);
            q4k_dequant_hi4_col(q0.y, sch, dmh, sw_col +  4u * 36u, 36u);
            q4k_dequant_hi4_col(q0.z, sch, dmh, sw_col +  8u * 36u, 36u);
            q4k_dequant_hi4_col(q0.w, sch, dmh, sw_col + 12u * 36u, 36u);
            q4k_dequant_hi4_col(q1.x, sch, dmh, sw_col + 16u * 36u, 36u);
            q4k_dequant_hi4_col(q1.y, sch, dmh, sw_col + 20u * 36u, 36u);
            q4k_dequant_hi4_col(q1.z, sch, dmh, sw_col + 24u * 36u, 36u);
            q4k_dequant_hi4_col(q1.w, sch, dmh, sw_col + 28u * 36u, 36u);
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

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW);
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
