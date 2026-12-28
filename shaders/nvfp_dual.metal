// =============================================================================
// nvfp_dual.metal — Dual-Grid Scale-Bit Quantization (NVFP3-DUAL & NVFP2.5-DUAL)
// High-Bandwidth Apple Silicon Compute Shaders for Muse Glimmer DFlash-2 Drafter
//
// Formats (rows % 16 == 0, K % 128 == 0, 16-weight subblocks):
//   NVFP3-DUAL (3.50 bpw):
//     - base [M, K/4]  : 2-bit magnitude index m2 in 0..3 (4/byte LSB-first)
//     - hi   [M, K/8]  : 1-bit sign sgn in 0..1           (8/byte LSB-first)
//     - sc   [M, K/16] : bit[7]=odd, bits[6:0]=UE4M3 micro-scale c in 0..126
//     - codebooks: odd=0 -> {0, 1, 2, 4}, odd=1 -> {0.5, 1.5, 3.0, 6.0}
//     - w = (sgn ? -1 : +1) * mag(odd, m2) * ue4m3_fast(c) * gscale
//
//   NVFP2.5-DUAL (2.50 bpw):
//     - base [M, K/4]  : 2-bit signed code c2 in 0..3     (4/byte LSB-first)
//     - sc   [M, K/16] : bit[7]=odd, bits[6:0]=UE4M3 micro-scale c in 0..126
//     - codebooks: odd=0 -> {-3, -1, +1, +3}, odd=1 -> {-6, -1, +1, +6}
//     - w = code(odd, c2) * ue4m3_fast(c) * gscale
//
// Note: `gscale` is factored out of the inner FP16 MMA loop and applied ONCE in
// FP32 during the epilogue, so all intermediate weights lie in [9.7e-4, 2688.0]
// (100% normal FP16 with zero subnormal underflow regardless of gscale!).
// Self-contained: all helpers prefixed nvfp_ for zero symbol collisions.
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Parameter Structs (32 bytes each, 16-byte aligned)
// =============================================================================

struct NvfpDualParams {
    uint  M;      // output rows (multiple of 16)
    uint  K;      // input cols  (multiple of 128)
    uint  B;      // batch / tokens (1..128+)
    uint  pad0;
    float gscale; // per-tensor global scale: max(amax / (6.0 * 448.0), 1e-12)
    uint  pad1;
    uint  pad2;
    uint  pad3;
};

struct NvfpDualSwigluParams {
    uint  M;           // intermediate rows (multiple of 16)
    uint  K;           // input cols        (multiple of 128)
    uint  B;           // batch / tokens    (1..16)
    uint  pad0;
    float gscale_gate; // gate per-tensor global scale
    float gscale_up;   // up per-tensor global scale
    uint  pad1;
    uint  pad2;
};

// =============================================================================
// Self-Contained nvfp_ Helpers
// =============================================================================

static inline float nvfp_ue4m3_fast(uint c) {
    c &= 0x7Fu;
    return (c >= 8u)
        ? as_type<float>((c << 20) + 0x3C000000u)
        : (float(c) * 0.001953125f);
}

static inline float nvfp_silu_f32(float x) {
    const float s = 1.0f / (1.0f + metal::precise::exp(metal::fabs(x)));
    return x * ((x < 0.0f) ? s : (1.0f - s));
}

static inline float4 nvfp_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

static inline half4 nvfp_bf4_u2_to_half4_fast(uint2 u2) {
    return half4(
        half(as_type<float>(u2.x << 16)),
        half(as_type<float>(u2.x & 0xFFFF0000u)),
        half(as_type<float>(u2.y << 16)),
        half(as_type<float>(u2.y & 0xFFFF0000u))
    );
}

// Unpack 16 NVFP3-DUAL weights (unscaled by gscale) into strided transposed TG column.
static inline void nvfp3_dequant16_col(
    uint b_word,
    uint h_bits,
    uint sc_byte,
    threadgroup half* dst,
    uint stride)
{
    const float sf = nvfp_ue4m3_fast(sc_byte);
    const bool is_odd = (sc_byte & 0x80u) != 0u;
    const half m0 = is_odd ? half(sf * 0.5f) : 0.0h;
    const half m1 = is_odd ? half(sf * 1.5f) : half(sf);
    const half m2 = is_odd ? half(sf * 3.0f) : half(sf * 2.0f);
    const half m3 = is_odd ? half(sf * 6.0f) : half(sf * 4.0f);

    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint c2 = (b_word >> (i * 2u)) & 3u;
        const half v01 = (c2 & 1u) ? m1 : m0;
        const half v23 = (c2 & 1u) ? m3 : m2;
        const half mag = (c2 & 2u) ? v23 : v01;
        const ushort sgn_mask = ushort(((h_bits >> i) & 1u) << 15);
        dst[i * stride] = as_type<half>(ushort(as_type<ushort>(mag) ^ sgn_mask));
    }
}

// Unpack 16 NVFP2.5-DUAL weights (unscaled by gscale) into strided transposed TG column.
static inline void nvfp25_dequant16_col(
    uint b_word,
    uint sc_byte,
    threadgroup half* dst,
    uint stride)
{
    const float sf = nvfp_ue4m3_fast(sc_byte);
    const half h_one = half(sf);
    const half h_big = half(sf * ((sc_byte & 0x80u) ? 6.0f : 3.0f));

    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint c2 = (b_word >> (i * 2u)) & 3u;
        const bool is_one = ((c2 ^ (c2 >> 1)) & 1u) != 0u;
        const half mag = is_one ? h_one : h_big;
        const ushort sign_mask = ushort((~c2 & 2u) << 14);
        dst[i * stride] = as_type<half>(ushort(as_type<ushort>(mag) | sign_mask));
    }
}

// FP32 dot of 16 NVFP3-DUAL weights (unscaled by gscale) against 16 FP32 activations.
static inline float nvfp3_dot16_f32(
    uint b_word,
    uint h_bits,
    uint sc_byte,
    float4 x0, float4 x1, float4 x2, float4 x3)
{
    const float sf = nvfp_ue4m3_fast(sc_byte);
    const bool is_odd = (sc_byte & 0x80u) != 0u;
    const float m0 = is_odd ? 0.5f : 0.0f;
    const float m1 = is_odd ? 1.5f : 1.0f;
    const float m2 = is_odd ? 3.0f : 2.0f;
    const float m3 = is_odd ? 6.0f : 4.0f;

    float xs[16] = {
        x0.x, x0.y, x0.z, x0.w,
        x1.x, x1.y, x1.z, x1.w,
        x2.x, x2.y, x2.z, x2.w,
        x3.x, x3.y, x3.z, x3.w
    };
    float acc = 0.0f;
    #pragma unroll
    for (uint i = 0u; i < 16u; ++i) {
        const uint c2 = (b_word >> (i * 2u)) & 3u;
        const float v01 = (c2 & 1u) ? m1 : m0;
        const float v23 = (c2 & 1u) ? m3 : m2;
        const float mag = (c2 & 2u) ? v23 : v01;
        const float w = ((h_bits >> i) & 1u) ? -mag : mag;
        acc = metal::fma(w, xs[i], acc);
    }
    return acc * sf;
}

// =============================================================================
// 1. B == 1 Peak-Bandwidth NVFP3-DUAL GEMV -> BF16 (Zero-Barrier, 0 TG SRAM)
//    8 lanes/row x 16 weights/lane = 128 weights/step (32B base, 16B hi, 8B sc),
//    4 sub-warps/SG x 2 rows/sub-warp = 8 rows/SG, NSG = 2 (TG = 64, 16 rows/TG).
// =============================================================================
// Grid: threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (64, 1, 1)

kernel void nvfp3_dual_gemv_t1_bf16(
    const device bfloat*    x    [[buffer(0)]],
    const device uchar*     base [[buffer(1)]],
    const device uchar*     hi   [[buffer(2)]],
    const device uchar*     sc   [[buffer(3)]],
    device bfloat*          y    [[buffer(4)]],
    constant NvfpDualParams& p   [[buffer(5)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint sg    [[simdgroup_index_in_threadgroup]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint sub_id = lane >> 3; // 0..3
    const uint sub_l  = lane & 7u; // 0..7 (8 subblocks = 128 K)
    const uint row0   = ((tg_id * 2u + sg) * 4u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint  n_chunks128 = p.K >> 7;
    const ulong row_sb      = ulong(p.K >> 4); // 16-weight subblocks per row

    const device uint*   b_all = reinterpret_cast<const device uint*>(base);
    const device ushort* h_all = reinterpret_cast<const device ushort*>(hi);
    const device uint4*  x4    = reinterpret_cast<const device uint4*>(x);

    const device uint*   b0_row = b_all + ulong(row0) * row_sb + ulong(sub_l);
    const device uint*   b1_row = b_all + ulong(r1)   * row_sb + ulong(sub_l);
    const device ushort* h0_row = h_all + ulong(row0) * row_sb + ulong(sub_l);
    const device ushort* h1_row = h_all + ulong(r1)   * row_sb + ulong(sub_l);
    const device uchar*  s0_row = sc    + ulong(row0) * row_sb + ulong(sub_l);
    const device uchar*  s1_row = sc    + ulong(r1)   * row_sb + ulong(sub_l);

    float acc0 = 0.0f;
    float acc1 = 0.0f;

    for (uint ch = 0u; ch < n_chunks128; ++ch) {
        const ulong sb_off = ulong(ch) * 8ul;
        const ulong x_off  = ulong(ch) * 16ul + ulong(sub_l) * 2ul;

        const uint4 xa = x4[x_off + 0ul];
        const uint4 xb = x4[x_off + 1ul];
        const float4 x0 = nvfp_bf4_to_f4(xa.xy);
        const float4 x1 = nvfp_bf4_to_f4(xa.zw);
        const float4 x2 = nvfp_bf4_to_f4(xb.xy);
        const float4 x3 = nvfp_bf4_to_f4(xb.zw);

        acc0 += nvfp3_dot16_f32(b0_row[sb_off], uint(h0_row[sb_off]), uint(s0_row[sb_off]), x0, x1, x2, x3);
        acc1 += nvfp3_dot16_f32(b1_row[sb_off], uint(h1_row[sb_off]), uint(s1_row[sb_off]), x0, x1, x2, x3);
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(4));

    if (sub_l == 0u) {
        y[row0] = bfloat(acc0 * p.gscale);
        if (row0 + 1u < p.M) {
            y[row0 + 1u] = bfloat(acc1 * p.gscale);
        }
    }
}

// =============================================================================
// 2. Small-Batch (1 <= B <= 16, or chunks of 16) NVFP3-DUAL MMA MatMul -> BF16
//    Single-SG (TG = 32, ZERO threadgroup_barrier -> simdgroup_barrier ONLY!),
//    BN = 32 rows/TG, BK = 64 (2 x 32 sub-steps), 3.45 KB TG SRAM (9 TGs/core!).
//    Each lane owns 1 output row and loads 64 weights in 1 uint4 + 1 uint2 + 1 uint
//    (28 bytes/64 weights = 3.50 bpw vs 36 bytes for Q4_K -> -22.2% DRAM traffic!).
// =============================================================================
// Grid: threadgroups = ((M + 31) / 32, 1, 1), threadsPerThreadgroup = (32, 1, 1)

kernel void nvfp3_dual_matmul_bf16(
    const device bfloat*    x    [[buffer(0)]],
    const device uchar*     base [[buffer(1)]],
    const device uchar*     hi   [[buffer(2)]],
    const device uchar*     sc   [[buffer(3)]],
    device bfloat*          y    [[buffer(4)]],
    constant NvfpDualParams& p   [[buffer(5)]],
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

    const uint  n_chunks64 = p.K >> 6;
    const ulong x_row_u4   = ulong(p.K >> 3);
    const ulong row_c64    = ulong(n_chunks64);

    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);
    const device uint4* base4 = reinterpret_cast<const device uint4*>(base);
    const device uint2* hi2   = reinterpret_cast<const device uint2*>(hi);
    const device uint*  sc1   = reinterpret_cast<const device uint*>(sc);

    const uint w_row = metal::min(r0 + lane, p.M - 1u);
    const device uint4* b4_row = base4 + ulong(w_row) * row_c64;
    const device uint2* h2_row = hi2   + ulong(w_row) * row_c64;
    const device uint*  s1_row = sc1   + ulong(w_row) * row_c64;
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

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint4 b4  = b4_row[ch];
            const uint2 h2  = h2_row[ch];
            const uint  sc4 = s1_row[ch];

            // --- Sub-step 0: weights 0..32 ---
            {
                const uint4 xv = x4_lo[ulong(ch) * 8ul];
                sx_lo[0] = nvfp_bf4_u2_to_half4_fast(xv.xy);
                sx_lo[1] = nvfp_bf4_u2_to_half4_fast(xv.zw);
            }
            nvfp3_dequant16_col(b4.x, h2.x & 0xFFFFu, sc4 & 0xFFu,        sw_col +  0u * 36u, 36u);
            nvfp3_dequant16_col(b4.y, h2.x >> 16,     (sc4 >> 8) & 0xFFu, sw_col + 16u * 36u, 36u);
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

            // --- Sub-step 1: weights 32..64 (already in registers!) ---
            {
                const uint4 xv = x4_lo[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = nvfp_bf4_u2_to_half4_fast(xv.xy);
                sx_lo[1] = nvfp_bf4_u2_to_half4_fast(xv.zw);
            }
            nvfp3_dequant16_col(b4.z, h2.y & 0xFFFFu, (sc4 >> 16) & 0xFFu, sw_col +  0u * 36u, 36u);
            nvfp3_dequant16_col(b4.w, h2.y >> 16,     (sc4 >> 24) & 0xFFu, sw_col + 16u * 36u, 36u);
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
                y[ulong(r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane] * p.gscale);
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
            const uint4 b4  = b4_row[ch];
            const uint2 h2  = h2_row[ch];
            const uint  sc4 = s1_row[ch];

            // --- Sub-step 0: weights 0..32 ---
            {
                const uint4 x0 = x4_lo[ulong(ch) * 8ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul];
                sx_lo[0] = nvfp_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = nvfp_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = nvfp_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = nvfp_bf4_u2_to_half4_fast(x1.zw);
            }
            nvfp3_dequant16_col(b4.x, h2.x & 0xFFFFu, sc4 & 0xFFu,        sw_col +  0u * 36u, 36u);
            nvfp3_dequant16_col(b4.y, h2.x >> 16,     (sc4 >> 8) & 0xFFu, sw_col + 16u * 36u, 36u);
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

            // --- Sub-step 1: weights 32..64 ---
            {
                const uint4 x0 = x4_lo[ulong(ch) * 8ul + 4ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = nvfp_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = nvfp_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = nvfp_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = nvfp_bf4_u2_to_half4_fast(x1.zw);
            }
            nvfp3_dequant16_col(b4.z, h2.y & 0xFFFFu, (sc4 >> 16) & 0xFFu, sw_col +  0u * 36u, 36u);
            nvfp3_dequant16_col(b4.w, h2.y >> 16,     (sc4 >> 24) & 0xFFu, sw_col + 16u * 36u, 36u);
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
                y[ulong(b0 + r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane] * p.gscale);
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
                y[ulong(b0 + 8u + r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane] * p.gscale);
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 3. Prefill (B > 16) NVFP3-DUAL 4-SG MMA GEMM -> BF16 (BM=32, BN=64, BK=32)
//    2D L2 panel swizzle (GROUP_N=4), 6.9 KB TG SRAM, exact 128-thread 1:1
//    subblock mapping (64 rows x 2 subblocks/step).
// =============================================================================
// Grid: threadgroups = ((M + 63) / 64, (B + 31) / 32, 1), threadsPerThreadgroup = (128, 1, 1)

kernel void nvfp3_dual_gemm_prefill_bf16(
    const device bfloat*    x    [[buffer(0)]],
    const device uchar*     base [[buffer(1)]],
    const device uchar*     hi   [[buffer(2)]],
    const device uchar*     sc   [[buffer(3)]],
    device bfloat*          y    [[buffer(4)]],
    constant NvfpDualParams& p   [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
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

    const uint  n_sub32 = p.K >> 5;
    const ulong row_sb  = ulong(p.K >> 4);

    const uint x_tok     = tid >> 2;
    const uint x_qtr     = tid & 3u;
    const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row_idx) * ulong(p.K >> 3) + ulong(x_qtr);
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    const uint w_loc     = tid >> 1; // 0..63
    const uint w_sb      = tid & 1u; // 0..1
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uint*   b_row = reinterpret_cast<const device uint*>(base) + ulong(w_row_idx) * row_sb + ulong(w_sb);
    const device ushort* h_row = reinterpret_cast<const device ushort*>(hi) + ulong(w_row_idx) * row_sb + ulong(w_sb);
    const device uchar*  s_row = sc + ulong(w_row_idx) * row_sb + ulong(w_sb);
    threadgroup half* sw_col = sW + (w_sb * 16u) * 72u + w_loc;

    for (uint sub = 0u; sub < n_sub32; ++sub) {
        {
            const uint4 xv = x4_row[ulong(sub) * 4ul];
            sx_dst4[0] = nvfp_bf4_u2_to_half4_fast(xv.xy);
            sx_dst4[1] = nvfp_bf4_u2_to_half4_fast(xv.zw);
        }
        {
            const ulong sb_off = ulong(sub) * 2ul;
            nvfp3_dequant16_col(b_row[sb_off], uint(h_row[sb_off]), uint(s_row[sb_off]), sw_col, 72u);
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
                y[ulong(t_base + lr) * ulong(p.M) + ulong(cb + lc)] = bfloat(myC[lr * 16u + lc] * p.gscale);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 4. Small-Batch (1 <= B <= 16, or chunks of 16) NVFP2.5-DUAL MMA MatMul -> BF16
//    Single-SG (TG = 32, ZERO threadgroup_barrier -> simdgroup_barrier ONLY!),
//    BN = 32 rows/TG, BK = 64 (2 x 32 sub-steps), 3.45 KB TG SRAM (9 TGs/core!).
//    Loads 64 weights in ONLY 1 uint4 + 1 uint (20 bytes/64 weights = 2.50 bpw
//    vs 36 bytes for Q4_K -> -44.4% DRAM weight traffic!).
// =============================================================================
// Grid: threadgroups = ((M + 31) / 32, 1, 1), threadsPerThreadgroup = (32, 1, 1)

kernel void nvfp25_dual_matmul_bf16(
    const device bfloat*    x    [[buffer(0)]],
    const device uchar*     base [[buffer(1)]],
    const device uchar*     sc   [[buffer(2)]],
    device bfloat*          y    [[buffer(3)]],
    constant NvfpDualParams& p   [[buffer(4)]],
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

    const uint  n_chunks64 = p.K >> 6;
    const ulong x_row_u4   = ulong(p.K >> 3);
    const ulong row_c64    = ulong(n_chunks64);

    const device uint4* x4    = reinterpret_cast<const device uint4*>(x);
    const device uint4* base4 = reinterpret_cast<const device uint4*>(base);
    const device uint*  sc1   = reinterpret_cast<const device uint*>(sc);

    const uint w_row = metal::min(r0 + lane, p.M - 1u);
    const device uint4* b4_row = base4 + ulong(w_row) * row_c64;
    const device uint*  s1_row = sc1   + ulong(w_row) * row_c64;
    threadgroup half* sw_col = sW + lane;

    const uint xb = lane >> 2; // 0..7
    const uint xk = lane & 3u; // 0..3
    threadgroup half4* sx_lo = reinterpret_cast<threadgroup half4*>(sX + xb * 36u + xk * 8u);
    threadgroup half4* sx_hi = reinterpret_cast<threadgroup half4*>(sX + (8u + xb) * 36u + xk * 8u);

    if (B <= 8u) {
        const device uint4* x4_lo = x4 + ulong(metal::min(xb, B - 1u)) * x_row_u4 + ulong(xk);
        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint4 b4  = b4_row[ch];
            const uint  sc4 = s1_row[ch];

            // --- Sub-step 0: weights 0..32 ---
            {
                const uint4 xv = x4_lo[ulong(ch) * 8ul];
                sx_lo[0] = nvfp_bf4_u2_to_half4_fast(xv.xy);
                sx_lo[1] = nvfp_bf4_u2_to_half4_fast(xv.zw);
            }
            nvfp25_dequant16_col(b4.x, sc4 & 0xFFu,        sw_col +  0u * 36u, 36u);
            nvfp25_dequant16_col(b4.y, (sc4 >> 8) & 0xFFu, sw_col + 16u * 36u, 36u);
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

            // --- Sub-step 1: weights 32..64 ---
            {
                const uint4 xv = x4_lo[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = nvfp_bf4_u2_to_half4_fast(xv.xy);
                sx_lo[1] = nvfp_bf4_u2_to_half4_fast(xv.zw);
            }
            nvfp25_dequant16_col(b4.z, (sc4 >> 16) & 0xFFu, sw_col +  0u * 36u, 36u);
            nvfp25_dequant16_col(b4.w, (sc4 >> 24) & 0xFFu, sw_col + 16u * 36u, 36u);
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
                y[ulong(r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane] * p.gscale);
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
            const uint4 b4  = b4_row[ch];
            const uint  sc4 = s1_row[ch];

            // --- Sub-step 0: weights 0..32 ---
            {
                const uint4 x0 = x4_lo[ulong(ch) * 8ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul];
                sx_lo[0] = nvfp_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = nvfp_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = nvfp_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = nvfp_bf4_u2_to_half4_fast(x1.zw);
            }
            nvfp25_dequant16_col(b4.x, sc4 & 0xFFu,        sw_col +  0u * 36u, 36u);
            nvfp25_dequant16_col(b4.y, (sc4 >> 8) & 0xFFu, sw_col + 16u * 36u, 36u);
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

            // --- Sub-step 1: weights 32..64 ---
            {
                const uint4 x0 = x4_lo[ulong(ch) * 8ul + 4ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = nvfp_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = nvfp_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = nvfp_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = nvfp_bf4_u2_to_half4_fast(x1.zw);
            }
            nvfp25_dequant16_col(b4.z, (sc4 >> 16) & 0xFFu, sw_col +  0u * 36u, 36u);
            nvfp25_dequant16_col(b4.w, (sc4 >> 24) & 0xFFu, sw_col + 16u * 36u, 36u);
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
                y[ulong(b0 + r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane] * p.gscale);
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
                y[ulong(b0 + 8u + r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane] * p.gscale);
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 5. Prefill (B > 16) NVFP2.5-DUAL 4-SG MMA GEMM -> BF16 (BM=32, BN=64, BK=32)
// =============================================================================
// Grid: threadgroups = ((M + 63) / 64, (B + 31) / 32, 1), threadsPerThreadgroup = (128, 1, 1)

kernel void nvfp25_dual_gemm_prefill_bf16(
    const device bfloat*    x    [[buffer(0)]],
    const device uchar*     base [[buffer(1)]],
    const device uchar*     sc   [[buffer(2)]],
    device bfloat*          y    [[buffer(3)]],
    constant NvfpDualParams& p   [[buffer(4)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint2 ntg  [[threadgroups_per_grid]],
    uint  tid  [[thread_index_in_threadgroup]],
    uint  sg   [[simdgroup_index_in_threadgroup]],
    uint  lane [[thread_index_in_simdgroup]])
{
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

    const uint  n_sub32 = p.K >> 5;
    const ulong row_sb  = ulong(p.K >> 4);

    const uint x_tok     = tid >> 2;
    const uint x_qtr     = tid & 3u;
    const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row_idx) * ulong(p.K >> 3) + ulong(x_qtr);
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    const uint w_loc     = tid >> 1;
    const uint w_sb      = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uint*  b_row = reinterpret_cast<const device uint*>(base) + ulong(w_row_idx) * row_sb + ulong(w_sb);
    const device uchar* s_row = sc + ulong(w_row_idx) * row_sb + ulong(w_sb);
    threadgroup half* sw_col = sW + (w_sb * 16u) * 72u + w_loc;

    for (uint sub = 0u; sub < n_sub32; ++sub) {
        {
            const uint4 xv = x4_row[ulong(sub) * 4ul];
            sx_dst4[0] = nvfp_bf4_u2_to_half4_fast(xv.xy);
            sx_dst4[1] = nvfp_bf4_u2_to_half4_fast(xv.zw);
        }
        {
            const ulong sb_off = ulong(sub) * 2ul;
            nvfp25_dequant16_col(b_row[sb_off], uint(s_row[sb_off]), sw_col, 72u);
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
                y[ulong(t_base + lr) * ulong(p.M) + ulong(cb + lc)] = bfloat(myC[lr * 16u + lc] * p.gscale);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
    }
}

// =============================================================================
// 6. Fused Small-Batch (1 <= B <= 16) NVFP2.5-DUAL SwiGLU Pair -> BF16
//    y[b, r] = silu((W_gate[r] . x[b]) * gscale_gate) * ((W_up[r] . x[b]) * gscale_up)
//    Single-SG (TG = 32), 16 output rows/TG: lanes 0..15 unpack W_gate, lanes 16..31
//    unpack W_up; shares sX load ONCE, eliminates mlp_gate & mlp_up global writes and
//    the separate SwiGLU kernel + barrier!
// =============================================================================
// Grid: threadgroups = ((M + 15) / 16, 1, 1), threadsPerThreadgroup = (32, 1, 1)

kernel void nvfp25_dual_swiglu_pair_bf16(
    const device bfloat*          x         [[buffer(0)]],
    const device uchar*           base_gate [[buffer(1)]],
    const device uchar*           sc_gate   [[buffer(2)]],
    const device uchar*           base_up   [[buffer(3)]],
    const device uchar*           sc_up     [[buffer(4)]],
    device bfloat*                y         [[buffer(5)]],
    constant NvfpDualSwigluParams& p        [[buffer(6)]],
    uint tg_id [[threadgroup_position_in_grid]],
    uint lane  [[thread_index_in_simdgroup]])
{
    const uint B  = p.B;
    const uint r0 = tg_id * 16u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    alignas(16) threadgroup half sX[16 * 36]; // 1,152 B
    alignas(16) threadgroup half sW[32 * 36]; // 2,304 B (cols 0..16 = gate, cols 16..32 = up)

    const uint  n_chunks64 = p.K >> 6;
    const ulong x_row_u4   = ulong(p.K >> 3);
    const ulong row_c64    = ulong(n_chunks64);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const bool is_up = (lane >= 16u);
    const uint w_row = metal::min(r0 + (lane & 15u), p.M - 1u);
    const device uint4* b4_row = reinterpret_cast<const device uint4*>(is_up ? base_up : base_gate)
        + ulong(w_row) * row_c64;
    const device uint*  s1_row = reinterpret_cast<const device uint*>(is_up ? sc_up : sc_gate)
        + ulong(w_row) * row_c64;
    threadgroup half* sw_col = sW + lane;

    const uint xb = lane >> 2; // 0..7
    const uint xk = lane & 3u; // 0..3
    threadgroup half4* sx_lo = reinterpret_cast<threadgroup half4*>(sX + xb * 36u + xk * 8u);
    threadgroup half4* sx_hi = reinterpret_cast<threadgroup half4*>(sX + (8u + xb) * 36u + xk * 8u);

    for (uint b0 = 0u; b0 < B; b0 += 16u) {
        const uint nb = metal::min(16u, B - b0);
        const device uint4* x4_lo = x4 + ulong(b0 + metal::min(xb, nb - 1u)) * x_row_u4 + ulong(xk);
        const device uint4* x4_hi = x4 + ulong(b0 + metal::min(8u + xb, nb - 1u)) * x_row_u4 + ulong(xk);

        simdgroup_float8x8 G00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 G01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 U00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 U01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 G10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 G11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 U10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 U11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint ch = 0u; ch < n_chunks64; ++ch) {
            const uint4 b4  = b4_row[ch];
            const uint  sc4 = s1_row[ch];

            // --- Sub-step 0: weights 0..32 ---
            {
                const uint4 x0 = x4_lo[ulong(ch) * 8ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul];
                sx_lo[0] = nvfp_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = nvfp_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = nvfp_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = nvfp_bf4_u2_to_half4_fast(x1.zw);
            }
            nvfp25_dequant16_col(b4.x, sc4 & 0xFFu,        sw_col +  0u * 36u, 36u);
            nvfp25_dequant16_col(b4.y, (sc4 >> 8) & 0xFFu, sw_col + 16u * 36u, 36u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                simdgroup_multiply_accumulate(G00, A0, B0, G00);
                simdgroup_multiply_accumulate(G01, A0, B1, G01);
                simdgroup_multiply_accumulate(G10, A1, B0, G10);
                simdgroup_multiply_accumulate(G11, A1, B1, G11);
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul);
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul);
                simdgroup_multiply_accumulate(U00, A0, B0, U00);
                simdgroup_multiply_accumulate(U01, A0, B1, U01);
                simdgroup_multiply_accumulate(U10, A1, B0, U10);
                simdgroup_multiply_accumulate(U11, A1, B1, U11);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);

            // --- Sub-step 1: weights 32..64 ---
            {
                const uint4 x0 = x4_lo[ulong(ch) * 8ul + 4ul];
                const uint4 x1 = x4_hi[ulong(ch) * 8ul + 4ul];
                sx_lo[0] = nvfp_bf4_u2_to_half4_fast(x0.xy);
                sx_lo[1] = nvfp_bf4_u2_to_half4_fast(x0.zw);
                sx_hi[0] = nvfp_bf4_u2_to_half4_fast(x1.xy);
                sx_hi[1] = nvfp_bf4_u2_to_half4_fast(x1.zw);
            }
            nvfp25_dequant16_col(b4.z, (sc4 >> 16) & 0xFFu, sw_col +  0u * 36u, 36u);
            nvfp25_dequant16_col(b4.w, (sc4 >> 24) & 0xFFu, sw_col + 16u * 36u, 36u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                simdgroup_multiply_accumulate(G00, A0, B0, G00);
                simdgroup_multiply_accumulate(G01, A0, B1, G01);
                simdgroup_multiply_accumulate(G10, A1, B0, G10);
                simdgroup_multiply_accumulate(G11, A1, B1, G11);
                simdgroup_load(B0, sW + ks * 36u + 16u, 36ul);
                simdgroup_load(B1, sW + ks * 36u + 24u, 36ul);
                simdgroup_multiply_accumulate(U00, A0, B0, U00);
                simdgroup_multiply_accumulate(U01, A0, B1, U01);
                simdgroup_multiply_accumulate(U10, A1, B0, U10);
                simdgroup_multiply_accumulate(U11, A1, B1, U11);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = reinterpret_cast<threadgroup float*>(sW);
        simdgroup_store(G00, myC +  0u, 32ul);
        simdgroup_store(G01, myC +  8u, 32ul);
        simdgroup_store(U00, myC + 16u, 32ul);
        simdgroup_store(U01, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (lane < 16u && (r0 + lane) < p.M) {
            for (uint r = 0u; r < 8u; ++r) {
                if (r < nb) {
                    const float g = myC[r * 32u + lane] * p.gscale_gate;
                    const float u = myC[r * 32u + 16u + lane] * p.gscale_up;
                    y[ulong(b0 + r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(nvfp_silu_f32(g) * u);
                }
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (nb > 8u) {
            simdgroup_store(G10, myC +  0u, 32ul);
            simdgroup_store(G11, myC +  8u, 32ul);
            simdgroup_store(U10, myC + 16u, 32ul);
            simdgroup_store(U11, myC + 24u, 32ul);
            simdgroup_barrier(mem_flags::mem_threadgroup);
            if (lane < 16u && (r0 + lane) < p.M) {
                for (uint r = 0u; r < 8u; ++r) {
                    if ((8u + r) < nb) {
                        const float g = myC[r * 32u + lane] * p.gscale_gate;
                        const float u = myC[r * 32u + 16u + lane] * p.gscale_up;
                        y[ulong(b0 + 8u + r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(nvfp_silu_f32(g) * u);
                    }
                }
            }
            if (b0 + 16u < B) {
                simdgroup_barrier(mem_flags::mem_threadgroup);
            }
        }
    }
}
