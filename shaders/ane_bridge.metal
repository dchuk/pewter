// =============================================================================
// ane_bridge.metal — Zero-Copy Metal <-> Apple Neural Engine (IOSurface) Bridge
//
// Kernels for concurrent GPU || ANE dynamic-weight FP16 prefill:
//   1. `ane_bf16_to_fp16_tile`        : BF16 [B, K_full] slice -> FP16 [B, K_t] (zero-padded)
//   2. `ane_accum_fp16_to_bf16`       : 1-tile FP16 [B, N_t] -> BF16 [B, N_full] (overwrite/FP32 add)
//      `ane_accum_fp16_2tile_to_bf16` : 2-tile FP32 sum -> single-round BF16
//      `ane_accum_fp16_4tile_to_bf16` : 4-tile FP32 sum -> single-round BF16
//      `ane_accum_fp16_6tile_to_bf16` : 6-tile FP32 sum -> single-round BF16
//      `ane_accum_fp16_to_f32`        : 1-tile FP16 -> FP32 staging (overwrite/add)
//      `ane_f32_to_bf16_tile`         : FP32 [B, N_t] -> BF16 [B, N_full] (overwrite/add)
//   3. `ane_dequant_q8_tile_to_fp16`  : Pack-of-Pups symmetric Q8 (g=128) -> FP16 [N_t, K_t]
//   4. `ane_dequant_q4k_tile_to_fp16` : GGML Q4_K (144B/256w) -> FP16 [N_t, K_t]
//   5. `ane_dequant_<fmt>_tile_to_fp16` for all 9 Ora-2.5bpw GGML superblock formats:
//      Q5_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS, IQ2_XXS, IQ1_M, Q6_K
//
// Self-contained: all symbols prefixed `ane_`. Compiles cleanly under both
// `-std=metal3.1 -ffast-math -Wall -Werror` and `-std=metal4.0 -ffast-math -Wall -Werror`.
// =============================================================================

#include <metal_stdlib>
using namespace metal;

// =============================================================================
// Parameter & Lookup Table Structs
// =============================================================================

struct AneSliceXParams {
    uint B;      // batch / tokens
    uint K_full; // full source row stride (cols)
    uint k0;     // starting column offset in X
    uint K_t;    // contiguous destination tile width (zero-padded past K_full)
};

struct AneAccumParams {
    uint B;        // batch / tokens
    uint N_full;   // full destination row stride (cols)
    uint n0;       // starting column offset in dst
    uint N_t;      // source tile width
    uint valid_n;  // valid columns to write (<= N_t, n0 + valid_n <= N_full)
    uint add_mode; // 0 = overwrite, 1 = accumulate into existing dst in FP32
    uint pad0;
    uint pad1;
};

struct AneDequantTileParams {
    uint M_full; // full source weight rows
    uint K_full; // full source weight cols (multiple of 128 for Q8, 256 for GGML)
    uint row0;   // starting weight row
    uint k0;     // starting weight col (multiple of 128 for Q8, 256 for GGML)
    uint N_t;    // destination tile rows (zero-padded past M_full)
    uint K_t;    // destination tile cols (zero-padded past K_full)
    uint pad0;
    uint pad1;
};

// Packed 21,504-byte (21.0 KB) GPU lookup buffer matching `gguf::build_iq_tables_gpu_bytes()`.
struct AneIqTables {
    uint2  iq2xxs_grid[256];  // offset     0, size 2048 B
    uint2  iq2xs_grid[512];   // offset  2048, size 4096 B
    uint2  iq2s_grid[1024];   // offset  6144, size 8192 B
    uint   iq3xxs_grid[256];  // offset 14336, size 1024 B
    uint   iq3s_grid[512];    // offset 15360, size 2048 B
    ushort iq1s_grid[2048];   // offset 17408, size 4096 B (8 x 2-bit codes: 0=-1, 1=0, 2=+1)
};

constant float ane_kvalues_iq4nl_f[16] = {
    -127.0f, -104.0f, -83.0f, -65.0f, -49.0f, -35.0f, -22.0f, -10.0f,
       1.0f,   13.0f,  25.0f,  38.0f,  53.0f,  69.0f,  89.0f, 113.0f
};

constant uint ANE_IQ_FMT_Q5K    = 0u;
constant uint ANE_IQ_FMT_IQ4XS  = 1u;
constant uint ANE_IQ_FMT_IQ3S   = 2u;
constant uint ANE_IQ_FMT_IQ3XXS = 3u;
constant uint ANE_IQ_FMT_IQ2S   = 4u;
constant uint ANE_IQ_FMT_IQ2XS  = 5u;
constant uint ANE_IQ_FMT_IQ2XXS = 6u;
constant uint ANE_IQ_FMT_IQ1M   = 7u;
constant uint ANE_IQ_FMT_Q6K    = 8u;
constant uint ANE_IQ_FMT_IQ1S   = 9u;

static inline uint ane_iq_block_bytes(uint fmt) {
    if (fmt == ANE_IQ_FMT_Q5K)    return 176u;
    if (fmt == ANE_IQ_FMT_IQ4XS)  return 136u;
    if (fmt == ANE_IQ_FMT_IQ3S)   return 110u;
    if (fmt == ANE_IQ_FMT_IQ3XXS) return  98u;
    if (fmt == ANE_IQ_FMT_IQ2S)   return  82u;
    if (fmt == ANE_IQ_FMT_IQ2XS)  return  74u;
    if (fmt == ANE_IQ_FMT_IQ2XXS) return  66u;
    if (fmt == ANE_IQ_FMT_IQ1M)   return  56u;
    if (fmt == ANE_IQ_FMT_IQ1S)   return  50u;
    return 210u; // ANE_IQ_FMT_Q6K
}

// =============================================================================
// Low-Level Bit & Alignment-Safe Helpers
// =============================================================================

static inline float4 ane_bf4_u16x4_to_f4(ushort4 raw) {
    return float4(
        as_type<float>(uint(raw.x) << 16u),
        as_type<float>(uint(raw.y) << 16u),
        as_type<float>(uint(raw.z) << 16u),
        as_type<float>(uint(raw.w) << 16u)
    );
}

static inline half4 ane_f4_to_clamped_h4(float4 v) {
    return half4(metal::clamp(v, -65504.0f, 65504.0f));
}

static inline bfloat4 ane_f4_to_bf4(float4 v) {
    return bfloat4(bfloat(v.x), bfloat(v.y), bfloat(v.z), bfloat(v.w));
}

// 16-byte (8 x 16-bit) coalesced vector pack/unpack helpers (0-ULP bit-exact on little-endian ARM64)
static inline void ane_u4_to_bf8_f4x2(uint4 raw, thread float4& lo, thread float4& hi) {
    lo = ane_bf4_u16x4_to_f4(as_type<ushort4>(raw.xy));
    hi = ane_bf4_u16x4_to_f4(as_type<ushort4>(raw.zw));
}

static inline void ane_u4_to_h4x2(uint4 raw, thread half4& lo, thread half4& hi) {
    lo = as_type<half4>(raw.xy);
    hi = as_type<half4>(raw.zw);
}

static inline uint4 ane_h4x2_to_u4(half4 lo, half4 hi) {
    return uint4(as_type<uint2>(lo), as_type<uint2>(hi));
}

static inline uint4 ane_bf4x2_to_u4(bfloat4 lo, bfloat4 hi) {
    return uint4(as_type<uint2>(lo), as_type<uint2>(hi));
}

static inline ushort ane_ld_u16(const device uchar* p) {
    return *(reinterpret_cast<const device ushort*>(p));
}

static inline half ane_ld_half(const device uchar* p) {
    return as_type<half>(ane_ld_u16(p));
}

static inline ushort2 ane_ld_u16x2(const device uchar* p) {
    return ushort2(*(reinterpret_cast<const device packed_ushort2*>(p)));
}

static inline uint ane_ld_u32_unaligned(const device uchar* p) {
    const ushort2 v = ane_ld_u16x2(p);
    return uint(v.x) | (uint(v.y) << 16u);
}

static inline uint ane_parity_signs(uint s7) {
    return s7 | ((metal::popcount(s7) & 1u) << 7u);
}

static inline half4 ane_iq_dequant4_signed_h4(uint g, uint s4, float scale) {
    const float4 v = float4(as_type<uchar4>(g)) * scale;
    const uint4 sm = (uint4(s4) << uint4(31u, 30u, 29u, 28u)) & uint4(0x80000000u);
    return half4(as_type<float4>(as_type<uint4>(v) ^ sm));
}

static inline void ane_iq1_dequant8_h4x2(ushort g16, float dl, float dm, device half4* dst4) {
    const uint g = uint(g16);
    const float4 c0 = float4(
        float( g        & 3u),
        float((g >> 2u) & 3u),
        float((g >> 4u) & 3u),
        float((g >> 6u) & 3u)
    );
    const float4 c1 = float4(
        float((g >>  8u) & 3u),
        float((g >> 10u) & 3u),
        float((g >> 12u) & 3u),
        float((g >> 14u) & 3u)
    );
    dst4[0] = half4((c0 + dm) * dl);
    dst4[1] = half4((c1 + dm) * dl);
}

// =============================================================================
// 1. Activation Slicing: BF16 [B, K_full] -> Contiguous FP16 [B, K_t]
//    16-byte coalesced `uint4` (8 x 16-bit) loads/stores with exact 0-ULP scalar tail.
//    Grid: (((K_t + 7) / 8 + 31) / 32, (B + 3) / 4, 1), TG: (32, 4, 1)
// =============================================================================

kernel void ane_bf16_to_fp16_tile(
    const device bfloat*     x   [[buffer(0)]],
    device half*             dst [[buffer(1)]],
    constant AneSliceXParams& p  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 8u;
    if (row >= p.B || col >= p.K_t) {
        return;
    }
    const ulong dst_off = ulong(row) * ulong(p.K_t) + ulong(col);
    const uint src_col  = p.k0 + col;

    if (col + 8u <= p.K_t && ((p.K_t & 7u) == 0u)) {
        device uint4* dst16 = reinterpret_cast<device uint4*>(dst + dst_off);
        if (src_col + 8u <= p.K_full && ((p.K_full & 7u) == 0u) && ((p.k0 & 7u) == 0u)) {
            const ulong src_off = ulong(row) * ulong(p.K_full) + ulong(src_col);
            const uint4 raw = *(reinterpret_cast<const device uint4*>(x + src_off));
            float4 v0, v1;
            ane_u4_to_bf8_f4x2(raw, v0, v1);
            *dst16 = ane_h4x2_to_u4(ane_f4_to_clamped_h4(v0), ane_f4_to_clamped_h4(v1));
        } else if (src_col >= p.K_full) {
            *dst16 = uint4(0u);
        } else {
            const device bfloat* x_row = x + ulong(row) * ulong(p.K_full);
            float4 v0 = float4(0.0f);
            float4 v1 = float4(0.0f);
            if (src_col + 0u < p.K_full) v0.x = float(x_row[src_col + 0u]);
            if (src_col + 1u < p.K_full) v0.y = float(x_row[src_col + 1u]);
            if (src_col + 2u < p.K_full) v0.z = float(x_row[src_col + 2u]);
            if (src_col + 3u < p.K_full) v0.w = float(x_row[src_col + 3u]);
            if (src_col + 4u < p.K_full) v1.x = float(x_row[src_col + 4u]);
            if (src_col + 5u < p.K_full) v1.y = float(x_row[src_col + 5u]);
            if (src_col + 6u < p.K_full) v1.z = float(x_row[src_col + 6u]);
            if (src_col + 7u < p.K_full) v1.w = float(x_row[src_col + 7u]);
            *dst16 = ane_h4x2_to_u4(ane_f4_to_clamped_h4(v0), ane_f4_to_clamped_h4(v1));
        }
        return;
    }

    const device bfloat* x_row = x + ulong(row) * ulong(p.K_full);
    for (uint i = 0u; i < 8u && (col + i) < p.K_t; ++i) {
        const uint sc = src_col + i;
        const float val = (sc < p.K_full) ? float(x_row[sc]) : 0.0f;
        dst[dst_off + i] = half(metal::clamp(val, -65504.0f, 65504.0f));
    }
}

// =============================================================================
// 2. Output Accumulation: FP16 [B, N_t] -> BF16 [B, N_full] / FP32
//    16-byte coalesced `uint4` (8 x 16-bit) loads/stores with exact 0-ULP scalar tail.
//    Grid: (((valid_n + 7) / 8 + 31) / 32, (B + 3) / 4, 1), TG: (32, 4, 1)
// =============================================================================

kernel void ane_accum_fp16_to_bf16(
    const device half*      src [[buffer(0)]],
    device bfloat*          dst [[buffer(1)]],
    constant AneAccumParams& p  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 8u;
    if (row >= p.B || col >= p.valid_n) {
        return;
    }
    const ulong src_off = ulong(row) * ulong(p.N_t) + ulong(col);
    const ulong dst_off = ulong(row) * ulong(p.N_full) + ulong(p.n0 + col);

    if (col + 8u <= p.valid_n && ((p.N_t & 7u) == 0u) && ((p.N_full & 7u) == 0u) && ((p.n0 & 7u) == 0u)) {
        half4 h0, h1;
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src + src_off)), h0, h1);
        float4 acc0 = float4(h0);
        float4 acc1 = float4(h1);
        device uint4* d16 = reinterpret_cast<device uint4*>(dst + dst_off);
        if (p.add_mode != 0u) {
            float4 prev0, prev1;
            ane_u4_to_bf8_f4x2(*d16, prev0, prev1);
            acc0 += prev0;
            acc1 += prev1;
        }
        *d16 = ane_bf4x2_to_u4(ane_f4_to_bf4(acc0), ane_f4_to_bf4(acc1));
        return;
    }

    for (uint i = 0u; i < 8u && (col + i) < p.valid_n; ++i) {
        float acc = float(src[src_off + i]);
        if (p.add_mode != 0u) {
            acc += float(dst[dst_off + i]);
        }
        dst[dst_off + i] = bfloat(acc);
    }
}

kernel void ane_accum_fp16_2tile_to_bf16(
    const device half*      src0 [[buffer(0)]],
    const device half*      src1 [[buffer(1)]],
    device bfloat*          dst  [[buffer(2)]],
    constant AneAccumParams& p   [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 8u;
    if (row >= p.B || col >= p.valid_n) {
        return;
    }
    const ulong src_off = ulong(row) * ulong(p.N_t) + ulong(col);
    const ulong dst_off = ulong(row) * ulong(p.N_full) + ulong(p.n0 + col);

    if (col + 8u <= p.valid_n && ((p.N_t & 7u) == 0u) && ((p.N_full & 7u) == 0u) && ((p.n0 & 7u) == 0u)) {
        half4 a0, a1, b0, b1;
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src0 + src_off)), a0, a1);
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src1 + src_off)), b0, b1);
        float4 acc0 = float4(a0) + float4(b0);
        float4 acc1 = float4(a1) + float4(b1);
        device uint4* d16 = reinterpret_cast<device uint4*>(dst + dst_off);
        if (p.add_mode != 0u) {
            float4 prev0, prev1;
            ane_u4_to_bf8_f4x2(*d16, prev0, prev1);
            acc0 += prev0;
            acc1 += prev1;
        }
        *d16 = ane_bf4x2_to_u4(ane_f4_to_bf4(acc0), ane_f4_to_bf4(acc1));
        return;
    }

    for (uint i = 0u; i < 8u && (col + i) < p.valid_n; ++i) {
        float acc = float(src0[src_off + i]) + float(src1[src_off + i]);
        if (p.add_mode != 0u) {
            acc += float(dst[dst_off + i]);
        }
        dst[dst_off + i] = bfloat(acc);
    }
}

kernel void ane_accum_fp16_4tile_to_bf16(
    const device half*      src0 [[buffer(0)]],
    const device half*      src1 [[buffer(1)]],
    const device half*      src2 [[buffer(2)]],
    const device half*      src3 [[buffer(3)]],
    device bfloat*          dst  [[buffer(4)]],
    constant AneAccumParams& p   [[buffer(5)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 8u;
    if (row >= p.B || col >= p.valid_n) {
        return;
    }
    const ulong src_off = ulong(row) * ulong(p.N_t) + ulong(col);
    const ulong dst_off = ulong(row) * ulong(p.N_full) + ulong(p.n0 + col);

    if (col + 8u <= p.valid_n && ((p.N_t & 7u) == 0u) && ((p.N_full & 7u) == 0u) && ((p.n0 & 7u) == 0u)) {
        half4 h0l, h0h, h1l, h1h, h2l, h2h, h3l, h3h;
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src0 + src_off)), h0l, h0h);
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src1 + src_off)), h1l, h1h);
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src2 + src_off)), h2l, h2h);
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src3 + src_off)), h3l, h3h);
        float4 acc0 = (float4(h0l) + float4(h1l)) + (float4(h2l) + float4(h3l));
        float4 acc1 = (float4(h0h) + float4(h1h)) + (float4(h2h) + float4(h3h));
        device uint4* d16 = reinterpret_cast<device uint4*>(dst + dst_off);
        if (p.add_mode != 0u) {
            float4 prev0, prev1;
            ane_u4_to_bf8_f4x2(*d16, prev0, prev1);
            acc0 += prev0;
            acc1 += prev1;
        }
        *d16 = ane_bf4x2_to_u4(ane_f4_to_bf4(acc0), ane_f4_to_bf4(acc1));
        return;
    }

    for (uint i = 0u; i < 8u && (col + i) < p.valid_n; ++i) {
        float acc = (float(src0[src_off + i]) + float(src1[src_off + i]))
                  + (float(src2[src_off + i]) + float(src3[src_off + i]));
        if (p.add_mode != 0u) {
            acc += float(dst[dst_off + i]);
        }
        dst[dst_off + i] = bfloat(acc);
    }
}

kernel void ane_accum_fp16_6tile_to_bf16(
    const device half*      src0 [[buffer(0)]],
    const device half*      src1 [[buffer(1)]],
    const device half*      src2 [[buffer(2)]],
    const device half*      src3 [[buffer(3)]],
    const device half*      src4 [[buffer(4)]],
    const device half*      src5 [[buffer(5)]],
    device bfloat*          dst  [[buffer(6)]],
    constant AneAccumParams& p   [[buffer(7)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 8u;
    if (row >= p.B || col >= p.valid_n) {
        return;
    }
    const ulong src_off = ulong(row) * ulong(p.N_t) + ulong(col);
    const ulong dst_off = ulong(row) * ulong(p.N_full) + ulong(p.n0 + col);

    if (col + 8u <= p.valid_n && ((p.N_t & 7u) == 0u) && ((p.N_full & 7u) == 0u) && ((p.n0 & 7u) == 0u)) {
        half4 h0l, h0h, h1l, h1h, h2l, h2h, h3l, h3h, h4l, h4h, h5l, h5h;
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src0 + src_off)), h0l, h0h);
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src1 + src_off)), h1l, h1h);
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src2 + src_off)), h2l, h2h);
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src3 + src_off)), h3l, h3h);
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src4 + src_off)), h4l, h4h);
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src5 + src_off)), h5l, h5h);
        float4 acc0 = (float4(h0l) + float4(h1l))
                    + (float4(h2l) + float4(h3l))
                    + (float4(h4l) + float4(h5l));
        float4 acc1 = (float4(h0h) + float4(h1h))
                    + (float4(h2h) + float4(h3h))
                    + (float4(h4h) + float4(h5h));
        device uint4* d16 = reinterpret_cast<device uint4*>(dst + dst_off);
        if (p.add_mode != 0u) {
            float4 prev0, prev1;
            ane_u4_to_bf8_f4x2(*d16, prev0, prev1);
            acc0 += prev0;
            acc1 += prev1;
        }
        *d16 = ane_bf4x2_to_u4(ane_f4_to_bf4(acc0), ane_f4_to_bf4(acc1));
        return;
    }

    for (uint i = 0u; i < 8u && (col + i) < p.valid_n; ++i) {
        float acc = (float(src0[src_off + i]) + float(src1[src_off + i]))
                  + (float(src2[src_off + i]) + float(src3[src_off + i]))
                  + (float(src4[src_off + i]) + float(src5[src_off + i]));
        if (p.add_mode != 0u) {
            acc += float(dst[dst_off + i]);
        }
        dst[dst_off + i] = bfloat(acc);
    }
}

kernel void ane_accum_fp16_to_f32(
    const device half*      src [[buffer(0)]],
    device float*           dst [[buffer(1)]],
    constant AneAccumParams& p  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 8u;
    if (row >= p.B || col >= p.valid_n) {
        return;
    }
    const ulong src_off = ulong(row) * ulong(p.N_t) + ulong(col);
    const ulong dst_off = ulong(row) * ulong(p.N_full) + ulong(p.n0 + col);

    if (col + 8u <= p.valid_n && ((p.N_t & 7u) == 0u) && ((p.N_full & 3u) == 0u) && ((p.n0 & 3u) == 0u)) {
        half4 h0, h1;
        ane_u4_to_h4x2(*(reinterpret_cast<const device uint4*>(src + src_off)), h0, h1);
        float4 acc0 = float4(h0);
        float4 acc1 = float4(h1);
        device float4* d4 = reinterpret_cast<device float4*>(dst + dst_off);
        if (p.add_mode != 0u) {
            acc0 += d4[0];
            acc1 += d4[1];
        }
        d4[0] = acc0;
        d4[1] = acc1;
        return;
    }

    for (uint i = 0u; i < 8u && (col + i) < p.valid_n; ++i) {
        float acc = float(src[src_off + i]);
        if (p.add_mode != 0u) {
            acc += dst[dst_off + i];
        }
        dst[dst_off + i] = acc;
    }
}

kernel void ane_f32_to_bf16_tile(
    const device float*     src [[buffer(0)]],
    device bfloat*          dst [[buffer(1)]],
    constant AneAccumParams& p  [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint row = gid.y;
    const uint col = gid.x * 8u;
    if (row >= p.B || col >= p.valid_n) {
        return;
    }
    const ulong src_off = ulong(row) * ulong(p.N_t) + ulong(col);
    const ulong dst_off = ulong(row) * ulong(p.N_full) + ulong(p.n0 + col);

    if (col + 8u <= p.valid_n && ((p.N_t & 3u) == 0u) && ((p.N_full & 7u) == 0u) && ((p.n0 & 7u) == 0u)) {
        const device float4* s4 = reinterpret_cast<const device float4*>(src + src_off);
        float4 acc0 = s4[0];
        float4 acc1 = s4[1];
        device uint4* d16 = reinterpret_cast<device uint4*>(dst + dst_off);
        if (p.add_mode != 0u) {
            float4 prev0, prev1;
            ane_u4_to_bf8_f4x2(*d16, prev0, prev1);
            acc0 += prev0;
            acc1 += prev1;
        }
        *d16 = ane_bf4x2_to_u4(ane_f4_to_bf4(acc0), ane_f4_to_bf4(acc1));
        return;
    }

    for (uint i = 0u; i < 8u && (col + i) < p.valid_n; ++i) {
        float acc = src[src_off + i];
        if (p.add_mode != 0u) {
            acc += float(dst[dst_off + i]);
        }
        dst[dst_off + i] = bfloat(acc);
    }
}

// =============================================================================
// 3. Pack-of-Pups Symmetric Q8 Dequant Tile -> Contiguous FP16 [N_t, K_t]
//    Format: (int(q) - 127) * float(scale), group_size = 128.
//    Requires k0 % 128 == 0, K_t % 128 == 0, K_full % 128 == 0.
//    Each thread processes 1 uint4 = 16 Q8 weights -> 4 x half4 coalesced store.
//    Grid: ((K_t / 16 + 31) / 32, (N_t + 3) / 4, 1), TG: (32, 4, 1)
// =============================================================================

kernel void ane_dequant_q8_tile_to_fp16(
    const device uchar*           w_u8       [[buffer(0)]],
    const device half*            scales_f16 [[buffer(1)]],
    device half*                  dst_fp16   [[buffer(2)]],
    constant AneDequantTileParams& p         [[buffer(3)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint r        = gid.y;
    const uint col_base = gid.x * 16u;
    if (r >= p.N_t || col_base >= p.K_t) {
        return;
    }
    const ulong dst_off = ulong(r) * ulong(p.K_t) + ulong(col_base);
    device half4* dst4  = reinterpret_cast<device half4*>(dst_fp16 + dst_off);

    const uint src_row = p.row0 + r;
    const uint src_col = p.k0 + col_base;
    if (src_row >= p.M_full || src_col >= p.K_full) {
        dst4[0] = half4(0.0h);
        dst4[1] = half4(0.0h);
        dst4[2] = half4(0.0h);
        dst4[3] = half4(0.0h);
        return;
    }

    const ulong row_u4   = ulong(p.K_full >> 4u);
    const ulong n_groups = ulong(p.K_full >> 7u);
    const uint  g_col    = src_col >> 7u;
    const float sc       = float(scales_f16[ulong(src_row) * n_groups + ulong(g_col)]);

    const device uint4* q4 = reinterpret_cast<const device uint4*>(w_u8)
        + ulong(src_row) * row_u4 + ulong(src_col >> 4u);
    const uint4 qv = *q4;

    dst4[0] = half4((float4(as_type<uchar4>(qv.x)) - 127.0f) * sc);
    dst4[1] = half4((float4(as_type<uchar4>(qv.y)) - 127.0f) * sc);
    dst4[2] = half4((float4(as_type<uchar4>(qv.z)) - 127.0f) * sc);
    dst4[3] = half4((float4(as_type<uchar4>(qv.w)) - 127.0f) * sc);
}

// =============================================================================
// 4. GGML Q4_K Dequant Tile -> Contiguous FP16 [N_t, K_t]
//    Format: block_q4_K (144 B = 9 x uint4 / 256 weights).
//    Requires k0 % 256 == 0, K_t % 256 == 0, K_full % 256 == 0.
//    8 threads per superblock (each thread unpacks 16 lo + 16 hi weights).
//    Grid: (((K_t >> 8) * 8 + 31) / 32, (N_t + 3) / 4, 1), TG: (32, 4, 1)
// =============================================================================

kernel void ane_dequant_q4k_tile_to_fp16(
    const device uchar*            w_q4k    [[buffer(0)]],
    device half*                   dst_fp16 [[buffer(1)]],
    constant AneDequantTileParams& p        [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint r         = gid.y;
    const uint n_sb_tile = p.K_t >> 8u;
    const uint sb_tile   = gid.x >> 3u;
    const uint t8        = gid.x & 7u;
    if (r >= p.N_t || sb_tile >= n_sb_tile) {
        return;
    }

    const uint j = t8 >> 1u; // 0..3 (chunk of 64 weights)
    const uint h = t8 & 1u;  // 0..1 (16 lo + 16 hi weights)
    const ulong dst_row_off = ulong(r) * ulong(p.K_t) + ulong(sb_tile) * 256ul + ulong(j) * 64ul + ulong(h) * 16ul;
    device half4* dst_lo = reinterpret_cast<device half4*>(dst_fp16 + dst_row_off);
    device half4* dst_hi = reinterpret_cast<device half4*>(dst_fp16 + dst_row_off + 32ul);

    const uint src_row   = p.row0 + r;
    const uint n_sb_full = p.K_full >> 8u;
    const uint sb_src    = (p.k0 >> 8u) + sb_tile;
    if (src_row >= p.M_full || sb_src >= n_sb_full) {
        dst_lo[0] = half4(0.0h);
        dst_lo[1] = half4(0.0h);
        dst_lo[2] = half4(0.0h);
        dst_lo[3] = half4(0.0h);
        dst_hi[0] = half4(0.0h);
        dst_hi[1] = half4(0.0h);
        dst_hi[2] = half4(0.0h);
        dst_hi[3] = half4(0.0h);
        return;
    }

    const ulong row_u4 = ulong(n_sb_full) * 9ul;
    const device uint4* blk4 = reinterpret_cast<const device uint4*>(w_q4k)
        + ulong(src_row) * row_u4 + ulong(sb_src) * 9ul;
    const uint4 hdr = blk4[0];
    const uint4 qv  = blk4[1u + t8];

    const half2 dm   = as_type<half2>(hdr.x);
    const float d    = float(dm.x);
    const float dmin = float(dm.y);
    const uint  s0   = hdr.y;
    const uint  s1   = hdr.z;
    const uint  s2   = hdr.w;
    const uint  sc_w = (j >= 2u)
        ? ((s2 & 0x0F0F0F0Fu) | ((s0 & 0xC0C0C0C0u) >> 2u))
        : (s0 & 0x3F3F3F3Fu);
    const uint  m_w  = (j >= 2u)
        ? (((s2 >> 4u) & 0x0F0F0F0Fu) | ((s1 & 0xC0C0C0C0u) >> 2u))
        : (s1 & 0x3F3F3F3Fu);
    const uint  sh   = (j & 1u) * 16u;

    const float4 d_lo = float4(d * float((sc_w >> sh) & 0xFFu));
    const float4 m_lo = float4(-dmin * float((m_w >> sh) & 0xFFu));
    const float4 d_hi = float4(d * float((sc_w >> (sh + 8u)) & 0xFFu));
    const float4 m_hi = float4(-dmin * float((m_w >> (sh + 8u)) & 0xFFu));

    const uint qw[4] = { qv.x, qv.y, qv.z, qv.w };
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uchar4 b = as_type<uchar4>(qw[g]);
        dst_lo[g] = half4(metal::fma(float4(b & uchar4(0x0Fu)), d_lo, m_lo));
        dst_hi[g] = half4(metal::fma(float4(b >> uchar4(4u)),   d_hi, m_hi));
    }
}

// =============================================================================
// 5. GGML Ora-2.5bpw Superblock Dequant Tiles -> Contiguous FP16 [N_t, K_t]
//    Covers ALL 9 formats: Q5_K, IQ4_XS, IQ3_S, IQ3_XXS, IQ2_S, IQ2_XS,
//    IQ2_XXS, IQ1_M, Q6_K.
//    Requires k0 % 256 == 0, K_t % 256 == 0, K_full % 256 == 0.
//    16 threads per superblock (l16 = 0..15 -> 16 contiguous weights = 4 x half4).
//    Grid: (((K_t >> 8) * 16 + 31) / 32, (N_t + 3) / 4, 1), TG: (32, 4, 1)
// =============================================================================

template <uint FMT>
static inline void ane_dequant_iq_tile_impl(
    const device uchar*            w_iq,
    const device AneIqTables*      tbl,
    device half*                   dst_fp16,
    constant AneDequantTileParams& p,
    uint2                          gid)
{
    const uint r         = gid.y;
    const uint n_sb_tile = p.K_t >> 8u;
    const uint sb_tile   = gid.x >> 4u;
    const uint l16       = gid.x & 15u;
    if (r >= p.N_t || sb_tile >= n_sb_tile) {
        return;
    }

    const ulong dst_off = ulong(r) * ulong(p.K_t) + ulong(sb_tile) * 256ul + ulong(l16) * 16ul;
    device half4* dst4  = reinterpret_cast<device half4*>(dst_fp16 + dst_off);

    const uint src_row   = p.row0 + r;
    const uint n_sb_full = p.K_full >> 8u;
    const uint sb_src    = (p.k0 >> 8u) + sb_tile;
    if (src_row >= p.M_full || sb_src >= n_sb_full) {
        dst4[0] = half4(0.0h);
        dst4[1] = half4(0.0h);
        dst4[2] = half4(0.0h);
        dst4[3] = half4(0.0h);
        return;
    }

    const ulong blk_b = ulong(ane_iq_block_bytes(FMT));
    const ulong row_b = ulong(n_sb_full) * blk_b;
    const device uchar* blk = w_iq + ulong(src_row) * row_b + ulong(sb_src) * blk_b;

    const uint sub_l = l16 >> 1u; // 0..7 (32-weight sub-block)
    const uint hlf   = l16 & 1u;  // 0..1 (lower/upper 16 weights)

    if (FMT == ANE_IQ_FMT_Q5K) {
        (void)tbl;
        const half2 dm   = *(reinterpret_cast<const device half2*>(blk));
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        uint sc, mn;
        if (sub_l < 4u) {
            sc = uint(blk[4u + sub_l]) & 63u;
            mn = uint(blk[8u + sub_l]) & 63u;
        } else {
            sc = (uint(blk[8u + sub_l]) & 0x0Fu) | ((uint(blk[sub_l]) >> 6u) << 4u);
            mn = (uint(blk[8u + sub_l]) >> 4u)   | ((uint(blk[4u + sub_l]) >> 6u) << 4u);
        }
        const float4 dl = float4(d * float(sc));
        const float4 ml = float4(-dmin * float(mn));
        const uint j     = sub_l >> 1u;
        const uint ql_sh = (sub_l & 1u) * 4u;
        const uint off   = hlf * 16u;
        const device uchar* qh_p = blk + 16u + off;
        const device uchar* ql_p = blk + 48u + j * 32u + off;

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint ql = ane_ld_u32_unaligned(ql_p + g * 4u);
            const uint qh = ane_ld_u32_unaligned(qh_p + g * 4u);
            const uint q  = ((ql >> ql_sh) & 0x0F0F0F0Fu) | (((qh >> sub_l) & 0x01010101u) << 4u);
            dst4[g] = half4(metal::fma(float4(as_type<uchar4>(q)), dl, ml));
        }
        return;
    }

    if (FMT == ANE_IQ_FMT_IQ4XS) {
        (void)tbl;
        const float d = float(ane_ld_half(blk + 0u));
        const uint scales_h = uint(ane_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (sub_l >> 1u)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu)
                      | (((scales_h >> (sub_l * 2u)) & 3u) << 4u);
        const float dl = d * float(int(ls) - 32);
        const uint sh  = hlf * 4u;
        const device uchar* qs_p = blk + 8u + sub_l * 16u;

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint qv = ane_ld_u32_unaligned(qs_p + g * 4u);
            const uchar4 qb = as_type<uchar4>((qv >> sh) & 0x0F0F0F0Fu);
            const float4 wf = float4(
                ane_kvalues_iq4nl_f[qb.x],
                ane_kvalues_iq4nl_f[qb.y],
                ane_kvalues_iq4nl_f[qb.z],
                ane_kvalues_iq4nl_f[qb.w]
            ) * dl;
            dst4[g] = half4(wf);
        }
        return;
    }

    if (FMT == ANE_IQ_FMT_IQ3S) {
        const float d = float(ane_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[106u + (sub_l >> 1u)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu;
        const float db = d * float(1u + 2u * sc_nib);
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort2 qs = ane_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const ushort sg  = ane_ld_u16(blk + 74u + sub_l * 4u + hlf * 2u);

        const uint g0 = tbl->iq3s_grid[(qs.x & 0xFFu) | ((qh_b & 1u) << 8u)];
        const uint g1 = tbl->iq3s_grid[(qs.x >> 8u)   | (((qh_b >> 1u) & 1u) << 8u)];
        const uint g2 = tbl->iq3s_grid[(qs.y & 0xFFu) | (((qh_b >> 2u) & 1u) << 8u)];
        const uint g3 = tbl->iq3s_grid[(qs.y >> 8u)   | (((qh_b >> 3u) & 1u) << 8u)];
        const uint s0 = uint(sg & 0xFFu);
        const uint s1 = uint(sg >> 8u);
        dst4[0] = ane_iq_dequant4_signed_h4(g0, s0,       db);
        dst4[1] = ane_iq_dequant4_signed_h4(g1, s0 >> 4u, db);
        dst4[2] = ane_iq_dequant4_signed_h4(g2, s1,       db);
        dst4[3] = ane_iq_dequant4_signed_h4(g3, s1 >> 4u, db);
        return;
    }

    if (FMT == ANE_IQ_FMT_IQ3XXS) {
        const float d = float(ane_ld_half(blk + 0u));
        const uint aux32 = ane_ld_u32_unaligned(blk + 66u + sub_l * 4u);
        const float db = d * (0.5f + float(aux32 >> 28u)) * 0.5f;
        const ushort2 qs = ane_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const uint ash = hlf * 14u;

        const uint g0 = tbl->iq3xxs_grid[qs.x & 0xFFu];
        const uint g1 = tbl->iq3xxs_grid[qs.x >> 8u];
        const uint g2 = tbl->iq3xxs_grid[qs.y & 0xFFu];
        const uint g3 = tbl->iq3xxs_grid[qs.y >> 8u];
        const uint s0 = ane_parity_signs((aux32 >> ash) & 127u);
        const uint s1 = ane_parity_signs((aux32 >> (ash + 7u)) & 127u);
        dst4[0] = ane_iq_dequant4_signed_h4(g0, s0,       db);
        dst4[1] = ane_iq_dequant4_signed_h4(g1, s0 >> 4u, db);
        dst4[2] = ane_iq_dequant4_signed_h4(g2, s1,       db);
        dst4[3] = ane_iq_dequant4_signed_h4(g3, s1 >> 4u, db);
        return;
    }

    if (FMT == ANE_IQ_FMT_IQ2S) {
        const float d = float(ane_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[74u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl = d * (0.5f + float(sc_nib)) * 0.25f;
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort qs = ane_ld_u16(blk + 2u + sub_l * 4u + hlf * 2u);
        const ushort sg = ane_ld_u16(blk + 34u + sub_l * 4u + hlf * 2u);

        const uint2 g0 = tbl->iq2s_grid[(qs & 0xFFu) | ((qh_b & 3u) << 8u)];
        const uint2 g1 = tbl->iq2s_grid[(qs >> 8u)   | (((qh_b >> 2u) & 3u) << 8u)];
        const uint s0 = uint(sg & 0xFFu);
        const uint s1 = uint(sg >> 8u);
        dst4[0] = ane_iq_dequant4_signed_h4(g0.x, s0,       dl);
        dst4[1] = ane_iq_dequant4_signed_h4(g0.y, s0 >> 4u, dl);
        dst4[2] = ane_iq_dequant4_signed_h4(g1.x, s1,       dl);
        dst4[3] = ane_iq_dequant4_signed_h4(g1.y, s1 >> 4u, dl);
        return;
    }

    if (FMT == ANE_IQ_FMT_IQ2XS) {
        const float d = float(ane_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[66u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl = d * (0.5f + float(sc_nib)) * 0.25f;
        const ushort2 qs = ane_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);

        const uint2 g0 = tbl->iq2xs_grid[qs.x & 511u];
        const uint2 g1 = tbl->iq2xs_grid[qs.y & 511u];
        const uint s0 = ane_parity_signs(uint(qs.x) >> 9u);
        const uint s1 = ane_parity_signs(uint(qs.y) >> 9u);
        dst4[0] = ane_iq_dequant4_signed_h4(g0.x, s0,       dl);
        dst4[1] = ane_iq_dequant4_signed_h4(g0.y, s0 >> 4u, dl);
        dst4[2] = ane_iq_dequant4_signed_h4(g1.x, s1,       dl);
        dst4[3] = ane_iq_dequant4_signed_h4(g1.y, s1 >> 4u, dl);
        return;
    }

    if (FMT == ANE_IQ_FMT_IQ2XXS) {
        const float d = float(ane_ld_half(blk + 0u));
        const device uchar* p8 = blk + 2u + sub_l * 8u;
        const uint aux1 = ane_ld_u32_unaligned(p8 + 4u);
        const float db = d * (0.5f + float(aux1 >> 28u)) * 0.25f;
        const ushort q2 = ane_ld_u16(p8 + hlf * 2u);
        const uint ash = hlf * 14u;

        const uint2 g0 = tbl->iq2xxs_grid[q2 & 0xFFu];
        const uint2 g1 = tbl->iq2xxs_grid[q2 >> 8u];
        const uint s0 = ane_parity_signs((aux1 >> ash) & 127u);
        const uint s1 = ane_parity_signs((aux1 >> (ash + 7u)) & 127u);
        dst4[0] = ane_iq_dequant4_signed_h4(g0.x, s0,       db);
        dst4[1] = ane_iq_dequant4_signed_h4(g0.y, s0 >> 4u, db);
        dst4[2] = ane_iq_dequant4_signed_h4(g1.x, s1,       db);
        dst4[3] = ane_iq_dequant4_signed_h4(g1.y, s1 >> 4u, db);
        return;
    }

    if (FMT == ANE_IQ_FMT_IQ1M) {
        const ushort sc0 = ane_ld_u16(blk + 48u);
        const ushort sc1 = ane_ld_u16(blk + 50u);
        const ushort sc2 = ane_ld_u16(blk + 52u);
        const ushort sc3 = ane_ld_u16(blk + 54u);
        const ushort d_u16 = ushort((sc0 >> 12u)
                                  | ((sc1 >> 8u) & 0x00F0u)
                                  | ((sc2 >> 4u) & 0x0F00u)
                                  | (sc3 & 0xF000u));
        const float d = float(as_type<half>(d_u16));
        const uint sc_pair = uint(ane_ld_u16(blk + 48u + (sub_l >> 1u) * 2u));
        const uint sh = (sub_l & 1u) * 6u + hlf * 3u;
        const float dl = d * float(2u * ((sc_pair >> sh) & 7u) + 1u);

        const ushort qs2 = ane_ld_u16(blk + sub_l * 4u + hlf * 2u);
        const uint qh    = uint(blk[32u + sub_l * 2u + hlf]);
        const uint idx0  = (uint(qs2) & 0xFFu) | ((qh << 8u) & 0x700u);
        const uint idx1  = (uint(qs2) >> 8u)   | ((qh << 4u) & 0x700u);
        const ushort g0  = tbl->iq1s_grid[idx0];
        const ushort g1  = tbl->iq1s_grid[idx1];
        const float dm0  = ((qh & 0x08u) != 0u) ? -1.125f : -0.875f;
        const float dm1  = ((qh & 0x80u) != 0u) ? -1.125f : -0.875f;

        ane_iq1_dequant8_h4x2(g0, dl, dm0, dst4 + 0u);
        ane_iq1_dequant8_h4x2(g1, dl, dm1, dst4 + 2u);
        return;
    }

    if (FMT == ANE_IQ_FMT_IQ1S) {
        const float d   = float(ane_ld_half(blk + 0u));
        const uint qh_w = uint(ane_ld_u16(blk + 34u + sub_l * 2u));
        const float dl  = d * float(2u * ((qh_w >> 12u) & 7u) + 1u);
        const float dm  = ((qh_w & 0x8000u) != 0u) ? -1.125f : -0.875f;

        const ushort qs2 = ane_ld_u16(blk + 2u + sub_l * 4u + hlf * 2u);
        const uint l0    = hlf * 2u;
        const uint l1    = l0 + 1u;
        const uint idx0  = (uint(qs2) & 0xFFu) | (((qh_w >> (3u * l0)) & 7u) << 8u);
        const uint idx1  = (uint(qs2) >> 8u)   | (((qh_w >> (3u * l1)) & 7u) << 8u);
        const ushort g0  = tbl->iq1s_grid[idx0];
        const ushort g1  = tbl->iq1s_grid[idx1];

        ane_iq1_dequant8_h4x2(g0, dl, dm, dst4 + 0u);
        ane_iq1_dequant8_h4x2(g1, dl, dm, dst4 + 2u);
        return;
    }

    // ANE_IQ_FMT_Q6K (210 B)
    {
        (void)tbl;
        const float d = float(ane_ld_half(blk + 208u));
        const uint half_idx = sub_l >> 2u;
        const uint quad     = sub_l & 3u;
        const uint off      = hlf * 16u;
        const device uchar* ql = blk + half_idx * 64u + (quad & 1u) * 32u + off;
        const device uchar* qh = blk + 128u + half_idx * 32u + off;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
        const uint ql_sh = (quad >> 1u) * 4u;
        const uint qh_sh = quad * 2u;
        const float dl   = d * float(sc[quad * 2u + hlf]);

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint b0 = g * 4u;
            const uint q = ((ane_ld_u32_unaligned(ql + b0) >> ql_sh) & 0x0F0F0F0Fu)
                         | (((ane_ld_u32_unaligned(qh + b0) >> qh_sh) & 0x03030303u) << 4u);
            dst4[g] = half4((float4(as_type<uchar4>(q)) - 32.0f) * dl);
        }
    }
}

#define DEFINE_ANE_IQ_DEQUANT_KERNEL(NAME, FMT)                         \
kernel void ane_dequant_##NAME##_tile_to_fp16(                          \
    const device uchar*            w_iq     [[buffer(0)]],              \
    const device AneIqTables*      tbl      [[buffer(1)]],              \
    device half*                   dst_fp16 [[buffer(2)]],              \
    constant AneDequantTileParams& p        [[buffer(3)]],              \
    uint2 gid [[thread_position_in_grid]])                              \
{                                                                       \
    ane_dequant_iq_tile_impl<FMT>(w_iq, tbl, dst_fp16, p, gid);         \
}

DEFINE_ANE_IQ_DEQUANT_KERNEL(q5k,    ANE_IQ_FMT_Q5K)
DEFINE_ANE_IQ_DEQUANT_KERNEL(iq4xs,  ANE_IQ_FMT_IQ4XS)
DEFINE_ANE_IQ_DEQUANT_KERNEL(iq3s,   ANE_IQ_FMT_IQ3S)
DEFINE_ANE_IQ_DEQUANT_KERNEL(iq3xxs, ANE_IQ_FMT_IQ3XXS)
DEFINE_ANE_IQ_DEQUANT_KERNEL(iq2s,   ANE_IQ_FMT_IQ2S)
DEFINE_ANE_IQ_DEQUANT_KERNEL(iq2xs,  ANE_IQ_FMT_IQ2XS)
DEFINE_ANE_IQ_DEQUANT_KERNEL(iq2xxs, ANE_IQ_FMT_IQ2XXS)
DEFINE_ANE_IQ_DEQUANT_KERNEL(iq1m,   ANE_IQ_FMT_IQ1M)
DEFINE_ANE_IQ_DEQUANT_KERNEL(iq1s,   ANE_IQ_FMT_IQ1S)
DEFINE_ANE_IQ_DEQUANT_KERNEL(q6k,    ANE_IQ_FMT_Q6K)

// =============================================================================
// 6. GGML Small-Block & BF16 Tile Dequantizers -> Contiguous FP16 [N_t, K_t]
//    Covers Q8_0 (34B/32w), IQ4_NL (18B/32w), Q2_0 (18B/64w), and BF16.
// =============================================================================

// Q8_0 (type 8, 34 B / 32 weights): 1 thread per 32-weight block -> 8 x half4
// Grid: (((K_t >> 5) + 31) / 32, (N_t + 3) / 4, 1), TG: (32, 4, 1)
kernel void ane_dequant_q8_0_tile_to_fp16(
    const device uchar*            w_q8_0   [[buffer(0)]],
    device half*                   dst_fp16 [[buffer(1)]],
    constant AneDequantTileParams& p        [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint r        = gid.y;
    const uint blk_tile = gid.x;
    const uint n_b_tile = p.K_t >> 5u;
    if (r >= p.N_t || blk_tile >= n_b_tile) {
        return;
    }
    const ulong dst_off = ulong(r) * ulong(p.K_t) + ulong(blk_tile) * 32ul;
    device half4* dst4  = reinterpret_cast<device half4*>(dst_fp16 + dst_off);

    const uint src_row  = p.row0 + r;
    const uint n_b_full = p.K_full >> 5u;
    const uint blk_src  = (p.k0 >> 5u) + blk_tile;
    if (src_row >= p.M_full || blk_src >= n_b_full) {
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) { dst4[g] = half4(0.0h); }
        return;
    }

    const device uchar* blk = w_q8_0 + ulong(src_row) * ulong(n_b_full) * 34ul + ulong(blk_src) * 34ul;
    const float d = float(ane_ld_half(blk));
    const device char* qs = reinterpret_cast<const device char*>(blk + 2u);
    #pragma unroll
    for (uint g = 0u; g < 8u; ++g) {
        const uint b0 = g * 4u;
        dst4[g] = half4(float4(float(qs[b0]), float(qs[b0 + 1u]), float(qs[b0 + 2u]), float(qs[b0 + 3u])) * d);
    }
}

// IQ4_NL (type 20, 18 B / 32 weights): 1 thread per 32-weight block -> 8 x half4
// Grid: (((K_t >> 5) + 31) / 32, (N_t + 3) / 4, 1), TG: (32, 4, 1)
kernel void ane_dequant_iq4nl_tile_to_fp16(
    const device uchar*            w_iq4nl  [[buffer(0)]],
    device half*                   dst_fp16 [[buffer(1)]],
    constant AneDequantTileParams& p        [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint r        = gid.y;
    const uint blk_tile = gid.x;
    const uint n_b_tile = p.K_t >> 5u;
    if (r >= p.N_t || blk_tile >= n_b_tile) {
        return;
    }
    const ulong dst_off = ulong(r) * ulong(p.K_t) + ulong(blk_tile) * 32ul;
    device half4* dst4  = reinterpret_cast<device half4*>(dst_fp16 + dst_off);

    const uint src_row  = p.row0 + r;
    const uint n_b_full = p.K_full >> 5u;
    const uint blk_src  = (p.k0 >> 5u) + blk_tile;
    if (src_row >= p.M_full || blk_src >= n_b_full) {
        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) { dst4[g] = half4(0.0h); }
        return;
    }

    const device uchar* blk = w_iq4nl + ulong(src_row) * ulong(n_b_full) * 18ul + ulong(blk_src) * 18ul;
    const float d = float(ane_ld_half(blk));
    const device uchar* qs = blk + 2u;
    #pragma unroll
    for (uint g = 0u; g < 4u; ++g) {
        const uint qv = ane_ld_u32_unaligned(qs + g * 4u);
        const uchar4 lo = as_type<uchar4>(qv & 0x0F0F0F0Fu);
        const uchar4 hi = as_type<uchar4>((qv >> 4u) & 0x0F0F0F0Fu);
        dst4[g] = half4(float4(
            ane_kvalues_iq4nl_f[lo.x], ane_kvalues_iq4nl_f[lo.y],
            ane_kvalues_iq4nl_f[lo.z], ane_kvalues_iq4nl_f[lo.w]) * d);
        dst4[4u + g] = half4(float4(
            ane_kvalues_iq4nl_f[hi.x], ane_kvalues_iq4nl_f[hi.y],
            ane_kvalues_iq4nl_f[hi.z], ane_kvalues_iq4nl_f[hi.w]) * d);
    }
}

// Q2_0 (type 42, 18 B / 64 weights): 1 thread per 64-weight block -> 16 x half4
// Grid: (((K_t >> 6) + 31) / 32, (N_t + 3) / 4, 1), TG: (32, 4, 1)
kernel void ane_dequant_q2_0_tile_to_fp16(
    const device uchar*            w_q2_0   [[buffer(0)]],
    device half*                   dst_fp16 [[buffer(1)]],
    constant AneDequantTileParams& p        [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint r        = gid.y;
    const uint blk_tile = gid.x;
    const uint n_b_tile = p.K_t >> 6u;
    if (r >= p.N_t || blk_tile >= n_b_tile) {
        return;
    }
    const ulong dst_off = ulong(r) * ulong(p.K_t) + ulong(blk_tile) * 64ul;
    device half4* dst4  = reinterpret_cast<device half4*>(dst_fp16 + dst_off);

    const uint src_row  = p.row0 + r;
    const uint n_b_full = p.K_full >> 6u;
    const uint blk_src  = (p.k0 >> 6u) + blk_tile;
    if (src_row >= p.M_full || blk_src >= n_b_full) {
        #pragma unroll
        for (uint g = 0u; g < 16u; ++g) { dst4[g] = half4(0.0h); }
        return;
    }

    const device uchar* blk = w_q2_0 + ulong(src_row) * ulong(n_b_full) * 18ul + ulong(blk_src) * 18ul;
    const float d = float(ane_ld_half(blk));
    const device uchar* qs = blk + 2u;
    #pragma unroll
    for (uint g = 0u; g < 16u; ++g) {
        const uint b = uint(qs[g]);
        const float4 qf = float4(
            float(int( b        & 3u) - 1),
            float(int((b >> 2u) & 3u) - 1),
            float(int((b >> 4u) & 3u) - 1),
            float(int((b >> 6u) & 3u) - 1));
        dst4[g] = half4(qf * d);
    }
}

// BF16 weights -> contiguous FP16 tile [N_t, K_t] (16-byte `uint4` = 8 weights per thread + exact scalar tail)
// Grid: (((K_t + 7) / 8 + 31) / 32, (N_t + 3) / 4, 1), TG: (32, 4, 1)
kernel void ane_dequant_bf16_tile_to_fp16(
    const device ushort*           w_bf16   [[buffer(0)]],
    device half*                   dst_fp16 [[buffer(1)]],
    constant AneDequantTileParams& p        [[buffer(2)]],
    uint2 gid [[thread_position_in_grid]])
{
    const uint r        = gid.y;
    const uint col_base = gid.x * 8u;
    if (r >= p.N_t || col_base >= p.K_t) {
        return;
    }
    const ulong dst_off = ulong(r) * ulong(p.K_t) + ulong(col_base);
    const uint src_row  = p.row0 + r;
    const uint src_col  = p.k0 + col_base;

    if (col_base + 8u <= p.K_t && ((p.K_t & 7u) == 0u)) {
        device uint4* dst16 = reinterpret_cast<device uint4*>(dst_fp16 + dst_off);
        if (src_row >= p.M_full || src_col >= p.K_full) {
            *dst16 = uint4(0u);
            return;
        }
        if (src_col + 8u <= p.K_full && ((p.K_full & 7u) == 0u) && ((p.k0 & 7u) == 0u)) {
            const uint4 raw = *(reinterpret_cast<const device uint4*>(
                w_bf16 + ulong(src_row) * ulong(p.K_full) + ulong(src_col)));
            float4 v0, v1;
            ane_u4_to_bf8_f4x2(raw, v0, v1);
            *dst16 = ane_h4x2_to_u4(ane_f4_to_clamped_h4(v0), ane_f4_to_clamped_h4(v1));
            return;
        }
        const device ushort* w_row = w_bf16 + ulong(src_row) * ulong(p.K_full);
        float4 v0 = float4(0.0f);
        float4 v1 = float4(0.0f);
        if (src_col + 0u < p.K_full) v0.x = as_type<float>(uint(w_row[src_col + 0u]) << 16u);
        if (src_col + 1u < p.K_full) v0.y = as_type<float>(uint(w_row[src_col + 1u]) << 16u);
        if (src_col + 2u < p.K_full) v0.z = as_type<float>(uint(w_row[src_col + 2u]) << 16u);
        if (src_col + 3u < p.K_full) v0.w = as_type<float>(uint(w_row[src_col + 3u]) << 16u);
        if (src_col + 4u < p.K_full) v1.x = as_type<float>(uint(w_row[src_col + 4u]) << 16u);
        if (src_col + 5u < p.K_full) v1.y = as_type<float>(uint(w_row[src_col + 5u]) << 16u);
        if (src_col + 6u < p.K_full) v1.z = as_type<float>(uint(w_row[src_col + 6u]) << 16u);
        if (src_col + 7u < p.K_full) v1.w = as_type<float>(uint(w_row[src_col + 7u]) << 16u);
        *dst16 = ane_h4x2_to_u4(ane_f4_to_clamped_h4(v0), ane_f4_to_clamped_h4(v1));
        return;
    }

    if (src_row >= p.M_full) {
        for (uint i = 0u; i < 8u && (col_base + i) < p.K_t; ++i) {
            dst_fp16[dst_off + i] = half(0.0h);
        }
        return;
    }
    const device ushort* w_row = w_bf16 + ulong(src_row) * ulong(p.K_full);
    for (uint i = 0u; i < 8u && (col_base + i) < p.K_t; ++i) {
        const uint sc = src_col + i;
        const float val = (sc < p.K_full) ? as_type<float>(uint(w_row[sc]) << 16u) : 0.0f;
        dst_fp16[dst_off + i] = half(metal::clamp(val, -65504.0f, 65504.0f));
    }
}

// =============================================================================
// 7. Gated DeltaNet Chunk-16 ANE Bridge Pack/Unpack & State Transpose Kernels
//    Bridges Pack-of-Pups GDN buffers:
//      q_in / k_in : BF16 [T, 16, 128] (hk = hv >> 1 broadcast to 2 value heads)
//      v_in / y_out: BF16 [T, 32, 128]
//      g_in / beta : FP32 [T, 32] (g_in is already gamma = exp(...) in [0, 1])
//      ssm_state   : FP32 [32, 128, 128] laid out [hv, dv, dk]
//    to/from 64-byte-aligned ANE FP16 IOSurfaces:
//      dst_q/k/v/y : FP16 [1, h_count, 16, 128]
//      dst_gb      : FP16 [1, h_count, 1, 32] ([0..16] = g_log, [16..32] = beta)
//      dst_state   : FP16 [1, h_count, 128, 128] laid out [h_loc, dk, dv] (transposed!)
// =============================================================================

struct AneGdnPackParams {
    uint t0;
    uint h_start;
    uint h_count;
    uint head_dim;
};

struct AneGdnStateParams {
    uint h_start;
    uint h_count;
    uint head_dim;
    uint pad;
};

// Grid: (1, 16, h_count), TG: (32, 1, 1) -> 32 threads x 4 elems = 128 head_dim
kernel void ane_gdn_pack_chunk16(
    const device bfloat*      q_in    [[buffer(0)]],
    const device bfloat*      k_in    [[buffer(1)]],
    const device bfloat*      v_in    [[buffer(2)]],
    const device float*       g_in    [[buffer(3)]],
    const device float*       beta_in [[buffer(4)]],
    device half*              dst_q   [[buffer(5)]],
    device half*              dst_k   [[buffer(6)]],
    device half*              dst_v   [[buffer(7)]],
    device half*              dst_gb  [[buffer(8)]],
    constant AneGdnPackParams& p      [[buffer(9)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint d4    = gid.x;
    const uint ti    = gid.y;
    const uint h_loc = gid.z;
    const uint d     = d4 * 4u;
    if (h_loc >= p.h_count || ti >= 16u || d >= p.head_dim) {
        return;
    }

    const uint hv = p.h_start + h_loc;
    const uint hk = hv >> 1u;
    const ulong t = ulong(p.t0 + ti);

    const ulong src_qk_off = t * 2048ul + ulong(hk) * 128ul + ulong(d);
    const ulong src_v_off  = t * 4096ul + ulong(hv) * 128ul + ulong(d);
    const ulong dst_off    = (ulong(h_loc) * 16ul + ulong(ti)) * ulong(p.head_dim) + ulong(d);

    const ushort4 q_raw = *(reinterpret_cast<const device ushort4*>(q_in + src_qk_off));
    const ushort4 k_raw = *(reinterpret_cast<const device ushort4*>(k_in + src_qk_off));
    const ushort4 v_raw = *(reinterpret_cast<const device ushort4*>(v_in + src_v_off));

    *(reinterpret_cast<device half4*>(dst_q + dst_off)) = ane_f4_to_clamped_h4(ane_bf4_u16x4_to_f4(q_raw) * 16.0f);
    *(reinterpret_cast<device half4*>(dst_k + dst_off)) = ane_f4_to_clamped_h4(ane_bf4_u16x4_to_f4(k_raw));
    *(reinterpret_cast<device half4*>(dst_v + dst_off)) = ane_f4_to_clamped_h4(ane_bf4_u16x4_to_f4(v_raw));

    if (d4 == 0u) {
        const ulong gb_src = t * 32ul + ulong(hv);
        const float g_val  = g_in[gb_src];
        const float b_val  = beta_in[gb_src];
        const float g_log  = metal::max(metal::log(metal::max(g_val, 1e-13f)), -16.0f);
        const ulong gb_dst = ulong(h_loc) * 32ul;
        dst_gb[gb_dst + ulong(ti)]       = half(g_log);
        dst_gb[gb_dst + 16ul + ulong(ti)] = half(metal::clamp(b_val, -65504.0f, 65504.0f));
    }
}

// Grid: (1, 16, h_count), TG: (32, 1, 1) -> 32 threads x 4 elems = 128 head_dim
kernel void ane_gdn_unpack_chunk16(
    const device half*        src_y [[buffer(0)]],
    device bfloat*            y_out [[buffer(1)]],
    constant AneGdnPackParams& p    [[buffer(2)]],
    uint3 gid [[thread_position_in_grid]])
{
    const uint d4    = gid.x;
    const uint ti    = gid.y;
    const uint h_loc = gid.z;
    const uint d     = d4 * 4u;
    if (h_loc >= p.h_count || ti >= 16u || d >= p.head_dim) {
        return;
    }

    const uint hv = p.h_start + h_loc;
    const ulong t = ulong(p.t0 + ti);
    const ulong src_off = (ulong(h_loc) * 16ul + ulong(ti)) * ulong(p.head_dim) + ulong(d);
    const ulong dst_off = t * 4096ul + ulong(hv) * 128ul + ulong(d);

    const float4 yf = float4(*(reinterpret_cast<const device half4*>(src_y + src_off))) * 0.0625f;
    *(reinterpret_cast<device bfloat4*>(y_out + dst_off)) = ane_f4_to_bf4(yf);
}

// Transpose & convert FP32 S[hv, dv, dk] -> FP16 S^T[h_loc, dk, dv]
// Grid: (head_dim / 16, head_dim / 16, h_count), TG: (16, 16, 1)
kernel void ane_gdn_pack_state(
    const device float*        state_in  [[buffer(0)]],
    device half*               dst_state [[buffer(1)]],
    constant AneGdnStateParams& p        [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid  [[thread_position_in_threadgroup]])
{
    const uint h_loc = tgid.z;
    if (h_loc >= p.h_count) {
        return;
    }
    const uint D = p.head_dim;
    const uint hv = p.h_start + h_loc;
    const uint dk_in = tgid.x * 16u + tid.x;
    const uint dv_in = tgid.y * 16u + tid.y;

    threadgroup half tile[16][17];
    if (dv_in < D && dk_in < D) {
        const ulong src_off = (ulong(hv) * ulong(D) + ulong(dv_in)) * ulong(D) + ulong(dk_in);
        tile[tid.y][tid.x] = half(metal::clamp(state_in[src_off], -65504.0f, 65504.0f));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint dv_out = tgid.y * 16u + tid.x;
    const uint dk_out = tgid.x * 16u + tid.y;
    if (dk_out < D && dv_out < D) {
        const ulong dst_off = (ulong(h_loc) * ulong(D) + ulong(dk_out)) * ulong(D) + ulong(dv_out);
        dst_state[dst_off] = tile[tid.x][tid.y];
    }
}

// Transpose & convert FP16 S^T[h_loc, dk, dv] -> FP32 S[hv, dv, dk]
// Grid: (head_dim / 16, head_dim / 16, h_count), TG: (16, 16, 1)
kernel void ane_gdn_unpack_state(
    const device half*         src_state [[buffer(0)]],
    device float*              state_out [[buffer(1)]],
    constant AneGdnStateParams& p        [[buffer(2)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint3 tid  [[thread_position_in_threadgroup]])
{
    const uint h_loc = tgid.z;
    if (h_loc >= p.h_count) {
        return;
    }
    const uint D = p.head_dim;
    const uint hv = p.h_start + h_loc;
    const uint dv_in = tgid.x * 16u + tid.x;
    const uint dk_in = tgid.y * 16u + tid.y;

    threadgroup float tile[16][17];
    if (dk_in < D && dv_in < D) {
        const ulong src_off = (ulong(h_loc) * ulong(D) + ulong(dk_in)) * ulong(D) + ulong(dv_in);
        tile[tid.y][tid.x] = float(src_state[src_off]);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint dk_out = tgid.y * 16u + tid.x;
    const uint dv_out = tgid.x * 16u + tid.y;
    if (dv_out < D && dk_out < D) {
        const ulong dst_off = (ulong(hv) * ulong(D) + ulong(dv_out)) * ulong(D) + ulong(dk_out);
        state_out[dst_off] = tile[tid.x][tid.y];
    }
}
