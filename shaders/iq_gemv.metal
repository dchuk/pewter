// =============================================================================
// iq_gemv.metal — Native Apple Silicon Metal 3.1 / 4.0 GEMV & MMA GEMM Suite
// for GGML Superblock Quantization Formats (QK_K = 256):
//   - Q5_K    (type 13, 176 B)
//   - IQ4_XS  (type 23, 136 B)
//   - IQ3_S   (type 21, 110 B)
//   - IQ3_XXS (type 18,  98 B)
//   - IQ2_S   (type 22,  82 B)
//   - IQ2_XS  (type 17,  74 B)
//   - IQ2_XXS (type 16,  66 B)
//   - IQ1_M   (type 29,  56 B)
//   - Q6_K    (type 14, 210 B)
//
// Roofline-tuned for Apple7+ (G13/G14/G15):
//   - `const device IqTables* tbl`: full 32-lane L1 data-cache gather unit avoids
//     Apple7 constant-cache serialization on divergent 21 KB codebook lookups.
//   - 16 lanes/superblock (16 weights/lane, 2 sub-warps/SG, TG=64):
//     * `t1` / `lm_head_t1`: NR0=4 (16 rows/TG), maxTG=768..832
//     * `t24` / `lm_head_t24`: NR0=2 (8 rows/TG), zero-barrier B=2..4, 0 TG SRAM
//   - Subnormal FP16 `0x00FF00FFu` + multiply-magic signs + mixed-precision FMA
//     for `t1`/`t24`, and bit-exact `0x64006400u - 1024.0h` 2x-rate FP16 unpack
//     for 1-SG (`TG=32`, `simdgroup_barrier` only) `smallb` / `lm_head_batch` / `shortlist`
//   - 4-SG (`TG=128`) `gemm_prefill` with all 128 threads dequantizing in parallel
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
using namespace metal;

// =============================================================================
// Parameter & Codebook Table Structs
// =============================================================================

struct IqGemvParams {
    uint  M;           // output rows
    uint  N;           // input cols (multiple of 256)
    uint  B;           // batch / tokens
    uint  out_f32;     // optional flag
    float logit_scale; // applied when != 0.0f && != 1.0f (lm_head kernels)
    float softcap;     // applied when > 0.0f: softcap * tanh(val / softcap)
    uint  pad0;
    uint  pad1;
};

struct IqShortlistParams {
    uint  B;           // batch / tokens (1..16)
    uint  N;           // input cols (multiple of 256)
    uint  m_active;    // number of 16-row tiles in tile_ids
    uint  valid_vocab; // valid vocab entries (rows >= valid_vocab emit -INFINITY)
    float logit_scale; // applied when != 0.0f && != 1.0f
    float softcap;     // applied when > 0.0f: softcap * tanh(val / softcap)
    uint  pad0;
    uint  pad1;
};

// Packed 21,504-byte (21.0 KB) GPU lookup buffer uploaded once on engine load.
// Layout matches `gguf::build_iq_tables_gpu_bytes()` byte-for-byte.
struct IqTables {
    uint2  iq2xxs_grid[256];  // offset     0, size 2048 B
    uint2  iq2xs_grid[512];   // offset  2048, size 4096 B
    uint2  iq2s_grid[1024];   // offset  6144, size 8192 B
    uint   iq3xxs_grid[256];  // offset 14336, size 1024 B
    uint   iq3s_grid[512];    // offset 15360, size 2048 B
    ushort iq1s_grid[2048];   // offset 17408, size 4096 B (8 x 2-bit codes: 0=-1, 1=0, 2=+1)
};

constant half iq_kvalues_iq4nl_h[16] = {
    -127.0h, -104.0h, -83.0h, -65.0h, -49.0h, -35.0h, -22.0h, -10.0h,
       1.0h,   13.0h,  25.0h,  38.0h,  53.0h,  69.0h,  89.0h, 113.0h
};

constant uint IQ_FMT_Q5K    = 0u;
constant uint IQ_FMT_IQ4XS  = 1u;
constant uint IQ_FMT_IQ3S   = 2u;
constant uint IQ_FMT_IQ3XXS = 3u;
constant uint IQ_FMT_IQ2S   = 4u;
constant uint IQ_FMT_IQ2XS  = 5u;
constant uint IQ_FMT_IQ2XXS = 6u;
constant uint IQ_FMT_IQ1M   = 7u;
constant uint IQ_FMT_Q6K    = 8u;

static inline uint iq_block_bytes(uint fmt) {
    if (fmt == IQ_FMT_Q5K)    return 176u;
    if (fmt == IQ_FMT_IQ4XS)  return 136u;
    if (fmt == IQ_FMT_IQ3S)   return 110u;
    if (fmt == IQ_FMT_IQ3XXS) return  98u;
    if (fmt == IQ_FMT_IQ2S)   return  82u;
    if (fmt == IQ_FMT_IQ2XS)  return  74u;
    if (fmt == IQ_FMT_IQ2XXS) return  66u;
    if (fmt == IQ_FMT_IQ1M)   return  56u;
    return 210u; // IQ_FMT_Q6K
}

// =============================================================================
// Alignment-Safe Loads & Zero-Conversion Subnormal FP16 Unpack Helpers
// =============================================================================

static inline ushort iq_ld_u16(const device uchar* p) {
    return *(reinterpret_cast<const device ushort*>(p));
}

static inline half iq_ld_half(const device uchar* p) {
    return as_type<half>(iq_ld_u16(p));
}

static inline ushort2 iq_ld_u16x2(const device uchar* p) {
    return ushort2(*(reinterpret_cast<const device packed_ushort2*>(p)));
}

static inline uint iq_ld_u32_unaligned(const device uchar* p) {
    const ushort2 v = iq_ld_u16x2(p);
    return uint(v.x) | (uint(v.y) << 16);
}

static inline uint iq_parity_signs(uint s7) {
    return s7 | ((metal::popcount(s7) & 1u) << 7);
}

static inline float4 iq_bf4_to_f4(uint2 u2) {
    return float4(
        as_type<float>(u2.x << 16),
        as_type<float>(u2.x & 0xFFFF0000u),
        as_type<float>(u2.y << 16),
        as_type<float>(u2.y & 0xFFFF0000u)
    );
}

static inline half4 iq_bf4_u2_to_half4(uint2 u2) {
    return half4(
        half(as_type<float>(u2.x << 16)),
        half(as_type<float>(u2.x & 0xFFFF0000u)),
        half(as_type<float>(u2.y << 16)),
        half(as_type<float>(u2.y & 0xFFFF0000u))
    );
}

static inline float iq_apply_logit_post(float val, float logit_scale, float softcap) {
    if (logit_scale != 0.0f && logit_scale != 1.0f) {
        val *= logit_scale;
    }
    if (softcap > 0.0f) {
        val = softcap * metal::precise::tanh(metal::clamp(val / softcap, -20.0f, 20.0f));
    }
    return val;
}

static inline float iq_dot4_subnorm_f32(uint g, uint s4, float4 xv, float acc) {
    const uint smx = ((s4 &  5u) * 0x20008000u) & 0x80008000u;
    const uint smy = ((s4 & 10u) * 0x10004000u) & 0x80008000u;
    const half2 w02 = as_type<half2>((g        & 0x00FF00FFu) | smx);
    const half2 w13 = as_type<half2>(((g >> 8) & 0x00FF00FFu) | smy);
    acc = metal::fma(float(w02.x), xv.x, acc);
    acc = metal::fma(float(w13.x), xv.y, acc);
    acc = metal::fma(float(w02.y), xv.z, acc);
    acc = metal::fma(float(w13.y), xv.w, acc);
    return acc;
}

static inline void iq_unpack4_subnorm_h2(uint g, uint s4, thread half2& w02, thread half2& w13) {
    const uint smx = ((s4 &  5u) * 0x20008000u) & 0x80008000u;
    const uint smy = ((s4 & 10u) * 0x10004000u) & 0x80008000u;
    w02 = as_type<half2>((g        & 0x00FF00FFu) | smx);
    w13 = as_type<half2>(((g >> 8) & 0x00FF00FFu) | smy);
}

// Subnormal FP16 dequant (`scale_24 = scale * 16777216.0f`): 0 u8->f16, 0 sign shifts, subnormal-safe!
static inline void iq_dequant4_u32_signed_col(
    uint g, uint s4, float scale_24, threadgroup half* dst, uint stride)
{
    const uint smx = ((s4 &  5u) * 0x20008000u) & 0x80008000u;
    const uint smy = ((s4 & 10u) * 0x10004000u) & 0x80008000u;
    const half2 w02 = as_type<half2>((g        & 0x00FF00FFu) | smx);
    const half2 w13 = as_type<half2>(((g >> 8) & 0x00FF00FFu) | smy);
    dst[0u * stride] = half(float(w02.x) * scale_24);
    dst[1u * stride] = half(float(w13.x) * scale_24);
    dst[2u * stride] = half(float(w02.y) * scale_24);
    dst[3u * stride] = half(float(w13.y) * scale_24);
}

static inline float iq_dot8_iq1_subnorm(ushort g16, float4 x0, float4 x1, float acc) {
    const uint g = uint(g16);
    const half2 c02 = as_type<half2>((g & 0x0003u)        | ((g & 0x0030u) << 12));
    const half2 c13 = as_type<half2>(((g >> 2) & 0x0003u) | ((g & 0x00C0u) << 10));
    const half2 c46 = as_type<half2>(((g >> 8) & 0x0003u) | ((g & 0x3000u) <<  4));
    const half2 c57 = as_type<half2>(((g >> 10) & 0x0003u)| ((g & 0xC000u) <<  2));
    acc = metal::fma(float(c02.x), x0.x, acc);
    acc = metal::fma(float(c13.x), x0.y, acc);
    acc = metal::fma(float(c02.y), x0.z, acc);
    acc = metal::fma(float(c13.y), x0.w, acc);
    acc = metal::fma(float(c46.x), x1.x, acc);
    acc = metal::fma(float(c57.x), x1.y, acc);
    acc = metal::fma(float(c46.y), x1.z, acc);
    acc = metal::fma(float(c57.y), x1.w, acc);
    return acc;
}

static inline void iq_dequant8_iq1_col(
    ushort g16, float dl_24, float dl_bias, threadgroup half* dst, uint stride)
{
    const uint g = uint(g16);
    const half2 c02 = as_type<half2>((g & 0x0003u)        | ((g & 0x0030u) << 12));
    const half2 c13 = as_type<half2>(((g >> 2) & 0x0003u) | ((g & 0x00C0u) << 10));
    const half2 c46 = as_type<half2>(((g >> 8) & 0x0003u) | ((g & 0x3000u) <<  4));
    const half2 c57 = as_type<half2>(((g >> 10) & 0x0003u)| ((g & 0xC000u) <<  2));
    dst[0u * stride] = half(metal::fma(float(c02.x), dl_24, dl_bias));
    dst[1u * stride] = half(metal::fma(float(c13.x), dl_24, dl_bias));
    dst[2u * stride] = half(metal::fma(float(c02.y), dl_24, dl_bias));
    dst[3u * stride] = half(metal::fma(float(c13.y), dl_24, dl_bias));
    dst[4u * stride] = half(metal::fma(float(c46.x), dl_24, dl_bias));
    dst[5u * stride] = half(metal::fma(float(c57.x), dl_24, dl_bias));
    dst[6u * stride] = half(metal::fma(float(c46.y), dl_24, dl_bias));
    dst[7u * stride] = half(metal::fma(float(c57.y), dl_24, dl_bias));
}

// =============================================================================
// Per-Format 16-Element FP32 Dot Product (`sub_l` in 0..7, `hlf` in 0..1)
// =============================================================================

template <uint FMT>
static inline float iq_dot16_f32(
    const device uchar*     blk,
    uint                    lane,
    const device IqTables*      tbl,
    float4 x0, float4 x1, float4 x2, float4 x3,
    float sx01, float sx23)
{
    const uint l16   = lane & 15u;
    const uint sub_l = l16 >> 1;
    const uint hlf   = l16 & 1u;

    if (FMT == IQ_FMT_Q5K) {
        const half2 dm = *(reinterpret_cast<const device half2*>(blk));
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        uchar sc, mn;
        if (sub_l < 4u) {
            sc = blk[4u + sub_l] & 63u;
            mn = blk[8u + sub_l] & 63u;
        } else {
            sc = (blk[8u + sub_l] & 0x0Fu) | ((blk[sub_l] >> 6) << 4);
            mn = (blk[8u + sub_l] >> 4)    | ((blk[4u + sub_l] >> 6) << 4);
        }
        const float dl = (d * 16777216.0f) * float(sc);
        const float ml = -dmin * float(mn);
        const uint j = sub_l >> 1;
        const uint ql_sh = (sub_l & 1u) * 4u;
        const uint qh_sh = sub_l;
        const uint off = hlf * 16u;
        const uint4 qh4 = *(reinterpret_cast<const device uint4*>(blk + 16u + off));
        const uint4 ql4 = *(reinterpret_cast<const device uint4*>(blk + 48u + j * 32u + off));

        float dq = 0.0f;
        #define Q5K_DOT4(QL, QH, XV) { \
            const uint q = (((QL) >> ql_sh) & 0x0F0F0F0Fu) | ((((QH) >> qh_sh) & 0x01010101u) << 4); \
            const half2 w02 = as_type<half2>(q        & 0x001F001Fu); \
            const half2 w13 = as_type<half2>((q >> 8) & 0x001F001Fu); \
            dq = metal::fma(float(w02.x), (XV).x, dq); \
            dq = metal::fma(float(w13.x), (XV).y, dq); \
            dq = metal::fma(float(w02.y), (XV).z, dq); \
            dq = metal::fma(float(w13.y), (XV).w, dq); \
        }
        Q5K_DOT4(ql4.x, qh4.x, x0);
        Q5K_DOT4(ql4.y, qh4.y, x1);
        Q5K_DOT4(ql4.z, qh4.z, x2);
        Q5K_DOT4(ql4.w, qh4.w, x3);
        #undef Q5K_DOT4
        return metal::fma(dl, dq, ml * (sx01 + sx23));
    }

    if (FMT == IQ_FMT_IQ4XS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint scales_h = uint(iq_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu)
                      | (((scales_h >> (sub_l * 2u)) & 3u) << 4);
        const float dl = d * float(int(ls) - 32);
        const device uint* q4 = reinterpret_cast<const device uint*>(blk + 8u + sub_l * 16u);
        const uint sh = hlf * 4u;

        float acc = 0.0f;
        #define IQ4XS_DOT4(QW, XV) { \
            const uchar4 qb = as_type<uchar4>(((QW) >> sh) & 0x0F0F0F0Fu); \
            acc = metal::fma(float(iq_kvalues_iq4nl_h[qb.x]), (XV).x, acc); \
            acc = metal::fma(float(iq_kvalues_iq4nl_h[qb.y]), (XV).y, acc); \
            acc = metal::fma(float(iq_kvalues_iq4nl_h[qb.z]), (XV).z, acc); \
            acc = metal::fma(float(iq_kvalues_iq4nl_h[qb.w]), (XV).w, acc); \
        }
        IQ4XS_DOT4(q4[0], x0);
        IQ4XS_DOT4(q4[1], x1);
        IQ4XS_DOT4(q4[2], x2);
        IQ4XS_DOT4(q4[3], x3);
        #undef IQ4XS_DOT4
        return dl * acc;
    }

    if (FMT == IQ_FMT_IQ3S) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[106u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu;
        const float db = (d * 16777216.0f) * float(1u + 2u * sc_nib);
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const ushort sg  = iq_ld_u16(blk + 74u + sub_l * 4u + hlf * 2u);

        const uint g0 = tbl->iq3s_grid[(qs.x & 0xFFu) | ((qh_b & 1u) << 8)];
        const uint g1 = tbl->iq3s_grid[(qs.x >> 8)    | (((qh_b >> 1) & 1u) << 8)];
        const uint g2 = tbl->iq3s_grid[(qs.y & 0xFFu) | (((qh_b >> 2) & 1u) << 8)];
        const uint g3 = tbl->iq3s_grid[(qs.y >> 8)    | (((qh_b >> 3) & 1u) << 8)];
        const uint s0 = uint(sg & 0xFFu);
        const uint s1 = uint(sg >> 8);
        float acc = 0.0f;
        acc = iq_dot4_subnorm_f32(g0, s0,      x0, acc);
        acc = iq_dot4_subnorm_f32(g1, s0 >> 4, x1, acc);
        acc = iq_dot4_subnorm_f32(g2, s1,      x2, acc);
        acc = iq_dot4_subnorm_f32(g3, s1 >> 4, x3, acc);
        return db * acc;
    }

    if (FMT == IQ_FMT_IQ3XXS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint aux32 = iq_ld_u32_unaligned(blk + 66u + sub_l * 4u);
        const float db = (d * 8388608.0f) * (0.5f + float(aux32 >> 28));
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const uint ash = hlf * 14u;

        const uint g0 = tbl->iq3xxs_grid[qs.x & 0xFFu];
        const uint g1 = tbl->iq3xxs_grid[qs.x >> 8];
        const uint g2 = tbl->iq3xxs_grid[qs.y & 0xFFu];
        const uint g3 = tbl->iq3xxs_grid[qs.y >> 8];
        const uint s0 = iq_parity_signs((aux32 >> ash) & 127u);
        const uint s1 = iq_parity_signs((aux32 >> (ash + 7u)) & 127u);
        float acc = 0.0f;
        acc = iq_dot4_subnorm_f32(g0, s0,      x0, acc);
        acc = iq_dot4_subnorm_f32(g1, s0 >> 4, x1, acc);
        acc = iq_dot4_subnorm_f32(g2, s1,      x2, acc);
        acc = iq_dot4_subnorm_f32(g3, s1 >> 4, x3, acc);
        return db * acc;
    }

    if (FMT == IQ_FMT_IQ2S) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[74u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl = (d * 4194304.0f) * (0.5f + float(sc_nib));
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort qs = iq_ld_u16(blk + 2u + sub_l * 4u + hlf * 2u);
        const ushort sg = iq_ld_u16(blk + 34u + sub_l * 4u + hlf * 2u);

        const uint2 g0 = tbl->iq2s_grid[(qs & 0xFFu) | ((qh_b & 3u) << 8)];
        const uint2 g1 = tbl->iq2s_grid[(qs >> 8)    | (((qh_b >> 2) & 3u) << 8)];
        const uint s0  = uint(sg & 0xFFu);
        const uint s1  = uint(sg >> 8);
        float acc = 0.0f;
        acc = iq_dot4_subnorm_f32(g0.x, s0,      x0, acc);
        acc = iq_dot4_subnorm_f32(g0.y, s0 >> 4, x1, acc);
        acc = iq_dot4_subnorm_f32(g1.x, s1,      x2, acc);
        acc = iq_dot4_subnorm_f32(g1.y, s1 >> 4, x3, acc);
        return dl * acc;
    }

    if (FMT == IQ_FMT_IQ2XS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[66u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl = (d * 4194304.0f) * (0.5f + float(sc_nib));
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);

        const uint2 g0 = tbl->iq2xs_grid[qs.x & 511u];
        const uint2 g1 = tbl->iq2xs_grid[qs.y & 511u];
        const uint s0  = iq_parity_signs(uint(qs.x) >> 9);
        const uint s1  = iq_parity_signs(uint(qs.y) >> 9);
        float acc = 0.0f;
        acc = iq_dot4_subnorm_f32(g0.x, s0,      x0, acc);
        acc = iq_dot4_subnorm_f32(g0.y, s0 >> 4, x1, acc);
        acc = iq_dot4_subnorm_f32(g1.x, s1,      x2, acc);
        acc = iq_dot4_subnorm_f32(g1.y, s1 >> 4, x3, acc);
        return dl * acc;
    }

    if (FMT == IQ_FMT_IQ2XXS) {
        const float d = float(iq_ld_half(blk + 0u));
        const device uchar* p8 = blk + 2u + sub_l * 8u;
        const uint aux1 = iq_ld_u32_unaligned(p8 + 4u);
        const float db = (d * 4194304.0f) * (0.5f + float(aux1 >> 28));
        const ushort q2 = iq_ld_u16(p8 + hlf * 2u);
        const uint ash = hlf * 14u;

        const uint2 g0 = tbl->iq2xxs_grid[q2 & 0xFFu];
        const uint2 g1 = tbl->iq2xxs_grid[q2 >> 8];
        const uint s0  = iq_parity_signs((aux1 >> ash) & 127u);
        const uint s1  = iq_parity_signs((aux1 >> (ash + 7u)) & 127u);
        float acc = 0.0f;
        acc = iq_dot4_subnorm_f32(g0.x, s0,      x0, acc);
        acc = iq_dot4_subnorm_f32(g0.y, s0 >> 4, x1, acc);
        acc = iq_dot4_subnorm_f32(g1.x, s1,      x2, acc);
        acc = iq_dot4_subnorm_f32(g1.y, s1 >> 4, x3, acc);
        return db * acc;
    }

    if (FMT == IQ_FMT_IQ1M) {
        const ushort4 sc = *(reinterpret_cast<const device ushort4*>(blk + 48u));
        const ushort d_u16 = (sc.x >> 12)
                           | ((sc.y >> 8) & 0x00F0u)
                           | ((sc.z >> 4) & 0x0F00u)
                           | (sc.w & 0xF000u);
        const float d = float(as_type<half>(d_u16));
        const uint sc_w = uint(sc[sub_l >> 1]);
        const uint sh   = (sub_l & 1u) * 6u + hlf * 3u;
        const float dl  = d * float(2u * ((sc_w >> sh) & 7u) + 1u);

        const ushort qs2 = iq_ld_u16(blk + sub_l * 4u + hlf * 2u);
        const uint qh    = uint(blk[32u + sub_l * 2u + hlf]);
        const uint idx0  = (uint(qs2) & 0xFFu) | ((qh << 8) & 0x700u);
        const uint idx1  = (uint(qs2) >> 8)    | ((qh << 4) & 0x700u);
        const ushort g0  = tbl->iq1s_grid[idx0];
        const ushort g1  = tbl->iq1s_grid[idx1];
        const float dm0  = ((qh & 0x08u) != 0u) ? -1.125f : -0.875f;
        const float dm1  = ((qh & 0x80u) != 0u) ? -1.125f : -0.875f;

        float acc = 0.0f;
        acc = iq_dot8_iq1_subnorm(g0, x0, x1, acc);
        acc = iq_dot8_iq1_subnorm(g1, x2, x3, acc);
        return dl * metal::fma(16777216.0f, acc, metal::fma(dm0, sx01, dm1 * sx23));
    }

    // IQ_FMT_Q6K (210 B)
    {
        const float d = float(iq_ld_half(blk + 208u));
        const uint half_idx = sub_l >> 2;
        const uint quad     = sub_l & 3u;
        const uint off      = hlf * 16u;
        const device uchar* ql = blk + half_idx * 64u + (quad & 1u) * 32u + off;
        const device uchar* qh = blk + 128u + half_idx * 32u + off;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
        const uint ql_sh = (quad >> 1) * 4u;
        const uint qh_sh = quad * 2u;
        const float dl = d * float(sc[quad * 2u + hlf]);

        float dq = 0.0f;
        #define Q6K_DOT4(OFF, XV) { \
            const uint q = ((iq_ld_u32_unaligned(ql + (OFF)) >> ql_sh) & 0x0F0F0F0Fu) \
                         | (((iq_ld_u32_unaligned(qh + (OFF)) >> qh_sh) & 0x03030303u) << 4); \
            const half2 w02 = as_type<half2>(q        & 0x003F003Fu); \
            const half2 w13 = as_type<half2>((q >> 8) & 0x003F003Fu); \
            dq = metal::fma(float(w02.x), (XV).x, dq); \
            dq = metal::fma(float(w13.x), (XV).y, dq); \
            dq = metal::fma(float(w02.y), (XV).z, dq); \
            dq = metal::fma(float(w13.y), (XV).w, dq); \
        }
        Q6K_DOT4( 0u, x0);
        Q6K_DOT4( 4u, x1);
        Q6K_DOT4( 8u, x2);
        Q6K_DOT4(12u, x3);
        #undef Q6K_DOT4
        return dl * metal::fma(16777216.0f, dq, -32.0f * (sx01 + sx23));
    }
}

// =============================================================================
// Per-Format Multi-Token (B = 2..4) 16-Element Dot Product
// =============================================================================

template <uint FMT, uint B_STATIC>
static inline void iq_dot16_multi(
    const device uchar*     blk,
    uint                    lane,
    const device IqTables*      tbl,
    const device uint4*     x4,
    ulong                   xb4,
    ulong                   x_row_u4,
    thread float            acc[B_STATIC])
{
    const uint l16   = lane & 15u;
    const uint sub_l = l16 >> 1;
    const uint hlf   = l16 & 1u;

    if (FMT == IQ_FMT_Q5K) {
        const half2 dm = *(reinterpret_cast<const device half2*>(blk));
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        uchar sc, mn;
        if (sub_l < 4u) {
            sc = blk[4u + sub_l] & 63u;
            mn = blk[8u + sub_l] & 63u;
        } else {
            sc = (blk[8u + sub_l] & 0x0Fu) | ((blk[sub_l] >> 6) << 4);
            mn = (blk[8u + sub_l] >> 4)    | ((blk[4u + sub_l] >> 6) << 4);
        }
        const float dl = (d * 16777216.0f) * float(sc);
        const float ml = -dmin * float(mn);
        const uint j = sub_l >> 1;
        const uint ql_sh = (sub_l & 1u) * 4u;
        const uint qh_sh = sub_l;
        const uint off = hlf * 16u;
        const uint4 qh4 = *(reinterpret_cast<const device uint4*>(blk + 16u + off));
        const uint4 ql4 = *(reinterpret_cast<const device uint4*>(blk + 48u + j * 32u + off));

        #define Q5K_M8(QLA, QHA, QLB, QHB, L_OFF) { \
            const uint qa = (((QLA) >> ql_sh) & 0x0F0F0F0Fu) | ((((QHA) >> qh_sh) & 0x01010101u) << 4); \
            const uint qb = (((QLB) >> ql_sh) & 0x0F0F0F0Fu) | ((((QHB) >> qh_sh) & 0x01010101u) << 4); \
            const half2 a02 = as_type<half2>(qa & 0x001F001Fu), a13 = as_type<half2>((qa >> 8) & 0x001F001Fu); \
            const half2 b02 = as_type<half2>(qb & 0x001F001Fu), b13 = as_type<half2>((qb >> 8) & 0x001F001Fu); \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                const uint4 xv = x4[ulong(t) * x_row_u4 + xb4 + ulong(L_OFF)]; \
                const float4 f0 = iq_bf4_to_f4(xv.xy); \
                const float4 f1 = iq_bf4_to_f4(xv.zw); \
                const float4 s  = f0 + f1; \
                float dq = metal::fma(float(a02.x), f0.x, metal::fma(float(a13.x), f0.y, metal::fma(float(a02.y), f0.z, float(a13.y) * f0.w))); \
                dq = metal::fma(float(b02.x), f1.x, metal::fma(float(b13.x), f1.y, metal::fma(float(b02.y), f1.z, metal::fma(float(b13.y), f1.w, dq)))); \
                acc[t] = metal::fma(dl, dq, metal::fma(ml, (s.x + s.y) + (s.z + s.w), acc[t])); \
            } \
        }
        Q5K_M8(ql4.x, qh4.x, ql4.y, qh4.y, 0u);
        Q5K_M8(ql4.z, qh4.z, ql4.w, qh4.w, 1u);
        #undef Q5K_M8
        return;
    }

    if (FMT == IQ_FMT_IQ4XS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint scales_h = uint(iq_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu)
                      | (((scales_h >> (sub_l * 2u)) & 3u) << 4);
        const float dl = d * float(int(ls) - 32);
        const device uint* q4 = reinterpret_cast<const device uint*>(blk + 8u + sub_l * 16u);
        const uint sh = hlf * 4u;

        #define IQ4XS_M8(QA, QB, L_OFF) { \
            const uchar4 ba = as_type<uchar4>(((QA) >> sh) & 0x0F0F0F0Fu); \
            const uchar4 bb = as_type<uchar4>(((QB) >> sh) & 0x0F0F0F0Fu); \
            const half4 wa = half4(iq_kvalues_iq4nl_h[ba.x], iq_kvalues_iq4nl_h[ba.y], iq_kvalues_iq4nl_h[ba.z], iq_kvalues_iq4nl_h[ba.w]); \
            const half4 wb = half4(iq_kvalues_iq4nl_h[bb.x], iq_kvalues_iq4nl_h[bb.y], iq_kvalues_iq4nl_h[bb.z], iq_kvalues_iq4nl_h[bb.w]); \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                const uint4 xv = x4[ulong(t) * x_row_u4 + xb4 + ulong(L_OFF)]; \
                const float4 f0 = iq_bf4_to_f4(xv.xy); \
                const float4 f1 = iq_bf4_to_f4(xv.zw); \
                float dt = metal::fma(float(wa.x), f0.x, metal::fma(float(wa.y), f0.y, metal::fma(float(wa.z), f0.z, float(wa.w) * f0.w))); \
                dt = metal::fma(float(wb.x), f1.x, metal::fma(float(wb.y), f1.y, metal::fma(float(wb.z), f1.z, metal::fma(float(wb.w), f1.w, dt)))); \
                acc[t] = metal::fma(dl, dt, acc[t]); \
            } \
        }
        IQ4XS_M8(q4[0], q4[1], 0u);
        IQ4XS_M8(q4[2], q4[3], 1u);
        #undef IQ4XS_M8
        return;
    }

    if (FMT == IQ_FMT_IQ3S) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[106u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu;
        const float db = (d * 16777216.0f) * float(1u + 2u * sc_nib);
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const ushort sg  = iq_ld_u16(blk + 74u + sub_l * 4u + hlf * 2u);

        #define IQ3S_M8(QSW, SB, QSH, L_OFF) { \
            half2 a02, a13, b02, b13; \
            iq_unpack4_subnorm_h2(tbl->iq3s_grid[((QSW) & 0xFFu) | (((qh_b >> (QSH)) & 1u) << 8)],        SB,      a02, a13); \
            iq_unpack4_subnorm_h2(tbl->iq3s_grid[((QSW) >> 8)    | (((qh_b >> ((QSH) + 1u)) & 1u) << 8)], (SB)>>4, b02, b13); \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                const uint4 xv = x4[ulong(t) * x_row_u4 + xb4 + ulong(L_OFF)]; \
                const float4 f0 = iq_bf4_to_f4(xv.xy); \
                const float4 f1 = iq_bf4_to_f4(xv.zw); \
                float dt = metal::fma(float(a02.x), f0.x, metal::fma(float(a13.x), f0.y, metal::fma(float(a02.y), f0.z, float(a13.y) * f0.w))); \
                dt = metal::fma(float(b02.x), f1.x, metal::fma(float(b13.x), f1.y, metal::fma(float(b02.y), f1.z, metal::fma(float(b13.y), f1.w, dt)))); \
                acc[t] = metal::fma(db, dt, acc[t]); \
            } \
        }
        IQ3S_M8(qs.x, uint(sg & 0xFFu), 0u, 0u);
        IQ3S_M8(qs.y, uint(sg >> 8),    2u, 1u);
        #undef IQ3S_M8
        return;
    }

    if (FMT == IQ_FMT_IQ3XXS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint aux32 = iq_ld_u32_unaligned(blk + 66u + sub_l * 4u);
        const float db = (d * 8388608.0f) * (0.5f + float(aux32 >> 28));
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const uint ash = hlf * 14u;

        #define IQ3XXS_M8(QSW, ASH, L_OFF) { \
            const uint s = iq_parity_signs((aux32 >> (ASH)) & 127u); \
            half2 a02, a13, b02, b13; \
            iq_unpack4_subnorm_h2(tbl->iq3xxs_grid[(QSW) & 0xFFu], s,      a02, a13); \
            iq_unpack4_subnorm_h2(tbl->iq3xxs_grid[(QSW) >> 8],    s >> 4, b02, b13); \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                const uint4 xv = x4[ulong(t) * x_row_u4 + xb4 + ulong(L_OFF)]; \
                const float4 f0 = iq_bf4_to_f4(xv.xy); \
                const float4 f1 = iq_bf4_to_f4(xv.zw); \
                float dt = metal::fma(float(a02.x), f0.x, metal::fma(float(a13.x), f0.y, metal::fma(float(a02.y), f0.z, float(a13.y) * f0.w))); \
                dt = metal::fma(float(b02.x), f1.x, metal::fma(float(b13.x), f1.y, metal::fma(float(b02.y), f1.z, metal::fma(float(b13.y), f1.w, dt)))); \
                acc[t] = metal::fma(db, dt, acc[t]); \
            } \
        }
        IQ3XXS_M8(qs.x, ash,      0u);
        IQ3XXS_M8(qs.y, ash + 7u, 1u);
        #undef IQ3XXS_M8
        return;
    }

    if (FMT == IQ_FMT_IQ2S) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[74u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl = (d * 4194304.0f) * (0.5f + float(sc_nib));
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort qs = iq_ld_u16(blk + 2u + sub_l * 4u + hlf * 2u);
        const ushort sg = iq_ld_u16(blk + 34u + sub_l * 4u + hlf * 2u);

        #define IQ2S_M8(IDX, SB, L_OFF) { \
            const uint2 g = tbl->iq2s_grid[IDX]; \
            half2 a02, a13, b02, b13; \
            iq_unpack4_subnorm_h2(g.x, SB,      a02, a13); \
            iq_unpack4_subnorm_h2(g.y, (SB)>>4, b02, b13); \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                const uint4 xv = x4[ulong(t) * x_row_u4 + xb4 + ulong(L_OFF)]; \
                const float4 f0 = iq_bf4_to_f4(xv.xy); \
                const float4 f1 = iq_bf4_to_f4(xv.zw); \
                float dt = metal::fma(float(a02.x), f0.x, metal::fma(float(a13.x), f0.y, metal::fma(float(a02.y), f0.z, float(a13.y) * f0.w))); \
                dt = metal::fma(float(b02.x), f1.x, metal::fma(float(b13.x), f1.y, metal::fma(float(b02.y), f1.z, metal::fma(float(b13.y), f1.w, dt)))); \
                acc[t] = metal::fma(dl, dt, acc[t]); \
            } \
        }
        IQ2S_M8((qs & 0xFFu) | ((qh_b & 3u) << 8),        uint(sg & 0xFFu), 0u);
        IQ2S_M8((qs >> 8)    | (((qh_b >> 2) & 3u) << 8), uint(sg >> 8),    1u);
        #undef IQ2S_M8
        return;
    }

    if (FMT == IQ_FMT_IQ2XS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[66u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl = (d * 4194304.0f) * (0.5f + float(sc_nib));
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);

        #define IQ2XS_M8(Q16, L_OFF) { \
            const uint2 g = tbl->iq2xs_grid[(Q16) & 511u]; \
            const uint s  = iq_parity_signs(uint(Q16) >> 9); \
            half2 a02, a13, b02, b13; \
            iq_unpack4_subnorm_h2(g.x, s,      a02, a13); \
            iq_unpack4_subnorm_h2(g.y, s >> 4, b02, b13); \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                const uint4 xv = x4[ulong(t) * x_row_u4 + xb4 + ulong(L_OFF)]; \
                const float4 f0 = iq_bf4_to_f4(xv.xy); \
                const float4 f1 = iq_bf4_to_f4(xv.zw); \
                float dt = metal::fma(float(a02.x), f0.x, metal::fma(float(a13.x), f0.y, metal::fma(float(a02.y), f0.z, float(a13.y) * f0.w))); \
                dt = metal::fma(float(b02.x), f1.x, metal::fma(float(b13.x), f1.y, metal::fma(float(b02.y), f1.z, metal::fma(float(b13.y), f1.w, dt)))); \
                acc[t] = metal::fma(dl, dt, acc[t]); \
            } \
        }
        IQ2XS_M8(qs.x, 0u);
        IQ2XS_M8(qs.y, 1u);
        #undef IQ2XS_M8
        return;
    }

    if (FMT == IQ_FMT_IQ2XXS) {
        const float d = float(iq_ld_half(blk + 0u));
        const device uchar* p8 = blk + 2u + sub_l * 8u;
        const uint aux1 = iq_ld_u32_unaligned(p8 + 4u);
        const float db = (d * 4194304.0f) * (0.5f + float(aux1 >> 28));
        const ushort q2 = iq_ld_u16(p8 + hlf * 2u);
        const uint ash = hlf * 14u;

        #define IQ2XXS_M8(IDX, ASH, L_OFF) { \
            const uint2 g = tbl->iq2xxs_grid[IDX]; \
            const uint s  = iq_parity_signs((aux1 >> (ASH)) & 127u); \
            half2 a02, a13, b02, b13; \
            iq_unpack4_subnorm_h2(g.x, s,      a02, a13); \
            iq_unpack4_subnorm_h2(g.y, s >> 4, b02, b13); \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                const uint4 xv = x4[ulong(t) * x_row_u4 + xb4 + ulong(L_OFF)]; \
                const float4 f0 = iq_bf4_to_f4(xv.xy); \
                const float4 f1 = iq_bf4_to_f4(xv.zw); \
                float dt = metal::fma(float(a02.x), f0.x, metal::fma(float(a13.x), f0.y, metal::fma(float(a02.y), f0.z, float(a13.y) * f0.w))); \
                dt = metal::fma(float(b02.x), f1.x, metal::fma(float(b13.x), f1.y, metal::fma(float(b02.y), f1.z, metal::fma(float(b13.y), f1.w, dt)))); \
                acc[t] = metal::fma(db, dt, acc[t]); \
            } \
        }
        IQ2XXS_M8(q2 & 0xFFu, ash,      0u);
        IQ2XXS_M8(q2 >> 8,    ash + 7u, 1u);
        #undef IQ2XXS_M8
        return;
    }

    if (FMT == IQ_FMT_IQ1M) {
        const ushort4 sc = *(reinterpret_cast<const device ushort4*>(blk + 48u));
        const ushort d_u16 = (sc.x >> 12)
                           | ((sc.y >> 8) & 0x00F0u)
                           | ((sc.z >> 4) & 0x0F00u)
                           | (sc.w & 0xF000u);
        const float d = float(as_type<half>(d_u16));
        const uint sc_w = uint(sc[sub_l >> 1]);
        const uint sh   = (sub_l & 1u) * 6u + hlf * 3u;
        const float dl  = d * float(2u * ((sc_w >> sh) & 7u) + 1u);
        const float dl24 = dl * 16777216.0f;

        const ushort qs2 = iq_ld_u16(blk + sub_l * 4u + hlf * 2u);
        const uint qh    = uint(blk[32u + sub_l * 2u + hlf]);
        const uint idx0  = (uint(qs2) & 0xFFu) | ((qh << 8) & 0x700u);
        const uint idx1  = (uint(qs2) >> 8)    | ((qh << 4) & 0x700u);
        const float dmb0 = dl * (((qh & 0x08u) != 0u) ? -1.125f : -0.875f);
        const float dmb1 = dl * (((qh & 0x80u) != 0u) ? -1.125f : -0.875f);

        #define IQ1M_M8(IDX, DMB, L_OFF) { \
            const uint g = uint(tbl->iq1s_grid[IDX]); \
            const half2 c02 = as_type<half2>((g & 0x0003u)         | ((g & 0x0030u) << 12)); \
            const half2 c13 = as_type<half2>(((g >> 2) & 0x0003u)  | ((g & 0x00C0u) << 10)); \
            const half2 c46 = as_type<half2>(((g >> 8) & 0x0003u)  | ((g & 0x3000u) <<  4)); \
            const half2 c57 = as_type<half2>(((g >> 10) & 0x0003u) | ((g & 0xC000u) <<  2)); \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                const uint4 xv = x4[ulong(t) * x_row_u4 + xb4 + ulong(L_OFF)]; \
                const float4 f0 = iq_bf4_to_f4(xv.xy); \
                const float4 f1 = iq_bf4_to_f4(xv.zw); \
                const float4 s  = f0 + f1; \
                float dc = metal::fma(float(c02.x), f0.x, metal::fma(float(c13.x), f0.y, metal::fma(float(c02.y), f0.z, float(c13.y) * f0.w))); \
                dc = metal::fma(float(c46.x), f1.x, metal::fma(float(c57.x), f1.y, metal::fma(float(c46.y), f1.z, metal::fma(float(c57.y), f1.w, dc)))); \
                acc[t] = metal::fma(dl24, dc, metal::fma(DMB, (s.x + s.y) + (s.z + s.w), acc[t])); \
            } \
        }
        IQ1M_M8(idx0, dmb0, 0u);
        IQ1M_M8(idx1, dmb1, 1u);
        #undef IQ1M_M8
        return;
    }

    // IQ_FMT_Q6K (210 B)
    {
        const float d = float(iq_ld_half(blk + 208u));
        const uint half_idx = sub_l >> 2;
        const uint quad     = sub_l & 3u;
        const uint off      = hlf * 16u;
        const device uchar* ql = blk + half_idx * 64u + (quad & 1u) * 32u + off;
        const device uchar* qh = blk + 128u + half_idx * 32u + off;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
        const uint ql_sh = (quad >> 1) * 4u;
        const uint qh_sh = quad * 2u;
        const float dl   = d * float(sc[quad * 2u + hlf]);
        const float dl24 = dl * 16777216.0f;
        const float ml   = -32.0f * dl;

        #define Q6K_M8(BOFF, L_OFF) { \
            const uint qa = ((iq_ld_u32_unaligned(ql + (BOFF)) >> ql_sh) & 0x0F0F0F0Fu) \
                          | (((iq_ld_u32_unaligned(qh + (BOFF)) >> qh_sh) & 0x03030303u) << 4); \
            const uint qb = ((iq_ld_u32_unaligned(ql + (BOFF) + 4u) >> ql_sh) & 0x0F0F0F0Fu) \
                          | (((iq_ld_u32_unaligned(qh + (BOFF) + 4u) >> qh_sh) & 0x03030303u) << 4); \
            const half2 a02 = as_type<half2>(qa & 0x003F003Fu), a13 = as_type<half2>((qa >> 8) & 0x003F003Fu); \
            const half2 b02 = as_type<half2>(qb & 0x003F003Fu), b13 = as_type<half2>((qb >> 8) & 0x003F003Fu); \
            _Pragma("unroll") \
            for (uint t = 0u; t < B_STATIC; ++t) { \
                const uint4 xv = x4[ulong(t) * x_row_u4 + xb4 + ulong(L_OFF)]; \
                const float4 f0 = iq_bf4_to_f4(xv.xy); \
                const float4 f1 = iq_bf4_to_f4(xv.zw); \
                const float4 s  = f0 + f1; \
                float dq = metal::fma(float(a02.x), f0.x, metal::fma(float(a13.x), f0.y, metal::fma(float(a02.y), f0.z, float(a13.y) * f0.w))); \
                dq = metal::fma(float(b02.x), f1.x, metal::fma(float(b13.x), f1.y, metal::fma(float(b02.y), f1.z, metal::fma(float(b13.y), f1.w, dq)))); \
                acc[t] = metal::fma(dl24, dq, metal::fma(ml, (s.x + s.y) + (s.z + s.w), acc[t])); \
            } \
        }
        Q6K_M8(0u, 0u);
        Q6K_M8(8u, 1u);
        #undef Q6K_M8
    }
}

// =============================================================================
// Per-Format 16-Element Half Dequant into Strided Transposed TG Column
// =============================================================================

template <uint FMT>
static inline void iq_dequant16_col(
    const device uchar*     blk,
    uint                    sub_l,
    uint                    hlf,
    const device IqTables*      tbl,
    threadgroup half*       dst,
    uint                    stride)
{
    if (FMT == IQ_FMT_Q5K) {
        const half2 dm = *(reinterpret_cast<const device half2*>(blk));
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        uchar sc, mn;
        if (sub_l < 4u) {
            sc = blk[4u + sub_l] & 63u;
            mn = blk[8u + sub_l] & 63u;
        } else {
            sc = (blk[8u + sub_l] & 0x0Fu) | ((blk[sub_l] >> 6) << 4);
            mn = (blk[8u + sub_l] >> 4)    | ((blk[4u + sub_l] >> 6) << 4);
        }
        const half4 dl_h = half4(half(d * float(sc)));
        const half4 ml_h = half4(half(-dmin * float(mn)));
        const uint j = sub_l >> 1;
        const uint ql_sh = (sub_l & 1u) * 4u;
        const uint qh_sh = sub_l;
        const uint off = hlf * 16u;
        const device uint* qh4 = reinterpret_cast<const device uint*>(blk + 16u + off);
        const device uint* ql4 = reinterpret_cast<const device uint*>(blk + 48u + j * 32u + off);

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint q = ((ql4[g] >> ql_sh) & 0x0F0F0F0Fu)
                         | (((qh4[g] >> qh_sh) & 0x01010101u) << 4);
            const half4 w = metal::fma(half4(as_type<uchar4>(q)), dl_h, ml_h);
            dst[(g * 4u + 0u) * stride] = w.x;
            dst[(g * 4u + 1u) * stride] = w.y;
            dst[(g * 4u + 2u) * stride] = w.z;
            dst[(g * 4u + 3u) * stride] = w.w;
        }
        return;
    }

    if (FMT == IQ_FMT_IQ4XS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint scales_h = uint(iq_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu)
                      | (((scales_h >> (sub_l * 2u)) & 3u) << 4);
        const half dl = half(d * float(int(ls) - 32));
        const device uint* q4 = reinterpret_cast<const device uint*>(blk + 8u + sub_l * 16u);
        const uint sh = hlf * 4u;

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uchar4 qb = as_type<uchar4>((q4[g] >> sh) & 0x0F0F0F0Fu);
            dst[(g * 4u + 0u) * stride] = dl * iq_kvalues_iq4nl_h[qb.x];
            dst[(g * 4u + 1u) * stride] = dl * iq_kvalues_iq4nl_h[qb.y];
            dst[(g * 4u + 2u) * stride] = dl * iq_kvalues_iq4nl_h[qb.z];
            dst[(g * 4u + 3u) * stride] = dl * iq_kvalues_iq4nl_h[qb.w];
        }
        return;
    }

    if (FMT == IQ_FMT_IQ3S) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[106u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu;
        const float db24 = (d * 16777216.0f) * float(1u + 2u * sc_nib);
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const ushort sg = iq_ld_u16(blk + 74u + sub_l * 4u + hlf * 2u);

        const uint g0 = tbl->iq3s_grid[(qs.x & 0xFFu) | ((qh_b & 1u) << 8)];
        const uint g1 = tbl->iq3s_grid[(qs.x >> 8)    | (((qh_b >> 1) & 1u) << 8)];
        const uint g2 = tbl->iq3s_grid[(qs.y & 0xFFu) | (((qh_b >> 2) & 1u) << 8)];
        const uint g3 = tbl->iq3s_grid[(qs.y >> 8)    | (((qh_b >> 3) & 1u) << 8)];
        const uint s0 = uint(sg & 0xFFu);
        const uint s1 = uint(sg >> 8);
        iq_dequant4_u32_signed_col(g0, s0,      db24, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_col(g1, s0 >> 4, db24, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_col(g2, s1,      db24, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_col(g3, s1 >> 4, db24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ3XXS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint aux32 = iq_ld_u32_unaligned(blk + 66u + sub_l * 4u);
        const float db24 = (d * 8388608.0f) * (0.5f + float(aux32 >> 28));
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);
        const uint ash = hlf * 14u;

        const uint g0 = tbl->iq3xxs_grid[qs.x & 0xFFu];
        const uint g1 = tbl->iq3xxs_grid[qs.x >> 8];
        const uint g2 = tbl->iq3xxs_grid[qs.y & 0xFFu];
        const uint g3 = tbl->iq3xxs_grid[qs.y >> 8];
        const uint s0 = iq_parity_signs((aux32 >> ash) & 127u);
        const uint s1 = iq_parity_signs((aux32 >> (ash + 7u)) & 127u);
        iq_dequant4_u32_signed_col(g0, s0,      db24, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_col(g1, s0 >> 4, db24, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_col(g2, s1,      db24, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_col(g3, s1 >> 4, db24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2S) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[74u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl24 = (d * 4194304.0f) * (0.5f + float(sc_nib));
        const uint qh_b = uint(blk[66u + sub_l]) >> (hlf * 4u);
        const ushort qs = iq_ld_u16(blk + 2u + sub_l * 4u + hlf * 2u);
        const ushort sg = iq_ld_u16(blk + 34u + sub_l * 4u + hlf * 2u);

        const uint2 g0 = tbl->iq2s_grid[(qs & 0xFFu) | ((qh_b & 3u) << 8)];
        const uint2 g1 = tbl->iq2s_grid[(qs >> 8)    | (((qh_b >> 2) & 3u) << 8)];
        const uint s0  = uint(sg & 0xFFu);
        const uint s1  = uint(sg >> 8);
        iq_dequant4_u32_signed_col(g0.x, s0,      dl24, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_col(g0.y, s0 >> 4, dl24, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_col(g1.x, s1,      dl24, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_col(g1.y, s1 >> 4, dl24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2XS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[66u + sub_l]) >> (hlf * 4u)) & 0x0Fu;
        const float dl24 = (d * 4194304.0f) * (0.5f + float(sc_nib));
        const ushort2 qs = iq_ld_u16x2(blk + 2u + sub_l * 8u + hlf * 4u);

        const uint2 g0 = tbl->iq2xs_grid[qs.x & 511u];
        const uint2 g1 = tbl->iq2xs_grid[qs.y & 511u];
        const uint s0  = iq_parity_signs(uint(qs.x) >> 9);
        const uint s1  = iq_parity_signs(uint(qs.y) >> 9);
        iq_dequant4_u32_signed_col(g0.x, s0,      dl24, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_col(g0.y, s0 >> 4, dl24, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_col(g1.x, s1,      dl24, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_col(g1.y, s1 >> 4, dl24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2XXS) {
        const float d = float(iq_ld_half(blk + 0u));
        const device uchar* p8 = blk + 2u + sub_l * 8u;
        const uint aux1 = iq_ld_u32_unaligned(p8 + 4u);
        const float db24 = (d * 4194304.0f) * (0.5f + float(aux1 >> 28));
        const ushort q2 = iq_ld_u16(p8 + hlf * 2u);
        const uint ash = hlf * 14u;

        const uint2 g0 = tbl->iq2xxs_grid[q2 & 0xFFu];
        const uint2 g1 = tbl->iq2xxs_grid[q2 >> 8];
        const uint s0  = iq_parity_signs((aux1 >> ash) & 127u);
        const uint s1  = iq_parity_signs((aux1 >> (ash + 7u)) & 127u);
        iq_dequant4_u32_signed_col(g0.x, s0,      db24, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_col(g0.y, s0 >> 4, db24, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_col(g1.x, s1,      db24, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_col(g1.y, s1 >> 4, db24, dst + 12u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ1M) {
        const ushort4 sc = *(reinterpret_cast<const device ushort4*>(blk + 48u));
        const ushort d_u16 = (sc.x >> 12)
                           | ((sc.y >> 8) & 0x00F0u)
                           | ((sc.z >> 4) & 0x0F00u)
                           | (sc.w & 0xF000u);
        const float d = float(as_type<half>(d_u16));
        const uint sc_w = uint(sc[sub_l >> 1]);
        const uint sh   = (sub_l & 1u) * 6u + hlf * 3u;
        const float dl_f  = d * float(2u * ((sc_w >> sh) & 7u) + 1u);
        const float dl_24 = dl_f * 16777216.0f;

        const ushort qs2 = iq_ld_u16(blk + sub_l * 4u + hlf * 2u);
        const uint qh    = uint(blk[32u + sub_l * 2u + hlf]);
        const uint idx0  = (uint(qs2) & 0xFFu) | ((qh << 8) & 0x700u);
        const uint idx1  = (uint(qs2) >> 8)    | ((qh << 4) & 0x700u);
        const ushort g0  = tbl->iq1s_grid[idx0];
        const ushort g1  = tbl->iq1s_grid[idx1];
        const float dm0  = ((qh & 0x08u) != 0u) ? -1.125f : -0.875f;
        const float dm1  = ((qh & 0x80u) != 0u) ? -1.125f : -0.875f;

        iq_dequant8_iq1_col(g0, dl_24, dl_f * dm0, dst + 0u * stride, stride);
        iq_dequant8_iq1_col(g1, dl_24, dl_f * dm1, dst + 8u * stride, stride);
        return;
    }

    // IQ_FMT_Q6K (210 B)
    {
        const float d = float(iq_ld_half(blk + 208u));
        const uint half_idx = sub_l >> 2;
        const uint quad     = sub_l & 3u;
        const uint off      = hlf * 16u;
        const device uchar* ql = blk + half_idx * 64u + (quad & 1u) * 32u + off;
        const device uchar* qh = blk + 128u + half_idx * 32u + off;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
        const uint ql_sh = (quad >> 1) * 4u;
        const uint qh_sh = quad * 2u;
        const half dl = half(d * float(sc[quad * 2u + hlf]));

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint b0 = g * 4u;
            const uint q = ((iq_ld_u32_unaligned(ql + b0) >> ql_sh) & 0x0F0F0F0Fu)
                         | (((iq_ld_u32_unaligned(qh + b0) >> qh_sh) & 0x03030303u) << 4);
            const half4 w = (half4(as_type<uchar4>(q)) - half4(32.0h)) * dl;
            dst[(b0 + 0u) * stride] = w.x;
            dst[(b0 + 1u) * stride] = w.y;
            dst[(b0 + 2u) * stride] = w.z;
            dst[(b0 + 3u) * stride] = w.w;
        }
    }
}

// Fast pure-FP16 4-weight signed dequant for 1-SG smallb/lm_head_batch/shortlist:
// `(g & 0x00FF00FFu) | 0x64006400u` = half2(1024 + b0, 1024 + b2) (bit-exact!),
// `- 1024.0h` * scale in 2x-rate Apple7 FP16 ALU, then XOR sign bits.
static inline void iq_dequant4_u32_signed_h2_col(
    uint g, uint s4, half scale, threadgroup half* dst, uint stride)
{
    const uint smx = ((s4 & 5u)  * 0x20008000u) & 0x80008000u;
    const uint smy = ((s4 & 10u) * 0x10004000u) & 0x80008000u;
    const half2 m02 = (as_type<half2>((g & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h)) * scale;
    const half2 m13 = (as_type<half2>(((g >> 8) & 0x00FF00FFu) | 0x64006400u) - half2(1024.0h)) * scale;
    const half2 w02 = as_type<half2>(as_type<uint>(m02) ^ smx);
    const half2 w13 = as_type<half2>(as_type<uint>(m13) ^ smy);
    dst[0u * stride] = w02.x;
    dst[1u * stride] = w13.x;
    dst[2u * stride] = w02.y;
    dst[3u * stride] = w13.y;
}

static inline void iq_dequant8_iq1_h2_col(
    ushort g16, half dl_h, half dl_bias_h, threadgroup half* dst, uint stride)
{
    const uint g = uint(g16);
    const half2 c02 = as_type<half2>((g & 0x0003u)        | ((g & 0x0030u) << 12) | 0x64006400u) - half2(1024.0h);
    const half2 c13 = as_type<half2>(((g >> 2) & 0x0003u) | ((g & 0x00C0u) << 10) | 0x64006400u) - half2(1024.0h);
    const half2 c46 = as_type<half2>(((g >> 8) & 0x0003u) | ((g & 0x3000u) <<  4) | 0x64006400u) - half2(1024.0h);
    const half2 c57 = as_type<half2>(((g >> 10) & 0x0003u)| ((g & 0xC000u) <<  2) | 0x64006400u) - half2(1024.0h);
    const half2 w02 = metal::fma(c02, dl_h, dl_bias_h);
    const half2 w13 = metal::fma(c13, dl_h, dl_bias_h);
    const half2 w46 = metal::fma(c46, dl_h, dl_bias_h);
    const half2 w57 = metal::fma(c57, dl_h, dl_bias_h);
    dst[0u * stride] = w02.x;
    dst[1u * stride] = w13.x;
    dst[2u * stride] = w02.y;
    dst[3u * stride] = w13.y;
    dst[4u * stride] = w46.x;
    dst[5u * stride] = w57.x;
    dst[6u * stride] = w46.y;
    dst[7u * stride] = w57.y;
}

// =============================================================================
// Per-Format 32-Element Half Dequant into Strided Transposed TG Column
// (1-SG TG=32 smallb / lm_head_batch / shortlist: uses `device` L1 gather cache
//  for 32-row divergent LUT lookups + pure-FP16 2x-rate half2 unpack!)
// =============================================================================

template <uint FMT>
static inline void iq_dequant32_col(
    const device uchar*     blk,
    uint                    sub_l,
    const device IqTables*  tbl,
    threadgroup half*       dst,
    uint                    stride)
{
    if (FMT == IQ_FMT_Q5K) {
        const half2 dm = *(reinterpret_cast<const device half2*>(blk));
        const float d    = float(dm.x);
        const float dmin = float(dm.y);
        uchar sc, mn;
        if (sub_l < 4u) {
            sc = blk[4u + sub_l] & 63u;
            mn = blk[8u + sub_l] & 63u;
        } else {
            sc = (blk[8u + sub_l] & 0x0Fu) | ((blk[sub_l] >> 6) << 4);
            mn = (blk[8u + sub_l] >> 4)    | ((blk[4u + sub_l] >> 6) << 4);
        }
        const half4 dl_h = half4(half(d * float(sc)));
        const half4 ml_h = half4(half(-dmin * float(mn)));
        const uint j = sub_l >> 1;
        const uint ql_sh = (sub_l & 1u) * 4u;
        const uint qh_sh = sub_l;
        const device uint* qh4 = reinterpret_cast<const device uint*>(blk + 16u);
        const device uint* ql4 = reinterpret_cast<const device uint*>(blk + 48u + j * 32u);

        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const uint q = ((ql4[g] >> ql_sh) & 0x0F0F0F0Fu)
                         | (((qh4[g] >> qh_sh) & 0x01010101u) << 4);
            const half4 w = metal::fma(half4(as_type<uchar4>(q)), dl_h, ml_h);
            dst[(g * 4u + 0u) * stride] = w.x;
            dst[(g * 4u + 1u) * stride] = w.y;
            dst[(g * 4u + 2u) * stride] = w.z;
            dst[(g * 4u + 3u) * stride] = w.w;
        }
        return;
    }

    if (FMT == IQ_FMT_IQ4XS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint scales_h = uint(iq_ld_u16(blk + 2u));
        const uint ls = ((uint(blk[4u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu)
                      | (((scales_h >> (sub_l * 2u)) & 3u) << 4);
        const half dl = half(d * float(int(ls) - 32));
        const device uint* q4 = reinterpret_cast<const device uint*>(blk + 8u + sub_l * 16u);

        #pragma unroll
        for (uint g = 0u; g < 4u; ++g) {
            const uint qw = q4[g];
            const uchar4 lo = as_type<uchar4>(qw & 0x0F0F0F0Fu);
            const uchar4 hi = as_type<uchar4>((qw >> 4) & 0x0F0F0F0Fu);
            dst[(g * 4u +  0u) * stride] = dl * iq_kvalues_iq4nl_h[lo.x];
            dst[(g * 4u +  1u) * stride] = dl * iq_kvalues_iq4nl_h[lo.y];
            dst[(g * 4u +  2u) * stride] = dl * iq_kvalues_iq4nl_h[lo.z];
            dst[(g * 4u +  3u) * stride] = dl * iq_kvalues_iq4nl_h[lo.w];
            dst[(g * 4u + 16u) * stride] = dl * iq_kvalues_iq4nl_h[hi.x];
            dst[(g * 4u + 17u) * stride] = dl * iq_kvalues_iq4nl_h[hi.y];
            dst[(g * 4u + 18u) * stride] = dl * iq_kvalues_iq4nl_h[hi.z];
            dst[(g * 4u + 19u) * stride] = dl * iq_kvalues_iq4nl_h[hi.w];
        }
        return;
    }

    if (FMT == IQ_FMT_IQ3S) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint sc_nib = (uint(blk[106u + (sub_l >> 1)]) >> ((sub_l & 1u) * 4u)) & 0x0Fu;
        const half db_h = half(d * float(1u + 2u * sc_nib));
        const uint qh_b = uint(blk[66u + sub_l]);
        const ushort2 qa = iq_ld_u16x2(blk + 2u + sub_l * 8u);
        const ushort2 qb = iq_ld_u16x2(blk + 6u + sub_l * 8u);
        const uint sg    = iq_ld_u32_unaligned(blk + 74u + sub_l * 4u);

        iq_dequant4_u32_signed_h2_col(tbl->iq3s_grid[(qa.x & 0xFFu) | ((qh_b & 1u) << 8)],         sg,       db_h, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3s_grid[(qa.x >> 8)    | (((qh_b >> 1) & 1u) << 8)],  sg >>  4, db_h, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3s_grid[(qa.y & 0xFFu) | (((qh_b >> 2) & 1u) << 8)],  sg >>  8, db_h, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3s_grid[(qa.y >> 8)    | (((qh_b >> 3) & 1u) << 8)],  sg >> 12, db_h, dst + 12u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3s_grid[(qb.x & 0xFFu) | (((qh_b >> 4) & 1u) << 8)],  sg >> 16, db_h, dst + 16u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3s_grid[(qb.x >> 8)    | (((qh_b >> 5) & 1u) << 8)],  sg >> 20, db_h, dst + 20u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3s_grid[(qb.y & 0xFFu) | (((qh_b >> 6) & 1u) << 8)],  sg >> 24, db_h, dst + 24u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3s_grid[(qb.y >> 8)    | (((qh_b >> 7) & 1u) << 8)],  sg >> 28, db_h, dst + 28u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ3XXS) {
        const float d = float(iq_ld_half(blk + 0u));
        const uint aux32 = iq_ld_u32_unaligned(blk + 66u + sub_l * 4u);
        const half db_h = half(0.5f * d * (0.5f + float(aux32 >> 28)));
        const ushort2 qa = iq_ld_u16x2(blk + 2u + sub_l * 8u);
        const ushort2 qb = iq_ld_u16x2(blk + 6u + sub_l * 8u);

        const uint s0 = iq_parity_signs(aux32 & 127u);
        const uint s1 = iq_parity_signs((aux32 >>  7) & 127u);
        const uint s2 = iq_parity_signs((aux32 >> 14) & 127u);
        const uint s3 = iq_parity_signs((aux32 >> 21) & 127u);
        iq_dequant4_u32_signed_h2_col(tbl->iq3xxs_grid[qa.x & 0xFFu], s0,      db_h, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3xxs_grid[qa.x >> 8],    s0 >> 4, db_h, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3xxs_grid[qa.y & 0xFFu], s1,      db_h, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3xxs_grid[qa.y >> 8],    s1 >> 4, db_h, dst + 12u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3xxs_grid[qb.x & 0xFFu], s2,      db_h, dst + 16u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3xxs_grid[qb.x >> 8],    s2 >> 4, db_h, dst + 20u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3xxs_grid[qb.y & 0xFFu], s3,      db_h, dst + 24u * stride, stride);
        iq_dequant4_u32_signed_h2_col(tbl->iq3xxs_grid[qb.y >> 8],    s3 >> 4, db_h, dst + 28u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2S) {
        const float d   = float(iq_ld_half(blk + 0u));
        const uint sc_b = uint(blk[74u + sub_l]);
        const half dl0  = half(0.25f * d * (0.5f + float(sc_b & 0x0Fu)));
        const half dl1  = half(0.25f * d * (0.5f + float(sc_b >> 4)));
        const uint qh_b = uint(blk[66u + sub_l]);
        const uint qs   = iq_ld_u32_unaligned(blk + 2u + sub_l * 4u);
        const uint sg   = iq_ld_u32_unaligned(blk + 34u + sub_l * 4u);

        const uint2 g0 = tbl->iq2s_grid[(qs         & 0xFFu) | ((qh_b & 3u) << 8)];
        const uint2 g1 = tbl->iq2s_grid[((qs >>  8) & 0xFFu) | (((qh_b >> 2) & 3u) << 8)];
        const uint2 g2 = tbl->iq2s_grid[((qs >> 16) & 0xFFu) | (((qh_b >> 4) & 3u) << 8)];
        const uint2 g3 = tbl->iq2s_grid[(qs >> 24)           | (((qh_b >> 6) & 3u) << 8)];
        iq_dequant4_u32_signed_h2_col(g0.x, sg,       dl0, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g0.y, sg >>  4, dl0, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g1.x, sg >>  8, dl0, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g1.y, sg >> 12, dl0, dst + 12u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g2.x, sg >> 16, dl1, dst + 16u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g2.y, sg >> 20, dl1, dst + 20u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g3.x, sg >> 24, dl1, dst + 24u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g3.y, sg >> 28, dl1, dst + 28u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2XS) {
        const float d   = float(iq_ld_half(blk + 0u));
        const uint sc_b = uint(blk[66u + sub_l]);
        const half dl0  = half(0.25f * d * (0.5f + float(sc_b & 0x0Fu)));
        const half dl1  = half(0.25f * d * (0.5f + float(sc_b >> 4)));
        const ushort2 qa = iq_ld_u16x2(blk + 2u + sub_l * 8u);
        const ushort2 qb = iq_ld_u16x2(blk + 6u + sub_l * 8u);

        const uint2 g0 = tbl->iq2xs_grid[qa.x & 511u];
        const uint2 g1 = tbl->iq2xs_grid[qa.y & 511u];
        const uint2 g2 = tbl->iq2xs_grid[qb.x & 511u];
        const uint2 g3 = tbl->iq2xs_grid[qb.y & 511u];
        const uint s0 = iq_parity_signs(uint(qa.x) >> 9);
        const uint s1 = iq_parity_signs(uint(qa.y) >> 9);
        const uint s2 = iq_parity_signs(uint(qb.x) >> 9);
        const uint s3 = iq_parity_signs(uint(qb.y) >> 9);
        iq_dequant4_u32_signed_h2_col(g0.x, s0,      dl0, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g0.y, s0 >> 4, dl0, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g1.x, s1,      dl0, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g1.y, s1 >> 4, dl0, dst + 12u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g2.x, s2,      dl1, dst + 16u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g2.y, s2 >> 4, dl1, dst + 20u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g3.x, s3,      dl1, dst + 24u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g3.y, s3 >> 4, dl1, dst + 28u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ2XXS) {
        const float d = float(iq_ld_half(blk + 0u));
        const device uchar* p8 = blk + 2u + sub_l * 8u;
        const uint q4   = iq_ld_u32_unaligned(p8);
        const uint aux1 = iq_ld_u32_unaligned(p8 + 4u);
        const half db_h = half(0.25f * d * (0.5f + float(aux1 >> 28)));

        const uint2 g0 = tbl->iq2xxs_grid[q4 & 0xFFu];
        const uint2 g1 = tbl->iq2xxs_grid[(q4 >>  8) & 0xFFu];
        const uint2 g2 = tbl->iq2xxs_grid[(q4 >> 16) & 0xFFu];
        const uint2 g3 = tbl->iq2xxs_grid[q4 >> 24];
        const uint s0 = iq_parity_signs(aux1 & 127u);
        const uint s1 = iq_parity_signs((aux1 >>  7) & 127u);
        const uint s2 = iq_parity_signs((aux1 >> 14) & 127u);
        const uint s3 = iq_parity_signs((aux1 >> 21) & 127u);
        iq_dequant4_u32_signed_h2_col(g0.x, s0,      db_h, dst +  0u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g0.y, s0 >> 4, db_h, dst +  4u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g1.x, s1,      db_h, dst +  8u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g1.y, s1 >> 4, db_h, dst + 12u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g2.x, s2,      db_h, dst + 16u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g2.y, s2 >> 4, db_h, dst + 20u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g3.x, s3,      db_h, dst + 24u * stride, stride);
        iq_dequant4_u32_signed_h2_col(g3.y, s3 >> 4, db_h, dst + 28u * stride, stride);
        return;
    }

    if (FMT == IQ_FMT_IQ1M) {
        const ushort4 sc = *(reinterpret_cast<const device ushort4*>(blk + 48u));
        const ushort d_u16 = (sc.x >> 12)
                           | ((sc.y >> 8) & 0x00F0u)
                           | ((sc.z >> 4) & 0x0F00u)
                           | (sc.w & 0xF000u);
        const float d = float(as_type<half>(d_u16));
        const uint sc_w = uint(sc[sub_l >> 1]);
        const uint sh0  = (sub_l & 1u) * 6u;
        const float dl0 = d * float(2u * ((sc_w >> sh0) & 7u) + 1u);
        const float dl1 = d * float(2u * ((sc_w >> (sh0 + 3u)) & 7u) + 1u);

        const uint qs4  = *(reinterpret_cast<const device uint*>(blk + sub_l * 4u));
        const uint qh2  = uint(iq_ld_u16(blk + 32u + sub_l * 2u));
        const uint qh0  = qh2 & 0xFFu;
        const uint qh1  = qh2 >> 8;

        const ushort g0 = tbl->iq1s_grid[(qs4         & 0xFFu) | ((qh0 << 8) & 0x700u)];
        const ushort g1 = tbl->iq1s_grid[((qs4 >>  8) & 0xFFu) | ((qh0 << 4) & 0x700u)];
        const ushort g2 = tbl->iq1s_grid[((qs4 >> 16) & 0xFFu) | ((qh1 << 8) & 0x700u)];
        const ushort g3 = tbl->iq1s_grid[(qs4 >> 24)           | ((qh1 << 4) & 0x700u)];
        const half dl0_h = half(dl0);
        const half dl1_h = half(dl1);
        const half b0_h = half(dl0 * (((qh0 & 0x08u) != 0u) ? -1.125f : -0.875f));
        const half b1_h = half(dl0 * (((qh0 & 0x80u) != 0u) ? -1.125f : -0.875f));
        const half b2_h = half(dl1 * (((qh1 & 0x08u) != 0u) ? -1.125f : -0.875f));
        const half b3_h = half(dl1 * (((qh1 & 0x80u) != 0u) ? -1.125f : -0.875f));

        iq_dequant8_iq1_h2_col(g0, dl0_h, b0_h, dst +  0u * stride, stride);
        iq_dequant8_iq1_h2_col(g1, dl0_h, b1_h, dst +  8u * stride, stride);
        iq_dequant8_iq1_h2_col(g2, dl1_h, b2_h, dst + 16u * stride, stride);
        iq_dequant8_iq1_h2_col(g3, dl1_h, b3_h, dst + 24u * stride, stride);
        return;
    }

    // IQ_FMT_Q6K (210 B)
    {
        const float d = float(iq_ld_half(blk + 208u));
        const uint half_idx = sub_l >> 2;
        const uint quad     = sub_l & 3u;
        const device uchar* ql = blk + half_idx * 64u + (quad & 1u) * 32u;
        const device uchar* qh = blk + 128u + half_idx * 32u;
        const device char*  sc = reinterpret_cast<const device char*>(blk + 192u + half_idx * 8u);
        const uint ql_sh = (quad >> 1) * 4u;
        const uint qh_sh = quad * 2u;
        const half dl0 = half(d * float(sc[quad * 2u + 0u]));
        const half dl1 = half(d * float(sc[quad * 2u + 1u]));

        #pragma unroll
        for (uint g = 0u; g < 8u; ++g) {
            const uint b0 = g * 4u;
            const half dl = (g < 4u) ? dl0 : dl1;
            const uint q = ((iq_ld_u32_unaligned(ql + b0) >> ql_sh) & 0x0F0F0F0Fu)
                         | (((iq_ld_u32_unaligned(qh + b0) >> qh_sh) & 0x03030303u) << 4);
            const half4 w = (half4(as_type<uchar4>(q)) - half4(32.0h)) * dl;
            dst[(b0 + 0u) * stride] = w.x;
            dst[(b0 + 1u) * stride] = w.y;
            dst[(b0 + 2u) * stride] = w.z;
            dst[(b0 + 3u) * stride] = w.w;
        }
    }
}

// =============================================================================
// 1. Zero-Barrier B = 1 GEMV -> BF16 (16 lanes/sb, NR0 = 4, 16 rows/TG, TG = 64)
//    Grid: ((M + 15) / 16, 1, 1), TG: (64, 1, 1)
// =============================================================================

template <uint FMT>
static inline void iq_gemv_t1_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device bfloat*          y,
    const device IqTables*      tbl,
    constant IqGemvParams&  p,
    uint tg_id, uint sg, uint lane)
{
    const uint sub_id = lane >> 4;
    const uint l16    = lane & 15u;
    const uint row0   = ((tg_id * 2u + sg) * 2u + sub_id) * 4u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);
    const uint r2 = metal::min(row0 + 2u, p.M - 1u);
    const uint r3 = metal::min(row0 + 3u, p.M - 1u);

    const uint  n_blocks = p.N >> 8;
    const ulong blk_b    = ulong(iq_block_bytes(FMT));
    const ulong row_b    = ulong(n_blocks) * blk_b;
    const device uchar* w0 = w + ulong(row0) * row_b;
    const device uchar* w1 = w + ulong(r1)   * row_b;
    const device uchar* w2 = w + ulong(r2)   * row_b;
    const device uchar* w3 = w + ulong(r3)   * row_b;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint b = 0u; b < n_blocks; ++b) {
        const ulong xb = ulong(b) * 32ul + ulong(l16) * 2ul;
        const uint4 u0 = x4[xb + 0ul];
        const uint4 u1 = x4[xb + 1ul];
        float4 x0 = iq_bf4_to_f4(u0.xy);
        float4 x1 = iq_bf4_to_f4(u0.zw);
        float4 x2 = iq_bf4_to_f4(u1.xy);
        float4 x3 = iq_bf4_to_f4(u1.zw);
        const float4 s01 = x0 + x1;
        const float4 s23 = x2 + x3;
        const float sx01 = (s01.x + s01.y) + (s01.z + s01.w);
        const float sx23 = (s23.x + s23.y) + (s23.z + s23.w);

        const ulong boff = ulong(b) * blk_b;
        acc0 += iq_dot16_f32<FMT>(w0 + boff, lane, tbl, x0, x1, x2, x3, sx01, sx23);
        acc1 += iq_dot16_f32<FMT>(w1 + boff, lane, tbl, x0, x1, x2, x3, sx01, sx23);
        acc2 += iq_dot16_f32<FMT>(w2 + boff, lane, tbl, x0, x1, x2, x3, sx01, sx23);
        acc3 += iq_dot16_f32<FMT>(w3 + boff, lane, tbl, x0, x1, x2, x3, sx01, sx23);
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(8));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(8));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(1));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(2));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(4));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(8));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(1));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(2));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(4));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(8));

    if (l16 == 0u) {
        y[row0] = bfloat(acc0);
        if (row0 + 1u < p.M) y[row0 + 1u] = bfloat(acc1);
        if (row0 + 2u < p.M) y[row0 + 2u] = bfloat(acc2);
        if (row0 + 3u < p.M) y[row0 + 3u] = bfloat(acc3);
    }
}

// =============================================================================
// 1b. Zero-Barrier B = 2..4 GEMV -> BF16 (16 lanes/sb, NR0 = 2, 8 rows/TG, TG = 64)
//     Grid: ((M + 7) / 8, 1, 1), TG: (64, 1, 1)
// =============================================================================

template <uint FMT, uint B_STATIC>
static inline void iq_gemv_t24_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device bfloat*          y,
    const device IqTables*      tbl,
    constant IqGemvParams&  p,
    uint tg_id, uint sg, uint lane)
{
    const uint sub_id = lane >> 4;
    const uint l16    = lane & 15u;
    const uint row0   = ((tg_id * 2u + sg) * 2u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint  n_blocks = p.N >> 8;
    const ulong blk_b    = ulong(iq_block_bytes(FMT));
    const ulong row_b    = ulong(n_blocks) * blk_b;
    const ulong x_row_u4 = ulong(p.N >> 3);
    const device uchar* w0 = w + ulong(row0) * row_b;
    const device uchar* w1 = w + ulong(r1)   * row_b;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    float acc0[B_STATIC], acc1[B_STATIC];
    #pragma unroll
    for (uint t = 0u; t < B_STATIC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (uint b = 0u; b < n_blocks; ++b) {
        const ulong xb4  = ulong(b) * 32ul + ulong(l16) * 2ul;
        const ulong boff = ulong(b) * blk_b;
        iq_dot16_multi<FMT, B_STATIC>(w0 + boff, lane, tbl, x4, xb4, x_row_u4, acc0);
        iq_dot16_multi<FMT, B_STATIC>(w1 + boff, lane, tbl, x4, xb4, x_row_u4, acc1);
    }

    #pragma unroll
    for (uint t = 0u; t < B_STATIC; ++t) {
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(1));
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(2));
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(4));
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(8));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(1));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(2));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(4));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(8));
    }

    if (l16 == 0u) {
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

// =============================================================================
// 2. Single-SG Hardware MMA Small-Batch (B >= 1, optimal B = 5..16) GEMV -> BF16
//    Single-SG (TG = 32, ZERO threadgroup_barrier -> simdgroup_barrier ONLY!),
//    BN = 32 rows/TG, BK = 32, 3,456 B TG SRAM (9 TGs/core on M1 Pro!).
//    Grid: ((M + 31) / 32, 1, 1), TG: (32, 1, 1)
// =============================================================================

template <uint FMT>
static inline void iq_gemv_smallb_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device bfloat*          y,
    const device IqTables*  tbl,
    constant IqGemvParams&  p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint tg_id, uint lane)
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    const uint  n_blocks = p.N >> 8;
    const uint  n_sub32  = p.N >> 5;
    const ulong blk_b    = ulong(iq_block_bytes(FMT));
    const ulong row_b    = ulong(n_blocks) * blk_b;
    const ulong x_row_u4 = ulong(p.N >> 3);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const uint w_row = metal::min(r0 + lane, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row) * row_b;
    threadgroup half* sw_col = sW + lane;

    const uint xb = lane >> 2; // 0..7
    const uint xk = lane & 3u; // 0..3 (8 bfloats = 32 K)
    threadgroup half4* sx_lo = reinterpret_cast<threadgroup half4*>(sX + xb * 36u + xk * 8u);
    threadgroup half4* sx_hi = reinterpret_cast<threadgroup half4*>(sX + (8u + xb) * 36u + xk * 8u);

    if (B <= 8u) {
        const device uint4* x4_lo = x4 + ulong(metal::min(xb, B - 1u)) * x_row_u4 + ulong(xk);
        simdgroup_float8x8 C0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C2 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 C3 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            {
                const uint4 xv = x4_lo[ulong(sub) * 4ul];
                sx_lo[0] = iq_bf4_u2_to_half4(xv.xy);
                sx_lo[1] = iq_bf4_u2_to_half4(xv.zw);
            }
            iq_dequant32_col<FMT>(w_row_ptr + ulong(sub >> 3) * blk_b, sub & 7u, tbl, sw_col, 36u);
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

        threadgroup float* myC = c_out;
        simdgroup_store(C0, myC +  0u, 32ul);
        simdgroup_store(C1, myC +  8u, 32ul);
        simdgroup_store(C2, myC + 16u, 32ul);
        simdgroup_store(C3, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if ((r0 + lane) < p.M) {
            for (uint r = 0u; r < B; ++r) {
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

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            {
                const uint4 xv0 = x4_lo[ulong(sub) * 4ul];
                sx_lo[0] = iq_bf4_u2_to_half4(xv0.xy);
                sx_lo[1] = iq_bf4_u2_to_half4(xv0.zw);
                const uint4 xv1 = x4_hi[ulong(sub) * 4ul];
                sx_hi[0] = iq_bf4_u2_to_half4(xv1.xy);
                sx_hi[1] = iq_bf4_u2_to_half4(xv1.zw);
            }
            iq_dequant32_col<FMT>(w_row_ptr + ulong(sub >> 3) * blk_b, sub & 7u, tbl, sw_col, 36u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul);
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul);
                simdgroup_multiply_accumulate(C00, A0, B0, C00);
                simdgroup_multiply_accumulate(C01, A0, B1, C01);
                simdgroup_multiply_accumulate(C02, A0, B2, C02);
                simdgroup_multiply_accumulate(C03, A0, B3, C03);
                simdgroup_multiply_accumulate(C10, A1, B0, C10);
                simdgroup_multiply_accumulate(C11, A1, B1, C11);
                simdgroup_multiply_accumulate(C12, A1, B2, C12);
                simdgroup_multiply_accumulate(C13, A1, B3, C13);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = c_out;
        simdgroup_store(C00, myC +  0u, 32ul);
        simdgroup_store(C01, myC +  8u, 32ul);
        simdgroup_store(C02, myC + 16u, 32ul);
        simdgroup_store(C03, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if ((r0 + lane) < p.M) {
            const uint n0 = metal::min(8u, nb);
            for (uint r = 0u; r < n0; ++r) {
                y[ulong(b0 + r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane]);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C10, myC +  0u, 32ul);
        simdgroup_store(C11, myC +  8u, 32ul);
        simdgroup_store(C12, myC + 16u, 32ul);
        simdgroup_store(C13, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if ((r0 + lane) < p.M && nb > 8u) {
            for (uint r = 0u; r < (nb - 8u); ++r) {
                y[ulong(b0 + 8u + r) * ulong(p.M) + ulong(r0 + lane)] = bfloat(myC[r * 32u + lane]);
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 3. High-Throughput Prefill MMA GEMM (BM = 32, BN = 64, BK = 32, 2D L2 Swizzle)
//    All 128 threads dequantize in parallel (2 threads/row x 16 weights/thread)!
//    Grid: ((M + 63) / 64, (B + 31) / 32, 1), TG: (128, 1, 1)
// =============================================================================

template <uint FMT>
static inline void iq_gemm_prefill_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device bfloat*          y,
    const device IqTables*      tbl,
    constant IqGemvParams&  p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint2 tgid, uint2 ntg, uint tid, uint sg, uint lane)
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
    const ulong blk_b    = ulong(iq_block_bytes(FMT));
    const ulong row_b    = ulong(n_blocks) * blk_b;

    const uint x_tok     = tid >> 2;
    const uint x_qtr     = tid & 3u;
    const uint x_row_idx = metal::min(t0 + x_tok, p.B - 1u);
    const device uint4* x4_row = reinterpret_cast<const device uint4*>(x)
        + ulong(x_row_idx) * ulong(p.N >> 3) + ulong(x_qtr);
    threadgroup half4* sx_dst4 = reinterpret_cast<threadgroup half4*>(sX + x_tok * 36u + x_qtr * 8u);

    const uint w_loc     = tid >> 1;
    const uint w_hlf     = tid & 1u;
    const uint w_row_idx = metal::min(r0 + w_loc, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row_idx) * row_b;
    threadgroup half* sw_col = sW + (w_hlf * 16u) * 72u + w_loc;

    for (uint sub = 0u; sub < n_sub32; ++sub) {
        {
            const uint4 xv = x4_row[ulong(sub) * 4ul];
            sx_dst4[0] = iq_bf4_u2_to_half4(xv.xy);
            sx_dst4[1] = iq_bf4_u2_to_half4(xv.zw);
        }
        iq_dequant16_col<FMT>(w_row_ptr + ulong(sub >> 3) * blk_b, sub & 7u, w_hlf, tbl, sw_col, 72u);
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

    threadgroup float* myC = c_out + sg * 128u;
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
// 4. LM Head B = 1 -> FP32 Logits (16 lanes/sb, NR0 = 4, 16 rows/TG, TG = 64)
//    Grid: ((M + 15) / 16, 1, 1), TG: (64, 1, 1)
// =============================================================================

template <uint FMT>
static inline void iq_lm_head_t1_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device float*           logits,
    const device IqTables*      tbl,
    constant IqGemvParams&  p,
    uint tg_id, uint sg, uint lane)
{
    const uint sub_id = lane >> 4;
    const uint l16    = lane & 15u;
    const uint row0   = ((tg_id * 2u + sg) * 2u + sub_id) * 4u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);
    const uint r2 = metal::min(row0 + 2u, p.M - 1u);
    const uint r3 = metal::min(row0 + 3u, p.M - 1u);

    const uint  n_blocks = p.N >> 8;
    const ulong blk_b    = ulong(iq_block_bytes(FMT));
    const ulong row_b    = ulong(n_blocks) * blk_b;
    const device uchar* w0 = w + ulong(row0) * row_b;
    const device uchar* w1 = w + ulong(r1)   * row_b;
    const device uchar* w2 = w + ulong(r2)   * row_b;
    const device uchar* w3 = w + ulong(r3)   * row_b;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    float acc0 = 0.0f;
    float acc1 = 0.0f;
    float acc2 = 0.0f;
    float acc3 = 0.0f;

    for (uint b = 0u; b < n_blocks; ++b) {
        const ulong xb = ulong(b) * 32ul + ulong(l16) * 2ul;
        const uint4 u0 = x4[xb + 0ul];
        const uint4 u1 = x4[xb + 1ul];
        float4 x0 = iq_bf4_to_f4(u0.xy);
        float4 x1 = iq_bf4_to_f4(u0.zw);
        float4 x2 = iq_bf4_to_f4(u1.xy);
        float4 x3 = iq_bf4_to_f4(u1.zw);
        const float4 s01 = x0 + x1;
        const float4 s23 = x2 + x3;
        const float sx01 = (s01.x + s01.y) + (s01.z + s01.w);
        const float sx23 = (s23.x + s23.y) + (s23.z + s23.w);

        const ulong boff = ulong(b) * blk_b;
        acc0 += iq_dot16_f32<FMT>(w0 + boff, lane, tbl, x0, x1, x2, x3, sx01, sx23);
        acc1 += iq_dot16_f32<FMT>(w1 + boff, lane, tbl, x0, x1, x2, x3, sx01, sx23);
        acc2 += iq_dot16_f32<FMT>(w2 + boff, lane, tbl, x0, x1, x2, x3, sx01, sx23);
        acc3 += iq_dot16_f32<FMT>(w3 + boff, lane, tbl, x0, x1, x2, x3, sx01, sx23);
    }

    acc0 += metal::simd_shuffle_xor(acc0, ushort(1));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(2));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(4));
    acc0 += metal::simd_shuffle_xor(acc0, ushort(8));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(1));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(2));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(4));
    acc1 += metal::simd_shuffle_xor(acc1, ushort(8));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(1));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(2));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(4));
    acc2 += metal::simd_shuffle_xor(acc2, ushort(8));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(1));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(2));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(4));
    acc3 += metal::simd_shuffle_xor(acc3, ushort(8));

    if (l16 == 0u) {
        logits[row0] = iq_apply_logit_post(acc0, p.logit_scale, p.softcap);
        if (row0 + 1u < p.M) logits[row0 + 1u] = iq_apply_logit_post(acc1, p.logit_scale, p.softcap);
        if (row0 + 2u < p.M) logits[row0 + 2u] = iq_apply_logit_post(acc2, p.logit_scale, p.softcap);
        if (row0 + 3u < p.M) logits[row0 + 3u] = iq_apply_logit_post(acc3, p.logit_scale, p.softcap);
    }
}

template <uint FMT, uint B_STATIC>
static inline void iq_lm_head_t24_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device float*           logits,
    const device IqTables*      tbl,
    constant IqGemvParams&  p,
    uint tg_id, uint sg, uint lane)
{
    const uint sub_id = lane >> 4;
    const uint l16    = lane & 15u;
    const uint row0   = ((tg_id * 2u + sg) * 2u + sub_id) * 2u;
    if (row0 >= p.M) {
        return;
    }
    const uint r1 = metal::min(row0 + 1u, p.M - 1u);

    const uint  n_blocks = p.N >> 8;
    const ulong blk_b    = ulong(iq_block_bytes(FMT));
    const ulong row_b    = ulong(n_blocks) * blk_b;
    const ulong x_row_u4 = ulong(p.N >> 3);
    const device uchar* w0 = w + ulong(row0) * row_b;
    const device uchar* w1 = w + ulong(r1)   * row_b;
    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    float acc0[B_STATIC], acc1[B_STATIC];
    #pragma unroll
    for (uint t = 0u; t < B_STATIC; ++t) {
        acc0[t] = 0.0f;
        acc1[t] = 0.0f;
    }

    for (uint b = 0u; b < n_blocks; ++b) {
        const ulong xb4  = ulong(b) * 32ul + ulong(l16) * 2ul;
        const ulong boff = ulong(b) * blk_b;
        iq_dot16_multi<FMT, B_STATIC>(w0 + boff, lane, tbl, x4, xb4, x_row_u4, acc0);
        iq_dot16_multi<FMT, B_STATIC>(w1 + boff, lane, tbl, x4, xb4, x_row_u4, acc1);
    }

    #pragma unroll
    for (uint t = 0u; t < B_STATIC; ++t) {
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(1));
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(2));
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(4));
        acc0[t] += metal::simd_shuffle_xor(acc0[t], ushort(8));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(1));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(2));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(4));
        acc1[t] += metal::simd_shuffle_xor(acc1[t], ushort(8));
    }

    if (l16 == 0u) {
        const bool has_r1 = (row0 + 1u < p.M);
        #pragma unroll
        for (uint t = 0u; t < B_STATIC; ++t) {
            logits[ulong(t) * ulong(p.M) + ulong(row0)] = iq_apply_logit_post(acc0[t], p.logit_scale, p.softcap);
            if (has_r1) {
                logits[ulong(t) * ulong(p.M) + ulong(row0 + 1u)] = iq_apply_logit_post(acc1[t], p.logit_scale, p.softcap);
            }
        }
    }
}

// =============================================================================
// 5. Single-SG LM Head Batched (B >= 1) -> FP32 Logits (Fused logit_scale + softcap)
//    Grid: ((M + 31) / 32, 1, 1), TG: (32, 1, 1)
// =============================================================================

template <uint FMT>
static inline void iq_lm_head_batch_impl(
    const device bfloat*    x,
    const device uchar*     w,
    device float*           logits,
    const device IqTables*  tbl,
    constant IqGemvParams&  p,
    threadgroup half*       sX,
    threadgroup half*       sW,
    threadgroup float*      c_out,
    uint tg_id, uint lane)
{
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || r0 >= p.M) {
        return;
    }

    const uint  n_blocks = p.N >> 8;
    const uint  n_sub32  = p.N >> 5;
    const ulong blk_b    = ulong(iq_block_bytes(FMT));
    const ulong row_b    = ulong(n_blocks) * blk_b;
    const ulong x_row_u4 = ulong(p.N >> 3);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);
    const uint w_row = metal::min(r0 + lane, p.M - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row) * row_b;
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

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            {
                const uint4 xv = x4_lo[ulong(sub) * 4ul];
                sx_lo[0] = iq_bf4_u2_to_half4(xv.xy);
                sx_lo[1] = iq_bf4_u2_to_half4(xv.zw);
            }
            iq_dequant32_col<FMT>(w_row_ptr + ulong(sub >> 3) * blk_b, sub & 7u, tbl, sw_col, 36u);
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

        threadgroup float* myC = c_out;
        simdgroup_store(C0, myC +  0u, 32ul);
        simdgroup_store(C1, myC +  8u, 32ul);
        simdgroup_store(C2, myC + 16u, 32ul);
        simdgroup_store(C3, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if ((r0 + lane) < p.M) {
            for (uint r = 0u; r < B; ++r) {
                logits[ulong(r) * ulong(p.M) + ulong(r0 + lane)] =
                    iq_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap);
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

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            {
                const uint4 xv0 = x4_lo[ulong(sub) * 4ul];
                sx_lo[0] = iq_bf4_u2_to_half4(xv0.xy);
                sx_lo[1] = iq_bf4_u2_to_half4(xv0.zw);
                const uint4 xv1 = x4_hi[ulong(sub) * 4ul];
                sx_hi[0] = iq_bf4_u2_to_half4(xv1.xy);
                sx_hi[1] = iq_bf4_u2_to_half4(xv1.zw);
            }
            iq_dequant32_col<FMT>(w_row_ptr + ulong(sub >> 3) * blk_b, sub & 7u, tbl, sw_col, 36u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul);
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul);
                simdgroup_multiply_accumulate(C00, A0, B0, C00);
                simdgroup_multiply_accumulate(C01, A0, B1, C01);
                simdgroup_multiply_accumulate(C02, A0, B2, C02);
                simdgroup_multiply_accumulate(C03, A0, B3, C03);
                simdgroup_multiply_accumulate(C10, A1, B0, C10);
                simdgroup_multiply_accumulate(C11, A1, B1, C11);
                simdgroup_multiply_accumulate(C12, A1, B2, C12);
                simdgroup_multiply_accumulate(C13, A1, B3, C13);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = c_out;
        simdgroup_store(C00, myC +  0u, 32ul);
        simdgroup_store(C01, myC +  8u, 32ul);
        simdgroup_store(C02, myC + 16u, 32ul);
        simdgroup_store(C03, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if ((r0 + lane) < p.M) {
            const uint n0 = metal::min(8u, nb);
            for (uint r = 0u; r < n0; ++r) {
                logits[ulong(b0 + r) * ulong(p.M) + ulong(r0 + lane)] =
                    iq_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap);
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C10, myC +  0u, 32ul);
        simdgroup_store(C11, myC +  8u, 32ul);
        simdgroup_store(C12, myC + 16u, 32ul);
        simdgroup_store(C13, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if ((r0 + lane) < p.M && nb > 8u) {
            for (uint r = 0u; r < (nb - 8u); ++r) {
                logits[ulong(b0 + 8u + r) * ulong(p.M) + ulong(r0 + lane)] =
                    iq_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap);
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// 6. Single-SG LM Head Shortlist (16-row tiles, DFlash-2) -> FP32 Logits
//    Grid: ((m_active * 16 + 31) / 32, 1, 1), TG: (32, 1, 1)
// =============================================================================

template <uint FMT>
static inline void iq_lm_head_shortlist_impl(
    const device bfloat*         x,
    const device uchar*          w,
    const device uint*           tile_ids,
    device float*                out,
    const device IqTables*       tbl,
    constant IqShortlistParams&  p,
    threadgroup half*            sX,
    threadgroup half*            sW,
    threadgroup float*           c_out,
    uint tg_id, uint lane)
{
    const uint out_rows = p.m_active * 16u;
    const uint B  = p.B;
    const uint r0 = tg_id * 32u;
    if (B == 0u || out_rows == 0u || r0 >= out_rows) {
        return;
    }

    const uint  n_blocks = p.N >> 8;
    const uint  n_sub32  = p.N >> 5;
    const ulong blk_b    = ulong(iq_block_bytes(FMT));
    const ulong row_b    = ulong(n_blocks) * blk_b;
    const ulong x_row_u4 = ulong(p.N >> 3);

    const device uint4* x4 = reinterpret_cast<const device uint4*>(x);

    const uint dst_row = r0 + lane;
    const uint src_row = (dst_row < out_rows)
        ? (tile_ids[dst_row >> 4] * 16u + (lane & 15u))
        : p.valid_vocab;
    const bool valid_out = (dst_row < out_rows) && (src_row < p.valid_vocab);
    const uint w_row = metal::min(src_row, p.valid_vocab - 1u);
    const device uchar* w_row_ptr = w + ulong(w_row) * row_b;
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

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            {
                const uint4 xv = x4_lo[ulong(sub) * 4ul];
                sx_lo[0] = iq_bf4_u2_to_half4(xv.xy);
                sx_lo[1] = iq_bf4_u2_to_half4(xv.zw);
            }
            iq_dequant32_col<FMT>(w_row_ptr + ulong(sub >> 3) * blk_b, sub & 7u, tbl, sw_col, 36u);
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

        threadgroup float* myC = c_out;
        simdgroup_store(C0, myC +  0u, 32ul);
        simdgroup_store(C1, myC +  8u, 32ul);
        simdgroup_store(C2, myC + 16u, 32ul);
        simdgroup_store(C3, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (dst_row < out_rows) {
            for (uint r = 0u; r < B; ++r) {
                const float val = valid_out
                    ? iq_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap)
                    : -INFINITY;
                out[ulong(r) * ulong(out_rows) + ulong(dst_row)] = val;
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

        for (uint sub = 0u; sub < n_sub32; ++sub) {
            {
                const uint4 xv0 = x4_lo[ulong(sub) * 4ul];
                sx_lo[0] = iq_bf4_u2_to_half4(xv0.xy);
                sx_lo[1] = iq_bf4_u2_to_half4(xv0.zw);
                const uint4 xv1 = x4_hi[ulong(sub) * 4ul];
                sx_hi[0] = iq_bf4_u2_to_half4(xv1.xy);
                sx_hi[1] = iq_bf4_u2_to_half4(xv1.zw);
            }
            iq_dequant32_col<FMT>(w_row_ptr + ulong(sub >> 3) * blk_b, sub & 7u, tbl, sw_col, 36u);
            simdgroup_barrier(mem_flags::mem_threadgroup);

            #pragma unroll
            for (uint ks = 0u; ks < 32u; ks += 8u) {
                simdgroup_half8x8 A0, A1, B0, B1, B2, B3;
                simdgroup_load(A0, sX + 0u * 36u + ks, 36ul);
                simdgroup_load(A1, sX + 8u * 36u + ks, 36ul);
                simdgroup_load(B0, sW + ks * 36u +  0u, 36ul);
                simdgroup_load(B1, sW + ks * 36u +  8u, 36ul);
                simdgroup_load(B2, sW + ks * 36u + 16u, 36ul);
                simdgroup_load(B3, sW + ks * 36u + 24u, 36ul);
                simdgroup_multiply_accumulate(C00, A0, B0, C00);
                simdgroup_multiply_accumulate(C01, A0, B1, C01);
                simdgroup_multiply_accumulate(C02, A0, B2, C02);
                simdgroup_multiply_accumulate(C03, A0, B3, C03);
                simdgroup_multiply_accumulate(C10, A1, B0, C10);
                simdgroup_multiply_accumulate(C11, A1, B1, C11);
                simdgroup_multiply_accumulate(C12, A1, B2, C12);
                simdgroup_multiply_accumulate(C13, A1, B3, C13);
            }
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }

        threadgroup float* myC = c_out;
        simdgroup_store(C00, myC +  0u, 32ul);
        simdgroup_store(C01, myC +  8u, 32ul);
        simdgroup_store(C02, myC + 16u, 32ul);
        simdgroup_store(C03, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (dst_row < out_rows) {
            const uint n0 = metal::min(8u, nb);
            for (uint r = 0u; r < n0; ++r) {
                const float val = valid_out
                    ? iq_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap)
                    : -INFINITY;
                out[ulong(b0 + r) * ulong(out_rows) + ulong(dst_row)] = val;
            }
        }
        simdgroup_barrier(mem_flags::mem_threadgroup);
        simdgroup_store(C10, myC +  0u, 32ul);
        simdgroup_store(C11, myC +  8u, 32ul);
        simdgroup_store(C12, myC + 16u, 32ul);
        simdgroup_store(C13, myC + 24u, 32ul);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        if (dst_row < out_rows && nb > 8u) {
            for (uint r = 0u; r < (nb - 8u); ++r) {
                const float val = valid_out
                    ? iq_apply_logit_post(myC[r * 32u + lane], p.logit_scale, p.softcap)
                    : -INFINITY;
                out[ulong(b0 + 8u + r) * ulong(out_rows) + ulong(dst_row)] = val;
            }
        }
        if (b0 + 16u < B) {
            simdgroup_barrier(mem_flags::mem_threadgroup);
        }
    }
}

// =============================================================================
// Macro Instantiation for All 9 GGML Superblock Formats
// =============================================================================

#define DEFINE_IQ_KERNELS(NAME, FMT)                                             \
kernel void iq_##NAME##_gemv_t1(                                                 \
    const device bfloat*    x   [[buffer(0)]],                                   \
    const device uchar*     w   [[buffer(1)]],                                   \
    device bfloat*          y   [[buffer(2)]],                                   \
    const device IqTables*      tbl [[buffer(3)]],                                   \
    constant IqGemvParams&  p   [[buffer(4)]],                                   \
    uint tg_id [[threadgroup_position_in_grid]],                                 \
    uint sg    [[simdgroup_index_in_threadgroup]],                               \
    uint lane  [[thread_index_in_simdgroup]])                                    \
{                                                                                \
    iq_gemv_t1_impl<FMT>(x, w, y, tbl, p, tg_id, sg, lane);                      \
}                                                                                \
                                                                                 \
[[max_total_threads_per_threadgroup(64)]]                                        \
kernel void iq_##NAME##_gemv_t24(                                                \
    const device bfloat*    x   [[buffer(0)]],                                   \
    const device uchar*     w   [[buffer(1)]],                                   \
    device bfloat*          y   [[buffer(2)]],                                   \
    const device IqTables*      tbl [[buffer(3)]],                                   \
    constant IqGemvParams&  p   [[buffer(4)]],                                   \
    uint tg_id [[threadgroup_position_in_grid]],                                 \
    uint sg    [[simdgroup_index_in_threadgroup]],                               \
    uint lane  [[thread_index_in_simdgroup]])                                    \
{                                                                                \
    if (p.B == 2u) {                                                             \
        iq_gemv_t24_impl<FMT, 2u>(x, w, y, tbl, p, tg_id, sg, lane);             \
    } else if (p.B == 3u) {                                                      \
        iq_gemv_t24_impl<FMT, 3u>(x, w, y, tbl, p, tg_id, sg, lane);             \
    } else if (p.B == 4u) {                                                      \
        iq_gemv_t24_impl<FMT, 4u>(x, w, y, tbl, p, tg_id, sg, lane);             \
    }                                                                            \
}                                                                                \
                                                                                 \
[[max_total_threads_per_threadgroup(32)]]                                        \
kernel void iq_##NAME##_gemv_smallb(                                             \
    const device bfloat*    x   [[buffer(0)]],                                   \
    const device uchar*     w   [[buffer(1)]],                                   \
    device bfloat*          y   [[buffer(2)]],                                   \
    const device IqTables*  tbl [[buffer(3)]],                                   \
    constant IqGemvParams&  p   [[buffer(4)]],                                   \
    uint tg_id [[threadgroup_position_in_grid]],                                 \
    uint lane  [[thread_index_in_simdgroup]])                                    \
{                                                                                \
    alignas(16) threadgroup union {                                              \
        struct {                                                                 \
            alignas(16) half sX[16 * 36];                                        \
            alignas(16) half sW[32 * 36];                                        \
        } tiles;                                                                 \
        alignas(16) float c_out[8 * 32];                                         \
    } smem;                                                                      \
    iq_gemv_smallb_impl<FMT>(x, w, y, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}                                                                                \
                                                                                 \
[[max_total_threads_per_threadgroup(128)]]                                       \
kernel void iq_##NAME##_gemm_prefill(                                            \
    const device bfloat*    x   [[buffer(0)]],                                   \
    const device uchar*     w   [[buffer(1)]],                                   \
    device bfloat*          y   [[buffer(2)]],                                   \
    const device IqTables*      tbl [[buffer(3)]],                                   \
    constant IqGemvParams&  p   [[buffer(4)]],                                   \
    uint2 tgid [[threadgroup_position_in_grid]],                                 \
    uint2 ntg  [[threadgroups_per_grid]],                                        \
    uint  tid  [[thread_index_in_threadgroup]],                                  \
    uint  sg   [[simdgroup_index_in_threadgroup]],                               \
    uint  lane [[thread_index_in_simdgroup]])                                    \
{                                                                                \
    alignas(16) threadgroup union {                                              \
        struct {                                                                 \
            alignas(16) half sX[32 * 36];                                        \
            alignas(16) half sW[32 * 72];                                        \
        } tiles;                                                                 \
        alignas(16) float c_out[4 * 128];                                        \
    } smem;                                                                      \
    iq_gemm_prefill_impl<FMT>(x, w, y, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tgid, ntg, tid, sg, lane);\
}                                                                                \
                                                                                 \
kernel void iq_##NAME##_lm_head_t1(                                              \
    const device bfloat*    x      [[buffer(0)]],                                \
    const device uchar*     w      [[buffer(1)]],                                \
    device float*           logits [[buffer(2)]],                                \
    const device IqTables*      tbl    [[buffer(3)]],                                \
    constant IqGemvParams&  p      [[buffer(4)]],                                \
    uint tg_id [[threadgroup_position_in_grid]],                                 \
    uint sg    [[simdgroup_index_in_threadgroup]],                               \
    uint lane  [[thread_index_in_simdgroup]])                                    \
{                                                                                \
    iq_lm_head_t1_impl<FMT>(x, w, logits, tbl, p, tg_id, sg, lane);              \
}                                                                                \
                                                                                 \
[[max_total_threads_per_threadgroup(64)]]                                        \
kernel void iq_##NAME##_lm_head_t24(                                             \
    const device bfloat*    x      [[buffer(0)]],                                \
    const device uchar*     w      [[buffer(1)]],                                \
    device float*           logits [[buffer(2)]],                                \
    const device IqTables*      tbl    [[buffer(3)]],                                \
    constant IqGemvParams&  p      [[buffer(4)]],                                \
    uint tg_id [[threadgroup_position_in_grid]],                                 \
    uint sg    [[simdgroup_index_in_threadgroup]],                               \
    uint lane  [[thread_index_in_simdgroup]])                                    \
{                                                                                \
    if (p.B == 2u) {                                                             \
        iq_lm_head_t24_impl<FMT, 2u>(x, w, logits, tbl, p, tg_id, sg, lane);     \
    } else if (p.B == 3u) {                                                      \
        iq_lm_head_t24_impl<FMT, 3u>(x, w, logits, tbl, p, tg_id, sg, lane);     \
    } else if (p.B == 4u) {                                                      \
        iq_lm_head_t24_impl<FMT, 4u>(x, w, logits, tbl, p, tg_id, sg, lane);     \
    }                                                                            \
}                                                                                \
                                                                                 \
[[max_total_threads_per_threadgroup(32)]]                                        \
kernel void iq_##NAME##_lm_head_batch(                                           \
    const device bfloat*    x      [[buffer(0)]],                                \
    const device uchar*     w      [[buffer(1)]],                                \
    device float*           logits [[buffer(2)]],                                \
    const device IqTables*  tbl    [[buffer(3)]],                                \
    constant IqGemvParams&  p      [[buffer(4)]],                                \
    uint tg_id [[threadgroup_position_in_grid]],                                 \
    uint lane  [[thread_index_in_simdgroup]])                                    \
{                                                                                \
    alignas(16) threadgroup union {                                              \
        struct {                                                                 \
            alignas(16) half sX[16 * 36];                                        \
            alignas(16) half sW[32 * 36];                                        \
        } tiles;                                                                 \
        alignas(16) float c_out[8 * 32];                                         \
    } smem;                                                                      \
    iq_lm_head_batch_impl<FMT>(x, w, logits, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}                                                                                \
                                                                                 \
[[max_total_threads_per_threadgroup(32)]]                                        \
kernel void iq_##NAME##_lm_head_shortlist(                                       \
    const device bfloat*        x        [[buffer(0)]],                          \
    const device uchar*         w        [[buffer(1)]],                          \
    const device uint*          tile_ids [[buffer(2)]],                          \
    device float*               out      [[buffer(3)]],                          \
    const device IqTables*      tbl      [[buffer(4)]],                          \
    constant IqShortlistParams& p        [[buffer(5)]],                          \
    uint tg_id [[threadgroup_position_in_grid]],                                 \
    uint lane  [[thread_index_in_simdgroup]])                                    \
{                                                                                \
    alignas(16) threadgroup union {                                              \
        struct {                                                                 \
            alignas(16) half sX[16 * 36];                                        \
            alignas(16) half sW[32 * 36];                                        \
        } tiles;                                                                 \
        alignas(16) float c_out[8 * 32];                                         \
    } smem;                                                                      \
    iq_lm_head_shortlist_impl<FMT>(x, w, tile_ids, out, tbl, p, smem.tiles.sX, smem.tiles.sW, smem.c_out, tg_id, lane); \
}

DEFINE_IQ_KERNELS(q5k,    IQ_FMT_Q5K)
DEFINE_IQ_KERNELS(iq4xs,  IQ_FMT_IQ4XS)
DEFINE_IQ_KERNELS(iq3s,   IQ_FMT_IQ3S)
DEFINE_IQ_KERNELS(iq3xxs, IQ_FMT_IQ3XXS)
DEFINE_IQ_KERNELS(iq2s,   IQ_FMT_IQ2S)
DEFINE_IQ_KERNELS(iq2xs,  IQ_FMT_IQ2XS)
DEFINE_IQ_KERNELS(iq2xxs, IQ_FMT_IQ2XXS)
DEFINE_IQ_KERNELS(iq1m,   IQ_FMT_IQ1M)
DEFINE_IQ_KERNELS(q6k,    IQ_FMT_Q6K)

#undef DEFINE_IQ_KERNELS
