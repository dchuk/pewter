// =============================================================================
// dflash.metal — DFlash2 Block-Diffusion Speculative Drafter Metal Kernels
// Target: Apple Silicon Metal 3.1 / 3.2 (G13 / M1 Pro: <= 12 KB SRAM, FP16 clamped)
// =============================================================================

#include <metal_stdlib>
#include <metal_simdgroup>
#include <metal_simdgroup_matrix>
#include <metal_atomic>
using namespace metal;

static inline half dflash_to_half_clamped(float v) {
    return half(metal::clamp(v, -65504.0f, 65504.0f));
}

static inline bool dflash_is_nan_f32(float x) {
    return (as_type<uint>(x) & 0x7FFFFFFFu) > 0x7F800000u;
}

// Strict descending top-k comparator: finite/inf descending, lowest index wins ties, NaN last.
static inline bool dflash_topk_better(float cur_v, uint cur_i, float best_v, uint best_i) {
    if (cur_i == 0xFFFFFFFFu) {
        return false;
    }
    if (best_i == 0xFFFFFFFFu) {
        return true;
    }
    const bool cur_nan  = dflash_is_nan_f32(cur_v);
    const bool best_nan = dflash_is_nan_f32(best_v);
    if (cur_nan) {
        return best_nan && (cur_i < best_i);
    }
    if (best_nan) {
        return true;
    }
    return (cur_v > best_v) || ((cur_v == best_v) && (cur_i < best_i));
}

// =============================================================================
// 1. dflash_grouped_conv: Wrapped Causal Dynamic Conv (k=2, G=128, GS=16, H=2048)
//    with side in {0, 1} and optional fused residual add!
// =============================================================================
// Grid:  threadgroups = (1, L, 1), threadsPerThreadgroup = (256, 1, 1)

struct DFlashConvParams {
    uint L;
    uint H;            // 2048
    uint G;            // 128
    uint GS;           // 16 (= H / G)
    uint taps;         // 2
    uint side;         // 0 (pre-sublayer) or 1 (post-sublayer)
    uint has_residual; // 1 -> add residual[pos, c]
    uint pad;
};

kernel void dflash_grouped_conv(
    const device bfloat* x        [[buffer(0)]], // [L, H]
    const device bfloat* proj     [[buffer(1)]], // [L, 2 * taps * G]
    const device float*  base_w   [[buffer(2)]], // [taps, H] (for this side)
    const device bfloat* residual [[buffer(3)]], // [L, H] (unused if has_residual == 0)
    device bfloat*       out      [[buffer(4)]], // [L, H]
    constant DFlashConvParams& p  [[buffer(5)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  tid  [[thread_index_in_threadgroup]])
{
    const uint pos = tgid.y;
    if (pos >= p.L) {
        return;
    }
    for (uint c = tid; c < p.H; c += 256u) {
        const uint g = c / p.GS;
        float acc = 0.0f;
        for (uint j = 0u; j < p.taps; ++j) {
            if (pos >= j) {
                const ulong d_idx =
                    (((ulong(pos) * 2ul + ulong(p.side)) * ulong(p.taps) + ulong(j)) * ulong(p.G) + ulong(g));
                const float coef = base_w[ulong(j) * ulong(p.H) + ulong(c)] + float(proj[d_idx]);
                acc = metal::fma(coef, float(x[ulong(pos - j) * ulong(p.H) + ulong(c)]), acc);
            }
        }
        if (p.has_residual != 0u) {
            acc = float(bfloat(acc)) + float(residual[ulong(pos) * ulong(p.H) + ulong(c)]);
        }
        out[ulong(pos) * ulong(p.H) + ulong(c)] = bfloat(acc);
    }
}

// =============================================================================
// 2. dflash_qk_norm_rope & dflash_ctx_kv_prep
//    Standard RMSNorm (NO +1.0!) + Full NeoX RoPE (dims=128, base=1e7) + Transpose
// =============================================================================
// dflash_qk_norm_rope: Grid threadgroups = (1, 20, L), threads = (32, 1, 1)
//                      tg_y: 0..15 = Q (16 heads), 16..17 = K (2 heads), 18..19 = V (2 heads)
// dflash_ctx_kv_prep:  Grid threadgroups = (1, 4, N),  threads = (32, 1, 1)
//                      writes directly into circular ring at slot (write_head + tok) % capacity!

struct DFlashRopeParams {
    int   offset;        // absolute sequence position of token 0
    uint  L;             // sequence length (block_len or ctx_new_len)
    uint  capacity;      // ring capacity (2040) for dflash_ctx_kv_prep
    uint  write_head;    // circular ring write head for dflash_ctx_kv_prep
    float neg_log2_step; // -log2(1e7) / 64.0f = -0.363335787f
    float eps;           // 1e-6f
    uint  pad0;
    uint  pad1;
};

kernel void dflash_qk_norm_rope(
    const device bfloat* qkv    [[buffer(0)]], // [L, (16 + 4) * 128 = 2560]
    const device float*  q_norm [[buffer(1)]], // [128] f32 standard weight (NO +1!)
    const device float*  k_norm [[buffer(2)]], // [128] f32 standard weight (NO +1!)
    device bfloat*       q_out  [[buffer(3)]], // [16, L, 128]
    device bfloat*       k_out  [[buffer(4)]], // [2, L, 128]
    device bfloat*       v_out  [[buffer(5)]], // [2, L, 128]
    constant DFlashRopeParams& p [[buffer(6)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint NQ = 16u;
    constexpr uint NKV = 2u;
    const uint tg  = tgid.y;
    const uint tok = tgid.z;
    if (tg >= NQ + 2u * NKV || tok >= p.L) {
        return;
    }
    const ulong qkv_w = ulong(NQ + 2u * NKV) * 128ul;
    const device bfloat* src_tok = qkv + ulong(tok) * qkv_w;

    if (tg < NQ + NKV) {
        const bool is_q = (tg < NQ);
        const uint h = is_q ? tg : (tg - NQ);
        const ulong src_off = ulong(tg) * 128ul;
        const device float* nw = is_q ? q_norm : k_norm;

        float v0 = float(src_tok[src_off + ulong(lane)]);
        float v1 = float(src_tok[src_off + ulong(lane + 32u)]);
        float v2 = float(src_tok[src_off + ulong(lane + 64u)]);
        float v3 = float(src_tok[src_off + ulong(lane + 96u)]);

        const float ss = metal::simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv = metal::rsqrt(ss / 128.0f + p.eps);
        v0 = float(bfloat(v0 * inv * nw[lane]));
        v1 = float(bfloat(v1 * inv * nw[lane + 32u]));
        v2 = float(bfloat(v2 * inv * nw[lane + 64u]));
        v3 = float(bfloat(v3 * inv * nw[lane + 96u]));

        const float pos = float(p.offset + int(tok));
        const float a0 = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
        const float c0 = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
        const float a1 = pos * metal::precise::exp2(float(lane + 32u) * p.neg_log2_step);
        const float c1 = metal::precise::cos(a1), s1 = metal::precise::sin(a1);

        device bfloat* dst = (is_q ? q_out : k_out) + (ulong(h) * ulong(p.L) + ulong(tok)) * 128ul;
        dst[lane]       = bfloat(v0 * c0 - v2 * s0);
        dst[lane + 32u] = bfloat(v1 * c1 - v3 * s1);
        dst[lane + 64u] = bfloat(v0 * s0 + v2 * c0);
        dst[lane + 96u] = bfloat(v1 * s1 + v3 * c1);
    } else {
        const uint h = tg - (NQ + NKV);
        const ulong src_off = ulong(tg) * 128ul;
        device bfloat* dst = v_out + (ulong(h) * ulong(p.L) + ulong(tok)) * 128ul;
        dst[lane]       = src_tok[src_off + ulong(lane)];
        dst[lane + 32u] = src_tok[src_off + ulong(lane + 32u)];
        dst[lane + 64u] = src_tok[src_off + ulong(lane + 64u)];
        dst[lane + 96u] = src_tok[src_off + ulong(lane + 96u)];
    }
}

kernel void dflash_ctx_kv_prep(
    const device bfloat* kv     [[buffer(0)]], // [N, 4 * 128 = 512]
    const device float*  k_norm [[buffer(1)]], // [128] f32
    device bfloat*       ring_k [[buffer(2)]], // [2, capacity, 128]
    device bfloat*       ring_v [[buffer(3)]], // [2, capacity, 128]
    constant DFlashRopeParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint NKV = 2u;
    const uint tg  = tgid.y;
    const uint tok = tgid.z;
    if (tg >= 2u * NKV || tok >= p.L) {
        return;
    }
    const uint ring_pos = (p.write_head + tok) % p.capacity;
    const device bfloat* src_tok = kv + ulong(tok) * 512ul;

    if (tg < NKV) {
        const uint h = tg;
        const ulong src_off = ulong(h) * 128ul;
        float v0 = float(src_tok[src_off + ulong(lane)]);
        float v1 = float(src_tok[src_off + ulong(lane + 32u)]);
        float v2 = float(src_tok[src_off + ulong(lane + 64u)]);
        float v3 = float(src_tok[src_off + ulong(lane + 96u)]);

        const float ss = metal::simd_sum(v0 * v0 + v1 * v1 + v2 * v2 + v3 * v3);
        const float inv = metal::rsqrt(ss / 128.0f + p.eps);
        v0 = float(bfloat(v0 * inv * k_norm[lane]));
        v1 = float(bfloat(v1 * inv * k_norm[lane + 32u]));
        v2 = float(bfloat(v2 * inv * k_norm[lane + 64u]));
        v3 = float(bfloat(v3 * inv * k_norm[lane + 96u]));

        const float pos = float(p.offset + int(tok));
        const float a0 = pos * metal::precise::exp2(float(lane) * p.neg_log2_step);
        const float c0 = metal::precise::cos(a0), s0 = metal::precise::sin(a0);
        const float a1 = pos * metal::precise::exp2(float(lane + 32u) * p.neg_log2_step);
        const float c1 = metal::precise::cos(a1), s1 = metal::precise::sin(a1);

        device bfloat* dst = ring_k + (ulong(h) * ulong(p.capacity) + ulong(ring_pos)) * 128ul;
        dst[lane]       = bfloat(v0 * c0 - v2 * s0);
        dst[lane + 32u] = bfloat(v1 * c1 - v3 * s1);
        dst[lane + 64u] = bfloat(v0 * s0 + v2 * c0);
        dst[lane + 96u] = bfloat(v1 * s1 + v3 * c1);
    } else {
        const uint h = tg - NKV;
        const ulong src_off = ulong(tg) * 128ul;
        device bfloat* dst = ring_v + (ulong(h) * ulong(p.capacity) + ulong(ring_pos)) * 128ul;
        dst[lane]       = src_tok[src_off + ulong(lane)];
        dst[lane + 32u] = src_tok[src_off + ulong(lane + 32u)];
        dst[lane + 64u] = src_tok[src_off + ulong(lane + 64u)];
        dst[lane + 96u] = src_tok[src_off + ulong(lane + 96u)];
    }
}

// =============================================================================
// 3. dflash_ring_gqa_attn (+ dflash_ring_gqa_attn_p2):
//    Hardware simdgroup_half8x8 MMA GQA-8 Circular-Ring SDPA (Hq=16, Hkv=2, D=128)
//    9.6 KB TG SRAM, BK=16, TG=64 (2 SGs), bottom-right causal mask!
// =============================================================================
// Pass 1 Grid: threadgroups = (1, 2, blk_len * splits), threads = (32, 2, 1) (64 threads)
// Pass 2 Grid: threadgroups = (1, 16, blk_len),         threads = (32, 1, 1) (32 threads)

struct DFlashRingAttnParams {
    int   ctx_len;   // active context tokens in ring [0..ctx_len)
    int   cap;       // ring capacity (2040)
    int   blk_len;   // current block length (e.g. 8)
    int   is_causal; // 1 -> bottom-right causal mask over current block
    uint  splits;    // 1 (ctx_len < 512) or 4 (ctx_len >= 512)
    float scale;     // 1 / sqrt(128) = 0.0883883476f
    uint  pad0;
    uint  pad1;
};

kernel void dflash_ring_gqa_attn(
    const device bfloat* q          [[buffer(0)]], // [16, blk_len, 128]
    const device bfloat* ring_k     [[buffer(1)]], // [2, cap, 128]
    const device bfloat* ring_v     [[buffer(2)]], // [2, cap, 128]
    const device bfloat* blk_k      [[buffer(3)]], // [2, blk_len, 128]
    const device bfloat* blk_v      [[buffer(4)]], // [2, blk_len, 128]
    device bfloat*       out_direct [[buffer(5)]], // [blk_len, 2048] (when splits == 1)
    device float*        part_o     [[buffer(6)]], // [16, blk_len, splits, 128] (when splits > 1)
    device float*        part_m     [[buffer(7)]], // [16, blk_len, splits]
    device float*        part_l     [[buffer(8)]], // [16, blk_len, splits]
    constant DFlashRingAttnParams& p [[buffer(9)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..1
    uint  lane [[thread_index_in_simdgroup]])      // 0..31
{
    constexpr uint H_Q = 16u;
    constexpr uint D   = 128u;
    constexpr uint BK  = 16u;

    const uint kv_h  = tgid.y;
    const uint q_sp  = tgid.z;
    const uint q_idx = q_sp / p.splits;
    const uint sp    = q_sp % p.splits;
    if (kv_h >= 2u || int(q_idx) >= p.blk_len) {
        return;
    }
    const uint tid = sg * 32u + lane;

    threadgroup half  kv_s[BK * D];      // 4 KB
    threadgroup float s_sg[2 * 8 * BK];  // 1 KB
    threadgroup half  p_s[8 * BK];       // 256 B
    threadgroup float diag_m[64];        // 256 B
    threadgroup float out_s[8 * D];      // 4 KB (total 9.6 KB)
    threadgroup float row_m[8];
    threadgroup float row_l[8];
    threadgroup atomic_uint need_rescale;

    if (tid < 64u) diag_m[tid] = 0.0f;
    if (tid < 8u) { row_m[tid] = -INFINITY; row_l[tid] = 0.0f; }

    for (uint r = 0u; r < 8u; ++r) {
        const uint q_h = kv_h * 8u + r;
        const device bfloat* qp = q + (ulong(q_h) * ulong(p.blk_len) + ulong(q_idx)) * ulong(D);
        const uint g0 = sg * 64u + lane * 2u;
        kv_s[r * D + g0]      = dflash_to_half_clamped(float(qp[g0]));
        kv_s[r * D + g0 + 1u] = dflash_to_half_clamped(float(qp[g0 + 1u]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    simdgroup_half8x8  q_mat[8];
    simdgroup_float8x8 o_mat[8];
    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_load(q_mat[c], kv_s + sg * 64u + uint(c) * 8u, ulong(D));
        o_mat[c] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    }

    const device bfloat* rk_head = ring_k + ulong(kv_h) * ulong(p.cap) * ulong(D);
    const device bfloat* rv_head = ring_v + ulong(kv_h) * ulong(p.cap) * ulong(D);
    const device bfloat* bk_head = blk_k  + ulong(kv_h) * ulong(p.blk_len) * ulong(D);
    const device bfloat* bv_head = blk_v  + ulong(kv_h) * ulong(p.blk_len) * ulong(D);

    const int k_start = (int(sp) * p.ctx_len) / int(p.splits);
    const int k_end   = ((int(sp) + 1) * p.ctx_len) / int(p.splits);
    const int n_ring_tiles = (k_end - k_start + 15) / 16;
    const int has_blk = (sp + 1u == p.splits) ? 1 : 0;
    const int total_tiles = n_ring_tiles + has_blk;

    const uint ld_tok = tid >> 2u; // 0..15
    const uint ld_ch  = tid & 3u;  // 0..3 (32 elems each)

    for (int ti = 0; ti < total_tiles; ++ti) {
        const bool is_blk = (ti == n_ring_tiles);
        const int t0 = is_blk ? 0 : (k_start + ti * 16);
        const int n_valid = is_blk
            ? ((p.is_causal != 0) ? (int(q_idx) + 1) : p.blk_len)
            : metal::min(16, k_end - t0);

        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (tid == 0u) atomic_store_explicit(&need_rescale, 0u, memory_order_relaxed);

        {
            threadgroup half* dst = kv_s + ld_tok * D + ld_ch * 32u;
            if (int(ld_tok) < n_valid) {
                const device bfloat* src = (is_blk ? bk_head : rk_head)
                    + ulong(t0 + int(ld_tok)) * ulong(D) + ulong(ld_ch * 32u);
                #pragma unroll
                for (uint i = 0u; i < 32u; ++i) dst[i] = dflash_to_half_clamped(float(src[i]));
            } else {
                #pragma unroll
                for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_float8x8 s0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        simdgroup_float8x8 s1 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_half8x8 k0, k1;
            simdgroup_load(k0, kv_s + sg * 64u + uint(c) * 8u, ulong(D), ulong2(0, 0), true);
            simdgroup_load(k1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D), ulong2(0, 0), true);
            simdgroup_multiply_accumulate(s0, q_mat[c], k0, s0);
            simdgroup_multiply_accumulate(s1, q_mat[c], k1, s1);
        }
        simdgroup_store(s0, s_sg + sg * 128u, ulong(BK));
        simdgroup_store(s1, s_sg + sg * 128u + 8u, ulong(BK));
        threadgroup_barrier(mem_flags::mem_threadgroup);

        for (uint pass = 0u; pass < 2u; ++pass) {
            const uint r = pass * 4u + (tid >> 4u);
            const uint t = tid & 15u;
            const bool valid = int(t) < n_valid;
            float sc = -INFINITY;
            if (valid) {
                const uint idx = r * BK + t;
                sc = (s_sg[idx] + s_sg[128u + idx]) * p.scale;
            }
            float tmax = sc;
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(8)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(4)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(2)));
            tmax = metal::max(tmax, metal::simd_shuffle_xor(tmax, ushort(1)));
            const float old_m = row_m[r];
            const float new_m = metal::max(old_m, tmax);
            const float alpha = (old_m == -INFINITY) ? 0.0f : metal::exp(old_m - new_m);
            const float pv = (!valid || sc == -INFINITY) ? 0.0f : metal::exp(sc - new_m);
            // Prescale by 1024.0f before FP16 cast to preserve 10 bits of subnormal softmax range
            // on Apple7/8 (FTZ on FP16 subnormals); 1024.0f cancels identically in O / l!
            const half ph = half(pv * 1024.0f);
            float tsum = float(ph);
            tsum += metal::simd_shuffle_xor(tsum, ushort(8));
            tsum += metal::simd_shuffle_xor(tsum, ushort(4));
            tsum += metal::simd_shuffle_xor(tsum, ushort(2));
            tsum += metal::simd_shuffle_xor(tsum, ushort(1));
            p_s[r * BK + t] = ph;
            if (t == 0u) {
                if (old_m != -INFINITY && new_m > old_m) {
                    atomic_store_explicit(&need_rescale, 1u, memory_order_relaxed);
                }
                diag_m[r * 8u + r] = alpha;
                row_m[r] = new_m;
                row_l[r] = row_l[r] * alpha + tsum;
            }
        }

        {
            threadgroup half* dst = kv_s + ld_tok * D + ld_ch * 32u;
            if (int(ld_tok) < n_valid) {
                const device bfloat* src = (is_blk ? bv_head : rv_head)
                    + ulong(t0 + int(ld_tok)) * ulong(D) + ulong(ld_ch * 32u);
                #pragma unroll
                for (uint i = 0u; i < 32u; ++i) dst[i] = dflash_to_half_clamped(float(src[i]));
            } else {
                #pragma unroll
                for (uint i = 0u; i < 32u; ++i) dst[i] = half(0.0h);
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        simdgroup_half8x8 p0, p1;
        simdgroup_load(p0, p_s, ulong(BK));
        simdgroup_load(p1, p_s + 8u, ulong(BK));
        if (atomic_load_explicit(&need_rescale, memory_order_relaxed) != 0u) {
            simdgroup_float8x8 a_diag;
            simdgroup_load(a_diag, diag_m, 8ul);
            #pragma unroll
            for (int c = 0; c < 8; ++c) {
                simdgroup_float8x8 scaled;
                simdgroup_multiply(scaled, a_diag, o_mat[c]);
                o_mat[c] = scaled;
            }
        }
        #pragma unroll
        for (int c = 0; c < 8; ++c) {
            simdgroup_half8x8 v0, v1;
            simdgroup_load(v0, kv_s + sg * 64u + uint(c) * 8u, ulong(D));
            simdgroup_load(v1, kv_s + 8u * D + sg * 64u + uint(c) * 8u, ulong(D));
            simdgroup_multiply_accumulate(o_mat[c], p0, v0, o_mat[c]);
            simdgroup_multiply_accumulate(o_mat[c], p1, v1, o_mat[c]);
        }
    }

    #pragma unroll
    for (int c = 0; c < 8; ++c) {
        simdgroup_store(o_mat[c], out_s + sg * 64u + uint(c) * 8u, ulong(D));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    if (p.splits == 1u) {
        for (uint r = 0u; r < 8u; ++r) {
            const uint q_h = kv_h * 8u + r;
            const uint g0 = sg * 64u + lane * 2u;
            const float inv_l = (row_l[r] > 0.0f) ? (1.0f / row_l[r]) : 0.0f;
            device bfloat* op = out_direct + (ulong(q_idx) * ulong(H_Q) + ulong(q_h)) * ulong(D);
            op[g0]      = bfloat(out_s[r * D + g0] * inv_l);
            op[g0 + 1u] = bfloat(out_s[r * D + g0 + 1u] * inv_l);
        }
    } else {
        for (uint r = 0u; r < 8u; ++r) {
            const uint q_h = kv_h * 8u + r;
            const uint g0 = sg * 64u + lane * 2u;
            const ulong slot = (ulong(q_h) * ulong(p.blk_len) + ulong(q_idx)) * ulong(p.splits) + ulong(sp);
            device float* po = part_o + slot * ulong(D);
            po[g0]      = out_s[r * D + g0];
            po[g0 + 1u] = out_s[r * D + g0 + 1u];
            if (tid == 0u) {
                part_m[slot] = row_m[r];
                part_l[slot] = row_l[r];
            }
        }
    }
}

kernel void dflash_ring_gqa_attn_p2(
    const device float* part_o [[buffer(0)]], // [16, blk_len, splits, 128]
    const device float* part_m [[buffer(1)]], // [16, blk_len, splits]
    const device float* part_l [[buffer(2)]], // [16, blk_len, splits]
    device bfloat*      out    [[buffer(3)]], // [blk_len, 2048]
    constant DFlashRingAttnParams& p [[buffer(4)]],
    uint3 tgid [[threadgroup_position_in_grid]],
    uint  lane [[thread_index_in_simdgroup]])
{
    constexpr uint H_Q = 16u;
    constexpr uint D   = 128u;
    const uint q_h   = tgid.y;
    const uint q_idx = tgid.z;
    if (q_h >= H_Q || int(q_idx) >= p.blk_len) {
        return;
    }
    const ulong base = (ulong(q_h) * ulong(p.blk_len) + ulong(q_idx)) * ulong(p.splits);

    float g_max = -INFINITY;
    for (uint sp = 0u; sp < p.splits; ++sp) {
        if (part_l[base + ulong(sp)] > 0.0f) {
            const float mv = part_m[base + ulong(sp)];
            if (mv > g_max) g_max = mv;
        }
    }
    float g_l = 0.0f;
    float4 go = float4(0.0f);
    for (uint sp = 0u; sp < p.splits; ++sp) {
        const float lv = part_l[base + ulong(sp)];
        if (lv <= 0.0f) continue;
        const float w = metal::exp(part_m[base + ulong(sp)] - g_max);
        g_l += w * lv;
        const device float* po = part_o + (base + ulong(sp)) * ulong(D) + ulong(lane) * 4ul;
        go = metal::fma(float4(w), float4(po[0], po[1], po[2], po[3]), go);
    }
    const float inv_l = (g_l > 0.0f) ? (1.0f / g_l) : 0.0f;
    const float4 ov = go * inv_l;
    device bfloat* op = out + (ulong(q_idx) * ulong(H_Q) + ulong(q_h)) * ulong(D) + ulong(lane) * 4ul;
    op[0] = bfloat(ov.x);
    op[1] = bfloat(ov.y);
    op[2] = bfloat(ov.z);
    op[3] = bfloat(ov.w);
}

// =============================================================================
// 4. dflash_topk16_shortlist: Single-Pass Exact Top-16 per Proposal Slot s in 0..S-1
//    Optional tile_ids -> real vocab ID remapping + optional output_multiplier/softcap!
// =============================================================================
// Grid:  threadgroups = (S, 1, 1), threadsPerThreadgroup = (128, 1, 1) (4 SGs)

struct DFlashTopk16Params {
    uint  S;                 // number of proposal slots (e.g. 7)
    uint  V_short;           // shortlist columns (M_active * 16, or full valid_vocab)
    uint  map_tiles;         // 1 -> vocab_id = tile_ids[col >> 4] * 16 + (col & 15); 0 -> raw col
    float output_multiplier; // 1.0f default
    float softcap;           // 0.0f disables softcap
    uint  pad0;
    uint  pad1;
    uint  pad2;
};

kernel void dflash_topk16_shortlist(
    const device float* logits      [[buffer(0)]], // [S, V_short]
    const device uint*  tile_ids    [[buffer(1)]], // [M_active] (unused if map_tiles == 0)
    device uint*        cand_ids    [[buffer(2)]], // [S, 16] u32 (real vocab IDs)
    device float*       cand_logits [[buffer(3)]], // [S, 16] f32 (scaled/softcapped unary logits)
    constant DFlashTopk16Params& p  [[buffer(4)]],
    uint slot [[threadgroup_position_in_grid]],
    uint tid  [[thread_position_in_threadgroup]], // 0..127
    uint sg   [[simdgroup_index_in_threadgroup]], // 0..3
    uint lane [[thread_index_in_simdgroup]])      // 0..31
{
    if (slot >= p.S) {
        return;
    }
    const device float* row = logits + ulong(slot) * ulong(p.V_short);

    // Each thread keeps a local top-16 in registers (1 single DRAM pass over V_short!).
    float tv[16];
    uint  ti[16];
    #pragma unroll
    for (uint k = 0u; k < 16u; ++k) {
        tv[k] = -INFINITY;
        ti[k] = 0xFFFFFFFFu;
    }
    float min_v = -INFINITY;
    uint  min_i = 0xFFFFFFFFu;
    uint  min_pos = 0u;

    for (uint col = tid; col < p.V_short; col += 128u) {
        float val = row[col];
        if (!metal::isfinite(val)) {
            val = -INFINITY;
        }
        // Fast reject: >99.9% of elements fail this single check!
        if (!dflash_topk_better(val, col, min_v, min_i)) {
            continue;
        }
        tv[min_pos] = val;
        ti[min_pos] = col;

        // Recompute worst slot among our 16 local entries
        uint wp = 0u;
        float wv = tv[0];
        uint  wi = ti[0];
        #pragma unroll
        for (uint k = 1u; k < 16u; ++k) {
            if (dflash_topk_better(wv, wi, tv[k], ti[k])) {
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

    // 16 rounds of exact global max extraction across all 128 threads -> sorted top-16!
    for (uint out_k = 0u; out_k < 16u; ++out_k) {
        // Find this thread's remaining best entry
        float bv = -INFINITY;
        uint  bi = 0xFFFFFFFFu;
        uint  bp = 0u;
        #pragma unroll
        for (uint k = 0u; k < 16u; ++k) {
            if (dflash_topk_better(tv[k], ti[k], bv, bi)) {
                bv = tv[k];
                bi = ti[k];
                bp = k;
            }
        }

        // Warp reduction
        float wv = bv;
        uint  wi = bi;
        #pragma unroll
        for (ushort s = 16; s >= 1; s >>= 1) {
            const float ov = metal::simd_shuffle_xor(wv, s);
            const uint  oi = metal::simd_shuffle_xor(wi, s);
            if (dflash_topk_better(ov, oi, wv, wi)) {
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
                if (dflash_topk_better(tg_v[s], tg_i[s], gv, gi)) {
                    gv = tg_v[s];
                    gi = tg_i[s];
                }
            }
            tg_win_idx = gi;

            float final_v = gv;
            if (p.output_multiplier != 1.0f) {
                final_v *= p.output_multiplier;
            }
            if (p.softcap > 0.0f) {
                final_v = metal::tanh(final_v / p.softcap) * p.softcap;
            }
            uint tok_id = (gi == 0xFFFFFFFFu) ? 0u : gi;
            if (p.map_tiles != 0u && gi != 0xFFFFFFFFu) {
                tok_id = tile_ids[gi >> 4] * 16u + (gi & 15u);
            }
            const ulong dst = ulong(slot) * 16ul + ulong(out_k);
            cand_ids[dst]    = tok_id;
            cand_logits[dst] = final_v;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        // Invalidate the winning entry in whichever thread owned it
        if (bi == tg_win_idx && bi != 0xFFFFFFFFu) {
            tv[bp] = -INFINITY;
            ti[bp] = 0xFFFFFFFFu;
        }
    }
}

// =============================================================================
// 5. dflash_bilinear_lattice (Single-TG Greedy Walk -> draft_tokens[S])
//    & dflash_pair_scores (Full [S, 16, 16] Bilinear Pair Matrix for Stochastic)
// =============================================================================
// dflash_bilinear_lattice: Grid threadgroups = (1, 1, 1), threads = (512, 1, 1) (16 SGs = 16 candidates!)
// dflash_pair_scores:      Grid threadgroups = (1, (S * K * K + 7) / 8, 1), threads = (32, 8, 1)

struct DFlashLatticeParams {
    uint S;         // proposal slots (7)
    uint K;         // top-k candidates per slot (16)
    uint R;         // selector rank (256)
    uint anchor_id; // vocabulary ID of block anchor token (predecessor for slot 0)
};

kernel void dflash_bilinear_lattice(
    const device uint*   cand_ids    [[buffer(0)]], // [S, 16] u32
    const device float*  cand_logits [[buffer(1)]], // [S, 16] f32 (unary logits)
    const device bfloat* h_proj      [[buffer(2)]], // [S, R] bf16
    const device uchar*  pred_q      [[buffer(3)]], // [V, R] u8 Q8 group-128
    const device half*   pred_s      [[buffer(4)]], // [V, R / 128] f16
    const device uchar*  succ_q      [[buffer(5)]], // [V, R] u8 Q8 group-128
    const device half*   succ_s      [[buffer(6)]], // [V, R / 128] f16
    device uint*         draft_out   [[buffer(7)]], // [S] u32
    constant DFlashLatticeParams& p  [[buffer(8)]],
    uint sg   [[simdgroup_index_in_threadgroup]],   // 0..15 (candidate c = sg)
    uint lane [[thread_index_in_simdgroup]])        // 0..31
{
    threadgroup float tg_scores[16];
    threadgroup uint  tg_pred_id;

    if (sg == 0u && lane == 0u) {
        tg_pred_id = p.anchor_id;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint n_groups = p.R >> 7;
    for (uint s = 0u; s < p.S; ++s) {
        if (sg < p.K) {
            const ulong pid = ulong(tg_pred_id);
            const ulong sid = ulong(cand_ids[ulong(s) * ulong(p.K) + ulong(sg)]);
            const device uchar*  pr_q = pred_q + pid * ulong(p.R);
            const device half*   pr_s = pred_s + pid * ulong(n_groups);
            const device uchar*  sr_q = succ_q + sid * ulong(p.R);
            const device half*   sr_s = succ_s + sid * ulong(n_groups);
            const device bfloat* hp   = h_proj + ulong(s) * ulong(p.R);

            float acc = 0.0f;
            for (uint r = lane; r < p.R; r += 32u) {
                const uint g = r >> 7;
                const float pv = float(int(pr_q[r]) - 127) * float(pr_s[g]);
                const float sv = float(int(sr_q[r]) - 127) * float(sr_s[g]);
                const float scaled = float(bfloat(pv * float(hp[r])));
                acc = metal::fma(scaled, sv, acc);
            }
            acc = metal::simd_sum(acc);
            if (lane == 0u) {
                tg_scores[sg] = cand_logits[ulong(s) * ulong(p.K) + ulong(sg)] + acc;
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        if (sg == 0u && lane == 0u) {
            uint best_c = 0u;
            float best_sc = tg_scores[0];
            for (uint c = 1u; c < p.K; ++c) {
                if (tg_scores[c] > best_sc) {
                    best_sc = tg_scores[c];
                    best_c = c;
                }
            }
            const uint chosen_tok = cand_ids[ulong(s) * ulong(p.K) + ulong(best_c)];
            draft_out[s] = chosen_tok;
            tg_pred_id = chosen_tok;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
}

kernel void dflash_pair_scores(
    const device uint*   cand_ids [[buffer(0)]], // [S, K] u32
    const device bfloat* h_proj   [[buffer(1)]], // [S, R] bf16
    const device uchar*  pred_q   [[buffer(2)]], // [V, R] u8 Q8 group-128
    const device half*   pred_s   [[buffer(3)]], // [V, R / 128] f16
    const device uchar*  succ_q   [[buffer(4)]], // [V, R] u8 Q8 group-128
    const device half*   succ_s   [[buffer(5)]], // [V, R / 128] f16
    device float*        pair_out [[buffer(6)]], // [S, K, K] f32
    constant DFlashLatticeParams& p [[buffer(7)]],
    uint2 tgid [[threadgroup_position_in_grid]],
    uint  sg   [[simdgroup_index_in_threadgroup]], // 0..7
    uint  lane [[thread_index_in_simdgroup]])
{
    const uint idx = tgid.y * 8u + sg;
    const uint total = p.S * p.K * p.K;
    if (idx >= total) {
        return;
    }
    const uint c   = idx % p.K;
    const uint tmp = idx / p.K;
    const uint pr_i = tmp % p.K;
    const uint s   = tmp / p.K;

    const uint n_groups = p.R >> 7;
    const ulong pid = (s == 0u)
        ? ulong(p.anchor_id)
        : ulong(cand_ids[ulong(s - 1u) * ulong(p.K) + ulong(pr_i)]);
    const ulong sid = ulong(cand_ids[ulong(s) * ulong(p.K) + ulong(c)]);
    const device uchar*  pr_q = pred_q + pid * ulong(p.R);
    const device half*   pr_s = pred_s + pid * ulong(n_groups);
    const device uchar*  sr_q = succ_q + sid * ulong(p.R);
    const device half*   sr_s = succ_s + sid * ulong(n_groups);
    const device bfloat* hp   = h_proj + ulong(s) * ulong(p.R);

    float acc = 0.0f;
    for (uint r = lane; r < p.R; r += 32u) {
        const uint g = r >> 7;
        const float pv = float(int(pr_q[r]) - 127) * float(pr_s[g]);
        const float sv = float(int(sr_q[r]) - 127) * float(sr_s[g]);
        const float scaled = float(bfloat(pv * float(hp[r])));
        acc = metal::fma(scaled, sv, acc);
    }
    acc = metal::simd_sum(acc);
    if (lane == 0u) {
        pair_out[idx] = acc;
    }
}
