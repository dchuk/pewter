//! Opt-in Apple10 / M5 INT8 Prefill Infrastructure & Metal Kernel Wrappers.
//!
//! Inspired by `DeeStiz/quench` PR #219 (`docs/int8-prefill.md`):
//! - Exposes `--prefill bf16|int8|auto` precision selection (`PEWTER_PREFILL_PRECISION`).
//! - Gates hardware INT8 prefill strictly to Apple10 / M5+ GPUs (`arch_gen >= 16`), with
//!   `Auto` activating only on Apple10+/M5+ running macOS 27+ and gracefully falling back
//!   to BF16 everywhere else with an explicit human-readable reason string.
//! - Provides reusable [`Int8PrefillScratch`] buffers and Metal compute encoder wrappers for
//!   `int8_pack_g64`, `int8_pack_g256`, `int8_matmul_q8_g64_portable`, `int8_matmul_q8_g64_m5`,
//!   and `int8_matmul_q4_g64_m5`.

use std::fmt;
use std::str::FromStr;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use objc2::runtime::ProtocolObject;
use objc2_metal::MTLComputeCommandEncoder;

use crate::metal::{MetalContext, MtlBuffer, macos_major_version};

/// Requested prefill matrix-multiplication precision (`--prefill bf16|int8|auto`,
/// `PEWTER_PREFILL_PRECISION`).
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub enum PrefillPrecision {
    /// Default BF16 prefill path across all Apple Silicon chips.
    #[default]
    Bf16,
    /// Opt-in Apple10 / M5+ hardware INT8 prefill (gracefully falls back to BF16 on older GPUs).
    Int8,
    /// Automatic selection: enables INT8 on Apple10+/M5+ macOS 27+, otherwise BF16.
    Auto,
}

impl PrefillPrecision {
    /// Canonical lowercase CLI / API string label (`"bf16"`, `"int8"`, `"auto"`).
    #[inline]
    pub const fn as_str(self) -> &'static str {
        match self {
            Self::Bf16 => "bf16",
            Self::Int8 => "int8",
            Self::Auto => "auto",
        }
    }

    /// Parse a prefill precision string (`"bf16"`, `"int8"`, `"auto"`, case-insensitive).
    pub fn from_str(s: &str) -> Result<Self> {
        match s.trim().to_ascii_lowercase().as_str() {
            "bf16" => Ok(Self::Bf16),
            "int8" => Ok(Self::Int8),
            "auto" => Ok(Self::Auto),
            other => bail!(
                "invalid prefill precision '{other}' (expected 'bf16', 'int8', or 'auto')"
            ),
        }
    }

    /// Read `PEWTER_PREFILL_PRECISION` from the environment, defaulting to [`Self::Bf16`]
    /// if unset or unrecognized.
    pub fn from_env() -> Self {
        std::env::var("PEWTER_PREFILL_PRECISION")
            .ok()
            .and_then(|v| Self::from_str(&v).ok())
            .unwrap_or(Self::Bf16)
    }
}

impl FromStr for PrefillPrecision {
    type Err = anyhow::Error;

    fn from_str(s: &str) -> Result<Self> {
        PrefillPrecision::from_str(s)
    }
}

impl fmt::Display for PrefillPrecision {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(self.as_str())
    }
}

/// Resolved runtime prefill precision paired with a human-readable explanation for startup
/// banners and `/v1/models` metadata.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PrefillResolution {
    pub effective: PrefillPrecision,
    pub reason: String,
}

/// Resolve the effective prefill precision given the user's request, detected Apple Silicon
/// `arch_gen` (`M1=13`, `M2=14`, `M3=15`, `Apple10/M4+=16`, `M5=17`), and `macos_major` version.
pub fn resolve_prefill_precision(
    requested: PrefillPrecision,
    arch_gen: u32,
    macos_major: u32,
) -> PrefillResolution {
    match requested {
        PrefillPrecision::Bf16 => PrefillResolution {
            effective: PrefillPrecision::Bf16,
            reason: "default BF16 prefill".to_string(),
        },
        PrefillPrecision::Int8 => {
            if arch_gen >= 16 {
                PrefillResolution {
                    effective: PrefillPrecision::Int8,
                    reason: "Apple10+/M5+ hardware INT8 prefill enabled".to_string(),
                }
            } else if arch_gen >= 7 {
                PrefillResolution {
                    effective: PrefillPrecision::Bf16,
                    reason: format!(
                        "INT8 prefill requires Apple10/M5+ matrix units; falling back to BF16 on Apple{}",
                        arch_gen - 6
                    ),
                }
            } else {
                PrefillResolution {
                    effective: PrefillPrecision::Bf16,
                    reason: "INT8 prefill requires Apple10/M5+ matrix units; falling back to BF16 on unsupported GPU"
                        .to_string(),
                }
            }
        }
        PrefillPrecision::Auto => {
            if arch_gen >= 16 && macos_major >= 27 {
                PrefillResolution {
                    effective: PrefillPrecision::Int8,
                    reason: "auto-selected INT8 prefill on Apple10+/M5+ macOS 27+".to_string(),
                }
            } else if arch_gen < 16 {
                let hw_desc = if arch_gen >= 7 {
                    format!("Apple{}", arch_gen - 6)
                } else {
                    "unsupported GPU".to_string()
                };
                PrefillResolution {
                    effective: PrefillPrecision::Bf16,
                    reason: format!(
                        "auto-selected BF16 prefill (INT8 requires Apple10/M5+ matrix units; detected {hw_desc})"
                    ),
                }
            } else {
                PrefillResolution {
                    effective: PrefillPrecision::Bf16,
                    reason: format!(
                        "auto-selected BF16 prefill (macOS 27+ required for auto INT8; detected macOS {macos_major})"
                    ),
                }
            }
        }
    }
}

/// Resolve effective prefill precision directly against a live [`MetalContext`] and host macOS.
pub fn resolve_prefill_precision_for_context(
    requested: PrefillPrecision,
    ctx: &MetalContext,
) -> PrefillResolution {
    resolve_prefill_precision(requested, ctx.metal_arch_gen(), macos_major_version())
}

// =============================================================================
// Shader Parameter Structs (verbatim match to `shaders/int8_prefill.metal`)
// =============================================================================

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Int8PackParams {
    m: u32,
    k: u32,
    m_pad: u32,
    pad: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct Int8MatmulParams {
    m: u32,
    n: u32,
    k: u32,
    w_group_size: u32,
}

/// Round logical batch size `m` up to a 32-row tile boundary for M5 tiled INT8 matmul kernels.
#[inline]
pub const fn pad_m_for_int8_prefill(m: usize) -> usize {
    if m == 0 { 0 } else { m.div_ceil(32) * 32 }
}

/// Reusable GPU scratch buffers holding packed INT8 prefill activations (`x_q`) and
/// per-block `(step, base, sum_x, 0)` FP32 metadata (`x_meta`).
pub struct Int8PrefillScratch {
    x_q: MtlBuffer,
    x_meta: MtlBuffer,
    cap_m_pad: usize,
    cap_k: usize,
}

impl Int8PrefillScratch {
    /// Allocate scratch buffers sized for up to `max_m` rows (auto-padded to a 32-row tile)
    /// and `max_k` inner columns (must be divisible by 64).
    pub fn new(ctx: &MetalContext, max_m: usize, max_k: usize) -> Result<Self> {
        if max_k == 0 || !max_k.is_multiple_of(64) {
            bail!("Int8PrefillScratch max_k ({max_k}) must be a positive multiple of 64");
        }
        let cap_m_pad = pad_m_for_int8_prefill(max_m.max(1));
        let x_q_bytes = cap_m_pad
            .checked_mul(max_k)
            .ok_or_else(|| anyhow::anyhow!("Int8PrefillScratch x_q size overflow"))?;
        let x_meta_bytes = cap_m_pad
            .checked_mul(max_k / 64)
            .and_then(|v| v.checked_mul(16)) // float4 = 16 bytes
            .ok_or_else(|| anyhow::anyhow!("Int8PrefillScratch x_meta size overflow"))?;

        let x_q = MtlBuffer::alloc(&ctx.device, x_q_bytes)?;
        let x_meta = MtlBuffer::alloc(&ctx.device, x_meta_bytes)?;
        ctx.register_dynamic_resident(&[&x_q, &x_meta]);
        Ok(Self {
            x_q,
            x_meta,
            cap_m_pad,
            cap_k: max_k,
        })
    }

    /// Grow scratch buffers on demand if `(m_pad, k)` exceeds current capacity.
    pub fn ensure_capacity(
        &mut self,
        ctx: &MetalContext,
        m_pad: usize,
        k: usize,
    ) -> Result<()> {
        if k == 0 || !k.is_multiple_of(64) {
            bail!("Int8PrefillScratch k ({k}) must be a positive multiple of 64");
        }
        let need_m_pad = pad_m_for_int8_prefill(m_pad.max(1));
        if need_m_pad <= self.cap_m_pad && k <= self.cap_k {
            return Ok(());
        }
        let new_m = self.cap_m_pad.max(need_m_pad);
        let new_k = self.cap_k.max(k);
        *self = Self::new(ctx, new_m, new_k)?;
        Ok(())
    }

    /// Packed INT8 activation buffer `[M_pad, K]` (`int8_t`).
    #[inline]
    pub fn x_q(&self) -> &MtlBuffer {
        &self.x_q
    }

    /// Per-block FP32 metadata buffer `[M_pad, K/64]` (or `[M_pad, K/256]` for g256) of `float4(step, base, sum_x, 0)`.
    #[inline]
    pub fn x_meta(&self) -> &MtlBuffer {
        &self.x_meta
    }

    #[inline]
    pub fn cap_m_pad(&self) -> usize {
        self.cap_m_pad
    }

    #[inline]
    pub fn cap_k(&self) -> usize {
        self.cap_k
    }
}

/// Encode `int8_pack_g64`: block-64 asymmetric INT8 activation quantization (`bfloat` `[M, K]` ->
/// `int8_t` `[M_pad, K]` + `float4` `(step, base, sum_x, 0)` `[M_pad, K/64]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_int8_pack_g64(
    ctx: &MetalContext,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x_bf16: &MtlBuffer,
    x_offset: usize,
    scratch: &Int8PrefillScratch,
    m: usize,
    k: usize,
    m_pad: usize,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    if k == 0 || !k.is_multiple_of(64) {
        bail!("encode_int8_pack_g64 requires K ({k}) to be a positive multiple of 64");
    }
    if m_pad < m {
        bail!("encode_int8_pack_g64 requires m_pad ({m_pad}) >= m ({m})");
    }
    if m_pad * k > scratch.x_q.len() || m_pad * (k / 64) * 16 > scratch.x_meta.len() {
        bail!(
            "Int8PrefillScratch too small for m_pad={m_pad}, k={k} (x_q={} B, x_meta={} B)",
            scratch.x_q.len(),
            scratch.x_meta.len()
        );
    }

    let pso = ctx.pipeline("int8_pack_g64")?;
    let params = Int8PackParams {
        m: m as u32,
        k: k as u32,
        m_pad: m_pad as u32,
        pad: 0,
    };
    MetalContext::dispatch_2d(
        encoder,
        pso,
        &[
            (x_bf16.raw(), x_offset),
            (scratch.x_q.raw(), 0),
            (scratch.x_meta.raw(), 0),
        ],
        &[(3, bytemuck::bytes_of(&params))],
        (k / 64, m_pad, 1),
        (32, 1, 1),
    );
    Ok(())
}

/// Encode `int8_pack_g256`: block-256 asymmetric INT8 activation quantization with nibble-friendly
/// `[0, 2, 4, 6, 1, 3, 5, 7]` lane ordering (`bfloat` `[M, K]` -> `int8_t` `[M_pad, K]` +
/// `float4` `(step, base, sum_x, 0)` `[M_pad, K/256]`).
#[allow(clippy::too_many_arguments)]
pub fn encode_int8_pack_g256(
    ctx: &MetalContext,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    x_bf16: &MtlBuffer,
    x_offset: usize,
    scratch: &Int8PrefillScratch,
    m: usize,
    k: usize,
    m_pad: usize,
) -> Result<()> {
    if m == 0 {
        return Ok(());
    }
    if k == 0 || !k.is_multiple_of(256) {
        bail!("encode_int8_pack_g256 requires K ({k}) to be a positive multiple of 256");
    }
    if m_pad < m {
        bail!("encode_int8_pack_g256 requires m_pad ({m_pad}) >= m ({m})");
    }
    if m_pad * k > scratch.x_q.len() || m_pad * (k / 256) * 16 > scratch.x_meta.len() {
        bail!(
            "Int8PrefillScratch too small for g256 m_pad={m_pad}, k={k} (x_q={} B, x_meta={} B)",
            scratch.x_q.len(),
            scratch.x_meta.len()
        );
    }

    let pso = ctx.pipeline("int8_pack_g256")?;
    let params = Int8PackParams {
        m: m as u32,
        k: k as u32,
        m_pad: m_pad as u32,
        pad: 0,
    };
    MetalContext::dispatch_2d(
        encoder,
        pso,
        &[
            (x_bf16.raw(), x_offset),
            (scratch.x_q.raw(), 0),
            (scratch.x_meta.raw(), 0),
        ],
        &[(3, bytemuck::bytes_of(&params))],
        (k / 256, m_pad, 1),
        (32, 1, 1),
    );
    Ok(())
}

/// Encode INT8 x Q8_0 (group-32 or group-64) matmul: `y[M, N] = x_packed[M, K] @ w_q[N, K]^T`.
///
/// Selects the Metal 4.0+ double-buffered TG-staged `int8_matmul_q8_g64_m5` kernel when
/// `prefer_m5_kernel` is true and the pipeline is available, otherwise dispatches the portable
/// `int8_matmul_q8_g64_portable` exact-integer-dot kernel (M1–M5 compatible).
#[allow(clippy::too_many_arguments)]
pub fn encode_int8_matmul_q8_g64(
    ctx: &MetalContext,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    scratch: &Int8PrefillScratch,
    w_q: &MtlBuffer,
    w_q_offset: usize,
    w_s: &MtlBuffer,
    w_s_offset: usize,
    y_bf16: &MtlBuffer,
    y_offset: usize,
    m: usize,
    n: usize,
    k: usize,
    w_group_size: usize,
    prefer_m5_kernel: bool,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 || !k.is_multiple_of(64) {
        bail!("encode_int8_matmul_q8_g64 requires K ({k}) to be a positive multiple of 64");
    }
    if w_group_size != 32 && w_group_size != 64 {
        bail!(
            "encode_int8_matmul_q8_g64 requires w_group_size of 32 or 64, got {w_group_size}"
        );
    }

    let params = Int8MatmulParams {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        w_group_size: w_group_size as u32,
    };

    let use_m5 = prefer_m5_kernel && ctx.pipelines.contains_key("int8_matmul_q8_g64_m5");
    if use_m5 {
        let pso = ctx.pipeline("int8_matmul_q8_g64_m5")?;
        MetalContext::dispatch_2d(
            encoder,
            pso,
            &[
                (scratch.x_q.raw(), 0),
                (scratch.x_meta.raw(), 0),
                (w_q.raw(), w_q_offset),
                (w_s.raw(), w_s_offset),
                (y_bf16.raw(), y_offset),
            ],
            &[(5, bytemuck::bytes_of(&params))],
            (n.div_ceil(32), m.div_ceil(32), 1),
            (128, 1, 1),
        );
    } else {
        let pso = ctx.pipeline("int8_matmul_q8_g64_portable")?;
        MetalContext::dispatch_2d(
            encoder,
            pso,
            &[
                (scratch.x_q.raw(), 0),
                (scratch.x_meta.raw(), 0),
                (w_q.raw(), w_q_offset),
                (w_s.raw(), w_s_offset),
                (y_bf16.raw(), y_offset),
            ],
            &[(5, bytemuck::bytes_of(&params))],
            (n.div_ceil(4), m, 1),
            (128, 1, 1),
        );
    }
    Ok(())
}

/// Encode Metal 4.0+ double-buffered TG-staged `int8_matmul_q4_g64_m5`:
/// `y[M, N] = x_packed[M, K] @ dequant_q4_affine(w_q, w_scales, w_biases)^T`.
#[allow(clippy::too_many_arguments)]
pub fn encode_int8_matmul_q4_g64_m5(
    ctx: &MetalContext,
    encoder: &ProtocolObject<dyn MTLComputeCommandEncoder>,
    scratch: &Int8PrefillScratch,
    w_q: &MtlBuffer,
    w_q_offset: usize,
    w_scales: &MtlBuffer,
    w_scales_offset: usize,
    w_biases: &MtlBuffer,
    w_biases_offset: usize,
    y_bf16: &MtlBuffer,
    y_offset: usize,
    m: usize,
    n: usize,
    k: usize,
) -> Result<()> {
    if m == 0 || n == 0 {
        return Ok(());
    }
    if k == 0 || !k.is_multiple_of(64) {
        bail!("encode_int8_matmul_q4_g64_m5 requires K ({k}) to be a positive multiple of 64");
    }

    let pso = ctx.pipeline("int8_matmul_q4_g64_m5")?;
    let params = Int8MatmulParams {
        m: m as u32,
        n: n as u32,
        k: k as u32,
        w_group_size: 64,
    };
    MetalContext::dispatch_2d(
        encoder,
        pso,
        &[
            (scratch.x_q.raw(), 0),
            (scratch.x_meta.raw(), 0),
            (w_q.raw(), w_q_offset),
            (w_scales.raw(), w_scales_offset),
            (w_biases.raw(), w_biases_offset),
            (y_bf16.raw(), y_offset),
        ],
        &[(6, bytemuck::bytes_of(&params))],
        (n.div_ceil(32), m.div_ceil(32), 1),
        (128, 1, 1),
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use half::f16;
    use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};

    #[inline]
    fn f32_to_bf16_bits(x: f32) -> u16 {
        let u = x.to_bits();
        if (u & 0x7FFF_FFFF) > 0x7F80_0000 {
            return ((u >> 16) | 0x0040) as u16;
        }
        let lsb = (u >> 16) & 1;
        (u.wrapping_add(0x7FFF).wrapping_add(lsb) >> 16) as u16
    }

    #[inline]
    fn bf16_bits_to_f32(b: u16) -> f32 {
        f32::from_bits((b as u32) << 16)
    }

    fn deterministic_matrix(rows: usize, cols: usize, seed: u64, scale: f32) -> Vec<f32> {
        let mut s = seed;
        let mut out = Vec::with_capacity(rows * cols);
        for r in 0..rows {
            // Introduce non-zero per-block bias so asymmetric quantization (`base`) is actively exercised.
            let row_bias = ((r % 7) as f32 - 3.0) * 0.25 * scale;
            for _ in 0..cols {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let u = ((s >> 40) as f32) / ((1u32 << 24) as f32); // [0, 1)
                out.push((u * 2.0 - 1.0) * scale + row_bias);
            }
        }
        out
    }

    fn quantize_q8_weights(w_f32: &[f32], n: usize, k: usize, group_size: usize) -> (Vec<i8>, Vec<u16>, Vec<f32>) {
        let n_groups = k / group_size;
        let mut w_q = vec![0i8; n * k];
        let mut w_s = vec![0u16; n * n_groups];
        let mut w_deq = vec![0.0f32; n * k];
        for row in 0..n {
            for g in 0..n_groups {
                let off = row * k + g * group_size;
                let mut absmax = 0.0f32;
                for i in 0..group_size {
                    absmax = absmax.max(w_f32[off + i].abs());
                }
                let sc_h = f16::from_f32(if absmax > 0.0 { absmax / 127.0 } else { 0.0 });
                let sc = sc_h.to_f32();
                w_s[row * n_groups + g] = sc_h.to_bits();
                let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                for i in 0..group_size {
                    let q = (w_f32[off + i] * inv).round().clamp(-127.0, 127.0) as i8;
                    w_q[off + i] = q;
                    w_deq[off + i] = (q as f32) * sc;
                }
            }
        }
        (w_q, w_s, w_deq)
    }

    fn cpu_matmul_ref(x: &[f32], w: &[f32], m: usize, n: usize, k: usize) -> Vec<f32> {
        let mut y = vec![0.0f32; m * n];
        for i in 0..m {
            for j in 0..n {
                let mut acc = 0.0f64;
                for kk in 0..k {
                    acc += (x[i * k + kk] as f64) * (w[j * k + kk] as f64);
                }
                y[i * n + j] = acc as f32;
            }
        }
        y
    }

    fn relative_l2_error(actual: &[f32], expected: &[f32]) -> f64 {
        assert_eq!(actual.len(), expected.len());
        let mut diff_sq = 0.0f64;
        let mut ref_sq = 0.0f64;
        for (&a, &e) in actual.iter().zip(expected.iter()) {
            let d = (a as f64) - (e as f64);
            diff_sq += d * d;
            ref_sq += (e as f64) * (e as f64);
        }
        if ref_sq == 0.0 {
            diff_sq.sqrt()
        } else {
            (diff_sq / ref_sq).sqrt()
        }
    }

    #[test]
    fn prefill_precision_parsing_and_resolution_matrix() {
        assert_eq!(PrefillPrecision::from_str("bf16").unwrap(), PrefillPrecision::Bf16);
        assert_eq!(PrefillPrecision::from_str("INT8").unwrap(), PrefillPrecision::Int8);
        assert_eq!(PrefillPrecision::from_str(" Auto ").unwrap(), PrefillPrecision::Auto);
        assert!(PrefillPrecision::from_str("fp8").is_err());

        // BF16 always resolves to BF16 across all chips & OS versions.
        for arch_gen in [13u32, 14, 15, 16, 17] {
            for macos in [26u32, 27] {
                let r = resolve_prefill_precision(PrefillPrecision::Bf16, arch_gen, macos);
                assert_eq!(r.effective, PrefillPrecision::Bf16);
                assert_eq!(r.reason, "default BF16 prefill");
            }
        }

        // Explicit INT8 on M1 (13), M2 (14), M3 (15) falls back to BF16 with Apple{arch_gen - 6}.
        let r_m1 = resolve_prefill_precision(PrefillPrecision::Int8, 13, 27);
        assert_eq!(r_m1.effective, PrefillPrecision::Bf16);
        assert!(r_m1.reason.contains("Apple7"), "reason={}", r_m1.reason);

        let r_m2 = resolve_prefill_precision(PrefillPrecision::Int8, 14, 26);
        assert_eq!(r_m2.effective, PrefillPrecision::Bf16);
        assert!(r_m2.reason.contains("Apple8"), "reason={}", r_m2.reason);

        let r_m3 = resolve_prefill_precision(PrefillPrecision::Int8, 15, 27);
        assert_eq!(r_m3.effective, PrefillPrecision::Bf16);
        assert!(r_m3.reason.contains("Apple9"), "reason={}", r_m3.reason);

        // Explicit INT8 on Apple10/M4+/M5 (arch_gen >= 16) enables INT8 even on macOS 26.
        for arch_gen in [16u32, 17] {
            for macos in [26u32, 27] {
                let r = resolve_prefill_precision(PrefillPrecision::Int8, arch_gen, macos);
                assert_eq!(r.effective, PrefillPrecision::Int8);
                assert!(r.reason.contains("Apple10+/M5+"), "reason={}", r.reason);
            }
        }

        // Auto on M1–M3 stays BF16 regardless of macOS version.
        for arch_gen in [13u32, 14, 15] {
            for macos in [26u32, 27] {
                let r = resolve_prefill_precision(PrefillPrecision::Auto, arch_gen, macos);
                assert_eq!(r.effective, PrefillPrecision::Bf16);
            }
        }

        // Auto on Apple10+/M5+: BF16 on macOS 26, INT8 on macOS 27+!
        for arch_gen in [16u32, 17] {
            let r26 = resolve_prefill_precision(PrefillPrecision::Auto, arch_gen, 26);
            assert_eq!(r26.effective, PrefillPrecision::Bf16);
            assert!(r26.reason.contains("macOS 27+"), "reason={}", r26.reason);

            let r27 = resolve_prefill_precision(PrefillPrecision::Auto, arch_gen, 27);
            assert_eq!(r27.effective, PrefillPrecision::Int8);
            assert!(r27.reason.contains("macOS 27+"), "reason={}", r27.reason);
        }
    }

    #[test]
    fn gpu_int8_pack_g64_and_matmul_q8_parity_against_cpu_fp32() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_int8_prefill_library(None)
            .expect("compile int8_prefill.metal");

        let m = 37usize; // intentionally non-multiple of 32 to test padding + bounds
        let n = 53usize; // intentionally non-multiple of 32
        let k = 256usize;
        let m_pad = pad_m_for_int8_prefill(m);
        assert_eq!(m_pad, 64);

        let x_f32_raw = deterministic_matrix(m, k, 0x1234_5678, 1.5);
        let x_bf16_bits: Vec<u16> = x_f32_raw.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let x_bf16_f32: Vec<f32> = x_bf16_bits.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let w_f32_raw = deterministic_matrix(n, k, 0x9ABC_DEF0, 0.75);

        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16_bits).unwrap();
        let mut scratch = Int8PrefillScratch::new(&ctx, m, k).unwrap();
        scratch.ensure_capacity(&ctx, m_pad, k).unwrap();

        for w_group_size in [64usize, 32usize] {
            let (w_q, w_s, w_deq) = quantize_q8_weights(&w_f32_raw, n, k, w_group_size);
            let y_ref = cpu_matmul_ref(&x_bf16_f32, &w_deq, m, n, k);

            let w_q_buf = MtlBuffer::from_slice(&ctx.device, &w_q).unwrap();
            let w_s_buf = MtlBuffer::from_slice(&ctx.device, &w_s).unwrap();
            let y_buf = MtlBuffer::alloc(&ctx.device, m * n * 2).unwrap();

            let cb = ctx.new_command_buffer();
            let enc = MetalContext::new_serial_encoder(&cb);
            encode_int8_pack_g64(&ctx, &enc, &x_buf, 0, &scratch, m, k, m_pad).unwrap();
            MetalContext::barrier_all(&enc);
            encode_int8_matmul_q8_g64(
                &ctx,
                &enc,
                &scratch,
                &w_q_buf,
                0,
                &w_s_buf,
                0,
                &y_buf,
                0,
                m,
                n,
                k,
                w_group_size,
                false, // portable kernel
            )
            .unwrap();
            enc.endEncoding();
            cb.commit();
            ctx.wait_cb(&cb);

            // Verify asymmetric quantization metadata & padding rows.
            let x_meta = scratch.x_meta().as_slice::<[f32; 4]>(m_pad * (k / 64));
            let x_q = scratch.x_q().as_slice::<i8>(m_pad * k);
            // Check exact FP32 sum_x on block 0 of row 0.
            let expected_sum0: f32 = x_bf16_f32[..64].iter().sum();
            assert!(
                (x_meta[0][2] - expected_sum0).abs() < 1e-3,
                "sum_x mismatch: got {}, expected {expected_sum0}",
                x_meta[0][2]
            );
            // Check padding rows are zeroed cleanly.
            for pm in m..m_pad {
                assert_eq!(x_meta[pm * (k / 64)], [0.0, 0.0, 0.0, 0.0]);
                assert!(x_q[pm * k..(pm + 1) * k].iter().all(|&q| q == 0));
            }

            let y_gpu_bits = y_buf.as_slice::<u16>(m * n);
            let y_gpu: Vec<f32> = y_gpu_bits.iter().map(|&b| bf16_bits_to_f32(b)).collect();
            let rel_l2 = relative_l2_error(&y_gpu, &y_ref);
            assert!(
                rel_l2 < 1.5e-2,
                "portable INT8xQ8_0 (g{w_group_size}) rel_l2={rel_l2:.5} >= 1.5e-2"
            );

            // Also verify Metal 4.0+ double-buffered TG-staged M5 kernel matches portable & CPU!
            if ctx.pipelines.contains_key("int8_matmul_q8_g64_m5") {
                let y_m5_buf = MtlBuffer::alloc(&ctx.device, m * n * 2).unwrap();
                let cb2 = ctx.new_command_buffer();
                let enc2 = MetalContext::new_serial_encoder(&cb2);
                encode_int8_matmul_q8_g64(
                    &ctx,
                    &enc2,
                    &scratch,
                    &w_q_buf,
                    0,
                    &w_s_buf,
                    0,
                    &y_m5_buf,
                    0,
                    m,
                    n,
                    k,
                    w_group_size,
                    true, // M5 TG-staged kernel
                )
                .unwrap();
                enc2.endEncoding();
                cb2.commit();
                ctx.wait_cb(&cb2);

                let y_m5: Vec<f32> = y_m5_buf
                    .as_slice::<u16>(m * n)
                    .iter()
                    .map(|&b| bf16_bits_to_f32(b))
                    .collect();
                let rel_l2_m5 = relative_l2_error(&y_m5, &y_ref);
                let rel_l2_vs_portable = relative_l2_error(&y_m5, &y_gpu);
                assert!(
                    rel_l2_m5 < 1.5e-2,
                    "M5 TG-staged INT8xQ8_0 (g{w_group_size}) rel_l2={rel_l2_m5:.5} >= 1.5e-2"
                );
                assert!(
                    rel_l2_vs_portable < 1e-3,
                    "M5 TG-staged vs portable mismatch: rel_l2={rel_l2_vs_portable:.6}"
                );
            }
        }
    }

    #[test]
    fn gpu_int8_pack_g256_lane_order_and_q4_m5_parity() {
        let Ok(mut ctx) = MetalContext::new() else {
            return;
        };
        ctx.compile_int8_prefill_library(None)
            .expect("compile int8_prefill.metal");

        let m = 19usize;
        let n = 41usize;
        let k = 256usize;
        let m_pad = pad_m_for_int8_prefill(m);

        let x_f32 = deterministic_matrix(m, k, 0xCAFE_BABE, 2.0);
        let x_bf16_bits: Vec<u16> = x_f32.iter().map(|&v| f32_to_bf16_bits(v)).collect();
        let x_bf16_f32: Vec<f32> = x_bf16_bits.iter().map(|&b| bf16_bits_to_f32(b)).collect();
        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_bf16_bits).unwrap();
        let scratch = Int8PrefillScratch::new(&ctx, m, k).unwrap();

        // 1. Verify int8_pack_g256 nibble-friendly [0, 2, 4, 6, 1, 3, 5, 7] lane order.
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        encode_int8_pack_g256(&ctx, &enc, &x_buf, 0, &scratch, m, k, m_pad).unwrap();
        enc.endEncoding();
        cb.commit();
        ctx.wait_cb(&cb);

        let meta = scratch.x_meta().as_slice::<[f32; 4]>(m_pad * (k / 256));
        let q = scratch.x_q().as_slice::<i8>(m_pad * k);
        let [step, base, sum_x, _] = meta[0];
        let expected_sum: f32 = x_bf16_f32[..256].iter().sum();
        assert!((sum_x - expected_sum).abs() < 2e-3);

        // Reconstruct row 0 via inverse [0, 2, 4, 6, 1, 3, 5, 7] permutation and verify exact fit.
        let perm = [0usize, 2, 4, 6, 1, 3, 5, 7];
        for g8 in 0..(256 / 8) {
            for (slot, &orig_lane) in perm.iter().enumerate() {
                let x_hat = base + (q[g8 * 8 + slot] as f32) * step;
                let x_orig = x_bf16_f32[g8 * 8 + orig_lane];
                assert!(
                    (x_hat - x_orig).abs() <= step * 0.55 + 1e-4,
                    "g256 lane {orig_lane} mismatch: x_hat={x_hat}, x_orig={x_orig}, step={step}"
                );
            }
        }

        // 2. Verify Metal 4.0+ int8_matmul_q4_g64_m5 affine Q4 parity against CPU FP32!
        if ctx.pipelines.contains_key("int8_matmul_q4_g64_m5") {
            let w_f32 = deterministic_matrix(n, k, 0x55AA_1122, 1.0);
            let n_blocks = k / 64;
            let mut w_packed = vec![0u8; n * (k / 2)];
            let mut w_scales = vec![0u16; n * n_blocks];
            let mut w_biases = vec![0u16; n * n_blocks];
            let mut w_deq = vec![0.0f32; n * k];

            for r in 0..n {
                for b in 0..n_blocks {
                    let off = r * k + b * 64;
                    let mut wmin = f32::INFINITY;
                    let mut wmax = f32::NEG_INFINITY;
                    for i in 0..64 {
                        wmin = wmin.min(w_f32[off + i]);
                        wmax = wmax.max(w_f32[off + i]);
                    }
                    let sc_h = f16::from_f32((wmax - wmin) / 15.0);
                    let bs_h = f16::from_f32(wmin);
                    let sc = sc_h.to_f32();
                    let bs = bs_h.to_f32();
                    w_scales[r * n_blocks + b] = sc_h.to_bits();
                    w_biases[r * n_blocks + b] = bs_h.to_bits();
                    let inv = if sc > 0.0 { 1.0 / sc } else { 0.0 };
                    for pair in 0..32 {
                        let q0 = ((w_f32[off + pair * 2] - bs) * inv)
                            .round()
                            .clamp(0.0, 15.0) as u8;
                        let q1 = ((w_f32[off + pair * 2 + 1] - bs) * inv)
                            .round()
                            .clamp(0.0, 15.0) as u8;
                        w_packed[r * (k / 2) + b * 32 + pair] = q0 | (q1 << 4);
                        w_deq[off + pair * 2] = bs + (q0 as f32) * sc;
                        w_deq[off + pair * 2 + 1] = bs + (q1 as f32) * sc;
                    }
                }
            }

            let y_ref = cpu_matmul_ref(&x_bf16_f32, &w_deq, m, n, k);
            let w_q_buf = MtlBuffer::from_slice(&ctx.device, &w_packed).unwrap();
            let w_s_buf = MtlBuffer::from_slice(&ctx.device, &w_scales).unwrap();
            let w_b_buf = MtlBuffer::from_slice(&ctx.device, &w_biases).unwrap();
            let y_buf = MtlBuffer::alloc(&ctx.device, m * n * 2).unwrap();

            let cb2 = ctx.new_command_buffer();
            let enc2 = MetalContext::new_serial_encoder(&cb2);
            encode_int8_pack_g64(&ctx, &enc2, &x_buf, 0, &scratch, m, k, m_pad).unwrap();
            MetalContext::barrier_all(&enc2);
            encode_int8_matmul_q4_g64_m5(
                &ctx, &enc2, &scratch, &w_q_buf, 0, &w_s_buf, 0, &w_b_buf, 0, &y_buf, 0, m, n, k,
            )
            .unwrap();
            enc2.endEncoding();
            cb2.commit();
            ctx.wait_cb(&cb2);

            let y_gpu: Vec<f32> = y_buf
                .as_slice::<u16>(m * n)
                .iter()
                .map(|&b| bf16_bits_to_f32(b))
                .collect();
            let rel_l2 = relative_l2_error(&y_gpu, &y_ref);
            assert!(
                rel_l2 < 1.5e-2,
                "M5 TG-staged INT8xQ4 affine rel_l2={rel_l2:.5} >= 1.5e-2"
            );
        }
    }
}
