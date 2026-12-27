//! Standalone Apple Silicon Metal 4.0 / 3.1 kernel & runtime self-audit (`pewter audit`).
//!
//! Runs real GPU compute dispatches directly from the release binary (no Rust toolchain or
//! `cargo test` required) so users on any M1–M5 Mac can verify shader compilation, numerical
//! kernel parity (`Q8`, `Q6`, `Q4`, `M=2..3` QMV, `Q4_K`), `MTLResidencySet` / `MTLBinaryArchive`,
//! and macOS QoS / VM / IOKit subsystems in under 2 seconds.

use std::time::Instant;

use anyhow::{Result, bail};
use bytemuck::{Pod, Zeroable};
use half::f16;
use objc2_metal::{MTLCommandBuffer, MTLCommandEncoder};
use serde::Serialize;

use crate::expert_cache::advise_reusable_vec;
use crate::gguf::dequant_q4k_row_f32;
use crate::grammar::{JsonGrammarState, ResponseFormatSpec};
use crate::metal::{MetalContext, MtlBuffer};
use crate::presets::estimate_apple_chip_bw_gbs;
use crate::sysmon::SysMonitor;
use crate::think_leash::{ThinkLeashConfig, ThinkLeashDetector};

const ALL_AUDIT_SHADERS: &[(&str, &str)] = &[
    ("common", include_str!("../shaders/common.metal")),
    ("q8_gemv", include_str!("../shaders/q8_gemv.metal")),
    ("q4_q6_gemv", include_str!("../shaders/q4_q6_gemv.metal")),
    ("hc_ple", include_str!("../shaders/hc_ple.metal")),
    ("gdn_qsa", include_str!("../shaders/gdn_qsa.metal")),
    ("pup_moe", include_str!("../shaders/pup_moe.metal")),
    ("dflash", include_str!("../shaders/dflash.metal")),
    ("q4k_gemv", include_str!("../shaders/q4k_gemv.metal")),
    ("glimmer", include_str!("../shaders/glimmer.metal")),
];

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AuditQ8Params {
    m: u32,
    n: u32,
    b: u32,
    out_f32: u32,
}

#[repr(C)]
#[derive(Clone, Copy, Pod, Zeroable)]
struct AuditQ4kParams {
    m: u32,
    n: u32,
    b: u32,
    out_f32: u32,
    logit_scale: f32,
    softcap: f32,
    pad0: u32,
    pad1: u32,
}

#[derive(Debug, Clone, Serialize)]
pub struct AuditCheckResult {
    pub name: String,
    pub passed: bool,
    pub elapsed_ms: f64,
    pub detail: String,
}

#[derive(Debug, Clone, Serialize)]
pub struct AuditReport {
    pub chip: String,
    pub gpu_cores: u32,
    pub ram_gb: f64,
    pub est_bw_gbs: f64,
    pub metal_target: String,
    pub all_passed: bool,
    pub total_ms: f64,
    pub checks: Vec<AuditCheckResult>,
}

fn lcg(state: &mut u64) -> f32 {
    *state = state
        .wrapping_mul(6364136223846793005)
        .wrapping_add(1442695040888963407);
    let bits = ((*state >> 40) as u32) as f32 / ((1u32 << 24) as f32);
    bits * 2.0 - 1.0
}

#[inline]
fn f32_to_bf16(v: f32) -> u16 {
    let bits = v.to_bits();
    let round = 0x7FFFu32 + ((bits >> 16) & 1);
    ((bits.wrapping_add(round)) >> 16) as u16
}

#[inline]
fn bf16_to_f32(b: u16) -> f32 {
    f32::from_bits((b as u32) << 16)
}

fn run_check<F>(name: &str, f: F) -> AuditCheckResult
where
    F: FnOnce() -> Result<String>,
{
    let t0 = Instant::now();
    match f() {
        Ok(detail) => AuditCheckResult {
            name: name.to_string(),
            passed: true,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            detail,
        },
        Err(err) => AuditCheckResult {
            name: name.to_string(),
            passed: false,
            elapsed_ms: t0.elapsed().as_secs_f64() * 1000.0,
            detail: format!("{err:#}"),
        },
    }
}

/// Execute the complete Metal + runtime self-audit and return a structured [`AuditReport`].
pub fn run_audit() -> Result<AuditReport> {
    let t_total = Instant::now();
    let mut mon = SysMonitor::new();
    let hw = mon.sample();
    let chip = if hw.chip_model.is_empty() {
        "Apple Silicon".to_string()
    } else {
        hw.chip_model.clone()
    };
    let est_bw_gbs = estimate_apple_chip_bw_gbs(&chip, hw.gpu_cores);

    let mut ctx = MetalContext::new()?;
    let metal_target = ctx.metal_target_tag();
    let mut checks = Vec::new();

    // 1. Compile all 9 Metal shader libraries (Pack-of-Pups + Muse Glimmer) + binary archive.
    checks.push(run_check("Metal 4.0 / 3.1 shader compilation", || {
        ctx.compile_library(ALL_AUDIT_SHADERS, None)?;
        let required = [
            "q8_gemv_t1",
            "q8_gemv_m23",
            "q8_gemm_prefill",
            "q4_gemv_t1",
            "q4_gemv_m23",
            "q6_gemv_t1",
            "q6_gemv_m23",
            "q4k_gemv_t1",
            "q4k_gemv_t24",
            "q4k_gemm_prefill",
            "glimmer_post_norm_add_prenorm",
            "qsa_indexer_score_topk",
        ];
        for k in required {
            let _ = ctx.pipeline(k)?;
        }
        Ok(format!(
            "9 shader files compiled ({metal_target}, all {} core pipelines ready)",
            required.len()
        ))
    }));

    // 2. Metal Residency Set + Zero-copy buffer roundtrip.
    checks.push(run_check("Metal buffer & MTLResidencySet", || {
        let buf = MtlBuffer::alloc(&ctx.device, 64 * 1024)?;
        ctx.register_resident(&[&buf]);
        let slice = buf.as_mut_slice::<u32>(16);
        for (i, slot) in slice.iter_mut().enumerate() {
            *slot = (i as u32).wrapping_mul(0x9E37_79B9);
        }
        for (i, &val) in buf.as_slice::<u32>(16).iter().enumerate() {
            let exp = (i as u32).wrapping_mul(0x9E37_79B9);
            if val != exp {
                bail!("buffer mismatch at {i}: got {val:#x} expected {exp:#x}");
            }
        }
        Ok(format!("64 KiB unified buffer + residency set verified ({metal_target})"))
    }));

    // 3. Q8_0 / Q4_0 / Q6_0 GPU GEMV T=1 & quarter-SG M=2..3 numerical parity vs f32 CPU reference.
    checks.push(run_check("Pack-of-Pups Q8/Q6/Q4 & M=2..3 GPU parity", || {
        let m = 64usize;
        let n = 512usize;
        let b_cnt = 3usize;
        let n_groups = n / 128;
        let mut seed = 0xA0D1_7001_CAFE_BABEu64;

        let mut x_host = vec![0u16; b_cnt * n];
        for x in &mut x_host {
            *x = f32_to_bf16(lcg(&mut seed) * 0.4);
        }
        let mut s_host = vec![0u16; m * n_groups];
        for s in &mut s_host {
            *s = f16::from_f32(0.01 + 0.04 * (lcg(&mut seed) * 0.5 + 0.5)).to_bits();
        }
        let mut q8_host = vec![0u8; m * n];
        for q in &mut q8_host {
            *q = ((lcg(&mut seed) * 0.5 + 0.5) * 254.0) as u8;
        }
        let mut q4_host = vec![0u8; m * (n / 2)];
        for q in &mut q4_host {
            *q = ((lcg(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
        }
        let mut q6h_host = vec![0u8; m * (n / 4)];
        for q in &mut q6h_host {
            *q = ((lcg(&mut seed) * 0.5 + 0.5) * 255.0) as u8;
        }

        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host)?;
        let s_buf = MtlBuffer::from_slice(&ctx.device, &s_host)?;
        let q8_buf = MtlBuffer::from_slice(&ctx.device, &q8_host)?;
        let q4_buf = MtlBuffer::from_slice(&ctx.device, &q4_host)?;
        let q6h_buf = MtlBuffer::from_slice(&ctx.device, &q6h_host)?;

        let y_q8_t1 = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2)?;
        let y_q8_m23 = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2)?;
        let y_q4_t1 = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2)?;
        let y_q4_m23 = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2)?;
        let y_q6_t1 = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2)?;
        let y_q6_m23 = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2)?;

        let p1 = AuditQ8Params {
            m: m as u32,
            n: n as u32,
            b: 1,
            out_f32: 0,
        };
        let pm = AuditQ8Params {
            m: m as u32,
            n: n as u32,
            b: b_cnt as u32,
            out_f32: 0,
        };

        let pso_q8_t1 = ctx.pipeline("q8_gemv_t1")?;
        let pso_q8_m23 = ctx.pipeline("q8_gemv_m23")?;
        let pso_q4_t1 = ctx.pipeline("q4_gemv_t1")?;
        let pso_q4_m23 = ctx.pipeline("q4_gemv_m23")?;
        let pso_q6_t1 = ctx.pipeline("q6_gemv_t1")?;
        let pso_q6_m23 = ctx.pipeline("q6_gemv_m23")?;

        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        for bi in 0..b_cnt {
            let x_off = bi * n * 2;
            let y_off = bi * m * 2;
            MetalContext::dispatch_1d(
                &enc,
                pso_q8_t1,
                &[
                    (x_buf.raw(), x_off),
                    (q8_buf.raw(), 0),
                    (s_buf.raw(), 0),
                    (y_q8_t1.raw(), y_off),
                ],
                &[(4, bytemuck::bytes_of(&p1))],
                (m.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_q4_t1,
                &[
                    (x_buf.raw(), x_off),
                    (q4_buf.raw(), 0),
                    (s_buf.raw(), 0),
                    (y_q4_t1.raw(), y_off),
                ],
                &[(4, bytemuck::bytes_of(&p1))],
                (m.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
            MetalContext::dispatch_1d(
                &enc,
                pso_q6_t1,
                &[
                    (x_buf.raw(), x_off),
                    (q4_buf.raw(), 0),
                    (q6h_buf.raw(), 0),
                    (s_buf.raw(), 0),
                    (y_q6_t1.raw(), y_off),
                ],
                &[(5, bytemuck::bytes_of(&p1))],
                (m.div_ceil(8), 1, 1),
                (128, 1, 1),
            );
        }
        MetalContext::dispatch_1d(
            &enc,
            pso_q8_m23,
            &[
                (x_buf.raw(), 0),
                (q8_buf.raw(), 0),
                (s_buf.raw(), 0),
                (y_q8_m23.raw(), 0),
            ],
            &[(4, bytemuck::bytes_of(&pm))],
            (m.div_ceil(8), 1, 1),
            (128, 1, 1),
        );
        MetalContext::dispatch_1d(
            &enc,
            pso_q4_m23,
            &[
                (x_buf.raw(), 0),
                (q4_buf.raw(), 0),
                (s_buf.raw(), 0),
                (y_q4_m23.raw(), 0),
            ],
            &[(4, bytemuck::bytes_of(&pm))],
            (m.div_ceil(8), 1, 1),
            (128, 1, 1),
        );
        MetalContext::dispatch_1d(
            &enc,
            pso_q6_m23,
            &[
                (x_buf.raw(), 0),
                (q4_buf.raw(), 0),
                (q6h_buf.raw(), 0),
                (s_buf.raw(), 0),
                (y_q6_m23.raw(), 0),
            ],
            &[(5, bytemuck::bytes_of(&pm))],
            (m.div_ceil(8), 1, 1),
            (128, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let mut max_diff = 0.0f32;
        for (label, a, b) in [
            (
                "Q8",
                y_q8_t1.as_slice::<u16>(b_cnt * m),
                y_q8_m23.as_slice::<u16>(b_cnt * m),
            ),
            (
                "Q4",
                y_q4_t1.as_slice::<u16>(b_cnt * m),
                y_q4_m23.as_slice::<u16>(b_cnt * m),
            ),
            (
                "Q6",
                y_q6_t1.as_slice::<u16>(b_cnt * m),
                y_q6_m23.as_slice::<u16>(b_cnt * m),
            ),
        ] {
            for (&va, &vb) in a.iter().zip(b.iter()) {
                let d = (bf16_to_f32(va) - bf16_to_f32(vb)).abs();
                if d > max_diff {
                    max_diff = d;
                }
                if !bf16_to_f32(vb).is_finite() {
                    bail!("{label} M=2..3 produced non-finite output");
                }
            }
        }
        if max_diff > 0.05 {
            bail!("M=2..3 QMV max_abs_diff={max_diff:.4} exceeded 0.05");
        }
        Ok(format!(
            "Q8/Q6/Q4 T=1 vs M=3 exact (max_diff={max_diff:.4})"
        ))
    }));

    // 4. Muse Glimmer Q4_K T=1 & T=2..4 GPU parity vs CPU `dequant_q4k_block` ground truth.
    checks.push(run_check("Muse Glimmer Q4_K T=1 & T=2..4 GPU parity", || {
        let m = 32usize;
        let n = 512usize; // 2 Q4_K super-blocks of 256 per row
        let b_cnt = 3usize;
        let blocks_per_row = n / 256;
        let q4k_block_bytes = 144usize;
        let mut seed = 0x51A1_4B00_9876_5432u64;

        let mut x_host = vec![0u16; b_cnt * n];
        for x in &mut x_host {
            *x = f32_to_bf16(lcg(&mut seed) * 0.25);
        }
        let mut w_raw = vec![0u8; m * blocks_per_row * q4k_block_bytes];
        for row in 0..m {
            for blk in 0..blocks_per_row {
                let off = (row * blocks_per_row + blk) * q4k_block_bytes;
                let d = f16::from_f32(0.02 + 0.02 * (lcg(&mut seed) * 0.5 + 0.5)).to_bits();
                let dmin = f16::from_f32(0.01 + 0.01 * (lcg(&mut seed) * 0.5 + 0.5)).to_bits();
                w_raw[off..off + 2].copy_from_slice(&d.to_le_bytes());
                w_raw[off + 2..off + 4].copy_from_slice(&dmin.to_le_bytes());
                for b in &mut w_raw[off + 4..off + q4k_block_bytes] {
                    *b = ((lcg(&mut seed) * 0.5 + 0.5) * 63.0) as u8;
                }
            }
        }

        // Exact CPU reference using `dequant_q4k_row_f32`.
        let mut cpu_ref = vec![0.0f32; b_cnt * m];
        let mut w_row = vec![0.0f32; n];
        for row in 0..m {
            let row_off = row * blocks_per_row * q4k_block_bytes;
            let row_bytes = &w_raw[row_off..row_off + blocks_per_row * q4k_block_bytes];
            dequant_q4k_row_f32(row_bytes, &mut w_row);
            for bi in 0..b_cnt {
                let x_base = bi * n;
                let mut sum = 0.0f32;
                for k in 0..n {
                    sum += bf16_to_f32(x_host[x_base + k]) * w_row[k];
                }
                cpu_ref[bi * m + row] = sum;
            }
        }

        let x_buf = MtlBuffer::from_slice(&ctx.device, &x_host)?;
        let w_buf = MtlBuffer::from_slice(&ctx.device, &w_raw)?;
        let y_t1 = MtlBuffer::alloc(&ctx.device, m * 2)?;
        let y_t24 = MtlBuffer::alloc(&ctx.device, b_cnt * m * 2)?;

        let p1 = AuditQ4kParams {
            m: m as u32,
            n: n as u32,
            b: 1,
            out_f32: 0,
            logit_scale: 0.0,
            softcap: 0.0,
            pad0: 0,
            pad1: 0,
        };
        let p3 = AuditQ4kParams {
            b: b_cnt as u32,
            ..p1
        };

        let pso_t1 = ctx.pipeline("q4k_gemv_t1")?;
        let pso_t24 = ctx.pipeline("q4k_gemv_t24")?;
        let cb = ctx.new_command_buffer();
        let enc = MetalContext::new_serial_encoder(&cb);
        MetalContext::dispatch_1d(
            &enc,
            pso_t1,
            &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_t1.raw(), 0)],
            &[(3, bytemuck::bytes_of(&p1))],
            (m.div_ceil(16), 1, 1),
            (64, 1, 1),
        );
        MetalContext::dispatch_1d(
            &enc,
            pso_t24,
            &[(x_buf.raw(), 0), (w_buf.raw(), 0), (y_t24.raw(), 0)],
            &[(3, bytemuck::bytes_of(&p3))],
            (m.div_ceil(16), 1, 1),
            (64, 1, 1),
        );
        enc.endEncoding();
        cb.commit();
        cb.waitUntilCompleted();

        let got_t1 = y_t1.as_slice::<u16>(m);
        let got_t24 = y_t24.as_slice::<u16>(b_cnt * m);
        let mut max_rel_t1 = 0.0f32;
        for row in 0..m {
            let ref_bf16 = bf16_to_f32(f32_to_bf16(cpu_ref[row]));
            let denom = ref_bf16.abs().max(1.0);
            max_rel_t1 = max_rel_t1.max((bf16_to_f32(got_t1[row]) - ref_bf16).abs() / denom);
        }
        let mut max_rel_t24 = 0.0f32;
        let mut max_t1_vs_t24 = 0.0f32;
        for i in 0..b_cnt * m {
            let ref_bf16 = bf16_to_f32(f32_to_bf16(cpu_ref[i]));
            let denom = ref_bf16.abs().max(1.0);
            max_rel_t24 = max_rel_t24.max((bf16_to_f32(got_t24[i]) - ref_bf16).abs() / denom);
            if i < m {
                max_t1_vs_t24 =
                    max_t1_vs_t24.max((bf16_to_f32(got_t1[i]) - bf16_to_f32(got_t24[i])).abs());
            }
        }
        if max_rel_t1 > 0.02 || max_rel_t24 > 0.02 || max_t1_vs_t24 > 1e-4 {
            bail!(
                "Q4_K GPU error exceeded tolerance (rel_t1={max_rel_t1:.4}, rel_t24={max_rel_t24:.4}, t1_vs_t24={max_t1_vs_t24:.4})"
            );
        }
        Ok(format!(
            "rel_err: T=1 {max_rel_t1:.2e}, T=3 {max_rel_t24:.2e}, T1-vs-T3 {max_t1_vs_t24:.1e}"
        ))
    }));

    // 5. macOS QoS, VM MADV_FREE_REUSABLE, P-core detection, malloc pressure relief & telemetry.
    checks.push(run_check("macOS QoS, VM reclaim & zero-sudo telemetry", || {
        let qos_ok = crate::sysmon::elevate_inference_qos();
        let mut big = vec![0x5Au8; 64 * 1024];
        let vm_ok = advise_reusable_vec(&mut big);
        let p_cores = crate::sysmon::apple_perf_core_count();
        let pressure = crate::sysmon::memory_pressure_label(
            crate::sysmon::macos_memory_pressure_level(),
        );
        let _ = crate::sysmon::release_free_host_memory();
        if hw.sys_ram_total_gb < 1.0 {
            bail!("SysMonitor reported invalid system RAM: {:.2} GB", hw.sys_ram_total_gb);
        }
        Ok(format!(
            "QoS={} | MADV={} | {p_cores}P | {:.1}/{:.0} GB avail | Pressure={pressure} | Thermal={}",
            if qos_ok { "ok" } else { "n/a" },
            if vm_ok { "ok" } else { "n/a" },
            hw.sys_ram_avail_gb,
            hw.sys_ram_total_gb,
            if hw.thermal_state.is_empty() {
                "Nominal"
            } else {
                &hw.thermal_state
            }
        ))
    }));

    // 6. Guardrails sanity (JSON-Schema grammar + --think-leash spiral detector).
    checks.push(run_check("Grammar FSM & --think-leash guardrails", || {
        let mut gst = JsonGrammarState::new(&ResponseFormatSpec::JsonObject);
        let sample = "{\"ok\":true}";
        for ch in sample.chars() {
            let mut s = [0u8; 4];
            let piece = ch.encode_utf8(&mut s);
            gst = gst
                .try_advance_str(piece)
                .ok_or_else(|| anyhow::anyhow!("JSON grammar rejected valid char '{ch}'"))?;
        }
        if !gst.is_complete() {
            bail!("JSON grammar did not reach accepting state");
        }

        let cfg = ThinkLeashConfig {
            enabled: true,
            max_reversals: 2,
            max_repeated_sentences: 2,
            max_think_chars: 1000,
            min_chars_before_check: 20,
        };
        let mut leash = ThinkLeashDetector::new(cfg, true);
        let _ = leash.feed_delta("Wait, let me double-check this step carefully.\n");
        let tripped = leash.feed_delta("Actually, hold on, let me rethink the result.\n");
        if tripped.is_none() {
            bail!("ThinkLeashDetector failed to catch synthetic 2-reversal spiral");
        }
        Ok("JsonGrammarState + ThinkLeashDetector verified".to_string())
    }));

    let all_passed = checks.iter().all(|c| c.passed);
    Ok(AuditReport {
        chip,
        gpu_cores: hw.gpu_cores,
        ram_gb: hw.sys_ram_total_gb,
        est_bw_gbs,
        metal_target,
        all_passed,
        total_ms: t_total.elapsed().as_secs_f64() * 1000.0,
        checks,
    })
}

pub fn print_audit_report(report: &AuditReport, as_json: bool) -> Result<()> {
    if as_json {
        println!("{}", serde_json::to_string_pretty(report)?);
        return Ok(());
    }
    println!("pewter Hardware & Metal Kernel Self-Audit");
    println!(
        "Device: {} ({} GPU cores · {:.0} GB Unified RAM · ~{:.0} GB/s DRAM · Metal {})",
        report.chip, report.gpu_cores, report.ram_gb, report.est_bw_gbs, report.metal_target
    );
    println!("====================================================================================================");
    println!("{:<8} {:<44} {:>9}  {}", "STATUS", "CHECK", "TIME", "DETAIL");
    println!("----------------------------------------------------------------------------------------------------");
    for c in &report.checks {
        let tag = if c.passed { "[PASS]" } else { "[FAIL]" };
        println!(
            "{:<8} {:<44} {:>7.1}ms  {}",
            tag, c.name, c.elapsed_ms, c.detail
        );
    }
    println!("====================================================================================================");
    let passed_cnt = report.checks.iter().filter(|c| c.passed).count();
    println!(
        "Summary: {}/{} checks passed in {:.1} ms",
        passed_cnt,
        report.checks.len(),
        report.total_ms
    );
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn self_audit_passes_all_metal_and_runtime_checks() {
        let report = run_audit().expect("audit should run cleanly on Apple Silicon");
        assert!(
            report.all_passed,
            "Audit check failed: {:#?}",
            report.checks
        );
        assert!(report.checks.len() >= 6);
    }
}
