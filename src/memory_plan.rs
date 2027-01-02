//! Static `16 KiB` Apple Silicon page-aligned memory planner (inspired by `a2o-labs/zipsr-mlx`).
//!
//! Computes deterministic, zero-allocation unified-memory and dirty `phys_footprint` estimates
//! across all three `pewter` model families (`Pack-of-Pups`, `Muse Glimmer 1.5-30B`, `Neutrino-2`)
//! for any context length (`4K..128K+`) and optional HorizonKV `kv_gpu_tokens` cap.

use std::path::Path;

use serde::{Deserialize, Serialize};

use crate::presets::{ModelFamily, PresetSpec};

/// Native Apple Silicon VM page size (`16 KiB`).
pub const APPLE_PAGE_BYTES: u64 = 16_384;

/// Upper bound (`16 MiB`) on a single scratch buffer retained persistently in the reusable
/// scratch pool across prefill/decode calls (per `Zefan-Cai/LastKV`).
///
/// Any temporary prefill buffer strictly larger than `16 MiB` is classified as ephemeral and
/// released immediately post-prefill rather than remaining permanently pinned in unified RAM.
pub const PERSISTENT_SCRATCH_POOL_CAP_BYTES: u64 = 16 * 1024 * 1024;

const MIB: u64 = 1024 * 1024;
const GIB: u64 = 1024 * 1024 * 1024;

/// Minimum macOS OS/WindowServer headroom (`4 GiB`) reserved by [`auto_metal_cache_budget_bytes`].
pub const AUTO_CACHE_OS_HEADROOM_MIN_BYTES: u64 = 4 * GIB;

/// Maximum macOS OS/WindowServer headroom (`12 GiB`) reserved by [`auto_metal_cache_budget_bytes`].
pub const AUTO_CACHE_OS_HEADROOM_MAX_BYTES: u64 = 12 * GIB;

/// Hard zero-swap reserve floor (`4 GiB`) enforced even when a user passes an explicit cache size
/// override (`warpgrid` `013f2181d8`).
pub const AUTO_CACHE_ZERO_SWAP_FLOOR_BYTES: u64 = 4 * GIB;

/// Compute a safe unified-memory Metal cache budget from live `MTLDevice.recommendedMaxWorkingSetSize`
/// (`warpgrid` `013f2181d8`):
/// - Automatic mode (`user_override_mib == None`):
///   `recommended_ws - clamp(10% of recommended_ws, 4 GiB, 12 GiB) - fixed_alloc`
/// - Explicit user override (`user_override_mib == Some(mib)`):
///   clamped so total resident memory never violates the hard `4 GiB` zero-swap reserve floor:
///   `min(mib * 1 MiB, recommended_ws - 4 GiB - fixed_alloc)`.
#[inline]
pub fn auto_metal_cache_budget_bytes(
    recommended_ws: u64,
    fixed_alloc: u64,
    user_override_mib: Option<usize>,
) -> u64 {
    let hard_ceiling = recommended_ws
        .saturating_sub(AUTO_CACHE_ZERO_SWAP_FLOOR_BYTES)
        .saturating_sub(fixed_alloc);
    if let Some(mib) = user_override_mib {
        let requested = (mib as u64).saturating_mul(MIB);
        return requested.min(hard_ceiling);
    }
    let os_headroom = (recommended_ws / 10).clamp(
        AUTO_CACHE_OS_HEADROOM_MIN_BYTES,
        AUTO_CACHE_OS_HEADROOM_MAX_BYTES,
    );
    recommended_ws
        .saturating_sub(os_headroom)
        .saturating_sub(fixed_alloc)
}

/// Query live `MTLDevice.recommendedMaxWorkingSetSize()` in bytes.
#[inline]
pub fn live_metal_recommended_working_set_bytes(
    device: &objc2::runtime::ProtocolObject<dyn objc2_metal::MTLDevice>,
) -> u64 {
    use objc2_metal::MTLDevice as _;
    device.recommendedMaxWorkingSetSize()
}

/// Allocation residency classification for temporary prefill/decode scratch buffers.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum ScratchBufferResidency {
    /// Fits within [`PERSISTENT_SCRATCH_POOL_CAP_BYTES`] (`<= 16 MiB`) — safe to keep pooled
    /// across calls for zero-allocation steady-state decode.
    PersistentPool,
    /// Exceeds [`PERSISTENT_SCRATCH_POOL_CAP_BYTES`] (`> 16 MiB`) — allocate ephemerally for
    /// long-prompt prefill and release immediately post-prefill to avoid pinning unified RAM.
    EphemeralRelease,
}

/// Classify a scratch buffer of `requested_bytes` against [`PERSISTENT_SCRATCH_POOL_CAP_BYTES`].
#[inline]
pub const fn classify_scratch_buffer_residency(requested_bytes: u64) -> ScratchBufferResidency {
    classify_scratch_buffer_residency_with_cap(requested_bytes, PERSISTENT_SCRATCH_POOL_CAP_BYTES)
}

/// Classify a scratch buffer of `requested_bytes` against an explicit `cap_bytes` threshold.
#[inline]
pub const fn classify_scratch_buffer_residency_with_cap(
    requested_bytes: u64,
    cap_bytes: u64,
) -> ScratchBufferResidency {
    if requested_bytes > cap_bytes {
        ScratchBufferResidency::EphemeralRelease
    } else {
        ScratchBufferResidency::PersistentPool
    }
}

/// Returns `true` when a temporary buffer of `requested_bytes` exceeds
/// [`PERSISTENT_SCRATCH_POOL_CAP_BYTES`] (`16 MiB`) and MUST be treated as ephemeral and
/// released immediately post-prefill instead of permanently pinned.
#[inline]
pub const fn is_ephemeral_prefill_scratch(requested_bytes: u64) -> bool {
    matches!(
        classify_scratch_buffer_residency(requested_bytes),
        ScratchBufferResidency::EphemeralRelease
    )
}

/// Return the `16 KiB`-aligned persistent pool bytes retained after prefill for a scratch buffer
/// of `requested_bytes`: retains `align_16k(requested_bytes)` when `<= 16 MiB`, or `0`
/// (ephemeral release post-prefill) when strictly larger than `16 MiB`.
#[inline]
pub const fn persistent_scratch_retained_bytes(requested_bytes: u64) -> u64 {
    if requested_bytes > PERSISTENT_SCRATCH_POOL_CAP_BYTES {
        0
    } else {
        align_16k(requested_bytes)
    }
}

// ---- Pack-of-Pups 35B MoE constants ----
/// Resident Q8 dense + ternary MoE weights (~11.9 GB).
const PUPS_RESIDENT_Q8_WEIGHTS_BYTES: u64 = 11_900_000_000;
/// Dense Q4H shared weights kept resident alongside SLRU expert cache (~1.30 GB).
const PUPS_SLRU_DENSE_Q4H_BYTES: u64 = 1_300_000_000;
/// TurboQuant-4 QSA KV cache footprint per 4K tokens (26.2 MiB, 16 KiB aligned).
pub const PUPS_QSA_KV_BYTES_PER_4K: u64 = align_16k(27_472_691);
/// 30-layer Gated DeltaNet recurrent state (conv + FP32 SSM + replay banks, ~63 MiB).
const PUPS_GDN_STATE_BYTES: u64 = 63 * MIB;
/// HorizonKV Zero-Drop Cold-Tail Value Moment Residual buffers (10 QSA layers × 128 KiB).
const PUPS_HKV_RESIDUAL_BYTES: u64 = 10 * 128 * 1024;
/// DFlash-2 Q4 drafter weights + ring/shortlist state (~160 MiB).
const PUPS_DFLASH_BYTES: u64 = 160 * MIB;
/// DFlash-2 dirty anonymous ring/activation subset (~24 MiB).
const PUPS_DFLASH_DIRTY_BYTES: u64 = 24 * MIB;
/// `ScratchArena` activation + logits + MoE dispatch buffers (~144 MiB).
const PUPS_SCRATCH_BYTES: u64 = 144 * MIB;

// ---- Muse Glimmer 1.5-30B constants ----
/// Default Ora-2.5bpw GGUF file size when weights are not yet installed locally (~8.88 GB).
const GLIMMER_DEFAULT_ORA_2_5BPW_BYTES: u64 = 8_880_000_000;
/// SSD-streamed `token_embd.weight` (~750 MB) excluded from Metal residency when `--embed ssd`.
const GLIMMER_SSD_TOKEN_EMBD_BYTES: u64 = 750_000_000;
/// Double-buffered NVMe layer staging arena in `glimmer-low-ram` (519 MiB).
const GLIMMER_LOW_RAM_STAGE_BYTES: u64 = 519 * MIB;
/// Pinned non-layer weights (norms, lm_head, routers) in `glimmer-low-ram` (~450 MiB).
const GLIMMER_LOW_RAM_PINNED_HEAD_BYTES: u64 = 450 * MIB;
/// Q8 4-group KV cache footprint per 4K tokens (79.4 MiB, 16 KiB aligned).
pub const GLIMMER_KV_BYTES_PER_4K: u64 = align_16k(83_256_934);
/// Muse Glimmer DFlash-2 drafter incl. KV/scratch (~1.30 GB).
const GLIMMER_DFLASH_BYTES: u64 = 1_300_000_000;
/// Dirty anonymous subset of Glimmer DFlash-2 (KV + scratch, ~128 MiB).
const GLIMMER_DFLASH_DIRTY_BYTES: u64 = 128 * MIB;
/// Muse Glimmer target activation scratch (~128 MiB).
const GLIMMER_SCRATCH_BYTES: u64 = 128 * MIB;

// ---- Inkling-2-Mini 26.4B (GSQ-RCO-IQ2_S) constants ----
/// Default Inkling-2-Mini GSQ-RCO-IQ2_S GGUF file size (~8.98 GB).
const INKLING_DEFAULT_IQ2S_BYTES: u64 = 8_980_000_000;
/// SSD-streamed BF16 `token_embd.weight` (~926 MB) excluded from Metal residency (`0 B` GPU).
const INKLING_SSD_TOKEN_EMBD_BYTES: u64 = 926_000_000;
/// FP16 KV cache across 48 logical slots (SWA 1024 + global) @ 4K tokens (~368.0 MiB, 16 KiB aligned).
pub const INKLING_KV_BYTES_PER_4K: u64 = align_16k(385_875_968);
/// Inkling-2-Mini activation & short-conv history scratch (~96 MiB).
const INKLING_SCRATCH_BYTES: u64 = 96 * MIB;

// ---- Mistral 5 NemoChonk Nano 95B-A7B (GSQ-RCO-IQ3_XXS) constants ----
/// Pinned dense weights + output head + norms (excluding 1.5 GiB SSD-streamed `token_embd` & 28 MoE layers, ~2.65 GB).
const NEMOCHONK_DENSE_WEIGHTS_BYTES: u64 = 2_650_000_000;
/// All 28 Latent Shortcut-MoE layers (512E × IQ3_XXS, ~30.5 GiB / 32.75 GB).
const NEMOCHONK_ALL_EXPERTS_BYTES: u64 = 32_750_000_000;
/// 32 GDP recurrent state buffers (conv1d + FP32 SSM state, ~27.1 MiB, 16 KiB aligned).
const NEMOCHONK_GDP_STATE_BYTES: u64 = align_16k(28_409_856);
/// 8 DSA MQA-16 KV + FP8 indexer cache per 4K tokens (8 * 4096 * 1156 B = 36.125 MiB, exact 16 KiB multiple).
pub const NEMOCHONK_KV_BYTES_PER_4K: u64 = align_16k(37_879_808);
/// NemoChonk decode/verify activation & logits scratch (~160 MiB).
const NEMOCHONK_SCRATCH_BYTES: u64 = 160 * MIB;

// ---- Neutrino-2 26.4B constants ----
/// Neutrino-2 compressed looped target + EAGLE-3 draft weights (~5.15 GB).
const NEUTRINO_WEIGHTS_BYTES: u64 = 5_150_000_000;
/// Fermion-KV `k4v2` per 4K tokens (303 MiB @ 32K = 37.875 MiB / 4K; exact 16 KiB multiple).
pub const NEUTRINO_KV_K4V2_BYTES_PER_4K: u64 = 39_714_816;
/// Fermion-KV `k3v2` per 4K tokens (261 MiB @ 32K = -42 MiB vs k4v2; exact 16 KiB multiple).
pub const NEUTRINO_KV_K3V2_BYTES_PER_4K: u64 = 34_209_792;
/// Fermion-KV `k2qjl` per 4K tokens (~224 MiB @ 32K = 28 MiB / 4K).
const NEUTRINO_KV_K2QJL_BYTES_PER_4K: u64 = 28 * MIB;
/// Uncompressed `fp16` KV per 4K tokens (~840 MiB @ 32K = 105 MiB / 4K).
const NEUTRINO_KV_FP16_BYTES_PER_4K: u64 = 105 * MIB;
/// Neutrino-2 activation & EAGLE-3 tree scratch (~32 MiB).
const NEUTRINO_SCRATCH_BYTES: u64 = 32 * MIB;

/// Round `bytes` up to the next Apple Silicon `16 KiB` (`16,384 B`) VM page boundary.
#[inline]
pub const fn align_16k(bytes: u64) -> u64 {
    if bytes == 0 {
        return 0;
    }
    let rem = bytes % APPLE_PAGE_BYTES;
    if rem == 0 {
        bytes
    } else {
        bytes.saturating_add(APPLE_PAGE_BYTES - rem)
    }
}

/// Static `16 KiB` page-aligned memory plan for a preset + context configuration.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct MemoryPlan {
    pub weights_bytes: u64,
    pub kv_bytes: u64,
    pub dflash_bytes: u64,
    pub scratch_bytes: u64,
    pub total_metal_bytes: u64,
    pub dirty_phys_bytes: u64,
    pub fits_system_ram: bool,
}

impl MemoryPlan {
    /// Planned Metal unified-memory footprint in decimal GB (`1e9`).
    #[inline]
    pub fn total_metal_gb(&self) -> f64 {
        self.total_metal_bytes as f64 / 1e9
    }

    /// Planned dirty `phys_footprint` in decimal GB (`1e9`).
    #[inline]
    pub fn dirty_phys_gb(&self) -> f64 {
        self.dirty_phys_bytes as f64 / 1e9
    }
}

/// Exact `16 KiB`-aligned KV cache byte cost per 4K (`4096`) tokens for `spec`.
pub fn kv_bytes_per_4k(spec: &PresetSpec) -> u64 {
    match spec.family {
        ModelFamily::PackOfPups => PUPS_QSA_KV_BYTES_PER_4K,
        ModelFamily::MuseGlimmer => GLIMMER_KV_BYTES_PER_4K,
        ModelFamily::Inkling2 => INKLING_KV_BYTES_PER_4K,
        ModelFamily::NemoChonk => NEMOCHONK_KV_BYTES_PER_4K,
        ModelFamily::Neutrino2 => match spec.kv_mode.unwrap_or("k4v2") {
            "k3v2" => NEUTRINO_KV_K3V2_BYTES_PER_4K,
            "k2qjl" => NEUTRINO_KV_K2QJL_BYTES_PER_4K,
            "fp16" => NEUTRINO_KV_FP16_BYTES_PER_4K,
            _ => NEUTRINO_KV_K4V2_BYTES_PER_4K,
        },
    }
}

#[inline]
fn scale_kv_for_seq(bytes_per_4k: u64, tokens: usize) -> u64 {
    let toks = tokens.max(1) as u128;
    let raw = (toks.saturating_mul(bytes_per_4k as u128)).div_ceil(4096);
    align_16k(raw.min(u64::MAX as u128) as u64)
}

/// Detect physical system RAM in bytes via macOS `sysctl hw.memsize` (fallback: `16 GiB`).
pub fn detect_system_ram_bytes() -> u64 {
    #[cfg(target_os = "macos")]
    {
        use std::ffi::{CString, c_void};
        let mut mem: u64 = 0;
        let mut sz = std::mem::size_of::<u64>();
        if let Ok(name) = CString::new("hw.memsize") {
            let rc = unsafe {
                libc::sysctlbyname(
                    name.as_ptr(),
                    (&mut mem as *mut u64) as *mut c_void,
                    &mut sz,
                    std::ptr::null_mut(),
                    0,
                )
            };
            if rc == 0 && mem >= 4 * GIB {
                return mem;
            }
        }
        16 * GIB
    }
    #[cfg(not(target_os = "macos"))]
    {
        16 * GIB
    }
}

/// Compute a `16 KiB` Apple Silicon page-aligned memory plan for `spec` on the current Mac.
pub fn plan_preset_memory(
    spec: &PresetSpec,
    model_path: &Path,
    installed: bool,
    max_seq: usize,
    kv_gpu_tokens: Option<usize>,
) -> MemoryPlan {
    plan_preset_memory_for_ram(
        spec,
        model_path,
        installed,
        max_seq,
        kv_gpu_tokens,
        detect_system_ram_bytes(),
    )
}

/// Deterministic variant of [`plan_preset_memory`] taking an explicit `sys_ram_bytes` budget.
pub fn plan_preset_memory_for_ram(
    spec: &PresetSpec,
    model_path: &Path,
    installed: bool,
    max_seq: usize,
    kv_gpu_tokens: Option<usize>,
    sys_ram_bytes: u64,
) -> MemoryPlan {
    let seq = max_seq.max(1);
    let per_4k = kv_bytes_per_4k(spec);

    let (weights_bytes, kv_bytes, dflash_bytes, scratch_bytes, dirty_phys_bytes) = match spec.family
    {
        ModelFamily::PackOfPups => {
            let eff_kv_tokens = kv_gpu_tokens
                .map(|cap| seq.min(cap.max(1)))
                .unwrap_or(seq);
            let qsa_kv = scale_kv_for_seq(per_4k, eff_kv_tokens);
            let hkv_res = if kv_gpu_tokens.is_some() {
                PUPS_HKV_RESIDUAL_BYTES
            } else {
                0
            };
            let kv = align_16k(qsa_kv.saturating_add(PUPS_GDN_STATE_BYTES).saturating_add(hkv_res));
            let dflash = if spec.dflash {
                align_16k(PUPS_DFLASH_BYTES)
            } else {
                0
            };
            let scratch = align_16k(PUPS_SCRATCH_BYTES);

            if let Some(cache_mib) = spec.expert_cache_mib {
                let cache_bytes = (cache_mib as u64).saturating_mul(MIB);
                let weights = align_16k(cache_bytes.saturating_add(PUPS_SLRU_DENSE_Q4H_BYTES));
                let dflash_dirty = if spec.dflash {
                    PUPS_DFLASH_DIRTY_BYTES
                } else {
                    0
                };
                // SLRU expert arena + KV + scratch + DFlash ring are anonymous dirty pages.
                let dirty = align_16k(
                    cache_bytes
                        .saturating_add(kv)
                        .saturating_add(scratch)
                        .saturating_add(dflash_dirty),
                );
                (weights, kv, dflash, scratch, dirty)
            } else {
                let weights = align_16k(PUPS_RESIDENT_Q8_WEIGHTS_BYTES);
                let dflash_dirty = if spec.dflash {
                    PUPS_DFLASH_DIRTY_BYTES
                } else {
                    0
                };
                // Resident Q8 weights + DFlash weights are zero-copy mmap clean file pages.
                let dirty = align_16k(
                    kv.saturating_add(scratch).saturating_add(dflash_dirty),
                );
                (weights, kv, dflash, scratch, dirty)
            }
        }
        ModelFamily::MuseGlimmer => {
            let kv = scale_kv_for_seq(per_4k, seq);
            let dflash = if spec.dflash {
                align_16k(GLIMMER_DFLASH_BYTES)
            } else {
                0
            };
            let scratch = align_16k(GLIMMER_SCRATCH_BYTES);
            let dflash_dirty = if spec.dflash {
                GLIMMER_DFLASH_DIRTY_BYTES
            } else {
                0
            };

            if let Some(layer_mib) = spec.layer_cache_mib {
                let layer_bytes = (layer_mib as u64).saturating_mul(MIB);
                let weights = align_16k(
                    layer_bytes
                        .saturating_add(GLIMMER_LOW_RAM_STAGE_BYTES)
                        .saturating_add(GLIMMER_LOW_RAM_PINNED_HEAD_BYTES),
                );
                let dirty = align_16k(
                    GLIMMER_LOW_RAM_STAGE_BYTES
                        .saturating_add(kv)
                        .saturating_add(scratch)
                        .saturating_add(dflash_dirty),
                );
                (weights, kv, dflash, scratch, dirty)
            } else {
                let gguf_bytes = if installed {
                    std::fs::metadata(model_path)
                        .ok()
                        .map(|m| m.len())
                        .filter(|&b| b >= 1_000_000_000)
                        .unwrap_or(GLIMMER_DEFAULT_ORA_2_5BPW_BYTES)
                } else {
                    GLIMMER_DEFAULT_ORA_2_5BPW_BYTES
                };
                let resident_gguf = if spec.embed.eq_ignore_ascii_case("ssd")
                    && gguf_bytes > GLIMMER_SSD_TOKEN_EMBD_BYTES.saturating_add(1_000_000_000)
                {
                    gguf_bytes.saturating_sub(GLIMMER_SSD_TOKEN_EMBD_BYTES)
                } else {
                    gguf_bytes
                };
                let weights = align_16k(resident_gguf);
                let dirty = align_16k(
                    kv.saturating_add(scratch).saturating_add(dflash_dirty),
                );
                (weights, kv, dflash, scratch, dirty)
            }
        }
        ModelFamily::Inkling2 => {
            let gguf_bytes = if installed {
                std::fs::metadata(model_path)
                    .ok()
                    .map(|m| m.len())
                    .filter(|&b| b >= 1_000_000_000)
                    .unwrap_or(INKLING_DEFAULT_IQ2S_BYTES)
            } else {
                INKLING_DEFAULT_IQ2S_BYTES
            };
            let resident_gguf = if gguf_bytes > INKLING_SSD_TOKEN_EMBD_BYTES.saturating_add(1_000_000_000) {
                gguf_bytes.saturating_sub(INKLING_SSD_TOKEN_EMBD_BYTES)
            } else {
                gguf_bytes
            };
            let weights = align_16k(resident_gguf);
            let kv = scale_kv_for_seq(per_4k, seq);
            let dflash = 0;
            let scratch = align_16k(INKLING_SCRATCH_BYTES);
            let dirty = align_16k(kv.saturating_add(scratch));
            (weights, kv, dflash, scratch, dirty)
        }
        ModelFamily::NemoChonk => {
            let dsa_kv = scale_kv_for_seq(per_4k, seq);
            let kv = align_16k(dsa_kv.saturating_add(NEMOCHONK_GDP_STATE_BYTES));
            let dflash = 0;
            let scratch = align_16k(NEMOCHONK_SCRATCH_BYTES);
            let usable_ws = ((sys_ram_bytes as u128) * 70 / 100) as u64;
            let base_kv = align_16k(
                scale_kv_for_seq(per_4k, spec.default_max_seq)
                    .saturating_add(NEMOCHONK_GDP_STATE_BYTES),
            );
            let fixed_base = NEMOCHONK_DENSE_WEIGHTS_BYTES
                .saturating_add(base_kv)
                .saturating_add(scratch);
            let cache_bytes = if let Some(cache_mib) = spec.expert_cache_mib {
                let requested = (cache_mib as u64).saturating_mul(MIB);
                requested.min(NEMOCHONK_ALL_EXPERTS_BYTES)
            } else {
                auto_metal_cache_budget_bytes(usable_ws, fixed_base, None)
                    .min(NEMOCHONK_ALL_EXPERTS_BYTES)
            };
            let weights = align_16k(NEMOCHONK_DENSE_WEIGHTS_BYTES.saturating_add(cache_bytes));
            let is_full_resident =
                spec.expert_cache_mib.is_none() && cache_bytes >= NEMOCHONK_ALL_EXPERTS_BYTES;
            let dirty = if is_full_resident {
                // Full-resident zero-copy mmap keeps weights clean file-backed pages.
                align_16k(kv.saturating_add(scratch))
            } else {
                // SLRU expert pool is anonymous Metal buffers + KV/GDP + scratch.
                align_16k(cache_bytes.saturating_add(kv).saturating_add(scratch))
            };
            (weights, kv, dflash, scratch, dirty)
        }
        ModelFamily::Neutrino2 => {
            let weights = align_16k(NEUTRINO_WEIGHTS_BYTES);
            let kv = scale_kv_for_seq(per_4k, seq);
            let dflash = 0;
            let scratch = align_16k(NEUTRINO_SCRATCH_BYTES);
            let dirty = align_16k(kv.saturating_add(scratch));
            (weights, kv, dflash, scratch, dirty)
        }
    };

    let total_metal_bytes = align_16k(
        weights_bytes
            .saturating_add(kv_bytes)
            .saturating_add(dflash_bytes)
            .saturating_add(scratch_bytes),
    );
    let dirty_phys_bytes = dirty_phys_bytes.min(total_metal_bytes);

    // Apple Silicon Metal `recommendedMaxWorkingSetSize` is ~67–75% of physical unified RAM.
    let usable_metal_budget = ((sys_ram_bytes as u128) * 70 / 100) as u64;
    let fits_system_ram =
        total_metal_bytes <= usable_metal_budget && dirty_phys_bytes <= usable_metal_budget;

    MemoryPlan {
        weights_bytes,
        kv_bytes,
        dflash_bytes,
        scratch_bytes,
        total_metal_bytes,
        dirty_phys_bytes,
        fits_system_ram,
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::presets::{ALL_PRESETS, PresetId};

    #[test]
    fn align_16k_handles_zero_exact_and_unaligned() {
        assert_eq!(align_16k(0), 0);
        assert_eq!(align_16k(1), APPLE_PAGE_BYTES);
        assert_eq!(align_16k(APPLE_PAGE_BYTES - 1), APPLE_PAGE_BYTES);
        assert_eq!(align_16k(APPLE_PAGE_BYTES), APPLE_PAGE_BYTES);
        assert_eq!(align_16k(APPLE_PAGE_BYTES + 1), 2 * APPLE_PAGE_BYTES);
    }

    #[test]
    fn all_presets_are_16k_aligned_and_monotonic_across_4k_to_32k() {
        let seqs = [4096usize, 8192, 16384, 32768];
        for spec in ALL_PRESETS {
            let mut prev_kv = 0u64;
            let mut prev_total = 0u64;
            for &seq in &seqs {
                let p = plan_preset_memory_for_ram(
                    spec,
                    Path::new("nonexistent.bin"),
                    false,
                    seq,
                    None,
                    32 * GIB,
                );
                assert_eq!(p.weights_bytes % APPLE_PAGE_BYTES, 0);
                assert_eq!(p.kv_bytes % APPLE_PAGE_BYTES, 0);
                assert_eq!(p.dflash_bytes % APPLE_PAGE_BYTES, 0);
                assert_eq!(p.scratch_bytes % APPLE_PAGE_BYTES, 0);
                assert_eq!(p.total_metal_bytes % APPLE_PAGE_BYTES, 0);
                assert_eq!(p.dirty_phys_bytes % APPLE_PAGE_BYTES, 0);
                assert_eq!(
                    p.total_metal_bytes,
                    p.weights_bytes + p.kv_bytes + p.dflash_bytes + p.scratch_bytes
                );
                assert!(p.dirty_phys_bytes <= p.total_metal_bytes);
                assert!(
                    p.kv_bytes > prev_kv,
                    "kv_bytes must grow strictly for {} at seq={seq}",
                    spec.slug
                );
                assert!(
                    p.total_metal_bytes > prev_total,
                    "total_metal_bytes must grow strictly for {} at seq={seq}",
                    spec.slug
                );
                prev_kv = p.kv_bytes;
                prev_total = p.total_metal_bytes;
            }
        }
    }

    #[test]
    fn pups_kv_gpu_tokens_bounds_kv_memory_o1() {
        let spec = PresetId::PupsLowRam.spec();
        let p4k = plan_preset_memory_for_ram(
            spec,
            Path::new("pups.pupbin"),
            false,
            4096,
            Some(4096),
            16 * GIB,
        );
        let p32k = plan_preset_memory_for_ram(
            spec,
            Path::new("pups.pupbin"),
            false,
            32768,
            Some(4096),
            16 * GIB,
        );
        let p128k = plan_preset_memory_for_ram(
            spec,
            Path::new("pups.pupbin"),
            false,
            131072,
            Some(4096),
            16 * GIB,
        );
        assert_eq!(p4k.kv_bytes, p32k.kv_bytes);
        assert_eq!(p32k.kv_bytes, p128k.kv_bytes);
        assert_eq!(p4k.total_metal_bytes, p128k.total_metal_bytes);

        // Without `kv_gpu_tokens`, 32K uses ~7 * 26.2 MiB more KV than 4K.
        let unbounded_4k =
            plan_preset_memory_for_ram(spec, Path::new("pups.pupbin"), false, 4096, None, 16 * GIB);
        let unbounded_32k = plan_preset_memory_for_ram(
            spec,
            Path::new("pups.pupbin"),
            false,
            32768,
            None,
            16 * GIB,
        );
        let delta_mib = (unbounded_32k.kv_bytes - unbounded_4k.kv_bytes) as f64 / MIB as f64;
        assert!((delta_mib - (7.0 * 26.2)).abs() < 0.25, "delta_mib={delta_mib}");
    }

    #[test]
    fn neutrino_k3v2_saves_42_mib_at_32k_and_glimmer_scales_at_79_4_mib_per_4k() {
        let nf = plan_preset_memory_for_ram(
            PresetId::NeutrinoFast.spec(),
            Path::new("neutrino"),
            false,
            32768,
            None,
            16 * GIB,
        );
        let nc = plan_preset_memory_for_ram(
            PresetId::NeutrinoCompact.spec(),
            Path::new("neutrino"),
            false,
            32768,
            None,
            16 * GIB,
        );
        assert_eq!(nf.kv_bytes, 303 * MIB);
        assert_eq!(nc.kv_bytes, 261 * MIB);
        assert_eq!(nf.kv_bytes - nc.kv_bytes, 42 * MIB);
        assert!((nf.total_metal_gb() - 5.50).abs() < 0.15);

        let g4 = plan_preset_memory_for_ram(
            PresetId::GlimmerFast.spec(),
            Path::new("glimmer"),
            false,
            4096,
            None,
            16 * GIB,
        );
        let g8 = plan_preset_memory_for_ram(
            PresetId::GlimmerFast.spec(),
            Path::new("glimmer"),
            false,
            8192,
            None,
            16 * GIB,
        );
        let g_delta_mib = (g8.kv_bytes - g4.kv_bytes) as f64 / MIB as f64;
        assert!((g_delta_mib - 79.4).abs() < 0.1, "g_delta_mib={g_delta_mib}");

        // System RAM fit checks across 8 GB / 16 GB / 24 GB Macs.
        let pups_fast_16 = plan_preset_memory_for_ram(
            PresetId::PupsFast.spec(),
            Path::new("pups.pupbin"),
            false,
            8192,
            None,
            16 * GIB,
        );
        let pups_fast_24 = plan_preset_memory_for_ram(
            PresetId::PupsFast.spec(),
            Path::new("pups.pupbin"),
            false,
            8192,
            None,
            24 * GIB,
        );
        assert!(!pups_fast_16.fits_system_ram);
        assert!(pups_fast_24.fits_system_ram);

        let pups_low_8 = plan_preset_memory_for_ram(
            PresetId::PupsLowRam.spec(),
            Path::new("pups.pupbin"),
            false,
            4096,
            None,
            8 * GIB,
        );
        assert!(pups_low_8.fits_system_ram);
    }

    #[test]
    fn persistent_scratch_pool_cap_marks_oversized_prefill_buffers_ephemeral() {
        assert_eq!(PERSISTENT_SCRATCH_POOL_CAP_BYTES, 16 * 1024 * 1024);
        assert_eq!(PERSISTENT_SCRATCH_POOL_CAP_BYTES % APPLE_PAGE_BYTES, 0);

        // Buffers at or below 16 MiB remain in the persistent pool.
        assert_eq!(
            classify_scratch_buffer_residency(0),
            ScratchBufferResidency::PersistentPool
        );
        assert_eq!(
            classify_scratch_buffer_residency(4 * MIB),
            ScratchBufferResidency::PersistentPool
        );
        assert_eq!(
            classify_scratch_buffer_residency(PERSISTENT_SCRATCH_POOL_CAP_BYTES),
            ScratchBufferResidency::PersistentPool
        );
        assert!(!is_ephemeral_prefill_scratch(PERSISTENT_SCRATCH_POOL_CAP_BYTES));
        assert_eq!(
            persistent_scratch_retained_bytes(PERSISTENT_SCRATCH_POOL_CAP_BYTES),
            PERSISTENT_SCRATCH_POOL_CAP_BYTES
        );
        assert_eq!(persistent_scratch_retained_bytes(1), APPLE_PAGE_BYTES);

        // Buffers strictly larger than 16 MiB are marked ephemeral and release to 0 post-prefill.
        let over_by_one = PERSISTENT_SCRATCH_POOL_CAP_BYTES + 1;
        let big_prefill = 128 * MIB;
        assert_eq!(
            classify_scratch_buffer_residency(over_by_one),
            ScratchBufferResidency::EphemeralRelease
        );
        assert_eq!(
            classify_scratch_buffer_residency(big_prefill),
            ScratchBufferResidency::EphemeralRelease
        );
        assert!(is_ephemeral_prefill_scratch(over_by_one));
        assert!(is_ephemeral_prefill_scratch(big_prefill));
        assert_eq!(persistent_scratch_retained_bytes(over_by_one), 0);
        assert_eq!(persistent_scratch_retained_bytes(big_prefill), 0);

        // Custom cap helper respects caller override.
        assert_eq!(
            classify_scratch_buffer_residency_with_cap(8 * MIB, 4 * MIB),
            ScratchBufferResidency::EphemeralRelease
        );
        assert_eq!(
            classify_scratch_buffer_residency_with_cap(4 * MIB, 4 * MIB),
            ScratchBufferResidency::PersistentPool
        );
    }

    #[test]
    fn auto_metal_cache_budget_respects_headroom_clamp_and_4gib_zero_swap_floor() {
        // 1. 16 GiB Mac (rec_ws ~ 12 GiB): 10% = 1.2 GiB -> clamps up to 4 GiB headroom.
        //    12 GiB - 4 GiB - 2 GiB = 6 GiB.
        assert_eq!(
            auto_metal_cache_budget_bytes(12 * GIB, 2 * GIB, None),
            6 * GIB
        );

        // 2. 64 GiB Mac (rec_ws ~ 48 GiB): 10% = 4.8 GiB (strictly inside [4, 12] GiB).
        let rec_48 = 48 * GIB;
        let expected_48 = rec_48 - (rec_48 / 10) - (10 * GIB);
        assert_eq!(
            auto_metal_cache_budget_bytes(rec_48, 10 * GIB, None),
            expected_48
        );

        // 3. 192 GiB Mac Studio (rec_ws ~ 144 GiB): 10% = 14.4 GiB -> clamps down to 12 GiB headroom.
        //    144 GiB - 12 GiB - 20 GiB = 112 GiB.
        assert_eq!(
            auto_metal_cache_budget_bytes(144 * GIB, 20 * GIB, None),
            112 * GIB
        );

        // 4. User override below hard ceiling is honored verbatim.
        assert_eq!(
            auto_metal_cache_budget_bytes(24 * GIB, 6 * GIB, Some(8192)),
            8192 * MIB
        );

        // 5. User override violating the hard 4 GiB zero-swap floor is clamped to
        //    `rec_ws - 4 GiB - fixed_alloc` (24 - 4 - 6 = 14 GiB).
        assert_eq!(
            auto_metal_cache_budget_bytes(24 * GIB, 6 * GIB, Some(20_480)),
            14 * GIB
        );

        // 6. Saturating underflow safety when fixed_alloc + 4 GiB >= rec_ws.
        assert_eq!(auto_metal_cache_budget_bytes(8 * GIB, 6 * GIB, None), 0);
        assert_eq!(
            auto_metal_cache_budget_bytes(8 * GIB, 6 * GIB, Some(4096)),
            0
        );
    }
}
