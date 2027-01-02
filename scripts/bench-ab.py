#!/usr/bin/env python3
"""Paired alternating-order A/B benchmark runner for pewter.

Modeled on DeeStiz/quench's rigorous A/B experiment workflow:
- Runs fresh processes in alternating order per round (Round 1: A,B; Round 2: B,A; ...)
  with optional discarded warmups and inter-run cooldown to cancel thermal/cache drift.
- Parses pewter CLI output across all 4 model backends (Pack-of-Pups, Muse Glimmer 1.5-30B,
  Inkling-2-Mini, Neutrino-2) for both `pewter bench` and `pewter generate`.
- Captures zero-PII macOS system telemetry before & after each run (chip/RAM, thermal state,
  memory pressure, swap delta) and flags thermal throttling or swap-out contamination.
- Verifies bit-exact output parity via SHA-256 across pairs and computes median paired
  deltas, wins/pairs, and a Markdown summary ready to paste into docs/EXPERIMENTS.md.
- Appends structured rows to benchmarks/experiments.csv.

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import hashlib
import json
import os
import re
import shlex
import statistics
import subprocess
import sys
import time
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

CSV_COLUMNS: Tuple[str, ...] = (
    "timestamp_utc",
    "experiment_id",
    "git_sha",
    "chip",
    "preset",
    "prompt_tag",
    "round",
    "order",
    "arm",
    "prefill_tok_s",
    "decode_tok_s",
    "ttft_ms",
    "wall_s",
    "output_sha256",
    "parity_match",
    "thermal_start",
    "thermal_end",
    "swap_delta_mib",
    "notes",
    "technique_ids",
    "active_flags",
)

KNOWN_PRESETS: Tuple[str, ...] = (
    "pups-fast",
    "pups-balanced",
    "pups-low-ram",
    "pups-ultra-low",
    "glimmer-fast",
    "glimmer-low-ram",
    "inkling-fast",
    "nemochonk-fast",
    "nemochonk-low-ram",
    "neutrino-fast",
    "neutrino-compact",
)


@dataclass
class TelemetrySample:
    thermal: str = "unknown"
    thermal_throttled: bool = False
    cpu_speed_limit: Optional[int] = None
    memory_pressure: str = "unknown"
    memory_pressure_elevated: bool = False
    swap_used_mib: Optional[float] = None


@dataclass
class ParsedMetrics:
    prefill_tok_s: Optional[float] = None
    decode_tok_s: Optional[float] = None
    standalone_decode_tok_s: Optional[float] = None
    spec_decode_tok_s: Optional[float] = None
    ttft_ms: Optional[float] = None
    peak_metal_gb: Optional[float] = None
    is_bench_report: bool = False
    bench_parity_failed: bool = False


@dataclass
class RunResult:
    round_num: int
    order: str
    arm: str
    label: str
    timestamp_utc: str
    wall_s: float
    returncode: int
    metrics: ParsedMetrics
    output_sha256: str
    has_text_parity: bool
    thermal_start: str
    thermal_end: str
    thermal_throttled: bool
    memory_pressure_end: str
    memory_pressure_elevated: bool
    swap_delta_mib: Optional[float]
    stdout_preview: str = ""
    stderr_tail: str = ""
    technique_ids: str = ""
    active_flags: str = ""


@dataclass
class ComboArmSpec:
    name: str
    technique_ids: List[str]
    env_overrides: Dict[str, str]
    extra_args: List[str]
    active_flags: str


@dataclass
class PairSummary:
    round_num: int
    order: str
    baseline: RunResult
    candidate: RunResult
    parity_match: Optional[bool]
    deltas_pct: Dict[str, Optional[float]] = field(default_factory=dict)


def utc_now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def run_quiet_cmd(cmd: Sequence[str], timeout: float = 5.0) -> Tuple[int, str, str]:
    try:
        proc = subprocess.run(
            list(cmd),
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            timeout=timeout,
            check=False,
        )
        return proc.returncode, proc.stdout.strip(), proc.stderr.strip()
    except (OSError, subprocess.TimeoutExpired):
        return -1, "", ""


def detect_chip_and_ram() -> Tuple[str, Optional[int]]:
    rc_brand, brand, _ = run_quiet_cmd(["sysctl", "-n", "machdep.cpu.brand_string"])
    rc_mem, mem_raw, _ = run_quiet_cmd(["sysctl", "-n", "hw.memsize"])
    chip = brand if rc_brand == 0 and brand else "unknown-chip"
    ram_gb: Optional[int] = None
    if rc_mem == 0 and mem_raw.isdigit():
        ram_gb = int(round(int(mem_raw) / (1024**3)))
    if ram_gb is not None and chip != "unknown-chip":
        return f"{chip} ({ram_gb}GB)", ram_gb
    return chip, ram_gb


def parse_thermal_output(text: str) -> Tuple[str, bool, Optional[int]]:
    if not text:
        return "unknown", False, None
    lower = text.lower()
    speed_limit: Optional[int] = None
    m_speed = re.search(r"CPU_Speed_Limit\s*=\s*(\d+)", text)
    if m_speed:
        speed_limit = int(m_speed.group(1))
    m_level = re.search(r"Thermal_Level\s*=\s*(\d+)", text)
    therm_level = int(m_level.group(1)) if m_level else None

    for state in ("critical", "serious", "fair", "nominal"):
        if re.search(rf"\b{state}\b", lower):
            throttled = state in ("serious", "critical") or (
                speed_limit is not None and speed_limit < 100
            )
            label = f"{state}({speed_limit}%)" if speed_limit is not None else state
            return label, throttled, speed_limit

    if speed_limit is not None:
        if speed_limit >= 100:
            return "nominal(100%)", False, speed_limit
        if speed_limit >= 80:
            return f"fair({speed_limit}%)", True, speed_limit
        if speed_limit >= 50:
            return f"serious({speed_limit}%)", True, speed_limit
        return f"critical({speed_limit}%)", True, speed_limit

    if "no thermal warning level has been recorded" in lower:
        return "nominal", False, None

    if therm_level is not None:
        if therm_level == 0:
            return "nominal", False, None
        return f"level={therm_level}", therm_level >= 1, None

    return "nominal", False, None


def parse_memory_pressure_output(text: str) -> Tuple[str, bool]:
    if not text:
        return "unknown", False
    lower = text.lower()
    m_free = re.search(r"free percentage:\s*(\d+)%", lower)
    free_pct = int(m_free.group(1)) if m_free else None

    if "critical" in lower or (free_pct is not None and free_pct < 10):
        tag = f"critical({free_pct}%)" if free_pct is not None else "critical"
        return tag, True
    if "warn" in lower or (free_pct is not None and free_pct < 20):
        tag = f"warn({free_pct}%)" if free_pct is not None else "warn"
        return tag, True
    if "normal" in lower or free_pct is not None:
        tag = f"normal({free_pct}%)" if free_pct is not None else "normal"
        return tag, False
    return "unknown", False


def parse_swap_used_mib(text: str) -> Optional[float]:
    if not text:
        return None
    m = re.search(r"used\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*([KMGT])", text, re.IGNORECASE)
    if not m:
        return None
    val = float(m.group(1))
    unit = m.group(2).upper()
    if unit == "K":
        return val / 1024.0
    if unit == "M":
        return val
    if unit == "G":
        return val * 1024.0
    if unit == "T":
        return val * 1024.0 * 1024.0
    return None


def sample_telemetry() -> TelemetrySample:
    rc_t, out_t, _ = run_quiet_cmd(["pmset", "-g", "therm"])
    thermal, throttled, speed_limit = parse_thermal_output(out_t if rc_t == 0 else "")

    rc_m, out_m, _ = run_quiet_cmd(["memory_pressure", "-Q"])
    mem_p, mem_elev = parse_memory_pressure_output(out_m if rc_m == 0 else "")

    rc_s, out_s, _ = run_quiet_cmd(["sysctl", "-n", "vm.swapusage"])
    swap_mib = parse_swap_used_mib(out_s if rc_s == 0 else "")

    return TelemetrySample(
        thermal=thermal,
        thermal_throttled=throttled,
        cpu_speed_limit=speed_limit,
        memory_pressure=mem_p,
        memory_pressure_elevated=mem_elev,
        swap_used_mib=swap_mib,
    )


def detect_git_sha(cwd: Optional[str]) -> str:
    cmd = ["git"]
    if cwd:
        cmd.extend(["-C", cwd])
    cmd.extend(["rev-parse", "--short", "HEAD"])
    rc, sha, _ = run_quiet_cmd(cmd)
    if rc != 0 or not sha:
        return "unknown"
    return sha


def detect_preset_from_cmd(cmd_tokens: Sequence[str]) -> str:
    joined = " ".join(cmd_tokens).lower().replace("_", "-")
    for preset in KNOWN_PRESETS:
        if f"--{preset}" in joined:
            return preset
    for token in cmd_tokens:
        t = token.lower()
        if "glimmer" in t:
            return "glimmer"
        if "inkling" in t:
            return "inkling"
        if "nemochonk" in t:
            return "nemochonk"
        if "neutrino" in t:
            return "neutrino"
        if "pup" in t:
            return "pups"
    return "custom"


def parse_pewter_output(
    stdout: str,
    stderr: str,
    metric_mode: str = "auto",
) -> ParsedMetrics:
    """Parse timing and memory metrics from pewter bench / generate CLI outputs."""
    m = ParsedMetrics()
    combined = f"{stdout}\n{stderr}"

    if re.search(
        r"(pewter\s+.*Benchmark|===\s*Inkling-2-Mini Benchmark|Prompt Processing\s*\(pp\d+\)|Prefill\s+pp\d+\s*:)",
        stdout,
    ):
        m.is_bench_report = True

    if re.search(r"parity=DIFF@\d+", combined):
        m.bench_parity_failed = True

    # 1. Prefill tok/s & TTFT (ms)
    # 1a. pewter bench (Pack-of-Pups, Glimmer, Neutrino):
    #     Prompt Processing (pp512)  :   423.91 tok/s  (1.208s)
    rx_pp_bench = re.search(
        r"Prompt Processing\s*\(pp(\d+)\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s(?:\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*s\s*\))?",
        combined,
    )
    if rx_pp_bench:
        m.prefill_tok_s = float(rx_pp_bench.group(2))
        if rx_pp_bench.group(3):
            m.ttft_ms = float(rx_pp_bench.group(3)) * 1000.0
        elif m.prefill_tok_s > 0:
            m.ttft_ms = (int(rx_pp_bench.group(1)) / m.prefill_tok_s) * 1000.0

    # 1b. pewter bench (Inkling):
    #     Prefill pp512  :   163.92 tok/s  (3.123 s)
    if m.prefill_tok_s is None:
        rx_pp_ink = re.search(
            r"Prefill\s+pp(\d+)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s(?:\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*s\s*\))?",
            combined,
        )
        if rx_pp_ink:
            m.prefill_tok_s = float(rx_pp_ink.group(2))
            if rx_pp_ink.group(3):
                m.ttft_ms = float(rx_pp_ink.group(3)) * 1000.0
            elif m.prefill_tok_s > 0:
                m.ttft_ms = (int(rx_pp_ink.group(1)) / m.prefill_tok_s) * 1000.0

    # 1c. pewter generate (Glimmer / Neutrino):
    #     prefill=42 tok (87.4 tok/s, 480ms) | decode=128 tok (13.0 tok/s, ...)
    rx_gen_gn = re.search(
        r"prefill\s*=\s*(\d+)\s*tok\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s(?:,\s*([0-9]+(?:\.[0-9]+)?)\s*ms)?\s*\)",
        combined,
    )
    if rx_gen_gn and m.prefill_tok_s is None:
        m.prefill_tok_s = float(rx_gen_gn.group(2))
        if rx_gen_gn.group(3):
            m.ttft_ms = float(rx_gen_gn.group(3))
        elif m.prefill_tok_s > 0:
            m.ttft_ms = (int(rx_gen_gn.group(1)) / m.prefill_tok_s) * 1000.0

    # 1d. pewter generate (Inkling):
    #     prefill: 42 tok in 0.256s (163.9 tok/s) | decode: 128 tok in 6.497s (19.70 tok/s)
    rx_gen_ink_pp = re.search(
        r"prefill:\s*(\d+)\s*tok\s+in\s+([0-9]+(?:\.[0-9]+)?)s\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s\s*\)",
        combined,
    )
    if rx_gen_ink_pp and m.prefill_tok_s is None:
        m.prefill_tok_s = float(rx_gen_ink_pp.group(3))
        m.ttft_ms = float(rx_gen_ink_pp.group(2)) * 1000.0

    # 1e. pewter generate (Pack-of-Pups):
    #     [pewter] pp=42 (385.1 tok/s) | tg=128 (71.44 tok/s)
    rx_gen_pups = re.search(
        r"pp\s*=\s*(\d+)\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s\s*\)\s*\|\s*tg\s*=\s*(\d+)\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s\s*\)",
        combined,
    )
    if rx_gen_pups:
        if m.prefill_tok_s is None:
            m.prefill_tok_s = float(rx_gen_pups.group(2))
            if m.prefill_tok_s > 0:
                m.ttft_ms = (int(rx_gen_pups.group(1)) / m.prefill_tok_s) * 1000.0
        if m.decode_tok_s is None:
            m.decode_tok_s = float(rx_gen_pups.group(4))

    # 1f. Generic prefill / ppNNN / TTFT patterns
    if m.prefill_tok_s is None:
        rx_pp_gen = re.search(
            r"(?:pp\d+|prefill)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s",
            combined,
            re.IGNORECASE,
        )
        if rx_pp_gen:
            m.prefill_tok_s = float(rx_pp_gen.group(1))

    rx_ttft = re.search(
        r"\bTTFT\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*(ms|s)\b",
        combined,
        re.IGNORECASE,
    )
    if rx_ttft:
        val = float(rx_ttft.group(1))
        m.ttft_ms = val if rx_ttft.group(2).lower() == "ms" else val * 1000.0

    # 2. Decode tok/s
    # 2a. Pack-of-Pups bench: 3-Domain Mean (tg128) : 71.44 tok/s
    pups_mean: Optional[float] = None
    rx_pups_mean = re.search(
        r"3-Domain Mean\s*\(tg\d+\)\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s",
        combined,
    )
    if rx_pups_mean:
        pups_mean = float(rx_pups_mean.group(1))

    # 2b. Glimmer / Neutrino bench: Standalone / Speculative / ContextCopy 3-Domain Mean
    rx_std_mean = re.search(
        r"Standalone 3-Domain Mean\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s",
        combined,
    )
    if rx_std_mean:
        m.standalone_decode_tok_s = float(rx_std_mean.group(1))

    rx_spec_mean = re.search(
        r"(?:Speculative|ContextCopy|MTP)\s+3-Domain Mean\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s",
        combined,
    )
    if rx_spec_mean:
        m.spec_decode_tok_s = float(rx_spec_mean.group(1))

    # 2c. Inkling bench (section-aware Mean lines)
    section: Optional[str] = None
    for line in combined.splitlines():
        if "Standalone Decode" in line:
            section = "standalone"
        elif "ContextCopyOnly Speculation" in line or "Speculative" in line:
            section = "spec"
        else:
            rx_ink_mean = re.search(r"^\s*Mean\s*:\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s", line)
            if rx_ink_mean:
                val = float(rx_ink_mean.group(1))
                if section == "standalone":
                    m.standalone_decode_tok_s = val
                elif section == "spec":
                    m.spec_decode_tok_s = val

    # 2d. pewter generate (Glimmer / Neutrino / Inkling)
    gen_decode: Optional[float] = None
    rx_gen_dec_gn = re.search(
        r"decode\s*=\s*\d+\s*tok\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s",
        combined,
    )
    if rx_gen_dec_gn:
        gen_decode = float(rx_gen_dec_gn.group(1))
    else:
        rx_gen_dec_ink = re.search(
            r"decode:\s*\d+\s*tok\s+in\s+[0-9.]+s\s*\(\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s\s*\)",
            combined,
        )
        if rx_gen_dec_ink:
            gen_decode = float(rx_gen_dec_ink.group(1))

    # 2e. Generic decode / tgNNN fallback
    generic_decode: Optional[float] = None
    rx_dec_gen = re.search(
        r"(?:tg\d+|decode)\s*[:=]\s*([0-9]+(?:\.[0-9]+)?)\s*tok/s",
        combined,
        re.IGNORECASE,
    )
    if rx_dec_gen:
        generic_decode = float(rx_dec_gen.group(1))

    # Select canonical decode_tok_s according to metric_mode
    if m.decode_tok_s is None:
        if metric_mode == "standalone":
            m.decode_tok_s = (
                m.standalone_decode_tok_s
                or pups_mean
                or m.spec_decode_tok_s
                or gen_decode
                or generic_decode
            )
        elif metric_mode == "spec":
            m.decode_tok_s = (
                m.spec_decode_tok_s
                or pups_mean
                or m.standalone_decode_tok_s
                or gen_decode
                or generic_decode
            )
        else:
            m.decode_tok_s = (
                m.spec_decode_tok_s
                or pups_mean
                or m.standalone_decode_tok_s
                or gen_decode
                or generic_decode
            )

    # 3. Peak / Active Metal RAM (GB)
    ram_patterns = (
        r"RAM\s*\(Metal\s*/\s*Phys\s*/\s*RSS\)\s*:\s*([0-9]+(?:\.[0-9]+)?)",
        r"Post-Bench Memory:\s*Metal=([0-9]+(?:\.[0-9]+)?)\s*GB",
        r"peak\s+metal\s*[:=]?\s*([0-9]+(?:\.[0-9]+)?)\s*(GB|GiB|MB|MiB)",
        r"\bmetal(?:_active)?\s*=\s*([0-9]+(?:\.[0-9]+)?)\s*GB",
        r"Memory\s*\(KV\s*/\s*Res\s*/\s*Phys\s*/\s*GPU\)\s*:[^/]*/[^/]*/[^/]*/\s*([0-9]+(?:\.[0-9]+)?)",
    )
    for pat in ram_patterns:
        matches = list(re.finditer(pat, combined, re.IGNORECASE))
        if matches:
            last = matches[-1]
            val = float(last.group(1))
            if last.lastindex and last.lastindex >= 2:
                unit = last.group(2).lower()
                if unit in ("mb", "mib"):
                    val /= 1024.0
            m.peak_metal_gb = val
            break

    return m


def parse_env_pairs(pairs: Optional[Sequence[str]]) -> Dict[str, str]:
    out: Dict[str, str] = {}
    for item in pairs or ():
        if "=" not in item:
            raise ValueError(f"Invalid env assignment '{item}' (expected KEY=VAL)")
        k, v = item.split("=", 1)
        k = k.strip()
        if not k:
            raise ValueError(f"Empty environment variable name in '{item}'")
        out[k] = v
    return out


def format_active_flags(env_overrides: Dict[str, str], extra_args: Sequence[str]) -> str:
    parts = [f"{k}={v}" for k, v in sorted(env_overrides.items())]
    if extra_args:
        parts.append(" ".join(extra_args))
    return ";".join(parts)


def parse_combo_arm_spec(raw: str) -> ComboArmSpec:
    """Parse NAME|TECH_ID1+TECH_ID2|ENV_OR_CLI_TOKENS into a ComboArmSpec."""
    parts = raw.split("|", 2)
    if len(parts) != 3:
        raise ValueError(
            f"Invalid --combo-arm '{raw}' (expected 'NAME|TECH_IDS|ENV_OR_ARGS', "
            f"e.g. 'seqlock|ane-seqlock-pingpong|PEWTER_ANE_SEQLOCK=1')"
        )
    name = parts[0].strip()
    if not name or name == "baseline":
        raise ValueError(f"Invalid combo arm name '{name}' (must be non-empty and not 'baseline')")
    tech_ids = [t.strip() for t in re.split(r"[+,;]", parts[1]) if t.strip()]
    tokens = shlex.split(parts[2]) if parts[2].strip() else []
    env_overrides: Dict[str, str] = {}
    extra_args: List[str] = []
    for tok in tokens:
        if re.match(r"^[A-Z][A-Z0-9_]*=", tok):
            k, v = tok.split("=", 1)
            env_overrides[k] = v
        else:
            extra_args.append(tok)
    return ComboArmSpec(
        name=name,
        technique_ids=tech_ids,
        env_overrides=env_overrides,
        extra_args=extra_args,
        active_flags=format_active_flags(env_overrides, extra_args),
    )


def build_arm_commands(args: argparse.Namespace) -> Tuple[List[str], List[str]]:
    shared_args = shlex.split(args.args) if args.args else []
    extra_a = shlex.split(args.args_a) if args.args_a else []
    extra_b = shlex.split(args.args_b) if args.args_b else []

    if args.baseline_cmd or args.candidate_cmd:
        if not args.baseline_cmd:
            raise ValueError("--baseline-cmd is required when using --candidate-cmd")
        base_cmd = shlex.split(args.baseline_cmd) + shared_args + extra_a
        cand_src = args.candidate_cmd or args.baseline_cmd
        cand_cmd = shlex.split(cand_src) + shared_args + extra_b
        return base_cmd, cand_cmd

    if args.binary_a or args.binary_b:
        bin_a = args.binary_a or args.binary_b
        bin_b = args.binary_b or args.binary_a
        base_cmd = [bin_a] + shared_args + extra_a
        cand_cmd = [bin_b] + shared_args + extra_b
        return base_cmd, cand_cmd

    raise ValueError(
        "Specify either --baseline-cmd / --candidate-cmd or --binary-a / --binary-b"
    )


def execute_arm(
    cmd: Sequence[str],
    env_overrides: Dict[str, str],
    round_num: int,
    order: str,
    arm: str,
    label: str,
    cwd: Optional[str],
    timeout: float,
    metric_mode: str,
    parity_mode: str,
    use_shell: bool = False,
    technique_ids: str = "",
    active_flags: str = "",
) -> RunResult:
    env = os.environ.copy()
    env.update(env_overrides)

    t_start = sample_telemetry()
    ts = utc_now_iso()
    wall_t0 = time.perf_counter()

    try:
        if use_shell:
            proc = subprocess.run(
                shlex.join(cmd),
                shell=True,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                cwd=cwd,
                timeout=timeout,
                check=False,
            )
        else:
            proc = subprocess.run(
                list(cmd),
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                text=True,
                env=env,
                cwd=cwd,
                timeout=timeout,
                check=False,
            )
        stdout = proc.stdout or ""
        stderr = proc.stderr or ""
        returncode = proc.returncode
    except subprocess.TimeoutExpired as exc:
        stdout = (exc.stdout.decode("utf-8", "replace") if isinstance(exc.stdout, bytes) else (exc.stdout or ""))
        stderr = (exc.stderr.decode("utf-8", "replace") if isinstance(exc.stderr, bytes) else (exc.stderr or ""))
        stderr += f"\n[bench-ab] TIMEOUT after {timeout:.1f}s"
        returncode = 124

    wall_s = time.perf_counter() - wall_t0
    t_end = sample_telemetry()

    swap_delta: Optional[float] = None
    if t_start.swap_used_mib is not None and t_end.swap_used_mib is not None:
        swap_delta = round(t_end.swap_used_mib - t_start.swap_used_mib, 2)

    metrics = parse_pewter_output(stdout, stderr, metric_mode=metric_mode)

    has_text_parity = False
    output_sha256 = ""
    if parity_mode == "stdout":
        output_sha256 = hashlib.sha256(stdout.encode("utf-8")).hexdigest()
        has_text_parity = True
    elif parity_mode == "auto":
        if not metrics.is_bench_report:
            output_sha256 = hashlib.sha256(stdout.encode("utf-8")).hexdigest()
            has_text_parity = True

    preview = stdout.strip().splitlines()[:2]
    stderr_lines = stderr.strip().splitlines()[-3:]

    return RunResult(
        round_num=round_num,
        order=order,
        arm=arm,
        label=label,
        timestamp_utc=ts,
        wall_s=wall_s,
        returncode=returncode,
        metrics=metrics,
        output_sha256=output_sha256,
        has_text_parity=has_text_parity,
        thermal_start=t_start.thermal,
        thermal_end=t_end.thermal,
        thermal_throttled=t_start.thermal_throttled or t_end.thermal_throttled,
        memory_pressure_end=t_end.memory_pressure,
        memory_pressure_elevated=t_start.memory_pressure_elevated or t_end.memory_pressure_elevated,
        swap_delta_mib=swap_delta,
        stdout_preview=" | ".join(preview)[:120],
        stderr_tail=" | ".join(stderr_lines)[:200],
        technique_ids=technique_ids,
        active_flags=active_flags,
    )


def pct_delta(base: Optional[float], cand: Optional[float]) -> Optional[float]:
    if base is None or cand is None or base == 0.0:
        return None
    return ((cand - base) / base) * 100.0


def compute_pair_summary(base: RunResult, cand: RunResult) -> PairSummary:
    if base.metrics.bench_parity_failed or cand.metrics.bench_parity_failed:
        parity_match: Optional[bool] = False
    elif base.has_text_parity and cand.has_text_parity:
        parity_match = base.output_sha256 == cand.output_sha256
    else:
        parity_match = None

    deltas = {
        "prefill_tok_s": pct_delta(base.metrics.prefill_tok_s, cand.metrics.prefill_tok_s),
        "decode_tok_s": pct_delta(base.metrics.decode_tok_s, cand.metrics.decode_tok_s),
        "ttft_ms": pct_delta(base.metrics.ttft_ms, cand.metrics.ttft_ms),
        "wall_s": pct_delta(base.wall_s, cand.wall_s),
    }
    return PairSummary(
        round_num=base.round_num,
        order=base.order,
        baseline=base,
        candidate=cand,
        parity_match=parity_match,
        deltas_pct=deltas,
    )


def aggregate_metric(
    pairs: Sequence[PairSummary],
    key: str,
    higher_is_better: bool,
) -> Dict[str, Optional[float]]:
    base_vals: List[float] = []
    cand_vals: List[float] = []
    deltas: List[float] = []
    wins = 0
    ties = 0
    total = 0

    for p in pairs:
        if key == "wall_s":
            bv, cv = p.baseline.wall_s, p.candidate.wall_s
        else:
            bv = getattr(p.baseline.metrics, key)
            cv = getattr(p.candidate.metrics, key)
        dv = p.deltas_pct.get(key)
        if bv is not None and cv is not None and dv is not None:
            base_vals.append(bv)
            cand_vals.append(cv)
            deltas.append(dv)
            total += 1
            if (cv > bv and higher_is_better) or (cv < bv and not higher_is_better):
                wins += 1
            elif cv == bv:
                ties += 1

    if not deltas:
        return {
            "base_median": None,
            "cand_median": None,
            "delta_median_pct": None,
            "wins": 0,
            "ties": 0,
            "pairs": 0,
        }
    return {
        "base_median": statistics.median(base_vals),
        "cand_median": statistics.median(cand_vals),
        "delta_median_pct": statistics.median(deltas),
        "wins": wins,
        "ties": ties,
        "pairs": total,
    }


def evaluate_verdict(
    pairs: Sequence[PairSummary],
    stats_map: Dict[str, Dict[str, Optional[float]]],
    min_gain_pct: float,
) -> Tuple[str, List[str]]:
    warnings: List[str] = []

    failed_runs = sum(
        1
        for p in pairs
        for r in (p.baseline, p.candidate)
        if r.returncode != 0
    )
    throttled_runs = sum(
        1
        for p in pairs
        for r in (p.baseline, p.candidate)
        if r.thermal_throttled
    )
    pressure_runs = sum(
        1
        for p in pairs
        for r in (p.baseline, p.candidate)
        if r.memory_pressure_elevated
    )
    swap_deltas = [
        r.swap_delta_mib
        for p in pairs
        for r in (p.baseline, p.candidate)
        if r.swap_delta_mib is not None
    ]
    max_swap_delta = max(swap_deltas) if swap_deltas else 0.0

    if throttled_runs > 0:
        warnings.append(
            f"Thermal throttling detected on {throttled_runs}/{len(pairs) * 2} run(s) — verify on AC power with cool thermals."
        )
    if max_swap_delta > 1.0:
        warnings.append(
            f"Swap-out detected (max swap delta +{max_swap_delta:.1f} MiB) — memory pressure may skew timings."
        )
    if pressure_runs > 0:
        warnings.append(
            f"Elevated macOS memory pressure observed on {pressure_runs}/{len(pairs) * 2} run(s)."
        )

    parity_checked = [p.parity_match for p in pairs if p.parity_match is not None]
    if any(match is False for match in parity_checked):
        return "REJECT (PARITY MISMATCH)", warnings
    if failed_runs > 0:
        return f"ERROR ({failed_runs} NON-ZERO EXIT)", warnings

    # Choose primary speed metric: decode_tok_s > prefill_tok_s > wall_s (inverted)
    primary_key = None
    primary_gain: Optional[float] = None
    primary_wins = 0
    primary_pairs = 0
    for key, invert in (("decode_tok_s", False), ("prefill_tok_s", False), ("wall_s", True)):
        st = stats_map[key]
        if st["delta_median_pct"] is not None:
            primary_key = key
            primary_gain = -st["delta_median_pct"] if invert else st["delta_median_pct"]
            primary_wins = int(st["wins"] or 0)
            primary_pairs = int(st["pairs"] or 0)
            break

    contaminated = throttled_runs > 0 or max_swap_delta > 1.0
    if primary_key is None or primary_gain is None:
        return "INCONCLUSIVE (NO METRICS PARSED)", warnings

    if primary_gain >= min_gain_pct and primary_wins > (primary_pairs / 2.0):
        if contaminated:
            return "PROVISIONAL ACCEPT — RETRY CLEAN (THERMAL/SWAP WARNING)", warnings
        return "ACCEPT", warnings
    if primary_gain <= -min_gain_pct:
        return "REJECT (REGRESSION)", warnings
    if contaminated:
        return "NEUTRAL / CONTAMINATED — RETRY CLEAN", warnings
    return "NEUTRAL / NOISE", warnings


def fmt_opt(val: Optional[float], decimals: int = 2, suffix: str = "") -> str:
    if val is None:
        return "—"
    return f"{val:.{decimals}f}{suffix}"


def fmt_delta(val: Optional[float]) -> str:
    if val is None:
        return "—"
    return f"{val:+.2f}%"


def render_markdown_report(
    experiment_id: str,
    git_sha: str,
    chip: str,
    preset: str,
    prompt_tag: str,
    baseline_label: str,
    candidate_label: str,
    pairs: Sequence[PairSummary],
    stats_map: Dict[str, Dict[str, Optional[float]]],
    verdict: str,
    warnings: Sequence[str],
    notes: str = "",
) -> str:
    parity_vals = [p.parity_match for p in pairs if p.parity_match is not None]
    if parity_vals:
        exact_cnt = sum(1 for v in parity_vals if v)
        parity_str = f"`{exact_cnt}/{len(parity_vals)}` exact SHA-256 match"
    else:
        parity_str = "`N/A` (benchmark summary output; run `pewter generate` for text SHA-256 parity)"

    base_ram = [p.baseline.metrics.peak_metal_gb for p in pairs if p.baseline.metrics.peak_metal_gb is not None]
    cand_ram = [p.candidate.metrics.peak_metal_gb for p in pairs if p.candidate.metrics.peak_metal_gb is not None]
    ram_line = ""
    if base_ram or cand_ram:
        b_gb = statistics.median(base_ram) if base_ram else None
        c_gb = statistics.median(cand_ram) if cand_ram else None
        ram_line = f" · **Metal RAM:** {fmt_opt(b_gb, 2, ' GB')} → {fmt_opt(c_gb, 2, ' GB')}"

    lines: List[str] = [
        f"### Experiment `{experiment_id}` — **{verdict}**",
        "",
        f"- **Hardware:** `{chip}` · **Git:** `{git_sha}` · **Preset:** `{preset}` · **Prompt:** `{prompt_tag}`{ram_line}",
        f"- **Arms:** `{baseline_label}` (A) vs. `{candidate_label}` (B) · **Schedule:** `{len(pairs)}` alternating fresh-process pairs (`A,B` / `B,A`)",
        f"- **Output Parity:** {parity_str}",
    ]
    if notes:
        lines.append(f"- **Notes:** {notes}")
    for w in warnings:
        lines.append(f"- **Warning:** {w}")

    lines.extend(
        [
            "",
            "| Metric | Baseline Median | Candidate Median | Median Paired Delta | Wins / Pairs |",
            "| :--- | :---: | :---: | :---: | :---: |",
        ]
    )

    metric_rows = (
        ("prefill_tok_s", "Prefill (`tok/s`)", 2, ""),
        ("decode_tok_s", "Decode (`tok/s`)", 2, ""),
        ("ttft_ms", "TTFT (`ms`, lower better)", 1, ""),
        ("wall_s", "Wall Time (`s`, lower better)", 3, ""),
    )
    for key, title, dec, suf in metric_rows:
        st = stats_map[key]
        wins_str = f"{st['wins']}/{st['pairs']}" if st["pairs"] else "—"
        lines.append(
            f"| {title} | {fmt_opt(st['base_median'], dec, suf)} | "
            f"{fmt_opt(st['cand_median'], dec, suf)} | **{fmt_delta(st['delta_median_pct'])}** | {wins_str} |"
        )

    lines.extend(
        [
            "",
            "| Round | Order | Prefill Δ | Decode Δ | TTFT Δ | Wall Δ | Parity | Thermal (A→B) | Swap Δ (MiB) |",
            "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
        ]
    )
    for p in pairs:
        if p.parity_match is True:
            par = f"exact (`{p.baseline.output_sha256[:8]}`)"
        elif p.parity_match is False:
            par = f"**DIFF** (`{p.baseline.output_sha256[:8]}`≠`{p.candidate.output_sha256[:8]}`)"
        else:
            par = "n/a"
        therm = f"{p.baseline.thermal_end} / {p.candidate.thermal_end}"
        swap_s = f"{fmt_opt(p.baseline.swap_delta_mib, 1)} / {fmt_opt(p.candidate.swap_delta_mib, 1)}"
        lines.append(
            f"| {p.round_num} | `{p.order}` | {fmt_delta(p.deltas_pct['prefill_tok_s'])} | "
            f"{fmt_delta(p.deltas_pct['decode_tok_s'])} | {fmt_delta(p.deltas_pct['ttft_ms'])} | "
            f"{fmt_delta(p.deltas_pct['wall_s'])} | {par} | `{therm}` | `{swap_s}` |"
        )

    return "\n".join(lines)


def format_csv_rows(
    experiment_id: str,
    git_sha: str,
    chip: str,
    preset: str,
    prompt_tag: str,
    pairs: Sequence[PairSummary],
    notes: str,
) -> List[Dict[str, str]]:
    rows: List[Dict[str, str]] = []
    for p in pairs:
        ordered_runs = (
            (p.baseline, p.candidate) if p.order == "A,B" else (p.candidate, p.baseline)
        )
        par_str = (
            "true" if p.parity_match is True else ("false" if p.parity_match is False else "na")
        )
        for r in ordered_runs:
            rows.append(
                {
                    "timestamp_utc": r.timestamp_utc,
                    "experiment_id": experiment_id,
                    "git_sha": git_sha,
                    "chip": chip,
                    "preset": preset,
                    "prompt_tag": prompt_tag,
                    "round": str(r.round_num),
                    "order": r.order,
                    "arm": r.arm,
                    "prefill_tok_s": (
                        f"{r.metrics.prefill_tok_s:.3f}" if r.metrics.prefill_tok_s is not None else ""
                    ),
                    "decode_tok_s": (
                        f"{r.metrics.decode_tok_s:.3f}" if r.metrics.decode_tok_s is not None else ""
                    ),
                    "ttft_ms": (
                        f"{r.metrics.ttft_ms:.2f}" if r.metrics.ttft_ms is not None else ""
                    ),
                    "wall_s": f"{r.wall_s:.4f}",
                    "output_sha256": r.output_sha256,
                    "parity_match": par_str,
                    "thermal_start": r.thermal_start,
                    "thermal_end": r.thermal_end,
                    "swap_delta_mib": (
                        f"{r.swap_delta_mib:.2f}" if r.swap_delta_mib is not None else ""
                    ),
                    "notes": notes,
                    "technique_ids": r.technique_ids,
                    "active_flags": r.active_flags,
                }
            )
    return rows


def append_csv_rows(csv_path: Path, rows: Sequence[Dict[str, str]]) -> None:
    csv_path.parent.mkdir(parents=True, exist_ok=True)
    need_header = (not csv_path.exists()) or csv_path.stat().st_size == 0
    if not need_header:
        with csv_path.open("r", encoding="utf-8", newline="") as fh:
            reader = csv.DictReader(fh)
            existing_cols = tuple(reader.fieldnames or ())
            if existing_cols and existing_cols != CSV_COLUMNS:
                existing_rows = list(reader)
                with csv_path.open("w", encoding="utf-8", newline="") as out_fh:
                    writer = csv.DictWriter(
                        out_fh,
                        fieldnames=list(CSV_COLUMNS),
                        extrasaction="ignore",
                        restval="",
                        lineterminator="\n",
                    )
                    writer.writeheader()
                    for old_row in existing_rows:
                        writer.writerow(old_row)
    with csv_path.open("a", encoding="utf-8", newline="") as fh:
        writer = csv.DictWriter(
            fh,
            fieldnames=list(CSV_COLUMNS),
            extrasaction="ignore",
            restval="",
            lineterminator="\n",
        )
        if need_header:
            writer.writeheader()
        for row in rows:
            writer.writerow(row)


def render_combo_markdown_report(
    experiment_id: str,
    git_sha: str,
    chip: str,
    preset: str,
    prompt_tag: str,
    arm_specs: Sequence[ComboArmSpec],
    per_arm_pairs: Dict[str, List[PairSummary]],
    per_arm_stats: Dict[str, Dict[str, Dict[str, Optional[float]]]],
    per_arm_verdicts: Dict[str, Tuple[str, List[str]]],
    rounds: int,
    notes: str = "",
) -> str:
    lines: List[str] = [
        f"### Combination Experiment `{experiment_id}` ({len(arm_specs)} candidate arms × {rounds} rotating rounds)",
        "",
        f"- **Hardware:** `{chip}` · **Git:** `{git_sha}` · **Preset:** `{preset}` · **Prompt:** `{prompt_tag}`",
    ]
    if notes:
        lines.append(f"- **Notes:** {notes}")

    lines.extend(
        [
            "",
            "| Arm | Technique IDs | Prefill Δ | Decode Δ | TTFT Δ | Wall Δ | Wins / Rnds | Parity | Verdict |",
            "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
        ]
    )
    solo_decode_deltas: Dict[str, float] = {}
    solo_prefill_deltas: Dict[str, float] = {}

    for spec in arm_specs:
        st = per_arm_stats[spec.name]
        verdict, _ = per_arm_verdicts[spec.name]
        pairs = per_arm_pairs[spec.name]
        parity_vals = [p.parity_match for p in pairs if p.parity_match is not None]
        if parity_vals:
            par = f"`{sum(1 for v in parity_vals if v)}/{len(parity_vals)}`"
        else:
            par = "n/a"
        dec_st = st["decode_tok_s"]
        pp_st = st["prefill_tok_s"]
        primary_st = dec_st if dec_st["pairs"] else (pp_st if pp_st["pairs"] else st["wall_s"])
        wins_str = f"{primary_st['wins']}/{primary_st['pairs']}" if primary_st["pairs"] else "—"
        tids_str = ", ".join(f"`{t}`" for t in spec.technique_ids) if spec.technique_ids else "—"
        lines.append(
            f"| `{spec.name}` | {tids_str} | **{fmt_delta(pp_st['delta_median_pct'])}** | "
            f"**{fmt_delta(dec_st['delta_median_pct'])}** | {fmt_delta(st['ttft_ms']['delta_median_pct'])} | "
            f"{fmt_delta(st['wall_s']['delta_median_pct'])} | {wins_str} | {par} | **{verdict}** |"
        )
        if len(spec.technique_ids) == 1:
            tid = spec.technique_ids[0]
            if dec_st["delta_median_pct"] is not None:
                solo_decode_deltas[tid] = dec_st["delta_median_pct"]
            if pp_st["delta_median_pct"] is not None:
                solo_prefill_deltas[tid] = pp_st["delta_median_pct"]

    # Interaction / Synergy Analysis for multi-technique arms
    interaction_rows: List[str] = []
    for spec in arm_specs:
        if len(spec.technique_ids) < 2:
            continue
        st = per_arm_stats[spec.name]
        for metric_label, solo_map, key in (
            ("Decode", solo_decode_deltas, "decode_tok_s"),
            ("Prefill", solo_prefill_deltas, "prefill_tok_s"),
        ):
            actual = st[key]["delta_median_pct"]
            if actual is not None and all(tid in solo_map for tid in spec.technique_ids):
                expected = sum(solo_map[tid] for tid in spec.technique_ids)
                diff = actual - expected
                if diff >= 1.0:
                    tag = "SYNERGY"
                elif diff <= -1.0:
                    tag = "INTERFERENCE"
                else:
                    tag = "ADDITIVE"
                interaction_rows.append(
                    f"| `{spec.name}` ({metric_label}) | {' + '.join(f'`{t}`' for t in spec.technique_ids)} | "
                    f"{expected:+.2f}% | **{actual:+.2f}%** | {diff:+.2f} pp | **{tag}** |"
                )

    if interaction_rows:
        lines.extend(
            [
                "",
                "#### Stacking & Interaction Analysis",
                "",
                "| Combo Arm | Components | Sum of Solo Δ | Actual Stacked Δ | Interaction | Classification |",
                "| :--- | :--- | :---: | :---: | :---: | :---: |",
            ]
        )
        lines.extend(interaction_rows)

    return "\n".join(lines)


def run_self_test() -> int:
    """Validate parsers, alternating order, SHA-256 parity, and paired math without touching CSV."""
    # 1. Parser coverage across all 4 pewter model outputs + bench & generate
    pups_bench = """
========================================================================
pewter Pack-of-Pups Benchmark — DFlash2(L=4..8 adaptive, kv=tq4)
  Prompt Processing (pp512):   423.91 tok/s  (1.208s)
  Decode tg128 [code ]       :    72.60 tok/s  (emit=4.12/cyc, acc=55.1%, k=6.8)
  3-Domain Mean (tg128)     :    71.44 tok/s
  RAM (Metal / Phys / RSS)  : 12.00 / 0.26 / 0.35 GB
========================================================================
"""
    pm = parse_pewter_output(pups_bench, "")
    assert pm.is_bench_report is True
    assert pm.prefill_tok_s == 423.91
    assert pm.decode_tok_s == 71.44
    assert pm.ttft_ms == 1208.0
    assert pm.peak_metal_gb == 12.00

    glimmer_bench = """
pewter Muse Glimmer 1.5-30B Benchmark — Apple M1 Pro
  Prompt Processing (pp512)  :    87.37 tok/s  (5.860s)
  --- Standalone (T=1, no speculation) ---
  Standalone 3-Domain Mean   :     9.12 tok/s
  --- Speculative (DFlash-2 k<=15, auto-tps, vocab=full202k + PromptLookup) ---
  Speculative 3-Domain Mean  :    13.02 tok/s  (1.43x vs standalone)
  RAM (Metal / Phys / RSS)   : 10.20 / 0.26 / 0.40 GB
"""
    gm_spec = parse_pewter_output(glimmer_bench, "", metric_mode="auto")
    gm_std = parse_pewter_output(glimmer_bench, "", metric_mode="standalone")
    assert gm_spec.prefill_tok_s == 87.37
    assert gm_spec.decode_tok_s == 13.02
    assert gm_std.decode_tok_s == 9.12
    assert gm_spec.peak_metal_gb == 10.20

    inkling_bench = """
=== Inkling-2-Mini Benchmark (M1 Pro / Apple Silicon) ===
  Prefill pp512  :   163.92 tok/s  (3.123 s)
  --- Standalone Decode (tg128) ---
    Mean  :   19.70 tok/s
  --- ContextCopyOnly Speculation (0 MB RAM, SAM 7->15, tg128) ---
    Mean  :   19.60 tok/s  (0.99x vs standalone)
  Post-Bench Memory: Metal=8.46 GB | Phys=0.14 GB | RSS=0.22 GB
"""
    im_auto = parse_pewter_output(inkling_bench, "", metric_mode="auto")
    im_std = parse_pewter_output(inkling_bench, "", metric_mode="standalone")
    assert im_auto.prefill_tok_s == 163.92
    assert im_auto.decode_tok_s == 19.60
    assert im_std.decode_tok_s == 19.70
    assert im_auto.peak_metal_gb == 8.46

    neutrino_gen_err = (
        "[neutrino] Powered by Neutrino, Fermion Research. | "
        "prefill=64 tok (201.4 tok/s, 318ms) | "
        "decode=128 tok (30.0 tok/s, 2.85 tok/step, acc=62.1%, pl_hits=0) | "
        "phys=5.52 GB, res=5.47 GB"
    )
    nm = parse_pewter_output("Exact generated answer text.\n", neutrino_gen_err)
    assert nm.is_bench_report is False
    assert nm.prefill_tok_s == 201.4
    assert nm.decode_tok_s == 30.0
    assert nm.ttft_ms == 318.0

    # 2. Telemetry parser unit tests
    assert parse_thermal_output("CPU_Speed_Limit = 100")[0] == "nominal(100%)"
    assert parse_thermal_output("CPU_Speed_Limit = 72")[1] is True
    assert parse_memory_pressure_output("System-wide memory free percentage: 64%") == (
        "normal(64%)",
        False,
    )
    assert parse_memory_pressure_output("System-wide memory free percentage: 8%")[1] is True
    assert abs((parse_swap_used_mib("total = 2048.00M  used = 512.50M  free = 1535.50M") or 0.0) - 512.5) < 1e-6
    assert abs((parse_swap_used_mib("total = 4.00G  used = 1.50G  free = 2.50G") or 0.0) - 1536.0) < 1e-6

    # 3. Live 2-round alternating synthetic fresh-process paired A/B test
    synth_script = (
        "import os, sys; "
        "arm = os.environ.get('BENCH_SYNTH_ARM', 'base'); "
        "pp = 400.0 if arm == 'base' else 432.0; "
        "tg = 70.0 if arm == 'base' else 75.6; "
        "sys.stdout.write('Hello greedy parity world\\n'); "
        "sys.stderr.write(f'[pewter] pp=512 ({pp:.1f} tok/s) | tg=128 ({tg:.2f} tok/s)\\n')"
    )
    py_exe = sys.executable
    base_cmd = [py_exe, "-c", synth_script]
    cand_cmd = [py_exe, "-c", synth_script]

    pairs: List[PairSummary] = []
    for r in range(1, 3):
        order = "A,B" if (r - 1) % 2 == 0 else "B,A"
        if order == "A,B":
            res_a = execute_arm(base_cmd, {"BENCH_SYNTH_ARM": "base"}, r, order, "baseline", "base", None, 10.0, "auto", "auto")
            res_b = execute_arm(cand_cmd, {"BENCH_SYNTH_ARM": "cand"}, r, order, "candidate", "cand", None, 10.0, "auto", "auto")
        else:
            res_b = execute_arm(cand_cmd, {"BENCH_SYNTH_ARM": "cand"}, r, order, "candidate", "cand", None, 10.0, "auto", "auto")
            res_a = execute_arm(base_cmd, {"BENCH_SYNTH_ARM": "base"}, r, order, "baseline", "base", None, 10.0, "auto", "auto")
        pairs.append(compute_pair_summary(res_a, res_b))

    assert pairs[0].order == "A,B" and pairs[1].order == "B,A"
    assert all(p.parity_match is True for p in pairs)
    stats_map = {
        "prefill_tok_s": aggregate_metric(pairs, "prefill_tok_s", True),
        "decode_tok_s": aggregate_metric(pairs, "decode_tok_s", True),
        "ttft_ms": aggregate_metric(pairs, "ttft_ms", False),
        "wall_s": aggregate_metric(pairs, "wall_s", False),
    }
    assert abs((stats_map["decode_tok_s"]["delta_median_pct"] or 0.0) - 8.0) < 0.05
    assert abs((stats_map["prefill_tok_s"]["delta_median_pct"] or 0.0) - 8.0) < 0.05
    verdict, warnings = evaluate_verdict(pairs, stats_map, min_gain_pct=2.0)
    assert verdict.startswith("ACCEPT") or verdict.startswith("PROVISIONAL ACCEPT")

    csv_rows = format_csv_rows("self-test", "deadbee", "Apple Silicon", "pups-fast", "synth", pairs, "synthetic")
    assert len(csv_rows) == 4
    assert tuple(csv_rows[0].keys()) == CSV_COLUMNS

    # Verify parity mismatch detection rejects immediately
    mismatch_script = "import sys; sys.stdout.write('divergent token!\\n'); sys.stderr.write('[pewter] pp=512 (450.0 tok/s) | tg=128 (90.00 tok/s)\\n')"
    res_bad = execute_arm([py_exe, "-c", mismatch_script], {}, 1, "A,B", "candidate", "bad", None, 10.0, "auto", "auto")
    bad_pair = compute_pair_summary(pairs[0].baseline, res_bad)
    assert bad_pair.parity_match is False
    bad_stats = {
        "prefill_tok_s": aggregate_metric([bad_pair], "prefill_tok_s", True),
        "decode_tok_s": aggregate_metric([bad_pair], "decode_tok_s", True),
        "ttft_ms": aggregate_metric([bad_pair], "ttft_ms", False),
        "wall_s": aggregate_metric([bad_pair], "wall_s", False),
    }
    bad_verdict, _ = evaluate_verdict([bad_pair], bad_stats, min_gain_pct=2.0)
    assert bad_verdict == "REJECT (PARITY MISMATCH)"

    md = render_markdown_report(
        "self-test",
        "deadbee",
        detect_chip_and_ram()[0],
        "pups-fast",
        "synthetic",
        "baseline",
        "candidate",
        pairs,
        stats_map,
        verdict,
        warnings,
        notes="synthetic self-test (no CSV modified)",
    )
    print(md)

    # 4. Synthetic multi-arm combination & synergy detection test
    combo_script = (
        "import os, sys; "
        "a = os.environ.get('OPT_A', '0') == '1'; "
        "b = os.environ.get('OPT_B', '0') == '1'; "
        "tg = 100.0 + (5.0 if a else 0.0) + (4.0 if b else 0.0) + (3.0 if (a and b) else 0.0); "
        "sys.stdout.write('Hello greedy combo\\n'); "
        "sys.stderr.write(f'[pewter] pp=512 (400.0 tok/s) | tg=128 ({tg:.2f} tok/s)\\n')"
    )
    arm_specs = [
        parse_combo_arm_spec("opt-a|tech-a|OPT_A=1"),
        parse_combo_arm_spec("opt-b|tech-b|OPT_B=1"),
        parse_combo_arm_spec("opt-ab|tech-a+tech-b|OPT_A=1 OPT_B=1"),
    ]
    c_pairs: Dict[str, List[PairSummary]] = {s.name: [] for s in arm_specs}
    for r in range(1, 3):
        base_r = execute_arm([py_exe, "-c", combo_script], {}, r, "rot", "baseline", "baseline", None, 10.0, "auto", "auto")
        for s in arm_specs:
            cand_r = execute_arm(
                [py_exe, "-c", combo_script], s.env_overrides, r, "rot", s.name, s.name, None, 10.0, "auto", "auto",
                technique_ids=";".join(s.technique_ids), active_flags=s.active_flags,
            )
            c_pairs[s.name].append(compute_pair_summary(base_r, cand_r))
    c_stats = {
        s.name: {
            "prefill_tok_s": aggregate_metric(c_pairs[s.name], "prefill_tok_s", True),
            "decode_tok_s": aggregate_metric(c_pairs[s.name], "decode_tok_s", True),
            "ttft_ms": aggregate_metric(c_pairs[s.name], "ttft_ms", False),
            "wall_s": aggregate_metric(c_pairs[s.name], "wall_s", False),
        }
        for s in arm_specs
    }
    c_verdicts = {s.name: evaluate_verdict(c_pairs[s.name], c_stats[s.name], 2.0) for s in arm_specs}
    combo_md = render_combo_markdown_report("self-test-combo", "deadbee", "Apple Silicon", "pups-fast", "synth", arm_specs, c_pairs, c_stats, c_verdicts, 2)
    assert "SYNERGY" in combo_md
    print("\n" + combo_md)
    print("\n[OK] bench-ab.py self-test passed (parsers, A,B/B,A schedule, combo synergy detection, SHA-256 parity, CSV schema).")
    return 0


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="bench-ab.py",
        description=(
            "Paired alternating-order (A,B / B,A) fresh-process A/B benchmark runner for pewter "
            "with SHA-256 greedy parity, macOS thermal/swap telemetry, Markdown summary, and CSV logging."
        ),
    )
    p.add_argument("--baseline-cmd", help="Baseline command string (e.g. './target/release/pewter bench --pups-fast')")
    p.add_argument("--candidate-cmd", help="Candidate command string (defaults to --baseline-cmd if omitted)")
    p.add_argument("--binary-a", help="Path to baseline binary (alternative to --baseline-cmd)")
    p.add_argument("--binary-b", help="Path to candidate binary (defaults to --binary-a if omitted)")
    p.add_argument("--args", default="", help="Shared CLI arguments appended to both arms")
    p.add_argument("--args-a", default="", help="Extra CLI arguments appended only to baseline (arm A)")
    p.add_argument("--args-b", default="", help="Extra CLI arguments appended only to candidate (arm B)")
    p.add_argument("--baseline-env", action="append", default=[], metavar="KEY=VAL", help="Env var override for baseline (repeatable)")
    p.add_argument("--candidate-env", action="append", default=[], metavar="KEY=VAL", help="Env var override for candidate (repeatable)")
    p.add_argument("--env", action="append", default=[], metavar="KEY=VAL", help="Shared env var override for both arms (repeatable)")
    p.add_argument("--baseline-label", default="baseline", help="Display label for arm A (default: baseline)")
    p.add_argument("--candidate-label", default="candidate", help="Display label for arm B (default: candidate)")

    p.add_argument("--rounds", type=int, default=3, help="Number of alternating A/B pairs (default: 3)")
    p.add_argument("--warmup", nargs="?", const=1, default=0, type=int, help="Discarded warmup runs per arm (default: 0; --warmup implies 1)")
    p.add_argument("--cooldown", type=float, default=2.0, help="Cooldown seconds between fresh-process runs (default: 2.0)")
    p.add_argument("--timeout", type=float, default=600.0, help="Per-run subprocess timeout in seconds (default: 600)")
    p.add_argument("--cwd", default=None, help="Working directory for benchmark commands")
    p.add_argument("--shell", action="store_true", help="Run commands via /bin/sh -c instead of direct exec")

    p.add_argument("--metric-mode", choices=("auto", "spec", "standalone"), default="auto", help="Decode metric preference for pewter bench (default: auto)")
    p.add_argument("--parity-mode", choices=("auto", "stdout", "none"), default="auto", help="SHA-256 parity mode (default: auto)")
    p.add_argument("--min-gain-pct", type=float, default=2.0, help="Minimum median paired gain %% for ACCEPT (default: 2.0)")

    p.add_argument("--experiment-id", default=None, help="Experiment ID slug (default: exp-<UTC timestamp>)")
    p.add_argument("--technique-id", action="append", default=[], help="Technique ID(s) from benchmarks/techniques.json tested by candidate (repeatable)")
    p.add_argument(
        "--combo-arm",
        action="append",
        default=[],
        metavar="NAME|TECH_IDS|ENV_OR_ARGS",
        help="Multi-arm combination sweep spec (repeatable; runs baseline + all combo arms in rotating order and computes synergy)",
    )
    p.add_argument("--preset", default=None, help="Preset label for CSV/table (auto-detected if omitted)")
    p.add_argument("--prompt-tag", default="default", help="Prompt/workload tag (e.g. pp512-tg128, code-lru)")
    p.add_argument("--notes", default="", help="Freeform notes stored in CSV and summary")
    p.add_argument("--csv", default="benchmarks/experiments.csv", help="CSV log path (default: benchmarks/experiments.csv)")
    p.add_argument("--no-csv", action="store_true", help="Skip appending rows to CSV")
    p.add_argument("--json-out", default=None, help="Optional path to write full JSON summary")
    p.add_argument("--quiet", action="store_true", help="Suppress per-run progress logs on stderr")

    p.add_argument("--dry-run", action="store_true", help="Print resolved schedule and telemetry snapshot without running commands or writing CSV")
    p.add_argument("--self-test", action="store_true", help="Run built-in parser + synthetic paired A/B self-test without modifying CSV")
    return p


def main(argv: Optional[Sequence[str]] = None) -> int:
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    if args.self_test:
        return run_self_test()

    if args.rounds < 1:
        parser.error("--rounds must be >= 1")
    if args.warmup < 0:
        parser.error("--warmup must be >= 0")
    if args.cooldown < 0:
        parser.error("--cooldown must be >= 0")

    try:
        base_cmd, cand_cmd = build_arm_commands(args)
        shared_env = parse_env_pairs(args.env)
        base_env = {**shared_env, **parse_env_pairs(args.baseline_env)}
        cand_env = {**shared_env, **parse_env_pairs(args.candidate_env)}
        combo_arms = [parse_combo_arm_spec(spec) for spec in args.combo_arm]
    except ValueError as exc:
        parser.error(str(exc))

    chip, _ = detect_chip_and_ram()
    git_sha = detect_git_sha(args.cwd)
    preset = args.preset or detect_preset_from_cmd(base_cmd)
    experiment_id = args.experiment_id or dt.datetime.now(dt.timezone.utc).strftime("exp-%Y%m%dT%H%M%SZ")
    cand_tech_ids = ";".join(t.strip() for t in args.technique_id if t.strip())
    base_active_flags = format_active_flags(parse_env_pairs(args.baseline_env), shlex.split(args.args_a) if args.args_a else [])
    cand_active_flags = format_active_flags(parse_env_pairs(args.candidate_env), shlex.split(args.args_b) if args.args_b else [])

    if combo_arms:
        if args.dry_run:
            tel = sample_telemetry()
            all_names = ["baseline"] + [s.name for s in combo_arms]
            print(f"[dry-run] combo experiment_id : {experiment_id}")
            print(f"[dry-run] chip / git          : {chip} | {git_sha}")
            print(f"[dry-run] preset / tag        : {preset} | {args.prompt_tag}")
            print(f"[dry-run] baseline            : {shlex.join(base_cmd)} env={base_env}")
            for s in combo_arms:
                print(f"[dry-run] arm {s.name:16s}: techs={s.technique_ids} env={s.env_overrides} args={s.extra_args}")
            rot = [f"R{r}: {','.join(all_names[(r-1)%len(all_names):] + all_names[:(r-1)%len(all_names)])}" for r in range(1, args.rounds + 1)]
            print(f"[dry-run] schedule            : {' | '.join(rot)}")
            print(f"[dry-run] telemetry           : thermal={tel.thermal} | mem_pressure={tel.memory_pressure} | swap_used={fmt_opt(tel.swap_used_mib, 1, ' MiB')}")
            return 0

        def clog(msg: str) -> None:
            if not args.quiet:
                print(msg, file=sys.stderr, flush=True)

        clog(f"[bench-ab combo] {experiment_id} | {chip} | git={git_sha} | preset={preset} | arms={len(combo_arms)+1} | rounds={args.rounds}")
        arm_entries: List[Tuple[str, List[str], Dict[str, str], str, str]] = [
            ("baseline", base_cmd, base_env, "", base_active_flags)
        ]
        for s in combo_arms:
            arm_entries.append(
                (s.name, base_cmd + s.extra_args, {**shared_env, **s.env_overrides}, ";".join(s.technique_ids), s.active_flags)
            )
        for w in range(1, args.warmup + 1):
            clog(f"[bench-ab combo] Warmup {w}/{args.warmup}...")
            for name, cmd, env_d, tids, aflags in arm_entries:
                _ = execute_arm(cmd, env_d, 0, "warmup", name, name, args.cwd, args.timeout, args.metric_mode, args.parity_mode, args.shell, tids, aflags)
                if args.cooldown > 0:
                    time.sleep(args.cooldown)

        per_arm_pairs: Dict[str, List[PairSummary]] = {s.name: [] for s in combo_arms}
        csv_rows_combo: List[Dict[str, str]] = []
        n_arms = len(arm_entries)
        for r in range(1, args.rounds + 1):
            shift = (r - 1) % n_arms
            ordered = arm_entries[shift:] + arm_entries[:shift]
            order_str = ",".join(e[0] for e in ordered)
            clog(f"[bench-ab combo] Round {r}/{args.rounds} (order={order_str})...")
            round_results: Dict[str, RunResult] = {}
            for idx, (name, cmd, env_d, tids, aflags) in enumerate(ordered):
                res = execute_arm(cmd, env_d, r, order_str, name, name, args.cwd, args.timeout, args.metric_mode, args.parity_mode, args.shell, tids, aflags)
                round_results[name] = res
                clog(f"  {name}: pp={fmt_opt(res.metrics.prefill_tok_s)} tg={fmt_opt(res.metrics.decode_tok_s)} wall={res.wall_s:.2f}s therm={res.thermal_end}")
                if (idx < n_arms - 1 or r < args.rounds) and args.cooldown > 0:
                    time.sleep(args.cooldown)
            base_res = round_results["baseline"]
            for s in combo_arms:
                per_arm_pairs[s.name].append(compute_pair_summary(base_res, round_results[s.name]))
            for name, _, _, _, _ in ordered:
                rr = round_results[name]
                par_str = "na"
                if name != "baseline":
                    pm = per_arm_pairs[name][-1].parity_match
                    par_str = "true" if pm is True else ("false" if pm is False else "na")
                csv_rows_combo.append(
                    {
                        "timestamp_utc": rr.timestamp_utc,
                        "experiment_id": experiment_id,
                        "git_sha": git_sha,
                        "chip": chip,
                        "preset": preset,
                        "prompt_tag": args.prompt_tag,
                        "round": str(r),
                        "order": order_str,
                        "arm": name,
                        "prefill_tok_s": f"{rr.metrics.prefill_tok_s:.3f}" if rr.metrics.prefill_tok_s is not None else "",
                        "decode_tok_s": f"{rr.metrics.decode_tok_s:.3f}" if rr.metrics.decode_tok_s is not None else "",
                        "ttft_ms": f"{rr.metrics.ttft_ms:.2f}" if rr.metrics.ttft_ms is not None else "",
                        "wall_s": f"{rr.wall_s:.4f}",
                        "output_sha256": rr.output_sha256,
                        "parity_match": par_str,
                        "thermal_start": rr.thermal_start,
                        "thermal_end": rr.thermal_end,
                        "swap_delta_mib": f"{rr.swap_delta_mib:.2f}" if rr.swap_delta_mib is not None else "",
                        "notes": args.notes,
                        "technique_ids": rr.technique_ids,
                        "active_flags": rr.active_flags,
                    }
                )

        per_arm_stats = {
            s.name: {
                "prefill_tok_s": aggregate_metric(per_arm_pairs[s.name], "prefill_tok_s", True),
                "decode_tok_s": aggregate_metric(per_arm_pairs[s.name], "decode_tok_s", True),
                "ttft_ms": aggregate_metric(per_arm_pairs[s.name], "ttft_ms", False),
                "wall_s": aggregate_metric(per_arm_pairs[s.name], "wall_s", False),
            }
            for s in combo_arms
        }
        per_arm_verdicts = {
            s.name: evaluate_verdict(per_arm_pairs[s.name], per_arm_stats[s.name], min_gain_pct=args.min_gain_pct)
            for s in combo_arms
        }
        print(
            render_combo_markdown_report(
                experiment_id, git_sha, chip, preset, args.prompt_tag,
                combo_arms, per_arm_pairs, per_arm_stats, per_arm_verdicts, args.rounds, args.notes,
            )
        )
        if not args.no_csv:
            csv_path = Path(args.csv)
            if not csv_path.is_absolute() and args.cwd:
                csv_path = Path(args.cwd) / csv_path
            append_csv_rows(csv_path, csv_rows_combo)
            clog(f"[bench-ab combo] Appended {len(csv_rows_combo)} row(s) to {csv_path}")
        if args.json_out:
            Path(args.json_out).write_text(
                json.dumps(
                    {
                        "experiment_id": experiment_id,
                        "mode": "combo",
                        "git_sha": git_sha,
                        "chip": chip,
                        "preset": preset,
                        "prompt_tag": args.prompt_tag,
                        "arms": [asdict(s) for s in combo_arms],
                        "stats": per_arm_stats,
                        "verdicts": {k: v[0] for k, v in per_arm_verdicts.items()},
                    },
                    indent=2,
                ) + "\n",
                encoding="utf-8",
            )
        return 0

    if args.dry_run:
        tel = sample_telemetry()
        schedule = [f"R{r}: {'A,B' if (r - 1) % 2 == 0 else 'B,A'}" for r in range(1, args.rounds + 1)]
        print(f"[dry-run] experiment_id : {experiment_id}")
        print(f"[dry-run] chip / git    : {chip} | {git_sha}")
        print(f"[dry-run] preset / tag  : {preset} | {args.prompt_tag}")
        print(f"[dry-run] baseline (A)  : {shlex.join(base_cmd)}  env={base_env}")
        print(f"[dry-run] candidate (B) : {shlex.join(cand_cmd)}  env={cand_env}")
        print(f"[dry-run] warmup/rounds : warmup={args.warmup}/arm | rounds={args.rounds} | cooldown={args.cooldown:.1f}s")
        print(f"[dry-run] schedule      : {' | '.join(schedule)}")
        print(
            f"[dry-run] telemetry     : thermal={tel.thermal} | mem_pressure={tel.memory_pressure} | "
            f"swap_used={fmt_opt(tel.swap_used_mib, 1, ' MiB')}"
        )
        print(f"[dry-run] csv target    : {'(disabled)' if args.no_csv else args.csv}")
        return 0

    def log(msg: str) -> None:
        if not args.quiet:
            print(msg, file=sys.stderr, flush=True)

    log(f"[bench-ab] {experiment_id} | {chip} | git={git_sha} | preset={preset} | rounds={args.rounds}")

    for w in range(1, args.warmup + 1):
        log(f"[bench-ab] Warmup {w}/{args.warmup}: running {args.baseline_label} (A) then {args.candidate_label} (B)...")
        _ = execute_arm(base_cmd, base_env, 0, "A,B", "baseline", args.baseline_label, args.cwd, args.timeout, args.metric_mode, args.parity_mode, args.shell)
        if args.cooldown > 0:
            time.sleep(args.cooldown)
        _ = execute_arm(cand_cmd, cand_env, 0, "A,B", "candidate", args.candidate_label, args.cwd, args.timeout, args.metric_mode, args.parity_mode, args.shell)
        if args.cooldown > 0:
            time.sleep(args.cooldown)

    pairs: List[PairSummary] = []
    for r in range(1, args.rounds + 1):
        order = "A,B" if (r - 1) % 2 == 0 else "B,A"
        log(f"[bench-ab] Round {r}/{args.rounds} (order={order})...")
        if order == "A,B":
            res_a = execute_arm(base_cmd, base_env, r, order, "baseline", args.baseline_label, args.cwd, args.timeout, args.metric_mode, args.parity_mode, args.shell, "", base_active_flags)
            log(f"  A ({args.baseline_label}): pp={fmt_opt(res_a.metrics.prefill_tok_s)} tg={fmt_opt(res_a.metrics.decode_tok_s)} wall={res_a.wall_s:.2f}s therm={res_a.thermal_end}")
            if args.cooldown > 0:
                time.sleep(args.cooldown)
            res_b = execute_arm(cand_cmd, cand_env, r, order, "candidate", args.candidate_label, args.cwd, args.timeout, args.metric_mode, args.parity_mode, args.shell, cand_tech_ids, cand_active_flags)
            log(f"  B ({args.candidate_label}): pp={fmt_opt(res_b.metrics.prefill_tok_s)} tg={fmt_opt(res_b.metrics.decode_tok_s)} wall={res_b.wall_s:.2f}s therm={res_b.thermal_end}")
        else:
            res_b = execute_arm(cand_cmd, cand_env, r, order, "candidate", args.candidate_label, args.cwd, args.timeout, args.metric_mode, args.parity_mode, args.shell, cand_tech_ids, cand_active_flags)
            log(f"  B ({args.candidate_label}): pp={fmt_opt(res_b.metrics.prefill_tok_s)} tg={fmt_opt(res_b.metrics.decode_tok_s)} wall={res_b.wall_s:.2f}s therm={res_b.thermal_end}")
            if args.cooldown > 0:
                time.sleep(args.cooldown)
            res_a = execute_arm(base_cmd, base_env, r, order, "baseline", args.baseline_label, args.cwd, args.timeout, args.metric_mode, args.parity_mode, args.shell, "", base_active_flags)
            log(f"  A ({args.baseline_label}): pp={fmt_opt(res_a.metrics.prefill_tok_s)} tg={fmt_opt(res_a.metrics.decode_tok_s)} wall={res_a.wall_s:.2f}s therm={res_a.thermal_end}")

        pairs.append(compute_pair_summary(res_a, res_b))
        if r < args.rounds and args.cooldown > 0:
            time.sleep(args.cooldown)

    stats_map = {
        "prefill_tok_s": aggregate_metric(pairs, "prefill_tok_s", True),
        "decode_tok_s": aggregate_metric(pairs, "decode_tok_s", True),
        "ttft_ms": aggregate_metric(pairs, "ttft_ms", False),
        "wall_s": aggregate_metric(pairs, "wall_s", False),
    }
    verdict, warnings = evaluate_verdict(pairs, stats_map, min_gain_pct=args.min_gain_pct)

    md = render_markdown_report(
        experiment_id=experiment_id,
        git_sha=git_sha,
        chip=chip,
        preset=preset,
        prompt_tag=args.prompt_tag,
        baseline_label=args.baseline_label,
        candidate_label=args.candidate_label,
        pairs=pairs,
        stats_map=stats_map,
        verdict=verdict,
        warnings=warnings,
        notes=args.notes,
    )
    print(md)

    if not args.no_csv:
        csv_rows = format_csv_rows(
            experiment_id=experiment_id,
            git_sha=git_sha,
            chip=chip,
            preset=preset,
            prompt_tag=args.prompt_tag,
            pairs=pairs,
            notes=args.notes,
        )
        csv_path = Path(args.csv)
        if not csv_path.is_absolute() and args.cwd:
            csv_path = Path(args.cwd) / csv_path
        append_csv_rows(csv_path, csv_rows)
        log(f"[bench-ab] Appended {len(csv_rows)} row(s) to {csv_path}")

    if args.json_out:
        out_payload = {
            "experiment_id": experiment_id,
            "git_sha": git_sha,
            "chip": chip,
            "preset": preset,
            "prompt_tag": args.prompt_tag,
            "verdict": verdict,
            "warnings": warnings,
            "stats": stats_map,
            "pairs": [asdict(p) for p in pairs],
        }
        Path(args.json_out).write_text(json.dumps(out_payload, indent=2) + "\n", encoding="utf-8")

    return 0 if not verdict.startswith("ERROR") else 1


if __name__ == "__main__":
    raise SystemExit(main())
