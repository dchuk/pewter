#!/usr/bin/env python3
"""Canonical Optimization Catalog validator, query CLI, and Markdown renderer for pewter.

Reads `benchmarks/techniques.json`, validates schema, referential integrity of
synergy/conflict/combination IDs, and zero-PII hygiene, and renders `docs/TECHNIQUES.md`.

Usage:
  ./scripts/render-techniques.py                  # Validate & regenerate docs/TECHNIQUES.md
  ./scripts/render-techniques.py --check          # Validate JSON + check docs/TECHNIQUES.md is in sync
  ./scripts/render-techniques.py --status discovered --chip apple7
  ./scripts/render-techniques.py --model pups --combos
  ./scripts/render-techniques.py --search radix

Zero external dependencies (Python 3 standard library only).
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

VALID_CATEGORIES = (
    "kernel",
    "attention",
    "moe",
    "speculative",
    "kv",
    "quant",
    "ane",
    "streaming",
    "serving",
    "gui",
    "tooling",
)

VALID_MODELS = ("pups", "glimmer", "inkling", "neutrino", "nemochonk", "all")
VALID_CHIPS = ("apple7", "apple8", "apple9", "apple10", "all")
VALID_STATUSES = ("discovered", "queued", "accepted", "opt-in", "rejected", "superseded")
VALID_EFFORTS = ("small", "medium", "large")
VALID_COMBO_STATUSES = ("synergy", "additive", "conflict", "mixed", "hypothesis")

MODEL_LABELS = {
    "pups": "Pack-of-Pups",
    "glimmer": "Muse Glimmer",
    "inkling": "Inkling-2-Mini",
    "neutrino": "Neutrino-2",
    "nemochonk": "NemoChonk 95B",
    "all": "All Models",
}

CHIP_LABELS = {
    "apple7": "M1 (Apple7)",
    "apple8": "M2 (Apple8)",
    "apple9": "M3/M4 (Apple9)",
    "apple10": "M5 (Apple10)",
    "all": "All Apple Silicon",
}

PII_PATTERNS: Tuple[Tuple[str, str], ...] = (
    (r"/Users/[A-Za-z0-9._-]+", "personal macOS home path"),
    (r"@gmail\.com|@hotmail\.com|@yahoo\.com", "personal email"),
    (r"[^a-zA-Z]sk-[A-Za-z0-9]{16,}", "API secret key"),
    (r"ghp_[A-Za-z0-9]{20,}", "GitHub personal access token"),
    (r"hf_[A-Za-z0-9]{20,}", "HuggingFace token"),
)


def repo_root() -> Path:
    return Path(__file__).resolve().parent.parent


def load_catalog(path: Path) -> Dict[str, Any]:
    raw = path.read_text(encoding="utf-8")
    return json.loads(raw)


def validate_catalog(data: Dict[str, Any], raw_text: str) -> List[str]:
    errors: List[str] = []

    if data.get("schema_version") != 1:
        errors.append(f"Unsupported schema_version: {data.get('schema_version')!r} (expected 1)")

    techniques = data.get("techniques")
    if not isinstance(techniques, list) or not techniques:
        errors.append("'techniques' must be a non-empty list")
        return errors

    seen_ids: Dict[str, int] = {}
    required_fields = (
        "id",
        "title",
        "category",
        "models",
        "chip_scope",
        "status",
        "source",
        "mechanism",
    )

    for idx, t in enumerate(techniques):
        if not isinstance(t, dict):
            errors.append(f"techniques[{idx}] is not an object")
            continue
        tid = t.get("id", f"<missing-{idx}>")
        for field in required_fields:
            if not t.get(field):
                errors.append(f"technique '{tid}': missing required field '{field}'")
        if tid in seen_ids:
            errors.append(f"Duplicate technique id '{tid}' (indices {seen_ids[tid]} and {idx})")
        seen_ids[tid] = idx

        if not re.match(r"^[a-z0-9][a-z0-9-]{2,64}$", str(tid)):
            errors.append(f"technique '{tid}': id must be lowercase kebab-case (3-65 chars)")

        cat = t.get("category")
        if cat not in VALID_CATEGORIES:
            errors.append(f"technique '{tid}': invalid category '{cat}'")

        status = t.get("status")
        if status not in VALID_STATUSES:
            errors.append(f"technique '{tid}': invalid status '{status}'")

        effort = t.get("effort")
        if effort is not None and effort not in VALID_EFFORTS:
            errors.append(f"technique '{tid}': invalid effort '{effort}'")

        for m in t.get("models") or []:
            if m not in VALID_MODELS:
                errors.append(f"technique '{tid}': invalid model '{m}'")

        for c in t.get("chip_scope") or []:
            if c not in VALID_CHIPS:
                errors.append(f"technique '{tid}': invalid chip_scope '{c}'")

    # Validate referential integrity for synergies & conflicts
    all_ids = set(seen_ids.keys())
    for t in techniques:
        tid = t.get("id", "?")
        for ref_field in ("synergies", "conflicts"):
            for ref in t.get(ref_field) or []:
                if ref not in all_ids:
                    errors.append(f"technique '{tid}': {ref_field} references unknown id '{ref}'")
                if ref == tid:
                    errors.append(f"technique '{tid}': {ref_field} references itself")

    # Validate combinations
    combos = data.get("combinations") or []
    seen_combo_ids = set()
    for idx, c in enumerate(combos):
        cid = c.get("id", f"<combo-{idx}>")
        if cid in seen_combo_ids:
            errors.append(f"Duplicate combination id '{cid}'")
        seen_combo_ids.add(cid)
        if c.get("status") not in VALID_COMBO_STATUSES:
            errors.append(f"combination '{cid}': invalid status '{c.get('status')}'")
        ctechs = c.get("techniques") or []
        if len(ctechs) < 2:
            errors.append(f"combination '{cid}': must reference at least 2 techniques")
        for ref in ctechs:
            if ref not in all_ids:
                errors.append(f"combination '{cid}': references unknown technique id '{ref}'")

    # Zero-PII check
    for rx, label in PII_PATTERNS:
        if re.search(rx, raw_text):
            errors.append(f"Possible PII detected in techniques.json ({label})")

    return errors


def esc(text: str) -> str:
    return text.replace("|", "\\|").replace("\n", " ").strip()


def fmt_models(models: Sequence[str]) -> str:
    if "all" in models:
        return "All"
    return ", ".join(MODEL_LABELS.get(m, m) for m in models)


def fmt_chips(chips: Sequence[str]) -> str:
    if "all" in chips:
        return "All"
    return ", ".join(CHIP_LABELS.get(c, c) for c in chips)


def fmt_flags(flags: Sequence[str]) -> str:
    if not flags:
        return "—"
    return " ".join(f"`{f}`" for f in flags)


def fmt_refs(refs: Sequence[str]) -> str:
    if not refs:
        return "—"
    return ", ".join(f"`{r}`" for r in refs)


def render_markdown(data: Dict[str, Any]) -> str:
    techniques: List[Dict[str, Any]] = data["techniques"]
    combos: List[Dict[str, Any]] = data.get("combinations") or []
    updated = data.get("updated_utc", "unknown")

    status_counts = Counter(t["status"] for t in techniques)
    cat_counts = Counter(t["category"] for t in techniques)

    lines: List[str] = [
        "<!-- AUTO-GENERATED from benchmarks/techniques.json via scripts/render-techniques.py. Do not edit directly. -->",
        "",
        "# pewter Optimization Catalog & Combination Matrix",
        "",
        (
            "Permanent, git-tracked knowledge base of every inference optimization technique "
            "discovered across upstream radar sweeps, shipped in `pewter`, kept opt-in, rejected "
            "with negative evidence, or tested in multi-feature combinations."
        ),
        "",
        (
            f"- **Last Updated:** `{updated}` · **Total Techniques:** `{len(techniques)}` · "
            f"**Tracked Combinations:** `{len(combos)}`"
        ),
        (
            f"- **By Status:** `accepted={status_counts['accepted']}` · "
            f"`opt-in={status_counts['opt-in']}` · `queued={status_counts['queued']}` · "
            f"`discovered={status_counts['discovered']}` · `rejected={status_counts['rejected']}` · "
            f"`superseded={status_counts['superseded']}`"
        ),
        (
            "- **Query CLI:** `./scripts/render-techniques.py --status discovered --chip apple7` · "
            "`./scripts/render-techniques.py --combos` · "
            "Paired A/B & multi-arm sweeps: [`scripts/bench-ab.py`](../scripts/bench-ab.py) → "
            "[`benchmarks/experiments.csv`](../benchmarks/experiments.csv) & [`docs/EXPERIMENTS.md`](EXPERIMENTS.md)"
        ),
        "",
        "---",
        "",
        "## 1. Combination & Interaction Matrix",
        "",
        (
            "Optimizations rarely compose linearly on Apple Silicon: two wins can amplify each other "
            "(**synergy**), stack independently (**additive**), or fight over registers, P-cores, "
            "NVMe bandwidth, or GPU:ANE balance (**conflict**). Use `./scripts/bench-ab.py --combo-arm` "
            "to measure `baseline`, `A`, `B`, and `A+B` in rotating rounds."
        ),
        "",
        "| Combo ID | Techniques | Models | Status | Interaction & Evidence | Action / Recommendation |",
        "| :--- | :--- | :--- | :---: | :--- | :--- |",
    ]

    for c in combos:
        status_badge = f"**{c['status'].upper()}**"
        evidence_parts = []
        if c.get("individual_results"):
            evidence_parts.append(f"Solo: {c['individual_results']}")
        if c.get("combined_result"):
            evidence_parts.append(f"Stacked: {c['combined_result']}")
        evidence = esc(" ".join(evidence_parts) or c.get("notes", "—"))
        lines.append(
            f"| `{c['id']}` | {fmt_refs(c['techniques'])} | {fmt_models(c.get('models') or ['all'])} | "
            f"{status_badge} | {evidence} | {esc(c.get('recommendation', '—'))} |"
        )

    def render_section(
        heading: str,
        intro: str,
        subset: List[Dict[str, Any]],
        show_revisit: bool = False,
        show_effort: bool = False,
    ) -> None:
        lines.extend(["", "---", "", heading, "", intro, ""])
        if not subset:
            lines.append("_None currently recorded._")
            return

        if show_effort and show_revisit:
            lines.append(
                "| ID | Technique | Models / Chips | Effort | Source | Mechanism & Notes | Synergies / Conflicts | Revisit / Trigger |"
            )
            lines.append("| :--- | :--- | :--- | :---: | :--- | :--- | :--- | :--- |")
        elif show_effort:
            lines.append(
                "| ID | Technique | Models / Chips | Effort | Source | Mechanism & Expected Gain | Synergies / Conflicts |"
            )
            lines.append("| :--- | :--- | :--- | :---: | :--- | :--- | :--- |")
        elif show_revisit:
            lines.append(
                "| ID | Technique | Models / Chips | Flags | Source | Measured Evidence | Revisit When |"
            )
            lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
        else:
            lines.append(
                "| ID | Technique | Models / Chips | Flags | Source | Measured Impact | Synergies / Conflicts |"
            )
            lines.append("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")

        for t in subset:
            mc = f"{fmt_models(t['models'])} · {fmt_chips(t['chip_scope'])}"
            syn_con = []
            if t.get("synergies"):
                syn_con.append(f"+ {fmt_refs(t['synergies'])}")
            if t.get("conflicts"):
                syn_con.append(f"⚠ {fmt_refs(t['conflicts'])}")
            rel = " <br> ".join(syn_con) if syn_con else "—"
            src = esc(t["source"])
            if t.get("source_url"):
                src = f"[{src}]({t['source_url']})"

            if show_effort and show_revisit:
                mech = esc(t["mechanism"])
                if t.get("measured"):
                    mech += f" — _{esc(t['measured'])}_"
                lines.append(
                    f"| `{t['id']}` | **{esc(t['title'])}** | {mc} | `{t.get('effort', '—')}` | "
                    f"{src} | {mech} | {rel} | {esc(t.get('revisit_when', '—'))} |"
                )
            elif show_effort:
                mech = esc(t["mechanism"])
                if t.get("measured"):
                    mech += f" — _{esc(t['measured'])}_"
                lines.append(
                    f"| `{t['id']}` | **{esc(t['title'])}** | {mc} | `{t.get('effort', '—')}` | "
                    f"{src} | {mech} | {rel} |"
                )
            elif show_revisit:
                ev = esc(t.get("measured") or t["mechanism"])
                lines.append(
                    f"| `{t['id']}` | **{esc(t['title'])}** | {mc} | {fmt_flags(t.get('flags') or [])} | "
                    f"{src} | {ev} | {esc(t.get('revisit_when', '—'))} |"
                )
            else:
                ev = esc(t.get("measured") or t["mechanism"])
                lines.append(
                    f"| `{t['id']}` | **{esc(t['title'])}** | {mc} | {fmt_flags(t.get('flags') or [])} | "
                    f"{src} | {ev} | {rel} |"
                )

    queued = [t for t in techniques if t["status"] == "queued"]
    discovered = [t for t in techniques if t["status"] == "discovered"]
    accepted = [t for t in techniques if t["status"] == "accepted"]
    opt_in = [t for t in techniques if t["status"] == "opt-in"]
    rejected = [t for t in techniques if t["status"] in ("rejected", "superseded")]

    render_section(
        f"## 2. Queued for Implementation & A/B Testing ({len(queued)})",
        "High-ROI candidates prioritized for the next optimization sprint.",
        queued,
        show_effort=True,
    )
    render_section(
        f"## 3. Discovered Backlog — Radar & Research Archive ({len(discovered)})",
        "Concrete techniques harvested from upstream radar sweeps (including Apple9+/M5-specific and large strategic bets) kept permanently so they are never lost between sessions.",
        discovered,
        show_effort=True,
        show_revisit=True,
    )
    render_section(
        f"## 4. Accepted & Default-On Techniques ({len(accepted)})",
        "Shipped optimizations verified on real hardware and active by default (or auto-gated by chip family).",
        accepted,
    )
    render_section(
        f"## 5. Opt-In & Trade-Off Techniques ({len(opt_in)})",
        "Implemented toggles that trade speed vs. RAM, require external sidecar files, target specific workloads, or await a combination partner.",
        opt_in,
        show_revisit=True,
    )
    render_section(
        f"## 6. Rejected & Negative-Evidence Registry ({len(rejected)})",
        "Disproven on Apple Silicon or backed by upstream paired A/B negative evidence. Do **not** re-implement unless the listed **Revisit When** trigger changes.",
        rejected,
        show_revisit=True,
    )

    lines.extend(
        [
            "",
            "---",
            "",
            "## Category Breakdown",
            "",
            " · ".join(f"`{k}`: {v}" for k, v in sorted(cat_counts.items())),
            "",
        ]
    )

    return "\n".join(lines)


def query_catalog(data: Dict[str, Any], args: argparse.Namespace) -> int:
    if args.combos:
        combos = data.get("combinations") or []
        for c in combos:
            if args.model and args.model not in (c.get("models") or ["all"]) and "all" not in (c.get("models") or []):
                continue
            print(f"[{c['status'].upper():10s}] {c['id']}: {' + '.join(c['techniques'])}")
            print(f"             {c.get('combined_result') or c.get('recommendation', '')}")
        return 0

    matches = []
    for t in data["techniques"]:
        if args.status and t["status"] != args.status:
            continue
        if args.category and t["category"] != args.category:
            continue
        if args.model and args.model not in t["models"] and "all" not in t["models"]:
            continue
        if args.chip and args.chip not in t["chip_scope"] and "all" not in t["chip_scope"]:
            continue
        if args.search:
            hay = json.dumps(t).lower()
            if args.search.lower() not in hay:
                continue
        matches.append(t)

    print(f"Found {len(matches)} technique(s):")
    for t in matches:
        syns = f" | synergies={','.join(t.get('synergies') or [])}" if t.get("synergies") else ""
        cons = f" | conflicts={','.join(t.get('conflicts') or [])}" if t.get("conflicts") else ""
        print(
            f"- [{t['status']:10s}] {t['id']} ({t['category']}, {','.join(t['models'])}, {','.join(t['chip_scope'])})"
            f"{syns}{cons}\n    {t['title']} — {t.get('measured') or t['mechanism']}"
        )
    return 0


def main(argv: Optional[Sequence[str]] = None) -> int:
    root = repo_root()
    p = argparse.ArgumentParser(description="Validate, query, and render pewter's Optimization Catalog.")
    p.add_argument("--json", default=str(root / "benchmarks" / "techniques.json"), help="Path to techniques.json")
    p.add_argument("--out", default=str(root / "docs" / "TECHNIQUES.md"), help="Output Markdown path")
    p.add_argument("--check", action="store_true", help="Validate JSON and verify docs/TECHNIQUES.md matches")
    p.add_argument("--status", choices=VALID_STATUSES, help="Filter techniques by status")
    p.add_argument("--category", choices=VALID_CATEGORIES, help="Filter techniques by category")
    p.add_argument("--model", choices=VALID_MODELS, help="Filter by model")
    p.add_argument("--chip", choices=VALID_CHIPS, help="Filter by chip scope")
    p.add_argument("--search", help="Case-insensitive substring search")
    p.add_argument("--combos", action="store_true", help="List tracked technique combinations")
    args = p.parse_args(argv)

    json_path = Path(args.json)
    out_path = Path(args.out)

    raw_text = json_path.read_text(encoding="utf-8")
    data = json.loads(raw_text)
    errors = validate_catalog(data, raw_text)
    if errors:
        for e in errors:
            print(f"[FAIL] {e}", file=sys.stderr)
        return 1

    if any((args.status, args.category, args.model, args.chip, args.search, args.combos)):
        return query_catalog(data, args)

    rendered = render_markdown(data)
    if args.check:
        if not out_path.exists():
            print(f"[FAIL] {out_path} does not exist. Run ./scripts/render-techniques.py", file=sys.stderr)
            return 1
        existing = out_path.read_text(encoding="utf-8")
        if existing != rendered:
            print(
                f"[FAIL] {out_path} is out of sync with {json_path}. Run ./scripts/render-techniques.py",
                file=sys.stderr,
            )
            return 1
        print(
            f"[OK] techniques catalog clean ({len(data['techniques'])} techniques, "
            f"{len(data.get('combinations') or [])} combinations, docs/TECHNIQUES.md in sync)."
        )
        return 0

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(rendered, encoding="utf-8")
    print(
        f"[OK] Rendered {out_path} ({len(data['techniques'])} techniques, "
        f"{len(data.get('combinations') or [])} combinations)."
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
