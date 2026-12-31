#!/usr/bin/env bash
# Verifies README.md freshness, readability (no jargon walls), preset/version sync,
# mandatory attribution, and zero PII. Run before committing doc or feature changes.
set -euo pipefail

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$REPO_ROOT"

python3 - <<'PY'
import re
import sys
from pathlib import Path

readme_path = Path("README.md")
cargo_path = Path("Cargo.toml")
presets_path = Path("src/presets.rs")

readme = readme_path.read_text(encoding="utf-8")
cargo = cargo_path.read_text(encoding="utf-8")
presets = presets_path.read_text(encoding="utf-8")

errors = []
warnings = []

# 1. Cargo.toml version matches Pewter-vX.Y.Z reference in README.md
m_ver = re.search(r'^version\s*=\s*"(\d+\.\d+\.\d+)"', cargo, re.MULTILINE)
if m_ver:
    ver = m_ver.group(1)
    expected_zip = f"Pewter-v{ver}-aarch64-apple-darwin.zip"
    if expected_zip not in readme:
        errors.append(
            f"Version mismatch: Cargo.toml is v{ver} but README.md does not reference `{expected_zip}`."
        )

# 2. Every visible named preset flag in src/presets.rs is documented in README.md
preset_blocks = re.findall(r"PresetSpec\s*\{(.*?)\n    \},", presets, re.DOTALL)
preset_flags = []
for blk in preset_blocks:
    if re.search(r"visible:\s*false", blk):
        continue
    m_flag = re.search(r'flag:\s*"(--[a-z0-9-]+)"', blk)
    if m_flag:
        preset_flags.append(m_flag.group(1))
preset_flags = sorted(set(preset_flags))
for flag in preset_flags:
    if flag not in readme:
        errors.append(f"Missing visible preset in README.md: `{flag}` exists in src/presets.rs but is not documented.")

# 3. Mandatory Neutrino attribution
if "Powered by Neutrino, Fermion Research." not in readme:
    errors.append("Missing mandatory attribution: 'Powered by Neutrino, Fermion Research.'")

# 4. Prevent dense jargon walls: no prose/bullet line outside tables/code/<details> > 950 chars
in_code = False
in_details = False
for lineno, line in enumerate(readme.splitlines(), start=1):
    stripped = line.strip()
    if stripped.startswith("```"):
        in_code = not in_code
        continue
    if stripped.startswith("<details>"):
        in_details = True
        continue
    if stripped.startswith("</details>"):
        in_details = False
        continue
    if in_code or in_details or not stripped or stripped.startswith("|") or stripped.startswith("<"):
        continue
    if len(stripped) > 950:
        errors.append(
            f"README.md:{lineno} is {len(stripped)} chars (> 950 char jargon-wall limit). "
            f"Split into concise plain-English bullets with a compact '*Under the hood:*' sub-bullet."
        )
    elif len(stripped) > 700:
        warnings.append(
            f"README.md:{lineno} is {len(stripped)} chars (getting dense; consider splitting for readability)."
        )

# 5. Ensure plain-English + technical two-layer section exists
if "Under the hood:" not in readme:
    errors.append("README.md is missing the two-layer '*Under the hood:*' plain-English + technical format.")

# 6. Zero PII check
pii_patterns = [
    (r"/Users/[A-Za-z0-9._-]+", "personal macOS home path"),
    (r"@gmail\.com|@hotmail\.com|@yahoo\.com", "personal email"),
    (r"[^a-zA-Z]sk-[A-Za-z0-9]{16,}", "API secret key"),
    (r"ghp_[A-Za-z0-9]{20,}", "GitHub personal access token"),
    (r"hf_[A-Za-z0-9]{20,}", "HuggingFace token"),
]
for rx, label in pii_patterns:
    if re.search(rx, readme):
        errors.append(f"Possible PII detected in README.md ({label}).")

for w in warnings:
    print(f"[WARN] {w}")
if errors:
    for e in errors:
        print(f"[FAIL] {e}", file=sys.stderr)
    sys.exit(1)

print(
    f"[OK] README.md hygiene passed "
    f"(v{m_ver.group(1) if m_ver else '?'}, {len(preset_flags)} presets synced, "
    f"jargon-wall & PII checks clean)."
)
PY

if [ -f "benchmarks/techniques.json" ] && [ -x "scripts/render-techniques.py" ]; then
  ./scripts/render-techniques.py --check
fi
