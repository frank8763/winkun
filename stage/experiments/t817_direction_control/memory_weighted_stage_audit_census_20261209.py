"""Bounded read-only census of already archived endpoint families."""

import json
from pathlib import Path
import time

ROOT = Path(__file__).resolve().parents[3]
BASE = ROOT / "stage"
DOC = BASE / "docs/day_20261206/memory_weighted_fork"
RUN = BASE / "runs/t817_direction_control/memory_weighted_fork"
OUT = DOC / "stage_audit_census_20261209.md"
deadline = time.monotonic() + 30.0
rows = []
for main in sorted(RUN.glob("*/main_result.json")):
    if time.monotonic() >= deadline:
        raise TimeoutError("fixed read-only census deadline")
    audit = main.with_name("audit_result.json")
    if not audit.exists():
        continue
    try:
        m = json.loads(main.read_text())
        a = json.loads(audit.read_text())
    except json.JSONDecodeError:
        continue
    arms = m.get("arms")
    if not isinstance(arms, list) or len(arms) != 2:
        continue
    audit_arms = a.get("arms")
    if not isinstance(audit_arms, list) or [x.get("outcome") for x in audit_arms] != [x.get("outcome") for x in arms]:
        raise AssertionError(main)
    doc = DOC / main.parent.name
    receipt = doc / "BACKUP_READBACK_RECEIPT.json"
    outcomes = [x.get("outcome") for x in arms]
    if any(outcome is None for outcome in outcomes):
        continue
    rows.append((main.parent.name, outcomes,
                 bool(m.get("qualifies_safe_vs_nonarrival")),
                 receipt.exists() and json.loads(receipt.read_text()).get("state") ==
                 "FULL_MEMBER_AND_INDEX_REMOTE_READBACK_VERIFIED"))
qualifying = [row for row in rows if row[2]]
lines = [
    "# Stage endpoint qualification read-only census 2026-12-09",
    "",
    f"Checked {len(rows)} archived endpoint directories with paired results.",
    f"Pre-registered second-family candidates marked qualified: {len(qualifying)}.",
    "This census reads archived results only and starts no simulator, physics, model, sampling, or optimizer.",
    "",
    "| directory | T501/T786 outcomes | second-family mark | full backup readback |",
    "| --- | --- | --- | --- |",
]
for name, outcomes, qualified, backed in rows:
    lines.append(f"| {name} | {' / '.join(outcomes)} | {qualified} | {backed} |")
OUT.write_text("\n".join(lines) + "\n")
print(f"rows={len(rows)} qualifying={len(qualifying)}")
