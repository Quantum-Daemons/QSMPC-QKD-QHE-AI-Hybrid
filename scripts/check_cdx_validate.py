#!/usr/bin/env python
"""Hold cdx-validate's CISA scorecard of the CBOM to `schemas/cdx-validate/cisa-2026-expected.json` (Round 86, batch 21).

cdx-validate (cdxgen 13.10.1) scores a BOM against CISA's 2026 minimum elements for an SBOM. A CBOM meets some of them by
its nature and cannot meet others (it has no inventory components), so its exit status alone says little. This reads
its JSON report and fails on any control whose status differs from the expected file's, on a control missing from
either side, and on a schema failure, so a change in what the file states is a reviewed change to the expected file.

    cdx-validate -i web/public/cbom/qsh.cdx.json --benchmark cisa -r json --include-pass --fail-severity critical -o report.json
    python scripts/check_cdx_validate.py report.json [schemas/cdx-validate/cisa-2026-expected.json]
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXPECTED = REPO / "schemas" / "cdx-validate" / "cisa-2026-expected.json"


def compare(report: dict, expected: dict) -> list[str]:
    problems = []
    if report.get("schemaValid") is not expected["schemaValid"]:
        problems.append(f"schemaValid is {report.get('schemaValid')}, expected {expected['schemaValid']}")
    found = {f["ruleId"]: f["status"] for f in report.get("findings", []) if str(f.get("ruleId", "")).startswith("CISA-")}
    want = {k: v["status"] for k, v in expected["controls"].items()}
    for rule in sorted(set(found) | set(want)):
        if rule not in found:
            problems.append(f"{rule}: expected {want[rule]}, not in the report")
        elif rule not in want:
            problems.append(f"{rule}: {found[rule]} in the report, not in the expected file")
        elif found[rule] != want[rule]:
            problems.append(f"{rule}: {found[rule]}, expected {want[rule]}")
    return problems


def main(argv: list[str]) -> int:
    if len(argv) not in (2, 3):
        print(__doc__)
        return 2
    report = json.loads(Path(argv[1]).read_text())
    expected = json.loads(Path(argv[2] if len(argv) == 3 else EXPECTED).read_text())
    counts: dict[str, int] = {}
    for v in expected["controls"].values():
        counts[v["status"]] = counts.get(v["status"], 0) + 1
    problems = compare(report, expected)
    for p in problems:
        print(f"DIFFERS  {p}")
    if problems:
        return 1
    print(f"cdx-validate's CISA scorecard is the expected one: {counts.get('pass', 0)} pass, {counts.get('fail', 0)} fail "
          f"(each with its reason in {EXPECTED.relative_to(REPO)}), {counts.get('manual', 0)} manual; schema valid")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv))
