#!/usr/bin/env python3
"""The AUC tie correction's record (references/auc-ties-correction-2026-11-29.md, written after the results it
corrects): for each of the five PFCP checks that import the held-out-day helper, its record as committed before the
re-run (in the tree of ORIGINALS_AT, the helper's fix) against the re-run record, every figure outside an AUC held
identical, and every AUC figure that moved listed with both values. Writes
docs/measurements/auc-ties-correction-2026-11-29.json.

    python scripts/record_auc_ties_correction.py
"""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
ORIGINALS_AT = "86c86f01471e84378fe360c254713591fe551674"   # the fix, committed before any re-run
MEAS = "docs/measurements"
RECORDS = {   # the check's pre-registration: (its record before the fix, its record re-run after it)
    "references/telecom-pfcp-held-out-day-preregistration.md":
        (f"{MEAS}/telecom-pfcp-held-out-day-2026-11-28.json", f"{MEAS}/telecom-pfcp-held-out-day-2026-11-29.json"),
    "references/telecom-pfcp-audit-app-layer-normal-only-preregistration.md":
        (f"{MEAS}/telecom-pfcp-audit-app-layer-normal-only-2026-11-28.json",
         f"{MEAS}/telecom-pfcp-audit-app-layer-normal-only-2026-11-29.json"),
    "references/telecom-5g-attacks-pfcp-preregistration.md":
        (f"{MEAS}/telecom-5g-attacks-pfcp-2026-11-29.json", f"{MEAS}/telecom-5g-attacks-pfcp-2026-11-29.json"),
    "references/telecom-ctd5g-pfcp-preregistration.md":
        (f"{MEAS}/telecom-ctd5g-pfcp-2026-11-29.json", f"{MEAS}/telecom-ctd5g-pfcp-2026-11-29.json"),
    "references/telecom-ctd5g-pfcp-structure-preregistration.md":
        (f"{MEAS}/telecom-ctd5g-pfcp-structure-2026-11-29.json", f"{MEAS}/telecom-ctd5g-pfcp-structure-2026-11-29.json"),
}
OUT = REPO / MEAS / "auc-ties-correction-2026-11-29.json"


def leaves(x, path: str = ""):
    if isinstance(x, dict):
        for k, v in x.items():
            yield from leaves(v, f"{path}/{k}")
    elif isinstance(x, list):
        for i, v in enumerate(x):
            yield from leaves(v, f"{path}[{i}]")
    else:
        yield path, x


def is_auc(path: str) -> bool:
    """A figure under a key that names an AUC (its value, its interval, its mean, minimum or maximum over seeds)."""
    return any("auc" in part.lower() for part in re.split(r"[/\[\]]", path))


def main() -> int:
    out = {"correction": "references/auc-ties-correction-2026-11-29.md", "originals_at_commit": ORIGINALS_AT,
           "rule": "a tie between a positive and a negative counts one half (midranks), as scikit-learn's roc_auc_score",
           "records": {}}
    for prereg, (orig, rerun) in RECORDS.items():
        shown = subprocess.run(["git", "show", f"{ORIGINALS_AT}:{orig}"], cwd=REPO, capture_output=True, check=True)
        a = dict(leaves(json.loads(shown.stdout)))
        b = dict(leaves(json.loads((REPO / rerun).read_text())))
        # The 5G-Attacks record later gained `rank_range_of_windows` (a field added beside the ranks it records, every
        # existing figure unchanged); a field added after the correction is not one it compares.
        b = {k: v for k, v in b.items() if "rank_range_of_windows" not in k}
        if set(a) != set(b):
            raise SystemExit(f"{rerun}: the re-run's figures are not the original's: write nothing")
        other = [p for p in a if not is_auc(p) and a[p] != b[p]]
        if other:
            raise SystemExit(f"{rerun}: {len(other)} figures other than an AUC moved, first {other[0]}: write nothing")
        aucs = [p for p in a if is_auc(p)]
        moved = sorted((p for p in aucs if a[p] != b[p]), key=lambda p: -abs(b[p] - a[p]))
        out["records"][rerun] = {
            "preregistration": prereg, "original": orig, "figures": len(a), "auc_figures": len(aucs),
            "figures_other_than_an_auc_identical": True, "auc_figures_moved": len(moved),
            "largest_move": (b[moved[0]] - a[moved[0]]) if moved else 0.0,
            "moves": [{"path": p, "original": a[p], "corrected": b[p]} for p in moved]}
        print(f"{rerun}: {len(aucs)} AUC figures, {len(moved)} moved, largest "
              f"{out['records'][rerun]['largest_move']:+.4f}", flush=True)
    OUT.write_text(json.dumps(out, indent=1) + "\n")
    print("wrote", OUT.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
