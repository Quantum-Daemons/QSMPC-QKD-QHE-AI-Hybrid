"""Write the telecom page's file on C9: how many 5G-NIDD test flows repeat a training flow, and the figures without them.

C9 (`references/telecom-nidd-copies-preregistration.md`, run by `scripts/train/telecom_nidd_copies.py`, record
`docs/measurements/telecom-nidd-copies-2026-12-06.json`) failed its criterion 1, and on the owner's choice of 2026-12-06
the page's note under the 5G-NIDD figure now gives the share of copies and the copy-free figures, as the
pre-registration says it then should. Every figure the note shows is copied here from the record (definition A: a copy
among the fit flows), so that none is typed by hand.

    python scripts/export_telecom_nidd_copies.py           # writes web/public/data/telecom_nidd/copies.json
    python scripts/export_telecom_nidd_copies.py --check   # exits 1 if the file is not what the record gives
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "docs" / "measurements" / "telecom-nidd-copies-2026-12-06.json"
#: C9c (Round 86, batch 38; on the owner's choice of 2026-12-06 its figures join the caption): the same recipe
#: retrained after removing the copies before the split.
RESPLIT = REPO / "docs" / "measurements" / "telecom-nidd-dedup-resplit-2026-12-06.json"
PREREG = REPO / "references" / "telecom-nidd-copies-preregistration.md"
PAGE_FILE = REPO / "web" / "public" / "data" / "telecom_nidd" / "copies.json"
#: 5G-NIDD's credit, as the other 5G-NIDD figure files carry it (so it is not retyped here).
CREDIT_FROM = REPO / "web" / "public" / "data" / "telecom_nidd" / "clean_protocols.json"
NEARLY_ALL = 0.9   # a class whose share of copies is at least this is named as "nearly every flow a copy"


def page_file() -> dict:
    r = json.loads(RECORD.read_text())
    a = r["definitions"]["A_fit"]
    sq, ctrl = a["square"], a["control"]
    return {
        "_about": ("C9 on the telecom page (Round 86, batch 37): the 5G-NIDD test flows of protocol P2 that repeat a "
                   "training flow exactly, inputs and label, and the square network's and the linear student's figures "
                   "without them, as pre-registered. Written by scripts/export_telecom_nidd_copies.py from the record."),
        "record": str(RECORD.relative_to(REPO)),
        "preregistration": str(PREREG.relative_to(REPO)),
        "date": "2026-12-06",
        "definition": "a copy is a fit flow with the same 30 inputs (F30) and the same label",
        "test_flows": r["data"]["parts"]["test"],
        "with_copy": a["test_with_copy"],
        "share": a["share"],
        "copy_free_flows": a["copy_free_flows"],
        "nearly_every_flow_a_copy": sorted(c for c, v in a["per_class"].items() if v["share"] >= NEARLY_ALL),
        "square_all_flamby": sq["all"]["flamby_metric"],
        "square_copy_free_flamby": sq["copy_free"]["flamby_metric"],
        "square_copy_free_interval": [sq["copy_free_bootstrap"]["low"], sq["copy_free_bootstrap"]["high"]],
        "control_copy_free_flamby": ctrl["copy_free"]["flamby_metric"],
        "too_small_to_read": {c: sq["copy_free"]["support"][c] for c in sq["copy_free"]["classes_below_support_30"]},
        "criteria": {"1_holds": r["criteria"]["1_holds"], "2_same_reading": r["criteria"]["2_same_reading"]},
        "resplit": resplit(),
        "attribution": json.loads(CREDIT_FROM.read_text())["attribution"],
    }


def resplit() -> dict:
    r = json.loads(RESPLIT.read_text())
    sq = [a["test"]["flamby_metric"] for a in r["arms"]["square"].values()]
    return {"record": str(RESPLIT.relative_to(REPO)), "rows": r["data"]["removal"]["rows"],
            "rows_kept": r["data"]["removal"]["after_step_2"], "test_flows": r["data"]["parts"]["test"]["rows"],
            "seeds": len(sq), "square_min": min(sq), "square_max": max(sq), "square_mean": r["criteria"]["1_figures"]["square_mean"],
            "control": r["control"]["test"]["flamby_metric"]}


def main() -> int:
    text = json.dumps(page_file(), indent=1) + "\n"
    if "--check" in sys.argv[1:]:
        if not PAGE_FILE.exists() or PAGE_FILE.read_text() != text:
            print(f"{PAGE_FILE.relative_to(REPO)} is not what the record gives: run this script", file=sys.stderr)
            return 1
        return 0
    PAGE_FILE.write_text(text)
    print(f"wrote {PAGE_FILE.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
