"""C9, run as pre-registered: the 5G-NIDD test flows that repeat a training flow, and the figures without them.

`references/telecom-nidd-copies-preregistration.md` was committed (a28d6f3c) before anything was counted and is frozen
at its SHA-256 in `scripts/train/telecom_nidd_copies.py`; the record is
`docs/measurements/telecom-nidd-copies-2026-12-06.json`. Held here, without the data the run read: the record names the
frozen text, its all-test figures are the two models' own records (the script stops otherwise), its counts add up, the
classes too small to read are named, and its two criteria follow from its own figures as the pre-registration states.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PREREG = REPO / "references" / "telecom-nidd-copies-preregistration.md"
RECORD = REPO / "docs" / "measurements" / "telecom-nidd-copies-2026-12-06.json"
SQUARE = REPO / "docs" / "measurements" / "telecom-nidd-square-student-2026-11-28.json"
RERUN = REPO / "docs" / "measurements" / "telecom-nidd-clean-protocols-2026-11-27.json"
SCRIPT = REPO / "scripts" / "train" / "telecom_nidd_copies.py"


def _record() -> dict:
    return json.loads(RECORD.read_text())


def test_the_record_names_the_frozen_text() -> None:
    frozen = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    assert _record()["preregistration"]["sha256"] == frozen
    assert f'PREREG_SHA256 = "{frozen}"' in SCRIPT.read_text()


def test_the_all_test_figures_are_the_models_own_records() -> None:
    r, sq, rerun = _record(), json.loads(SQUARE.read_text()), json.loads(RERUN.read_text())
    seed = str(sq["export_seed"])
    want_sq = sq["arms"]["square"][seed]["float64"]["test"]
    want_ctrl = rerun["student"]["F30/P2"]["test"]
    for d in r["definitions"].values():
        assert d["square"]["all"]["flamby_metric"] == want_sq["flamby_metric"]
        assert d["square"]["all"]["macro_f1"] == want_sq["macro_f1"]
        assert d["control"]["all"]["flamby_metric"] == want_ctrl["flamby_metric"]
        assert d["control"]["all"]["macro_f1"] == want_ctrl["macro_f1"]


def test_the_counts_add_up() -> None:
    r = _record()
    n_test = r["data"]["parts"]["test"]
    for name, d in r["definitions"].items():
        assert d["test_with_copy"] + d["copy_free_flows"] == n_test, name
        assert sum(v["with_copy"] for v in d["per_class"].values()) == d["test_with_copy"], name
        assert sum(v["of"] for v in d["per_class"].values()) == n_test, name
        assert sum(v["with_copy"] for v in d["per_station"].values()) == d["test_with_copy"], name
        assert sum(d["square"]["copy_free"]["support"].values()) == d["copy_free_flows"], name
        for c, v in d["per_class"].items():
            assert d["square"]["copy_free"]["support"].get(c, 0) == v["of"] - v["with_copy"], (name, c)
        assert d["distinct_vectors_with_copy"] <= r["distinct_test_vectors"] <= n_test
    # Definition B adds the validation part to the pool, so it can only find more copies.
    assert r["definitions"]["B_fit_or_validation"]["test_with_copy"] >= r["definitions"]["A_fit"]["test_with_copy"]


def test_the_classes_too_small_to_read_are_named() -> None:
    for d in _record()["definitions"].values():
        for m in ("square", "control"):
            cf = d[m]["copy_free"]
            assert cf["classes_below_support_30"] == sorted(c for c, s in cf["support"].items() if s < 30)
            assert bool(cf["note"]) == bool(cf["classes_below_support_30"])


def test_the_criteria_follow_from_the_figures() -> None:
    r = _record()
    a = r["definitions"]["A_fit"]
    sq_all, sq_free = a["square"]["all"]["flamby_metric"], a["square"]["copy_free"]["flamby_metric"]
    c1 = sq_free >= sq_all - 0.01 and a["square"]["copy_free"]["macro_f1"] >= 0.90
    c2 = sq_free >= a["control"]["copy_free"]["flamby_metric"] + 0.010
    assert r["criteria"]["1_holds"] is c1
    assert r["criteria"]["2_same_reading"] is c2
    text = SCRIPT.read_text()
    assert "HOLD, FLOOR, OVER_CONTROL = 0.01, 0.90, 0.010" in text
    assert "SMALL_SUPPORT = 30" in text


def test_the_preregistration_fixes_the_same_margins() -> None:
    text = " ".join(PREREG.read_text().split())
    assert "at least its all-test figure minus 0.01" in text
    assert "copy-free macro-F1 is at least 0.90" in text
    assert "at least the linear student's plus 0.010" in text
    assert "support is below 30" in text


PAGE_FILE = REPO / "web" / "public" / "data" / "telecom_nidd" / "copies.json"
NOTE = REPO / "web" / "src" / "components" / "NiddSquareNote.tsx"
COMPUTE = REPO / "web" / "src" / "lib" / "clientCompute.ts"


def test_the_page_file_is_what_the_record_gives() -> None:
    """Criterion 1 failed, so on the owner's choice of 2026-12-06 the page shows the copy-free figure; its file is the
    exporter's output from the record, byte for byte."""
    import subprocess
    import sys
    r = subprocess.run([sys.executable, str(REPO / "scripts" / "export_telecom_nidd_copies.py"), "--check"],
                       cwd=REPO, capture_output=True, text=True)
    assert r.returncode == 0, r.stderr
    page, rec = json.loads(PAGE_FILE.read_text()), _record()
    assert page["record"] == str(RECORD.relative_to(REPO))
    assert page["share"] == rec["definitions"]["A_fit"]["share"]
    assert page["criteria"] == {"1_holds": rec["criteria"]["1_holds"], "2_same_reading": rec["criteria"]["2_same_reading"]}


def test_the_note_reads_every_figure_from_the_file() -> None:
    note = NOTE.read_text()
    for field in ("c.share", "c.with_copy", "c.test_flows", "c.nearly_every_flow_a_copy", "c.copy_free_flows",
                  "c.square_copy_free_flamby", "c.square_copy_free_interval[0]", "c.square_copy_free_interval[1]",
                  "c.square_all_flamby", "c.control_copy_free_flamby", "c.too_small_to_read", "c.record"):
        assert field in note, field
    # No figure of the record is typed into the note by hand.
    for typed in ("68.4", "0.9330", "0.8427", "95,824", "44,350"):
        assert typed not in note, typed
    compute = COMPUTE.read_text()
    assert "loadTelecomCopies()" in compute and "copies };" in compute
