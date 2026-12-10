"""P1 of batch 41: false alarms of a QBER monitor on honest IrelandQCI rows, checked against its frozen rules.

The record `docs/measurements/irelandqci-honest-false-alarms.json` is re-derived here from its own counts: every
interval, every p-value and every decision is recomputed and compared, so an edit to one number shows. Where the
record's rows are on this machine, the whole check is rerun and must give the same bytes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest
from scipy.stats import binomtest, fisher_exact

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("p1check", REPO / "scripts" / "qkd_honest_false_alarm_check.py")
p1 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = p1  # its dataclasses look the module up
_spec.loader.exec_module(p1)

RECORD = json.loads(p1.RECORD.read_text())


def test_the_record_names_the_frozen_preregistration() -> None:
    on_disk = hashlib.sha256(p1.PREREG.read_bytes()).hexdigest()
    assert on_disk == p1.PREREG_SHA256 == RECORD["preregistration"]["sha256"]
    assert RECORD["record"]["doi"] == "10.5281/zenodo.21792844"
    assert RECORD["record"]["licence"] == "CC BY 4.0"


def _each_test(analysis: dict):
    for fam, res in analysis.items():
        yield fam, "T0", res["T0"]
        for cond, t in res["shifted"].items():
            yield fam, f"{cond}/T1", t["T1"]
            yield fam, f"{cond}/T2", t["T2"]


@pytest.mark.parametrize("which", ["primary", "secondary"])
def test_counts_rates_and_intervals_agree(which: str) -> None:
    for fam, name, t in _each_test(RECORD[which]):
        assert t["n"] == sum(c["n"] for c in t["per_setting"].values()), (fam, name)
        assert t["k"] == sum(c["k"] for c in t["per_setting"].values()), (fam, name)
        assert t["testable"] == (t["n"] > 0)
        if t["testable"]:
            assert t["rate"] == t["k"] / t["n"]
            lo, hi = p1.clopper_pearson(t["k"], t["n"], p1.REPORT_CONFIDENCE)
            assert t["interval_95"] == pytest.approx([lo, hi], abs=1e-12)
            assert t["interval_95_contains_alpha"] == (lo <= p1.ALPHA <= hi)


@pytest.mark.parametrize("which", ["primary", "secondary"])
def test_p_values_and_decisions_follow_the_frozen_rules(which: str) -> None:
    level = 0.05 / 15
    assert RECORD["rules"]["level_per_test"] == level
    for fam, res in RECORD[which].items():
        t0 = res["T0"]
        for cond, t in res["shifted"].items():
            t1, t2 = t["T1"], t["T2"]
            p = fisher_exact([[t1["k"], t1["n"] - t1["k"]], [t0["k"], t0["n"] - t0["k"]]], alternative="greater")[1]
            assert t1["p_above_T0"] == pytest.approx(p, rel=1e-9), (fam, cond)
            assert t1["raises"] == (p < level)
            b, c = t2["discordant"]["calibration_monitor_only"], t2["discordant"]["recalibrated_only"]
            assert t2["k_with_calibration_monitor"] - b + c == t2["k"]
            pm = binomtest(b, b + c, 0.5, alternative="greater").pvalue if b + c else 1.0
            assert t2["p_mcnemar_fewer"] == pytest.approx(pm, rel=1e-9)
            p2 = fisher_exact([[t2["k"], t2["n"] - t2["k"]], [t0["k"], t0["n"] - t0["k"]]], alternative="greater")[1]
            assert t2["p_above_T0"] == pytest.approx(p2, rel=1e-9)
            assert t2["restored"] == (pm < level and p2 >= level)
    key = "decision" if which == "primary" else "decision_secondary_reported_only"
    assert p1.decide(RECORD[which]) == RECORD[key]


def test_what_the_record_says_and_does_not_say() -> None:
    d = RECORD["decision"]
    assert d["H1"] == "holds" and d["H2"] == "holds"
    # Only injected classical light moved the monitor; the attenuation transients did not reach the level.
    assert all(c.startswith(("B0/injected_", "B50/injected_")) for c in d["raising"])
    assert "B0/injected_3dbm" not in d["raising"]
    assert not any(t["T1"]["raises"] for t in RECORD["primary"]["A"]["shifted"].values())
    assert "no attack data" in RECORD["what"]


def _data_present() -> bool:
    root = Path(os.environ.get("QSH_DATA_ROOT", REPO / "data-full"))
    return (root / "raw" / "irelandqci-qkd" / "PROVENANCE.json").exists()


@pytest.mark.skipif(not _data_present(), reason="the IrelandQCI record is not on this machine")
def test_the_check_reproduces_the_record_byte_for_byte() -> None:
    assert p1.dump(p1.compute()) == p1.RECORD.read_text()
