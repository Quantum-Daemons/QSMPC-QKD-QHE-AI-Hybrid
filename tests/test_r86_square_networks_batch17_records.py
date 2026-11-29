"""Batch 17's two pre-registered square networks, held to their own rules and to what the docs say of them (Round 86).

`references/medical-wdbc-square-network-preregistration.md` and `references/telecom-qkd-square-student-preregistration.md`
were frozen on the owner's choice of 2026-11-29, and each script refuses to run unless its file hashes to the SHA-256 it
holds. This recomputes every verdict in the two records from the records' own figures by the pre-registrations' rules,
so a verdict written by hand or by a changed script fails here, and holds the figures the docs copy to the records.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MEAS = REPO / "docs" / "measurements"
SEEDS = ("1", "2", "3", "4", "5")
CASES = {
    "wdbc": ("references/medical-wdbc-square-network-preregistration.md", "scripts/check_medical_wdbc_square_network.py",
             MEAS / "medical-wdbc-square-network-2026-11-29.json"),
    "qkd": ("references/telecom-qkd-square-student-preregistration.md", "scripts/check_telecom_qkd_square_student.py",
            MEAS / "telecom-qkd-square-student-2026-11-29.json"),
}


def _record(case: str) -> dict:
    return json.loads(CASES[case][2].read_text())


def _chosen(losses: dict) -> float:
    """The penalty of the lowest validation loss, a tie to the larger penalty (the smaller C)."""
    return min((float(c) for c in losses), key=lambda c: (round(losses[_key(losses, c)], 12), c))


def _key(losses: dict, c: float) -> str:
    return next(k for k in losses if float(k) == c)


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_record_was_written_under_the_frozen_preregistration(case: str) -> None:
    prereg, script, _ = CASES[case]
    r = _record(case)
    assert r["preregistration"]["file"] == prereg
    assert r["preregistration"]["sha256"] == hashlib.sha256((REPO / prereg).read_bytes()).hexdigest()
    assert f'PREREG_SHA256 = "{r["preregistration"]["sha256"]}"' in (REPO / script).read_text()


@pytest.mark.parametrize("case", sorted(CASES))
def test_the_ckks_verdict_follows_from_thirty_runs_a_set(case: str) -> None:
    r = _record(case)
    assert sorted(r["ckks"]) == ["A2", "B"]
    for s in r["ckks"].values():
        assert s["runs"] == 30
        assert (s["largest_logit_error"] <= 1e-3) == (s["runs_over_limit"] == 0)
    key = "3_fidelity_from_run_to_run" if case == "wdbc" else "2_fidelity_from_run_to_run"
    assert r["criteria"][key] == all(s["runs_over_limit"] == 0 and s["decisions_changed_beyond_twice_the_error"] == 0
                                     for s in r["ckks"].values())


def test_the_wdbc_verdicts_follow_from_the_records_figures() -> None:
    r = _record("wdbc")
    ctl, sq, c = r["control"], r["square"], r["criteria"]
    assert float(ctl["chosen_C"]) == _chosen(ctl["validation_log_loss"])
    errors = [sq["seeds"][s]["held_out_errors"] for s in SEEDS]
    aucs = [sq["seeds"][s]["held_out_auc"] for s in SEEDS]
    assert sq["median_held_out_errors"] == statistics.median(errors)
    assert sq["mean_held_out_auc"] == pytest.approx(statistics.fmean(aucs), abs=1e-15)
    assert c["1_fewer_errors"] == (statistics.median(errors) < ctl["held_out_errors"])
    assert c["2_auc_at_least"] == (statistics.fmean(aucs) >= ctl["held_out_auc"])
    assert sq["exported_seed"] == int(min(SEEDS, key=lambda s: (sq["seeds"][s]["validation_log_loss"], int(s))))
    assert r["data"]["held_out_malignant"] == 39


def test_the_qkd_verdicts_follow_from_the_records_figures() -> None:
    r = _record("qkd")
    ctl, sq, c = r["control"], r["square"], r["criteria"]
    assert float(ctl["chosen_C"]) == _chosen(ctl["validation_soft_log_loss"])
    f1s = [sq["seeds"][s]["test_macro_f1"] for s in SEEDS]
    assert sq["mean_test_macro_f1"] == pytest.approx(statistics.fmean(f1s), abs=1e-15)
    assert c["1_decisions"] == (statistics.fmean(f1s) >= ctl["test_macro_f1"]
                                and all(sq["seeds"][s]["classes_predicted"] == 8 for s in SEEDS))
    assert c["3_one_row_path"].startswith("pending" if c["1_decisions"] else "not run")
    assert sq["exported_seed"] == int(min(SEEDS, key=lambda s: (sq["seeds"][s]["validation_soft_log_loss"], int(s))))
    # The control's recipe is the shipped student's: refitted at C = 10 it is that student's weights.
    assert r["shipped_recipe_refitted"]["max_abs_difference_from_the_shipped_weights"] <= 1e-9
    assert r["data"]["rows"] == 2400 and r["data"]["test_rows"] == 600 and len(r["data"]["classes"]) == 8


def test_the_docs_copy_the_records() -> None:
    doc = " ".join((REPO / "docs" / "models-and-benchmarks.md").read_text().split())   # line breaks as spaces
    findings = " ".join((REPO / "docs" / "findings.md").read_text().split())
    w, q = _record("wdbc"), _record("qkd")
    errs = ", ".join(str(w["square"]["seeds"][s]["held_out_errors"]) for s in SEEDS[:-1])
    assert f"makes {errs} and {w['square']['seeds']['5']['held_out_errors']} errors" in doc
    assert f"makes {w['control']['held_out_errors']} held-out errors at an AUC of {w['control']['held_out_auc']:.4f}" in doc
    assert f"its mean AUC is {w['square']['mean_held_out_auc']:.4f}" in doc
    errs = ", ".join(str(q["square"]["seeds"][s]["test_errors"]) for s in SEEDS[:-1])
    assert f"makes {errs} and {q['square']['seeds']['5']['test_errors']} errors" in doc
    assert f"a mean macro-F1 of {q['square']['mean_test_macro_f1']:.4f}" in doc
    assert f"macro-F1 {q['control']['test_macro_f1']:.4f}" in doc
    kept_cap = sum(q["square"]["seeds"][s]["kept_epoch"] == 500 for s in SEEDS)
    assert kept_cap == 3 and "three of the five" in doc
    for rec, text in ((w, doc), (q, doc)):
        for name in ("A2", "B"):
            mant, exp = f"{rec['ckks'][name]['largest_logit_error']:.1e}".split("e")
            assert f"{mant} \\times 10^{{{int(exp)}}}" in text
    assert (f"mean macro-F1 is {q['square']['mean_test_macro_f1']:.4f} against the linear student's "
            f"{q['control']['test_macro_f1']:.4f}") in findings
    assert f"lower mean AUC ({w['square']['mean_held_out_auc']:.4f} against {w['control']['held_out_auc']:.4f})" in findings
