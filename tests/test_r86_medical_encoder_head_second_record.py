"""The medical encoder-head second pre-registration's record, held to its own rules (Round 86).

`references/medical-encoder-head-second-preregistration.md` was frozen on the owner's choice of 2026-11-30, and
`scripts/check_medical_encoder_head_second.py` refuses to run unless it hashes to the SHA-256 the script holds. This
recomputes every verdict in `docs/measurements/medical-encoder-head-second-2026-11-30.json` from the record's own
figures by the pre-registration's rules - the margin from Hanley and McNeil's formula, criterion 1(a) from the seeds,
1(b) by Holm's procedure from the recorded one-sided p-values, 2 from the floors, 4 and 5 from the runs, and the page's
choice - so a verdict written by hand or by a changed script fails here.
"""

from __future__ import annotations

import hashlib
import json
import math
import statistics
from pathlib import Path

import pytest

from qsh.models import metrics

REPO = Path(__file__).resolve().parents[1]
PREREG = "references/medical-encoder-head-second-preregistration.md"
SCRIPT = REPO / "scripts" / "check_medical_encoder_head_second.py"
RECORD = REPO / "docs" / "measurements" / "medical-encoder-head-second-2026-11-30.json"
SEEDS = ("1", "2", "3", "4", "5")
JUDGED = ("R1a", "R1b", "R2", "R3")
FLOOR, RANKME_FLOOR, ALPHA, LIMIT = 0.60, 4.0, 0.05, 1e-3

pytestmark = pytest.mark.skipif(not RECORD.exists(), reason="the second pre-registration's record is not written yet")


def _record() -> dict:
    return json.loads(RECORD.read_text())


def test_the_record_was_written_under_the_frozen_preregistration() -> None:
    r = _record()
    assert r["preregistration"]["file"] == PREREG
    assert r["preregistration"]["sha256"] == hashlib.sha256((REPO / PREREG).read_bytes()).hexdigest()
    assert f'PREREG_SHA256 = "{r["preregistration"]["sha256"]}"' in SCRIPT.read_text()
    assert r["c1b_judged"] is True                                   # the owner's choice before freezing
    assert r["judging_set"]["images"] == 104 and r["judging_set"]["malignant"] == 36


def test_the_margin_is_one_hanley_mcneil_standard_error_at_the_controls_mean() -> None:
    c = _record()["control"]
    a = statistics.mean(c["seeds"][s]["test_auc_judging"] for s in SEEDS)
    assert abs(c["mean_test_auc_judging"] - a) < 1e-9
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    m = math.sqrt((a * (1 - a) + 35 * (q1 - a * a) + 67 * (q2 - a * a)) / (36 * 68))
    assert abs(c["margin_hanley_mcneil"] - m) < 1e-12 and abs(c["threshold"] - (a + m)) < 1e-12
    assert abs(c["exported_test_auc_all_156"] - c["recorded_exported_test_auc_all_156"]) <= 1e-6


def test_every_arm_reports_every_seed() -> None:
    r = _record()
    for arm in (*JUDGED, "R2g"):
        seeds = r["arms"][arm]["seeds"]
        assert sorted(seeds) == list(SEEDS), arm
        for s in SEEDS:
            for k in ("val_auc", "test_auc_judging", "test_auc_all_156", "agrees_with_teacher_judging"):
                assert 0 <= seeds[s][k] <= 1, (arm, s, k)


def test_criterion_1_follows_from_the_seeds_and_holm() -> None:
    r = _record()
    thr = r["control"]["threshold"]
    pvals = {a: r["arms"][a]["paired_delong_vs_control"]["p_one_sided"] for a in JUDGED}
    holm = metrics.holm(pvals, ALPHA)
    for arm in JUDGED:
        a, c = r["arms"][arm], r["criteria"]["arms"][arm]
        mean = statistics.mean(a["seeds"][s]["test_auc_judging"] for s in SEEDS)
        assert abs(a["mean_test_auc_judging"] - mean) < 1e-9, arm
        assert c["1a_mean_at_least_the_threshold"] == (mean >= thr), arm
        assert c["1b_paired_delong_rejected_by_holm"] == holm["rejected"][arm], arm
        assert c["1_closer_to_the_teacher"] == (c["1a_mean_at_least_the_threshold"] and c["1b_paired_delong_rejected_by_holm"]), arm
        exported = max(SEEDS, key=lambda s: (a["seeds"][s]["val_auc"], -int(s)))
        assert a["exported_seed"] == int(exported), arm


def test_criterion_2_follows_from_the_floors() -> None:
    r = _record()
    for arm in JUDGED:
        a = r["arms"][arm]
        held = all(a["seeds"][s]["test_auc_judging"] >= FLOOR and a["seeds"][s]["predicts_both_classes"] for s in SEEDS)
        if arm in ("R2", "R3"):
            held = held and all(a["encoders"][s]["rankme"] >= RANKME_FLOOR for s in SEEDS)
        assert r["criteria"]["arms"][arm]["2_no_collapse"] == held, arm


def test_criteria_4_and_5_follow_from_the_runs_and_the_page_choice_from_the_rule() -> None:
    r = _record()
    if "ckks" not in r or "browser" not in r:
        pytest.skip("the CKKS and browser stages have not run yet")
    passing = []
    for arm in JUDGED:
        c = r["criteria"]["arms"][arm]
        for name, s in r["ckks"][arm].items():
            assert s["runs"] == 30 and s["rows"] == 156, (arm, name)
            assert c["4_fidelity_from_run_to_run"][name] == (s["runs_over_limit"] == 0
                                                              and s["decisions_changed_beyond_twice_the_error"] == 0)
            assert (s["largest_logit_error"] <= LIMIT) == (s["runs_over_limit"] == 0), (arm, name)
        b = r["browser"]["arms"][arm]
        for name, s in b["sets"].items():
            ok = all(x["total_ms"] <= 30000 and x["memory_bytes"] <= 1.5e9 and x["rows"] == 156 for x in s["runs"])
            assert c["5_fit_for_the_page"][name] == (ok and b["encoder_bytes"] <= 50_000_000), (arm, name)
        sets_ok = [n for n in c["4_fidelity_from_run_to_run"] if c["4_fidelity_from_run_to_run"][n] and c["5_fit_for_the_page"].get(n)]
        if c["1_closer_to_the_teacher"] and c["2_no_collapse"] and c["3_latent_fits_the_slots"] and sets_ok:
            passing.append((arm, r["arms"][arm]["mean_val_auc"], 0 if arm != "R2" else 1))
    passing.sort(key=lambda t: (-t[1], t[2]))
    assert r["page_choice"]["chosen"] == (passing[0][0] if passing else None)


def test_the_docs_figures_are_the_records() -> None:
    r = _record()
    doc = (REPO / "docs" / "models-and-benchmarks.md").read_text()
    c = r["control"]
    figures = [f"{c['mean_test_auc_judging']:.4f}", f"{c['margin_hanley_mcneil']:.4f}", f"{c['threshold']:.4f}",
               f"{r['teacher']['test_auc_judging']:.4f}"]
    for arm in (*JUDGED, "R2g"):
        a = r["arms"][arm]
        figures += [f"{a['mean_test_auc_judging']:.4f}", f"{a['mean_test_auc_all_156']:.4f}"]
    for arm in ("R1a", "R1b"):
        figures.append(f"{r['arms'][arm]['paired_delong_vs_control']['p_one_sided']:.4f}")
    figures.append(f"{r['arms']['R1b']['mean_val_auc']:.4f}")
    figures.append(f"{r['arms']['R1a']['mean_val_auc']:.4f}")
    for f in figures:
        assert f in doc, f
    assert r["page_choice"]["chosen"] == "R1b"
