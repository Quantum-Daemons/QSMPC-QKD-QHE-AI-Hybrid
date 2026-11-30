"""The medical encoder-head pre-registration's record, held to its own rules and to what the docs say of it (Round 86).

`references/medical-encoder-head-preregistration.md` was frozen on the owner's choice of 2026-11-30, and
`scripts/check_medical_encoder_head.py` refuses to run unless that file hashes to the SHA-256 it holds. This recomputes
every verdict in `docs/measurements/medical-encoder-head-2026-11-30.json` from the record's own figures by the
pre-registration's rules, so a verdict written by hand or by a changed script fails here, and holds the figures the docs
copy to the record.
"""

from __future__ import annotations

import hashlib
import json
import statistics
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
PREREG = "references/medical-encoder-head-preregistration.md"
SCRIPT = REPO / "scripts" / "check_medical_encoder_head.py"
RECORD = REPO / "docs" / "measurements" / "medical-encoder-head-2026-11-30.json"
SEEDS = ("1", "2", "3", "4", "5")
MARGIN = 0.044          # criterion 1: one standard error, fixed before any figure


def _record() -> dict:
    return json.loads(RECORD.read_text())


def _mean_test(arm: dict) -> float:
    return statistics.mean(arm["seeds"][s]["test_auc"] for s in SEEDS)


def test_the_record_was_written_under_the_frozen_preregistration() -> None:
    r = _record()
    assert r["preregistration"]["file"] == PREREG
    assert r["preregistration"]["sha256"] == hashlib.sha256((REPO / PREREG).read_bytes()).hexdigest()
    assert f'PREREG_SHA256 = "{r["preregistration"]["sha256"]}"' in SCRIPT.read_text()


def test_every_arm_gives_every_seeds_test_and_validation_auc() -> None:
    """"Whatever the outcome, the record gives every seed's test and validation AUC for every arm.\""""
    r = _record()
    for arm in ("control", "candidate", "reference_teacher_features"):
        assert sorted(r[arm]["seeds"]) == list(SEEDS), arm
        for s in SEEDS:
            seed = r[arm]["seeds"][s]
            assert 0.5 <= seed["val_auc"] <= 1 and 0.5 <= seed["test_auc"] <= 1, (arm, s)
        assert abs(r[arm]["mean_test_auc"] - _mean_test(r[arm])) < 1e-9, arm


def test_the_control_reproduces_its_record_before_anything_else() -> None:
    r = _record()
    c = r["control"]
    assert abs(c["seeds"][str(c["recorded_exported_seed"])]["test_auc"] - c["recorded_exported_test_auc"]) <= 1e-6


def test_criterion_1_follows_from_the_seeds() -> None:
    r = _record()
    threshold = _mean_test(r["control"]) + MARGIN
    assert abs(r["criteria"]["1_threshold"] - threshold) < 1e-9
    assert r["criteria"]["1_closer_to_the_teacher"] == (_mean_test(r["candidate"]) >= threshold)
    assert r["criteria"]["1_closer_to_the_teacher"] is False


def test_criterion_2_follows_from_the_seeds() -> None:
    r = _record()
    held = all(r["candidate"]["seeds"][s]["test_auc"] >= 0.60 and r["candidate"]["seeds"][s]["predicts_both_classes"]
               for s in SEEDS)
    assert r["criteria"]["2_no_collapse"] == held is True


def test_criterion_3_the_latent_fits_the_slots() -> None:
    r = _record()
    assert r["criteria"]["3_latent_fits_the_slots"] == (r["candidate"]["encoder"]["latent"] <= 4096) is True


def test_criterion_4_follows_from_thirty_runs_a_set() -> None:
    r = _record()
    sets = r["ckks"]["sets"]
    assert sorted(sets) == ["A2", "B"]
    for name, s in sets.items():
        assert s["runs"] == 30 and s["rows"] == 156, name
        assert (s["largest_logit_error"] <= 1e-3) == (s["runs_over_limit"] == 0), name
        assert r["criteria"]["4_fidelity_from_run_to_run"][name] == (
            s["runs_over_limit"] == 0 and s["decisions_changed_beyond_twice_the_error"] == 0), name


def test_criterion_5_follows_from_three_runs_a_set_in_a_fresh_worker() -> None:
    r = _record()
    b = r["browser"]
    assert b["budget"] == {"total_ms": 30000, "memory_bytes": 1.5e9} and b["threads"] == 1
    for name, s in b["sets"].items():
        runs = s["runs"]
        assert len(runs) == 3 and all(x["ok"] and x["rows"] == 156 for x in runs), name
        fits = all(x["total_ms"] <= b["budget"]["total_ms"] and x["memory_bytes"] <= b["budget"]["memory_bytes"]
                   for x in runs)
        assert r["criteria"]["5_fit_for_the_page"][name] == fits, name
        assert all(x["latent_max_abs_vs_python"] < 1e-5 for x in runs), name


def _sci(x: float) -> str:
    """A logit error as the docs write it, two figures: $`4.7 \\times 10^{-6}`$."""
    mantissa, exponent = f"{x:.1e}".split("e")
    return f"{mantissa} \\times 10^{{{int(exponent)}}}"


def test_the_docs_figures_are_the_records() -> None:
    r = _record()
    doc = (REPO / "docs" / "models-and-benchmarks.md").read_text()
    sets, runs = r["ckks"]["sets"], r["browser"]["sets"]
    slowest = {k: max(x["total_ms"] for x in v["runs"]) / 1000 for k, v in runs.items()}
    memory = {k: max(x["memory_bytes"] for x in v["runs"]) / 1e9 for k, v in runs.items()}
    figures = [
        f"{_mean_test(r['control']):.4f}", f"{_mean_test(r['candidate']):.4f}",
        f"{_mean_test(r['reference_teacher_features']):.4f}", f"{r['criteria']['1_threshold']:.4f}",
        *(f"{r['candidate']['seeds'][s]['test_auc']:.4f}" for s in SEEDS),
        _sci(sets["A2"]["largest_logit_error"]), _sci(sets["B"]["largest_logit_error"]),
        f"{slowest['A2']:.2f} s", f"{slowest['B']:.2f} s", f"{memory['A2']:.3f} GB", f"{memory['B']:.3f} GB",
    ]
    for f in figures:
        assert f in doc, f
