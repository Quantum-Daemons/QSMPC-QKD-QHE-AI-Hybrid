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


SAT = MEAS / "satellite-forecaster-square-student-2026-11-29.json"
NIDD = MEAS / "telecom-nidd-federated-square-2026-11-29.json"
GPU_CASES = {
    "satellite": ("references/satellite-forecaster-square-student-preregistration.md",
                  "scripts/check_satellite_forecaster_square_student.py", SAT),
    "nidd_federated": ("references/telecom-nidd-federated-square-preregistration.md",
                       "scripts/check_telecom_nidd_federated_square.py", NIDD),
}


@pytest.mark.parametrize("case", sorted(GPU_CASES))
def test_the_gpu_records_were_written_under_their_frozen_preregistrations(case: str) -> None:
    prereg, script, path = GPU_CASES[case]
    r = json.loads(path.read_text())
    assert r["preregistration"]["file"] == prereg
    assert r["preregistration"]["sha256"] == hashlib.sha256((REPO / prereg).read_bytes()).hexdigest()
    assert f'PREREG_SHA256 = "{r["preregistration"]["sha256"]}"' in (REPO / script).read_text()
    assert r["environment"]["device"] == "cuda"


def test_the_satellite_verdicts_follow_from_the_records_figures() -> None:
    r = json.loads(SAT.read_text())
    ctl, sq, c = r["control"], r["square"], r["criteria"]
    # The control is the published ridge: refitted to the bit, and its figures the student's record.
    assert ctl["largest_difference_from_the_published_weights"] <= 1e-9 and ctl["reproduces_the_published_record"]
    f05 = [sq["seeds"][s]["corrected_event_wise_f0_5"] for s in SEEDS]
    mae = [sq["seeds"][s]["forecast_mae_unlabelled_windows"] for s in SEEDS]
    assert c["1_events"] == (statistics.fmean(f05) >= ctl["corrected_event_wise_f0_5"])
    assert c["2_forecast"] == (statistics.fmean(mae) <= ctl["forecast_mae_unlabelled_windows"] + 0.01)
    assert sq["exported_seed"] == int(min(SEEDS, key=lambda s: (sq["seeds"][s]["validation_mse"], int(s))))
    sets = r["ckks"]["sets"]
    assert sorted(sets) == ["A2", "B"] and all(s["runs"] == 30 and s["rows"] == 8640 for s in sets.values())
    assert c["3_fidelity_from_run_to_run"] == all(s["runs_over_limit"] == 0 and s["flags_changed_beyond_twice_the_error"] == 0
                                                  for s in sets.values())
    if "browser" in r:
        ridge = r["browser"]["ridge"]["median_total_ms"]
        for name, s in r["browser"]["square"].items():
            meets = all(run["total_ms"] <= 3 * ridge and run["wasm_memory_bytes"] <= 1.5e9 for run in s["runs"])
            assert len(s["runs"]) == 3 and c["4_page"][name] == meets == s["criterion_4"]


def test_the_nidd_federation_verdicts_follow_from_the_records_figures() -> None:
    r = json.loads(NIDD.read_text())
    fed, c = r["federated"], r["criteria"]
    seeds = ("5", "6", "7", "8", "9")
    pooled_rec = json.loads((MEAS / "telecom-nidd-square-student-2026-11-28.json").read_text())
    pooled = [pooled_rec["arms"]["square"][s]["test"]["flamby_metric"] for s in seeds]
    assert r["pooled"]["seeds_test_flamby_metric"] == pooled          # the page's square network's record, not refitted
    test = [fed["seeds"][s]["test"]["flamby_metric"] for s in seeds]
    assert fed["mean_test_flamby_metric"] == pytest.approx(statistics.fmean(test), abs=1e-15)
    assert c["1_close_to_pooling"] == (statistics.fmean(test) >= statistics.fmean(pooled) - 0.005)
    alone = {st: statistics.fmean(a["seeds"][s]["test"]["flamby_metric"] for s in seeds) for st, a in r["alone"].items()}
    assert sorted(alone) == ["station_1", "station_2"]
    assert c["2_better_than_either_station_alone"] == all(statistics.fmean(test) > m for m in alone.values())
    masks = [fed["seeds"][s]["masks"] for s in seeds]
    assert all(m["messages"] == 60 for m in masks)                    # 30 rounds, weights and counts each round
    assert c["3_masks_hold"] == all(m["counts_exact"] and m["largest_contribution"] < m["ring_limit"]
                                    and m["largest_weight_sum_minus_float_sum"] <= 2 ** -20 for m in masks)
    assert fed["export_seed"] == int(max(seeds, key=lambda s: (fed["seeds"][s]["validation"]["flamby_metric"], -int(s))))
    for name, s in r["ckks"]["sets"].items():
        assert s["runs"] == 30 and s["rows"] == 2048
        assert c["4_fidelity_from_run_to_run"][name] == (s["runs_over_limit"] == 0
                                                         and s["decisions_changed_beyond_twice_the_error"] == 0)
    if "page" in r:
        replay = r["page"]["replay"]
        for name, s in r["page"]["browser"]["sets"].items():
            meets = replay["bitExact"] == replay["coordinates"] and all(run["total_ms"] <= 30_000 for run in s["runs"])
            assert len(s["runs"]) == 3 and c["5_fit_for_the_page"][name] == meets


def test_the_docs_copy_the_gpu_records() -> None:
    doc = " ".join((REPO / "docs" / "models-and-benchmarks.md").read_text().split())
    findings = " ".join((REPO / "docs" / "findings.md").read_text().split())
    s, n = json.loads(SAT.read_text()), json.loads(NIDD.read_text())
    assert f"(mean event F0.5 {s['square']['mean_corrected_event_wise_f0_5']:.4f})" in doc
    assert f"its mean forecast MAE is {s['square']['mean_forecast_mae_unlabelled_windows']:.4f}" in doc
    assert f"MAE {s['control']['forecast_mae_unlabelled_windows']:.4f} on the unlabelled windows" in doc
    assert f"against the page's ridge path's {s['browser']['ridge']['median_total_ms'] / 1000:.1f} s" in doc
    for name in ("A2", "B"):
        mant, exp = f"{s['ckks']['sets'][name]['largest_forecast_error']:.1e}".split("e")
        assert f"{mant} \\times 10^{{{int(exp)}}}" in doc
        mant, exp = f"{n['ckks']['sets'][name]['largest_logit_error']:.1e}".split("e")
        assert f"{mant} \\times 10^{{{int(exp)}}}" in doc
    assert f"over seeds 5 to 9 is {n['federated']['mean_test_flamby_metric']:.4f}" in doc
    assert f"pooled square network's {n['pooled']['mean_test_flamby_metric']:.4f}" in doc
    assert f"first station's own network ({n['alone']['station_1']['mean_test_flamby_metric']:.4f}" in doc
    replay = n["page"]["replay"]
    assert f"({replay['bitExact']:,} of {replay['coordinates']:,} coordinates)" in doc
    assert (f"MAE {s['square']['mean_forecast_mae_unlabelled_windows']:.4f} against "
            f"{s['control']['forecast_mae_unlabelled_windows']:.4f}") in findings
    assert (f"({n['federated']['mean_test_flamby_metric']:.4f} against {n['pooled']['mean_test_flamby_metric']:.4f})"
            in findings)


def test_the_docs_give_the_satellite_networks_validation_fit_beside_the_ridges() -> None:
    doc = " ".join((REPO / "docs" / "models-and-benchmarks.md").read_text().split())
    s = json.loads(SAT.read_text())
    best = [s["square"]["seeds"][k]["validation_mse"] for k in SEEDS]
    ridge = next(t["validation_mse"] for t in s["control"]["ridge_validation_table"]
                 if t["alpha"] == s["control"]["ridge_alpha"])
    assert f"is {min(best):.3f} to {max(best):.3f} over the seeds, against the ridge's {ridge:.4f}" in doc
    rose = [k for k in SEEDS if s["square"]["seeds"][k]["kept_epoch"] < len(s["square"]["seeds"][k]["validation_mse_by_epoch"])]
    kept = [s["square"]["seeds"][k]["kept_epoch"] for k in rose]
    assert len(rose) == 4 and f"in four of the five seeds the MSE rose again after its lowest epoch ({min(kept)} to {max(kept)})" in doc
