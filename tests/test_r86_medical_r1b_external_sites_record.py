"""R1b on two unseen sites: the record, held to its pre-registration's rules (Round 86, batch 21).

`references/medical-r1b-external-sites-preregistration.md` was frozen on the owner's choice of 2026-11-30, and
`scripts/check_medical_r1b_external_sites.py` refuses to run unless it hashes to the SHA-256 the script holds. This
recomputes every verdict in `docs/measurements/medical-r1b-external-sites-2026-11-30.json` from the record's own figures
- E1 by Holm's procedure from the recorded one-sided p-values, each p from its DeLong z, E2 from the runs - checks the
data the pre-registration names (the complement of the pool's patients, no leakage at r 0.98), and requires the docs,
the registry note (the Hub card's text) and the page's card to state the record's figures.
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
PREREG = "references/medical-r1b-external-sites-preregistration.md"
SCRIPT = REPO / "scripts" / "check_medical_r1b_external_sites.py"
POOL_SCRIPT = REPO / "scripts" / "build_breast_ultrasound_pool.py"
RECORD = REPO / "docs" / "measurements" / "medical-r1b-external-sites-2026-11-30.json"
SECOND = REPO / "docs" / "measurements" / "medical-encoder-head-second-2026-11-30.json"
CARD = REPO / "web" / "src" / "components" / "EncoderSquareHeadCkks.tsx"
KEY = "medical_fl.encoder_square_head"
SITES, ARMS, SEEDS = ("busbra_odd", "breast"), ("whole", "crop"), (1, 2, 3, 4, 5)
EXPORTED, ALPHA, LIMIT, NEARDUP = 2, 0.05, 1e-3, 0.98


def _record() -> dict:
    return json.loads(RECORD.read_text())


def test_the_record_was_written_under_the_frozen_preregistration() -> None:
    r = _record()
    assert r["preregistration"]["file"] == PREREG and r["preregistration"]["committed_in"] == "a9a1131"
    assert r["preregistration"]["sha256"] == hashlib.sha256((REPO / PREREG).read_bytes()).hexdigest()
    assert f'PREREG_SHA256 = "{r["preregistration"]["sha256"]}"' in SCRIPT.read_text()


def test_the_scored_patients_are_the_pools_complement_and_none_is_near_a_pool_image() -> None:
    # The pool took BUS-BRA's patients at even 0-based positions of the sorted case numbers; this check the odd ones.
    assert "pool_cases = set(cases[0::2])" in POOL_SCRIPT.read_text()
    assert "held = set(cases[1::2])" in SCRIPT.read_text()
    d = _record()["data"]
    b, s = d["busbra_odd"], d["breast"]
    assert (b["images"], b["malignant"], b["patients"], b["pool_patients_not_scored"]) == (935, 313, 532, 532)
    assert (s["images"], s["malignant"], s["images_without_a_box_scored_whole"]) == (256, 98, 4)
    for site in SITES:
        assert d[site]["leakage_flagged"] == len(d[site]["leakage_flagged_indices"]) == 0, site
        assert d[site]["leakage_largest_r"] < NEARDUP, site


def test_the_guard_gave_back_the_second_records_breastmnist_aucs() -> None:
    g = _record()["score"]["guard_on_breastmnist"]
    second = json.loads(SECOND.read_text())
    assert g["recorded"] == second["arms"]["R1b"]["seeds"][str(EXPORTED)]["test_auc_all_156"]
    assert g["recorded_control"] == second["control"]["exported_test_auc_all_156"]
    assert abs(g["r1b_seed2_test_auc_all_156"] - g["recorded"]) <= 2e-3
    assert abs(g["control_test_auc_all_156"] - g["recorded_control"]) <= 1e-6


def test_every_site_and_arm_reports_every_model_and_the_seed_summary_follows() -> None:
    s = _record()["score"]["sites"]
    for site in SITES:
        for arm in ARMS:
            a = s[site][arm]
            names = {f"R1b seed {k}" for k in SEEDS} | {"control (seed 2)", "medical_fl.square_student", "medical_fl.resnet18 (fp32)"}
            assert set(a["figures"]) == names, (site, arm)
            for f in a["figures"].values():
                assert 0 <= f["auc"] <= 1 and f["auc_ci95"][0] <= f["auc"] <= f["auc_ci95"][1], (site, arm)
            seeds = [a["figures"][f"R1b seed {k}"]["auc"] for k in SEEDS]
            summary = a["r1b_five_seeds_auc"]
            assert abs(summary["mean"] - statistics.mean(seeds)) < 1e-12 and summary["min"] == min(seeds) and summary["max"] == max(seeds)


def test_e1_follows_from_each_delong_test_and_holm_over_the_two_sites() -> None:
    r = _record()["score"]
    pvals = {}
    for site in SITES:
        for arm in ARMS:
            a = r["sites"][site][arm]
            dl = a["paired_delong_r1b_vs_control"]
            assert abs(dl["auc_a"] - a["figures"][f"R1b seed {EXPORTED}"]["auc"]) < 1e-12, (site, arm)
            assert abs(dl["auc_b"] - a["figures"]["control (seed 2)"]["auc"]) < 1e-12, (site, arm)
            assert abs(dl["difference"] - (dl["auc_a"] - dl["auc_b"])) < 1e-12 and abs(dl["z"] - dl["difference"] / dl["se"]) < 1e-9
            assert abs(dl["p_one_sided"] - 0.5 * math.erfc(dl["z"] / math.sqrt(2))) < 1e-9, (site, arm)
        pvals[site] = r["sites"][site]["whole"]["paired_delong_r1b_vs_control"]["p_one_sided"]
    holm = metrics.holm(pvals, ALPHA)
    assert r["criteria"]["E1_alpha"] == ALPHA
    for site in SITES:
        c = r["criteria"]["E1"][site]
        assert c["p_one_sided"] == pvals[site]
        assert c["rejected_by_holm"] == c["r1b_carries_better_than_the_control"] == holm["rejected"][site], site
    assert r["criteria"]["E1"]["busbra_odd"]["rejected_by_holm"] is True
    assert r["criteria"]["E1"]["breast"]["rejected_by_holm"] is False


def test_e2_follows_from_the_runs() -> None:
    c = _record()["ckks"]
    assert c["limit"] == LIMIT
    images = {site: _record()["data"][site]["images"] for site in SITES}
    held = True
    for site in SITES:
        for name in ("A2", "B"):
            s = c["sets"][site][name]
            assert s["runs"] == 30 and s["rows"] == images[site], (site, name)
            assert (s["largest_logit_error"] <= LIMIT) == (s["runs_over_limit"] == 0), (site, name)
            held = held and s["runs_over_limit"] == 0 and s["decisions_changed_beyond_twice_the_error"] == 0
    assert c["E2_holds"] == held is True


def test_the_control_is_the_pages_square_student() -> None:
    r = _record()
    for site in SITES:
        for arm in ARMS:
            d = r["descriptive_after_the_record"]["control_vs_page_square_student"][f"{site}_{arm}"]
            assert d["largest_logit_difference"] < 1e-5 and d["argmax_differs"] == 0, (site, arm)
            f = r["score"]["sites"][site][arm]["figures"]
            assert abs(f["control (seed 2)"]["auc"] - f["medical_fl.square_student"]["auc"]) < 1e-4, (site, arm)


def _stated() -> list[str]:
    r = _record()
    s = r["score"]["sites"]
    figures = []
    for site in SITES:
        w = s[site]["whole"]["figures"]
        figures += [f"{w[f'R1b seed {EXPORTED}']['auc']:.3f}", f"{w['control (seed 2)']['auc']:.3f}"]
    figures.append(f"{r['score']['criteria']['E1']['busbra_odd']['p_one_sided']:.4f}")
    return figures


def test_the_docs_the_registry_note_and_the_page_state_the_records_figures() -> None:
    from qsh.models import registry

    r = _record()
    doc = (REPO / "docs" / "models-and-benchmarks.md").read_text()
    note = registry.get(KEY).notes
    card = CARD.read_text()
    for f in _stated():
        assert f in note, f"the registry note (the Hub card's text) lacks {f}"
        assert f in card, f"the page's card lacks {f}"
        assert f in doc, f"docs/models-and-benchmarks.md lacks {f}"
    for name in ("A2", "B"):
        worst = max(r["ckks"]["sets"][site][name]["largest_logit_error"] for site in SITES)
        assert f"{worst:.1e}".replace("e-0", "e-") in card, name
    assert PREREG in note and "medical-r1b-external-sites-2026-11-30.json" in card
    assert "does not carry to a site it never saw" in note and "does not carry to a site it never saw" in card
    readme = (REPO / "models" / "medical_breastmnist_encoder_square_head" / "README.md").read_text()
    assert note in readme, "the Hub card was not regenerated from the registry note"
