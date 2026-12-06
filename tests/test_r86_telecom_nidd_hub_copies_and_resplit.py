"""C9b and C9c, run as pre-registered (Round 86, batch 38; the owner's choices of 2026-12-06).

C9b (`references/telecom-nidd-hub-copies-preregistration.md`, record `docs/measurements/telecom-nidd-hub-copies-2026-12-06.json`)
counts the Hub's 5G-NIDD models' test rows that repeat a training row and scores the models without them. C9c
(`references/telecom-nidd-dedup-resplit-preregistration.md`, record `docs/measurements/telecom-nidd-dedup-resplit-2026-12-06.json`)
retrains the square network and its control after removing copies before the split. Held here, without the data the
runs read: each record names its frozen text, its counts add up, its criteria follow from its own figures, and C9b's
all-test figures are the models' records.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HUB_PREREG = REPO / "references" / "telecom-nidd-hub-copies-preregistration.md"
HUB_RECORD = REPO / "docs" / "measurements" / "telecom-nidd-hub-copies-2026-12-06.json"
HUB_SCRIPT = REPO / "scripts" / "train" / "telecom_nidd_hub_copies.py"
RS_PREREG = REPO / "references" / "telecom-nidd-dedup-resplit-preregistration.md"
RS_RECORD = REPO / "docs" / "measurements" / "telecom-nidd-dedup-resplit-2026-12-06.json"
RS_SCRIPT = REPO / "scripts" / "train" / "telecom_nidd_dedup_resplit.py"


def test_each_record_names_its_frozen_text() -> None:
    for prereg, record, script in ((HUB_PREREG, HUB_RECORD, HUB_SCRIPT), (RS_PREREG, RS_RECORD, RS_SCRIPT)):
        frozen = hashlib.sha256(prereg.read_bytes()).hexdigest()
        assert json.loads(record.read_text())["preregistration"]["sha256"] == frozen, record.name
        assert f'PREREG_SHA256 = "{frozen}"' in script.read_text(), script.name


def test_c9b_reproduces_the_published_figures_and_counts_add_up() -> None:
    r = json.loads(HUB_RECORD.read_text())
    metrics = json.loads((REPO / "models" / "metrics.json").read_text())
    want = {"telecom_ids.nidd": metrics["telecom_ids.nidd"]["macro_f1"],
            "telecom_ids.nidd_federated": metrics["telecom_ids.nidd_federated"]["flamby_macro_f1"]}
    n_test = r["data"]["test"]
    for key, m in r["models"].items():
        assert m["reproduces_its_record"] is True and m["all_test_figure"] == want[key] == m["recorded"], key
        for name in ("A_fit", "B_fit_or_validation"):
            d = m[name]
            assert d["test_with_copy"] + d["copy_free_rows"] == n_test, (key, name)
            assert sum(v["with_copy"] for v in d["per_class"].values()) == d["test_with_copy"], (key, name)
            assert sum(v["with_copy"] for v in d["per_station"].values()) == d["test_with_copy"], (key, name)
            assert d["copy_free"]["classes_below_support_30"] == sorted(
                c for c, s in d["copy_free"]["support"].items() if s < 30), (key, name)
        a = m["A_fit"]
        holds = a["copy_free"]["figure"] >= a["all"]["figure"] - 0.01 and a["copy_free"]["macro_f1"] >= 0.90
        assert m["criterion"]["holds"] is holds, key
    # The classifier has no validation part, so its two definitions are the same set.
    gbm = r["models"]["telecom_ids.nidd"]
    assert gbm["A_fit"]["test_with_copy"] == gbm["B_fit_or_validation"]["test_with_copy"]
    assert gbm["vector_only_as_recorded_2026_11_09"]["recorded"] == gbm["vector_only_as_recorded_2026_11_09"]["recomputed"]


def test_c9c_removes_copies_before_the_split_and_its_criteria_follow() -> None:
    r = json.loads(RS_RECORD.read_text())
    d = r["data"]
    rm = d["removal"]
    assert rm["rows"] - rm["removed_step_1"] == rm["after_step_1"]
    assert rm["after_step_1"] - rm["removed_step_2"] == rm["after_step_2"]
    assert sum(p["rows"] for p in d["parts"].values()) == rm["after_step_2"]
    assert d["test_rows_repeating_a_learnt_row"] == 0
    sq = [a["test"]["flamby_metric"] for a in r["arms"]["square"].values()]
    assert sorted(r["arms"]["square"]) == ["5", "6", "7", "8", "9"]
    c1 = sum(sq) / len(sq) >= r["control"]["test"]["flamby_metric"] + 0.010
    support = d["parts"]["test"]["per_class"]
    c2 = all(a["test"]["macro_f1"] >= 0.80 and all(f > 0 for c, f in a["test_class_f1"].items() if support.get(c, 0) >= 30)
             for a in r["arms"]["square"].values())
    assert r["criteria"]["1_same_reading"] is c1 and r["criteria"]["2_no_collapse"] is c2
    assert r["classes_below_support_30"] == sorted(c for c, n in support.items() if 0 < n < 30)


def test_the_registry_notes_state_c9b_s_figures() -> None:
    """On the owner's choice of 2026-12-06 both models' notes (their Hub cards and the page's Models section) give the
    share of copies and the copy-free figure; every number is the record's."""
    import sys
    sys.path.insert(0, str(REPO / "src"))
    from qsh.models import registry
    r = json.loads(HUB_RECORD.read_text())
    for key, m in r["models"].items():
        a = m["A_fit"]
        notes = registry.get(key).notes
        assert f"{a['test_with_copy']:,} of the {r['data']['test']:,} test rows ({100 * a['share']:.1f} percent)" in notes, key
        assert (f"is {a['copy_free']['figure']:.4f} (95 percent interval {a['copy_free_bootstrap']['low']:.4f} to "
                f"{a['copy_free_bootstrap']['high']:.4f}) against {a['all']['figure']:.4f}") in notes, key
