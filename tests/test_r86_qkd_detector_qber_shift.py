"""P2 of batch 41: the shipped QKD-attack detector with only its QBER input moved to honest commercial levels.

The record `docs/measurements/telecom-qkd-detector-qber-shift.json` is re-derived from its own counts: every interval
and every decision is recomputed, and the graphs it names must be the pinned ones. Where the record's rows and the
published graphs are on this machine, the whole check is rerun and must give the same bytes.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("p2check", REPO / "scripts" / "qkd_detector_qber_shift_check.py")
p2 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = p2  # its helpers come from P1's script, whose dataclasses look the module up
_spec.loader.exec_module(p2)

RECORD = json.loads(p2.RECORD.read_text())


def test_the_record_names_the_frozen_preregistration_and_the_pinned_graphs() -> None:
    assert hashlib.sha256(p2.PREREG.read_bytes()).hexdigest() == p2.PREREG_SHA256 == RECORD["preregistration"]["sha256"]
    pins = json.loads((REPO / "models" / "hub_file_hashes.json").read_text())
    for key, sha in RECORD["graphs_sha256"].items():
        assert sha == pins[key]["files"]["onnx/model.onnx"], key
    assert RECORD["student_weights_agree_with_graph"] == 1.0
    assert RECORD["record"]["doi"] == "10.5281/zenodo.21792844"


def _m1_rows():
    for name, d in RECORD["decision_levels"].items():
        yield name, d["M1"], True
    for name, d in RECORD["descriptive"]["grid"].items():
        yield name, d, False
    for name, d in RECORD["descriptive"]["p1_per_setting_medians"].items():
        yield name, d["M1"], False


def test_every_interval_and_reading_follows_the_frozen_rule() -> None:
    for name, m1, _ in _m1_rows():
        for model, row in m1.items():
            assert sum(row["predicted"].values()) == row["n"] == 400, (name, model)
            assert row["read_as_normal"] == row["predicted"].get("normal", 0)
            lo, hi = p2.p1.clopper_pearson(row["read_as_normal"], row["n"], 0.95)
            assert row["interval_95"] == pytest.approx([lo, hi], abs=1e-12)
            assert row["reads_honest_as_attack"] == (row["fraction"] < 0.5 and hi < 0.5)


def test_the_decision_is_the_levels_read_as_attack() -> None:
    read = {m: [k for k, d in RECORD["decision_levels"].items() if d["M1"][m]["reads_honest_as_attack"]]
            for m in p2.MODELS}
    assert RECORD["decision"]["levels_read_as_attack"] == read
    assert RECORD["decision"]["H1_random_forest"] == ("holds" if read["telecom_ids.qml"] else "fails")
    assert RECORD["decision"]["H1s_student"] == ("holds" if read["telecom_ids.student"] else "fails")


def test_what_the_record_says() -> None:
    # Honest QBER of six commercial systems (0.0083 to 0.0457) did not move either model's reading of honest rows.
    assert RECORD["decision"]["H1_random_forest"] == "fails" and RECORD["decision"]["H1s_student"] == "fails"
    levels = sorted(d["level"] for d in RECORD["decision_levels"].values())
    assert 0.008 < levels[0] and levels[-1] < 0.05
    assert "no real telemetry for the detector" in RECORD["what"]


def _inputs_present() -> bool:
    data = Path(os.environ.get("QSH_DATA_ROOT", REPO / "data-full")) / "raw" / "irelandqci-qkd" / "PROVENANCE.json"
    graph = Path(os.environ.get("QSH_PUBLISHED_GRAPHS", REPO)) / "models" / "telecom_qml_ids" / "onnx" / "model.onnx"
    return data.exists() and graph.exists()


@pytest.mark.skipif(not _inputs_present(), reason="the IrelandQCI record or the published graphs are not on this machine")
def test_the_check_reproduces_the_record_byte_for_byte() -> None:
    assert p2.dump(p2.compute()) == p2.RECORD.read_text()
