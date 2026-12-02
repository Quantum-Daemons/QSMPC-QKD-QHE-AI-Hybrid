"""The int8 ResNet-18 the medical page loads has a recorded test AUC, held to its pins and its fp32 twin (Round 86).

`scripts/measure_resnet18_int8_auc.py` scored both pinned graphs of `medical_fl.resnet18` on BreastMNIST's test split on
2026-12-02 (`docs/measurements/medical-resnet18-int8-auc-2026-12-02.json`): until then the card's 0.9147 was the fp32
model's and only the int8 graph's argmax agreement was recorded. Held here, without the graphs or the data:

1. the record scored the files `models/hub_file_hashes.json` pins, at its revision;
2. the fp32 graph gives back the registry's AUC within one pair of a positive and a negative image (a tie the export's
   1.5e-5 error can break), so the record measured the same model the card describes;
3. the two graphs agree on every decision, and the models document quotes the record's two AUCs as they are.
"""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "docs" / "measurements" / "medical-resnet18-int8-auc-2026-12-02.json"


def test_the_record_scored_the_pinned_graphs() -> None:
    rec = json.loads(RECORD.read_text(encoding="utf-8"))
    pins = json.loads((REPO / "models" / "hub_file_hashes.json").read_text(encoding="utf-8"))["medical_fl.resnet18"]
    assert rec["hf_revision"] == pins["revision"]
    for name in ("fp32", "int8"):
        g = rec["graphs"][name]
        assert g["sha256"] == pins["files"][g["file"]], name


def test_the_fp32_graph_is_the_registry_model_within_one_pair() -> None:
    rec = json.loads(RECORD.read_text(encoding="utf-8"))
    registry = json.loads((REPO / "models" / "metrics.json").read_text(encoding="utf-8"))["medical_fl.resnet18"]["auc"]
    gap = rec["fp32_against_the_registry"]
    assert rec["registry_auc"] == registry
    assert abs(rec["graphs"]["fp32"]["auc"] - registry) <= gap["one_pair"]
    assert rec["n"] == 156 and rec["argmax_agreement"] == 1.0


def test_the_models_document_quotes_the_record() -> None:
    rec = json.loads(RECORD.read_text(encoding="utf-8"))
    doc = " ".join((REPO / "docs" / "models-and-benchmarks.md").read_text(encoding="utf-8").split())
    for name in ("int8", "fp32"):
        assert f"{rec['graphs'][name]['auc']:.6f}" in doc, name
    assert "medical-resnet18-int8-auc-2026-12-02.json" in doc
