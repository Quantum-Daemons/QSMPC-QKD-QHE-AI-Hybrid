"""The medical page's BreastMNIST benchmark card: MedMNIST v2's Table 3 as printed, beside this page's recorded models.

Round 86, batch 24 (the owner's choice of 2026-12-03: 2D figures from published, licensed numbers). Held here: the
table's seven rows and their source (the article under CC BY 4.0, the evaluator's code at its commit); its ResNet-18
(28) row is the baseline the registry already cites; each student's accuracy is pinned to the evaluation sample the
registry pins, by SHA-256, and equals that file's when the published files are on this machine (QSH_PUBLISHED_GRAPHS);
the card reads the registry for the rest and draws no ranking; Results (JSON) classifies its export.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "web" / "public" / "data" / "medical" / "medmnist_v2_breastmnist.json"
CARD = REPO / "web" / "src" / "components" / "MedBreastMnistBenchmarkCard.tsx"
LOCAL_DIRS = {"medical_fl.student": "medical_breastmnist_student", "medical_fl.square_student": "medical_breastmnist_square_student",
              "medical_fl.encoder_square_head": "medical_breastmnist_encoder_square_head"}


def _registry() -> dict[str, dict]:
    out: dict[str, dict] = {}

    def walk(x):
        if isinstance(x, dict):
            if isinstance(x.get("key"), str) and x["key"].startswith("medical_fl."):
                out[x["key"]] = x
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(json.loads((REPO / "web" / "src" / "lib" / "config.defaults.json").read_text()))
    return out


def test_the_table_and_its_source() -> None:
    d = json.loads(DATA.read_text(encoding="ascii"))
    assert [r["method"] for r in d["rows"]] == ["ResNet-18 (28)", "ResNet-18 (224)", "ResNet-50 (28)", "ResNet-50 (224)", "auto-sklearn",
                                                 "AutoKeras", "Google AutoML Vision"]
    assert all(0.5 < r["AUC"] < 1 and 0.5 < r["ACC"] < 1 for r in d["rows"])
    s = d["source"]
    assert s["licence"] == "CC BY 4.0" and s["doi"] == "https://doi.org/10.1038/s41597-022-01721-8" and s["table"] == "Table 3, BreastMNIST"
    assert re.fullmatch(r"[0-9a-f]{40}", s["metrics_code"]["commit"]) and s["metrics_code"]["licence"] == "Apache-2.0"
    assert "> 0.5" in s["metrics_code"]["acc"] and "roc_auc_score" in s["metrics_code"]["auc"]


def test_the_resnet18_row_is_the_registry_s_baseline() -> None:
    row = json.loads(DATA.read_text())["rows"][0]
    assert _registry()["medical_fl.resnet18"]["metric"]["baseline"] == row["AUC"] == 0.901


def test_each_student_accuracy_is_pinned_to_the_registry_s_evaluation_sample() -> None:
    models = json.loads(DATA.read_text())["this_page_accuracy"]["models"]
    reg = _registry()
    assert set(models) == set(LOCAL_DIRS)
    for key, m in models.items():
        assert m["eval_sample_sha256"] == reg[key]["file_sha256"]["eval_sample.json"], key
        assert m["hf_revision"] == reg[key]["hf_revision"] and m["hf_repo_id"] == reg[key]["hf_repo_id"], key
    # The samples are tracked, so this tree's copy is read first: the published checkout holds main's, and a branch that
    # corrects a sample's text (the Hub review of 2026-12-05) pins the new file before main has it.
    root = os.environ.get("QSH_PUBLISHED_GRAPHS")
    if not all((REPO / "models" / d / "eval_sample.json").exists() for d in LOCAL_DIRS.values()) and not root:
        if os.environ.get("QSH_REQUIRE_PUBLISHED_GRAPHS") == "1":
            pytest.fail("QSH_REQUIRE_PUBLISHED_GRAPHS=1 and QSH_PUBLISHED_GRAPHS is not set")
        pytest.skip("the published evaluation samples are not on this machine (QSH_PUBLISHED_GRAPHS); the pins were checked")
    for key, m in models.items():
        here = REPO / "models" / LOCAL_DIRS[key] / "eval_sample.json"
        raw = (here if here.exists() else Path(root) / "models" / LOCAL_DIRS[key] / "eval_sample.json").read_bytes()
        assert hashlib.sha256(raw).hexdigest() == m["eval_sample_sha256"], key
        assert round(json.loads(raw)["expected"]["accuracy"], 6) == m["accuracy"], key


def test_the_card_reads_the_registry_and_ranks_nothing() -> None:
    card = CARD.read_text(encoding="utf-8")
    for key in ("medical_fl.resnet18", "medical_fl.resnet50", "medical_fl.student", "medical_fl.square_student", "medical_fl.encoder_square_head"):
        assert f'"{key}"' in card
    assert not re.search(r"\b0\.[789][0-9]{3,}\b", card), "the card writes a model's figure instead of reading it"
    text = " ".join(card.split())
    assert "not a ranking" in text and "the official test split of 156 images" in text
    for word in ("outperform", "beats", "better than", "best model", "state of the art", "top-ranked"):
        assert word not in text.lower(), word
    assert '"breastmnist-benchmark": { leftOut:' in (REPO / "web" / "src" / "lib" / "resultsBundle.ts").read_text()
