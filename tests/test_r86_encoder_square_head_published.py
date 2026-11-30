"""The teacher-guided client encoder with an encrypted square head, as published, is the second pre-registration's R1b
(Round 86, batch 19; on the owner's choice of 2026-11-30, made public that day).

Its folder (`models/medical_breastmnist_encoder_square_head`, by `scripts/export_medical_encoder_square_head.py`) must be
the record's exported seed; its sample's judging set the near-duplicate record's; and every figure the registry, the
achieved metrics and the page's card state must be the record's. With the graphs on this machine, the head on the
encoder's latents must give the record's test AUCs back.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
KEY = "medical_fl.encoder_square_head"
FOLDER = REPO / "models" / "medical_breastmnist_encoder_square_head"
RECORD = REPO / "docs" / "measurements" / "medical-encoder-head-second-2026-11-30.json"
NEARDUP = REPO / "docs" / "measurements" / "breastmnist-near-duplicates-2026-11-30.json"
CARD = REPO / "web" / "src" / "components" / "EncoderSquareHeadCkks.tsx"


def _record() -> dict:
    return json.loads(RECORD.read_text())


def test_the_published_folder_is_the_pinned_one() -> None:
    hashes = json.loads((REPO / "models" / "hub_file_hashes.json").read_text())
    pins = hashes[KEY] if KEY in hashes else hashes.get("models", {}).get(KEY)
    assert pins, "the model's files are not pinned"
    flat = json.dumps(pins)
    for name in ("weights.json", "eval_sample.json"):
        digest = hashlib.sha256((FOLDER / name).read_bytes()).hexdigest()
        assert digest in flat, f"{name} is not the pinned file"


def test_the_sample_judges_on_the_near_duplicate_records_set() -> None:
    sample = json.loads((FOLDER / "eval_sample.json").read_text())
    assert sample["judging_set"] == json.loads(NEARDUP.read_text())["judging_set"]["test_indices"]
    assert len(sample["samples"]) == len(sample["labels"]) == 156 and sample["input"]["shape"] == [1, 1, 28, 28]


def test_the_achieved_metrics_are_the_records() -> None:
    r = _record()
    a = r["arms"]["R1b"]
    seed = str(a["exported_seed"])
    m = json.loads((REPO / "models" / "metrics.json").read_text())[KEY]
    assert m["export_seed"] == a["exported_seed"] and r["page_choice"]["chosen"] == "R1b"
    assert m["auc"] == a["seeds"][seed]["test_auc_all_156"] and m["auc_judging"] == a["seeds"][seed]["test_auc_judging"]
    assert m["five_seeds_test_auc"]["judging_set"]["seeds"] == {s: a["seeds"][s]["test_auc_judging"] for s in "12345"}
    for name in ("A2", "B"):
        assert m["ckks"][name]["max_abs_logit_error"] == r["ckks"]["R1b"][name]["largest_logit_error"]
    assert m["preregistration"] == r["preregistration"]


def test_the_registry_note_and_the_page_state_the_records_figures() -> None:
    from qsh.models import registry

    r = _record()
    a = r["arms"]["R1b"]
    seed = str(a["exported_seed"])
    figures = [f"{a['mean_test_auc_judging']:.4f}", f"{r['control']['mean_test_auc_judging']:.4f}",
               f"{r['teacher']['test_auc_judging']:.4f}", f"{a['seeds'][seed]['test_auc_judging']:.4f}",
               f"{a['seeds'][seed]['test_auc_all_156']:.4f}"]
    note = registry.get(KEY).notes
    card = CARD.read_text()
    for f in figures:
        assert f in note, f"the registry note lacks {f}"
        assert f in card, f"the page's card lacks {f}"
    for arm in ("R2", "R3", "R1a"):
        assert f"{r['arms'][arm]['mean_test_auc_judging']:.4f}" in card, arm
    assert f"{r['ckks']['R1b']['A2']['largest_logit_error']:.1e}".replace("e-0", "e-") in note
    assert f"{r['ckks']['R1b']['B']['largest_logit_error']:.1e}".replace("e-0", "e-") in note


def test_the_head_on_the_encoders_latents_gives_the_records_aucs() -> None:
    enc = FOLDER / "onnx" / "encoder.onnx"
    if not enc.exists():
        pytest.skip("the encoder graph is not on this machine (it is fetched from the Hub, not tracked)")
    ort = pytest.importorskip("onnxruntime")
    from sklearn.metrics import roc_auc_score

    sample = json.loads((FOLDER / "eval_sample.json").read_text())
    w = json.loads((FOLDER / "weights.json").read_text())
    x = np.asarray(sample["samples"], dtype=np.float32).reshape(-1, 1, 28, 28)
    y = np.asarray(sample["labels"])
    z = ort.InferenceSession(str(enc), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0].astype(np.float64)
    h = ((z - np.array(w["centre"])) / np.array(w["scale"])) @ np.array(w["w1"]).T + np.array(w["b1"])
    lg = (h * h) @ np.array(w["w2"]).T + np.array(w["b2"])
    score = lg[:, 1] - lg[:, 0]
    j = np.array(sample["judging_set"])
    a = _record()["arms"]["R1b"]
    seed = str(a["exported_seed"])
    # The samples are rounded to 6 decimals, so the AUCs are held to the record's within a rank's worth of ties.
    assert abs(roc_auc_score(y[j], score[j]) - a["seeds"][seed]["test_auc_judging"]) < 2e-3
    assert abs(roc_auc_score(y, score) - a["seeds"][seed]["test_auc_all_156"]) < 2e-3
