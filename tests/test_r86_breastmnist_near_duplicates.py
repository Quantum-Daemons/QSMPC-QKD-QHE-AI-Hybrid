"""BreastMNIST's near-duplicate record holds together, and matches a recomputation where the data are present (Round 86).

`docs/measurements/breastmnist-near-duplicates-2026-11-30.json` (`scripts/check_breastmnist_near_duplicates.py`) defines
the judging set of `references/medical-encoder-head-second-preregistration.md`: the test images with no training or
validation image at Pearson r of 0.98 or more. A changed threshold, a hand-edited index or a set that no longer covers
the 156 test images fails here; with the data and the two published models on the machine, so does any figure that a
recomputation does not give back.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "docs" / "measurements" / "breastmnist-near-duplicates-2026-11-30.json"
SCRIPT = REPO / "scripts" / "check_breastmnist_near_duplicates.py"


def _record() -> dict:
    return json.loads(RECORD.read_text())


def _script():
    spec = importlib.util.spec_from_file_location("check_breastmnist_near_duplicates", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_judging_set_and_the_flagged_images_partition_the_test_split() -> None:
    r = _record()
    keep = r["judging_set"]["test_indices"]
    flagged = [x["test_index"] for x in r["flagged"]["items"]]
    assert keep == sorted(set(keep)) and flagged == sorted(set(flagged))
    assert set(keep).isdisjoint(flagged) and set(keep) | set(flagged) == set(range(156))
    assert r["judging_set"]["count"] == len(keep) == 104 and r["flagged"]["count"] == len(flagged) == 52
    assert r["judging_set"]["malignant"] + r["flagged"]["malignant"] == r["data"]["test_malignant"] == 42


def test_every_flagged_image_is_at_or_above_the_threshold() -> None:
    r = _record()
    assert r["method"]["threshold"] == _script().THRESHOLD == 0.98
    assert all(x["r"] >= 0.98 for x in r["flagged"]["items"])
    counts = [r["test_images_at_or_above"][t] for t in ("0.999", "0.995", "0.99", "0.98", "0.97", "0.95")]
    assert counts == sorted(counts) and r["test_images_at_or_above"]["0.98"] == 52
    assert r["flagged"]["mean_abs_difference_under_2"] == sum(x["mean_abs_difference"] < 2 for x in r["flagged"]["items"])


def test_the_published_models_barely_move_without_the_near_duplicates() -> None:
    """The record's reading: without the 52, neither published model's AUC moves by more than 0.003."""
    for name, a in _record()["published_models_auc"].items():
        assert abs(a["all_156"] - a["judging_set"]) < 0.003, name
    assert _record()["published_models_auc"]["square_student"]["all_156"] == 0.819758   # the exported seed's record


def _data_present() -> bool:
    root = Path(os.environ.get("QSH_DATA_ROOT", REPO / "data-full"))
    npz = root / "raw" / "medmnist" / "breastmnist.npz"
    teacher = REPO / "models" / "medical_breastmnist_resnet18" / "onnx" / "model.onnx"
    return (npz.is_file() and teacher.is_file()
            and hashlib.md5(npz.read_bytes()).hexdigest() == _script().NPZ_MD5)


@pytest.mark.skipif(not _data_present(), reason="BreastMNIST and the teacher's graph are not on this machine")
def test_a_recomputation_gives_the_record_back() -> None:
    pytest.importorskip("onnxruntime")
    assert _script().compute() == _record()
