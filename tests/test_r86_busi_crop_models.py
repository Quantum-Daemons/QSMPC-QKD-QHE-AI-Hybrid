"""The two BUSI-crop students' folders (Round 86, batch 14; the owner's choice of 2026-11-29: new crop models on the Hub,
private until the owner approves public, the page unchanged).

Each card and each `weights.json`'s metrics are what `scripts/export_busi_crop_students.py` writes from the record; each
card says the model is not for clinical use and that BUSI's authors publish no licence; no BUSI data and no fixture is
tracked; the page names neither model; and when the Hub staging file exists, every staged repository is private and
every staged file is the local file.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("export_busi_crop_students", REPO / "scripts" / "export_busi_crop_students.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
HUB = REPO / "models" / "busi_crop_students_hub.json"


def test_each_card_and_its_metrics_are_the_records() -> None:
    rec = json.loads(E.RECORD.read_text())
    for key, out in E.OUT.items():
        assert (out / "README.md").read_text() == E.card(key, rec), out.name
        assert json.loads((out / "weights.json").read_text())["metrics"] == E.metrics(key, rec), out.name


def test_each_weights_file_names_this_model_not_the_published_one() -> None:
    for key, out in E.OUT.items():
        w = json.loads((out / "weights.json").read_text())
        assert w["student_key"] == f"{key}.busi_crops"
        assert "does not run this model" in w["note"] and "The browser runs this student" not in w["note"]


def test_each_card_states_its_limits() -> None:
    for out in E.OUT.values():
        text = (out / "README.md").read_text()
        assert "**Not for clinical use.**" in text
        assert "**BUSI's authors publish no licence.**" in text
        assert "tagged CC0-1.0 by its uploader, who is not an author" in text
        assert "**On whole frames it\nfalls**" in text or "**On whole frames it falls**" in text


def test_no_busi_data_or_fixture_is_tracked() -> None:
    tracked = subprocess.run(["git", "ls-files", "models/medical_busi_crop_student", "models/medical_busi_crop_square_student"],
                             cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
    assert tracked, "the two folders' cards and weights are tracked"
    assert not [f for f in tracked if f.endswith((".npy", ".png", ".onnx", ".safetensors"))]
    assert not [f for f in subprocess.run(["git", "ls-files"], cwd=REPO, capture_output=True, text=True, check=True).stdout.split()
                if "busi" in f.lower() and f.endswith((".png", ".jpg", ".npy", ".npz", ".zip"))]


def test_the_page_names_neither_model() -> None:
    hits = []
    for f in (REPO / "web" / "src").rglob("*.ts*"):
        t = f.read_text(encoding="utf-8")
        if "busi_crop" in t or "busi-crop" in t:
            hits.append(str(f.relative_to(REPO)))
    assert hits == []


def test_the_hub_staging_is_private_and_holds_the_local_files() -> None:
    if not HUB.exists():
        return
    hub = json.loads(HUB.read_text())
    assert set(hub) == set(E.OUT)
    for key, h in hub.items():
        assert h["private"] is True and h["repo"].endswith(E.HUB[key])
        for rel, digest in h["files"].items():
            local = E.OUT[key] / rel
            if local.exists():
                assert hashlib.sha256(local.read_bytes()).hexdigest() == digest, (key, rel)
