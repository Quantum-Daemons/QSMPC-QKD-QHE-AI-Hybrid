"""The two BUSI-crop students' folders (Round 86, batch 14; the owner's choice of 2026-11-29: new crop models on the Hub,
private until the owner approves public, the page unchanged).

Each card and each `model_summary.json`'s metrics are what `scripts/export_busi_crop_students.py` writes from the record;
the summary holds no trained parameter and, where `weights.json` is on this machine (under `private/`, which git
ignores), is that file without them; each card says the model is not for clinical use and that BUSI's authors publish
no licence; no BUSI data, no fixture and no weights file is tracked, and `.gitignore` names none of them; the page names
neither model; and when the Hub staging file exists, every staged repository is private and every staged file is the
local file.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("export_busi_crop_students", REPO / "scripts" / "export_busi_crop_students.py")
E = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(E)
HUB = REPO / "models" / "busi_crop_students_hub.json"


def test_each_card_and_its_metrics_are_the_records() -> None:
    rec = json.loads(E.RECORD.read_text())
    for key, out in E.OUT.items():
        assert (out / "README.md").read_text() == E.card(key, rec), out.name
        assert json.loads((out / "model_summary.json").read_text())["metrics"] == E.metrics(key, rec), out.name
        if E.local(key, "weights.json").exists():  # under private/: present only where the export ran
            assert json.loads(E.local(key, "weights.json").read_text())["metrics"] == E.metrics(key, rec), out.name


def test_each_summary_names_this_model_and_holds_no_trained_parameter() -> None:
    for key, out in E.OUT.items():
        s = json.loads((out / "model_summary.json").read_text())
        assert s["student_key"] == f"{key}.busi_crops"
        assert "does not run this model" in s["note"] and "The browser runs this student" not in s["note"]
        assert "dense" not in s and not {"weight", "bias"} & set(s.get("conv", {})), out.name
        floats = []

        def walk(o: object) -> None:
            if isinstance(o, dict):
                for k, v in o.items():
                    if k != "metrics":
                        walk(v)
            elif isinstance(o, list):
                for v in o:
                    walk(v)
            elif isinstance(o, float):
                floats.append(o)

        walk(s)
        assert floats == [], f"{out.name}: a non-integer number outside the metrics could be a trained value: {floats[:5]}"


def test_where_the_weights_are_on_disk_the_summary_is_them_without_the_trained_parameters() -> None:
    present = {key: out for key, out in E.OUT.items() if E.local(key, "weights.json").exists()}
    if not present:
        pytest.skip("the weights files are under private/ (BUSI's authors publish no licence) and not on this machine")
    for key, out in present.items():
        w = json.loads(E.local(key, "weights.json").read_text())
        assert w["student_key"] == f"{key}.busi_crops"
        assert E.summary(w) == json.loads((out / "model_summary.json").read_text()), out.name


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
    assert tracked, "the two folders' cards are tracked"
    assert {f.rsplit("/", 1)[1] for f in tracked} >= {"README.md", "model_summary.json"}
    # The owner's choices of 2026-12-01: weights trained on BUSI, whose authors publish no licence, are not in this public
    # repository; they stay on the Hub, private. Tracked from 2026-11-29 by an error, they left the whole history on
    # 2026-12-02.
    assert not [f for f in tracked if f.endswith((".npy", ".png", ".onnx", ".safetensors", "weights.json"))]
    # The weights sit under private/, the one folder .gitignore names, so .gitignore names no BUSI file.
    ignore = (REPO / ".gitignore").read_text()
    assert "/private" in ignore.split("\n") and not re.search(r"busi_crop|\bBUSI\b", ignore)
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
            local = E.local(key, rel)
            if local.exists():
                assert hashlib.sha256(local.read_bytes()).hexdigest() == digest, (key, rel)
