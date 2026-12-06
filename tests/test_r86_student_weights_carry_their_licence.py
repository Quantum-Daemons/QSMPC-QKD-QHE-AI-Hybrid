"""Seven published students' weights.json carry their training data's licence, link, credit and change note (Round 86, batch 36).

WHY THIS EXISTS. The Hub review of 2026-12-05 found that the large MLP's, the compact GNN's and the federated model's weights
files carried the training data's licence, its link, the credit and a note of what the file is, and that seven students'
files carried none, although each travels alone, to the Hub and out of it. On the owner's choices of 2026-12-06 the seven were
given them from one source, `registry.weights_file_licence`, which reads the model's DatasetSpec, so the file and its card
cannot disagree on the credit; every script that writes one of the seven adds it.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from qsh.models import registry

REPO = Path(__file__).resolve().parents[1]
FIELDS = ("licence", "licence_url", "attribution", "modifications")
#: The writers of the six files, and the call each must make.
WRITERS = ["src/qsh/models/distil.py", "scripts/train/medical_square_student.py",
           "scripts/train/satellite_student_forecaster.py", "scripts/export_nodule3d_student.py"]


@pytest.mark.parametrize("key", sorted(registry.WEIGHTS_FILE_NOTES))
def test_each_file_carries_what_the_registry_gives(key: str) -> None:
    shipped = json.loads((REPO / registry.ARTIFACT_DIRS[key] / "weights.json").read_text())
    want = registry.weights_file_licence(key)
    assert set(want) == set(FIELDS)
    assert {f: shipped.get(f) for f in FIELDS} == want, f"{key}: its weights.json does not carry the registry's licence fields"
    ds = registry.get(key).dataset
    assert want["attribution"] == ds.attribution and want["licence"] == ds.licence
    links = {"CC-BY-4.0": "https://creativecommons.org/licenses/by/4.0/", "CC-BY-3.0": "https://creativecommons.org/licenses/by/3.0/",
             "CC-BY-3.0-IGO": "https://creativecommons.org/licenses/by/3.0/igo/", "CDLA-Sharing-1.0": "https://cdla.dev/sharing-1-0/"}
    assert want["licence_url"] == links[ds.licence.split()[0]]
    assert "No " in want["modifications"] and "ships in this file" in want["modifications"]


def test_the_three_d_page_file_embeds_the_same_fields() -> None:
    page = json.loads((REPO / "web" / "public" / "data" / "medical" / "nodule3d_square_student.json").read_text())
    want = registry.weights_file_licence("medical_fl.nodule3d_square_student")
    assert {f: page["weights"].get(f) for f in FIELDS} == want


def test_every_writer_adds_them() -> None:
    for rel in WRITERS:
        assert "weights_file_licence(" in (REPO / rel).read_text(), f"{rel} writes a weights file without the licence fields"


def test_a_model_outside_the_six_gets_nothing_and_a_missing_credit_is_refused(monkeypatch) -> None:
    assert registry.weights_file_licence("telecom_ids.student") == {}
    key = "satellite_comms.student"
    spec = registry.get(key)
    blank = spec.dataset.__class__(**{**spec.dataset.__dict__, "attribution": ""})
    monkeypatch.setattr(registry, "get", lambda k: spec.__class__(**{**spec.__dict__, "dataset": blank}))
    with pytest.raises(ValueError, match="no attribution"):
        registry.weights_file_licence(key)
