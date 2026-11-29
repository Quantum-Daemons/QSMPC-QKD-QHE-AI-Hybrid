"""The AUC tie correction's record (references/auc-ties-correction-2026-11-29.md) is the current records' figures: every
corrected value it lists is the value at that path in the re-run record, and the cards read the re-run records."""

from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "docs" / "measurements" / "auc-ties-correction-2026-11-29.json"


def _at(doc, path: str):
    x = doc
    for part in path.strip("/").replace("[", "/[").split("/"):
        if part.startswith("["):
            x = x[int(part[1:-1])]
        elif part:
            x = x[part]
    return x


def test_every_corrected_value_is_the_re_run_records():
    c = json.loads(RECORD.read_text())
    assert len(c["records"]) == 5
    for rerun, r in c["records"].items():
        doc = json.loads((REPO / rerun).read_text())
        assert r["figures_other_than_an_auc_identical"] is True
        assert r["auc_figures_moved"] == len(r["moves"])
        for m in r["moves"]:
            assert "auc" in m["path"].lower()
            assert _at(doc, m["path"]) == m["corrected"], (rerun, m["path"])
            assert m["corrected"] >= m["original"] - 1e-12, (rerun, m["path"])   # a tie counted one half never lowers it


def test_the_pfcp_card_reads_the_re_run_records():
    card = json.loads((REPO / "web" / "public" / "data" / "telecom" / "pfcp_held_out_day.json").read_text())
    assert card["record"] == "docs/measurements/telecom-pfcp-held-out-day-2026-11-29.json"
    assert card["audit"]["record"] == "docs/measurements/telecom-pfcp-audit-app-layer-normal-only-2026-11-29.json"
