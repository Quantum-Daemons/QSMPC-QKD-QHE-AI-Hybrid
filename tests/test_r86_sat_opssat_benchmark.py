"""The satellite page's OPS-SAT-AD benchmark card: the paper's Table 3 as printed, beside this page's recorded models.

Round 86, batch 24 (the owner's choice of 2026-12-03: 2D figures from published, licensed numbers). Held here: the
table has the paper's thirty detectors with their seven metrics and the source the card cites (the article under CC BY
4.0, the metric code at its commit); its FCNN row is the figure the registry already cites as the satellite model's
baseline; the card reads this page's figures from the registry and the QCNN record rather than writing numbers of its
own; the card says the F1s are at different thresholds and draws no ranking; and Results (JSON) classifies its export.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "web" / "public" / "data" / "satellite" / "opssat_ad_benchmark.json"
CARD = REPO / "web" / "src" / "components" / "SatOpssatBenchmarkCard.tsx"
METRICS = ("AUCPR", "AUCROC", "Accuracy", "F1", "Precision", "Recall", "MCC")


def _registry_model(key: str) -> dict:
    found = []

    def walk(x):
        if isinstance(x, dict):
            if x.get("key") == key:
                found.append(x)
            for v in x.values():
                walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)

    walk(json.loads((REPO / "web" / "src" / "lib" / "config.defaults.json").read_text()))
    assert len(found) == 1, key
    return found[0]


def test_the_table_is_the_paper_s_thirty_rows_with_their_source() -> None:
    d = json.loads(DATA.read_text(encoding="ascii"))
    rows = d["rows"]
    assert len(rows) == 30 and len({r["model"] for r in rows}) == 30
    assert sum(r["supervised"] for r in rows) == 7
    for r in rows:
        assert set(r) == {"model", "supervised", *METRICS}
        assert all(r[m] is None or 0 <= r[m] <= 1 for m in METRICS if m != "MCC")
    assert [r["model"] for r in rows if any(r[m] is None for m in METRICS)] == ["DIF"], "only DIF's precision is blank in the paper"
    src = d["source"]
    assert src["licence"] == "CC BY 4.0" and src["table"] == "Table 3" and src["doi"] == "https://doi.org/10.1038/s41597-025-05035-3"
    assert re.fullmatch(r"[0-9a-f]{40}", src["metrics_code"]["commit"]) and src["metrics_code"]["licence"] == "MIT"
    assert "average_precision_score" in src["metrics_code"]["auc_pr"] and "f1_score" in src["metrics_code"]["f1"]


def test_the_fcnn_row_is_the_baseline_the_registry_already_cites() -> None:
    fcnn = next(r for r in json.loads(DATA.read_text())["rows"] if r["model"] == "FCNN")
    metric = _registry_model("satellite_comms.opssat")["metric"]
    assert metric["baseline"] == fcnn["AUCPR"] == 0.979
    assert f"F1 {fcnn['F1']}" in metric["baseline_source"] and f"MCC {fcnn['MCC']}" in metric["baseline_source"]


def test_the_card_reads_this_page_s_figures_and_draws_no_ranking() -> None:
    card = CARD.read_text(encoding="utf-8")
    for key in ('"satellite_comms.opssat"', '"satellite_comms.opssat_student"', "qcnn_seed0.average_precision", "qcnn_seed0.minority_f1"):
        assert key in card, key
    assert not re.search(r"\b0\.9[0-9]{3,}\b", card), "the card writes a model's figure instead of reading it"
    text = " ".join(card.split())
    assert "at different thresholds" in text and "not a ranking" in text
    low = text.lower()
    for word in ("outperform", "beats", "better than", "best model", "state of the art", "rank first", "top-ranked"):
        assert word not in low, word
    bundle = (REPO / "web" / "src" / "lib" / "resultsBundle.ts").read_text()
    assert '"opssat-benchmark": { leftOut:' in bundle
