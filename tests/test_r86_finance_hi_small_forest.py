"""The finance page's HI-Small forest: two CC BY papers' F1s as printed, beside this page's recorded figures, no ranking.

Round 86, batch 24 (the owner's choice of 2026-12-03: 2D figures from published, licensed numbers). Held here: the
data file carries the two papers (CC BY 4.0, by their arXiv records) with fourteen rows each and their protocols, and
names Altman et al. only as a source the first paper repeats; the TCEE row was the ceiling until 2026-12-04, and the ExSTraQt ceiling since then is not drawn (its licence is arXiv's non-exclusive one);
the card reads this page's figures from the registry, groups by source, and draws no ranking; Results (JSON) classifies
its export.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
DATA = REPO / "web" / "public" / "data" / "finance" / "amlworld_hi_small_published.json"
CARD = REPO / "web" / "src" / "components" / "FinanceHiSmallForest.tsx"


def test_the_two_papers_as_printed() -> None:
    d = json.loads(DATA.read_text(encoding="ascii"))
    a, b = d["papers"]
    assert (a["url"], b["url"]) == ("https://arxiv.org/abs/2306.11586v3", "https://arxiv.org/abs/2610.29667v1")
    assert a["licence"] == b["licence"] == "CC BY 4.0"
    assert len(a["rows"]) == len(b["rows"]) == 14
    for paper in (a, b):
        for r in paper["rows"]:
            assert set(r) == {"method", "f1", "sd"} and 0 < r["f1"] < 100 and 0 <= r["sd"] < 10
    assert {r["method"]: r["f1"] for r in a["rows"]}["Multi-PNA+EU"] == 68.16
    assert {r["method"]: r["f1"] for r in b["rows"]}["Multi-GNN (Egressy et al., 2024)"] == 49.28
    assert "2306.16424" in a["note"] and "non-exclusive" in a["note"]


def test_the_tcee_row_is_the_previous_ceiling_and_the_new_one_is_not_drawn() -> None:
    """TCEE's best row was the ceiling until 2026-12-04; the ceiling since then is ExSTraQt's 78.90, a preprint under
    arXiv's non-exclusive licence, so its table is cited in the registry and not copied into this CC BY file."""
    d = json.loads(DATA.read_text())
    top = max(d["papers"][1]["rows"], key=lambda r: r["f1"])
    registry = (REPO / "web" / "src" / "lib" / "config.defaults.json").read_text()
    assert top["f1"] == 77.88 and '"ceiling": 0.789' in registry
    assert all("2604.02899" not in p["url"] for p in d["papers"])


def test_the_card_reads_this_page_s_figures_and_ranks_nothing() -> None:
    card = CARD.read_text(encoding="utf-8")
    for key in ("finance_aml.gbm", "finance_aml.mlp_large", "finance_aml.gnn_compact", "finance_aml.gnn", "finance_aml.gnn_causal"):
        assert f'"{key}"' in card
    assert not re.search(r"\b0\.6[0-9]{3,}\b", card), "the card writes a model's figure instead of reading it"
    text = " ".join(card.split())
    assert "not ranked across groups" in text
    for word in ("outperform", "beats", "better than", "best model", "state of the art", "top-ranked"):
        assert word not in text.lower(), word
    assert '"hi-small-forest": { leftOut:' in (REPO / "web" / "src" / "lib" / "resultsBundle.ts").read_text()
