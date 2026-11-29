"""The held-out-day helper's AUC counts a tie between a positive and a negative one half, as scikit-learn does
(references/auc-ties-correction-2026-11-29.md). Until 2026-11-29 its ordinal ranks counted every tie against the
positive, so the PFCP checks that import it read low wherever their scores tie; nothing else may rank an AUC so."""

from __future__ import annotations

import ast
import importlib.util
from pathlib import Path

import numpy as np
from sklearn.metrics import roc_auc_score

REPO = Path(__file__).resolve().parents[1]


def _helper():
    path = REPO / "scripts" / "check_pfcp_held_out_day.py"
    spec = importlib.util.spec_from_file_location("check_pfcp_held_out_day", path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_a_tie_counts_one_half_as_in_scikit_learn():
    H = _helper()
    y = np.r_[np.ones(50), np.zeros(950)].astype(int)
    assert H.auc(np.zeros(1000), y) == 0.5
    rng = np.random.default_rng(0)
    for levels in (2, 3, 10):
        s = rng.integers(0, levels, 1000).astype(float)
        assert abs(H.auc(s, y) - roc_auc_score(y, s)) < 1e-12
    s = rng.normal(size=1000)
    assert abs(H.auc(s, y) - roc_auc_score(y, s)) < 1e-12


def test_float32_scores_count_exact_pairs():
    """A booster's probabilities are float32; the AUC times the pairs is still a whole or half count of pairs."""
    H = _helper()
    rng = np.random.default_rng(2)
    y = (rng.random(600) < 0.3).astype(int)
    s = np.round(rng.random(600), 2).astype(np.float32)
    pairs = int(y.sum()) * int((1 - y).sum())
    got = H.auc(s, y) * pairs
    assert abs(got * 2 - round(got * 2)) < 1e-9
    assert abs(H.auc(s, y) - roc_auc_score(y, s.astype(np.float64))) < 1e-12


def test_the_order_of_the_rows_does_not_move_it():
    H = _helper()
    rng = np.random.default_rng(1)
    s = rng.integers(0, 4, 500).astype(float)
    y = (rng.random(500) < 0.2).astype(int)
    p = rng.permutation(500)
    assert abs(H.auc(s, y) - H.auc(s[p], y[p])) < 1e-12


def test_no_auc_is_ranked_by_ordinal_ranks():
    """No function named for an AUC, and no function that builds the Mann-Whitney statistic from rank sums (the
    single-feature leak screen did, under another name), ranks by ordinal ranks."""
    offenders = []
    for root in ("scripts", "src"):
        for path in sorted((REPO / root).rglob("*.py")):
            text = path.read_text(encoding="utf-8")
            for node in ast.walk(ast.parse(text)):
                if not isinstance(node, ast.FunctionDef):
                    continue
                body = (ast.get_source_segment(text, node) or "").replace(" ", "")
                rank_sum = "(n_pos+1)/2" in body or "(len(pos)+1)/2" in body
                if "argsort(np.argsort" in body and ("auc" in node.name.lower() or rank_sum):
                    offenders.append(f"{path.relative_to(REPO)}:{node.lineno} {node.name}")
    assert not offenders, offenders
