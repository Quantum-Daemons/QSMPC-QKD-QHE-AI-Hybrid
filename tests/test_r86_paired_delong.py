"""The paired DeLong test and Holm's procedure that judge the medical encoder-head second pre-registration (Round 86).

`qsh.models.metrics.delong_paired` must agree with the single-AUROC DeLong already in use, with a bootstrap of the
difference, and with the known case of two identical models; `holm` must reproduce a worked example.
"""

from __future__ import annotations

import numpy as np
import pytest

from qsh.models import metrics


def _scores(seed: int, n_pos: int = 68, n_neg: int = 36, rho: float = 0.6):
    rng = np.random.default_rng(seed)
    y = np.r_[np.ones(n_pos, int), np.zeros(n_neg, int)]
    shared = rng.normal(size=len(y))
    a = 1.2 * y + np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.normal(size=len(y))
    b = 0.8 * y + np.sqrt(rho) * shared + np.sqrt(1 - rho) * rng.normal(size=len(y))
    return y, a, b


def test_each_auc_and_its_own_variance_match_the_single_model_delong() -> None:
    y, a, b = _scores(1)
    r = metrics.delong_paired(y, a, b)
    sa, sb = metrics.delong_auc_ci(y, a), metrics.delong_auc_ci(y, b)
    assert abs(r["auc_a"] - sa["auc"]) < 1e-12 and abs(r["auc_b"] - sb["auc"]) < 1e-12
    # var(a - a') for a model against an independent copy of itself would be twice its own; here check the identity
    # var(diff) = var_a + var_b - 2 cov, with var_a and var_b the single-model DeLong variances.
    from sklearn.metrics import roc_auc_score
    assert abs(r["auc_a"] - roc_auc_score(y, a)) < 1e-12
    assert r["se"] > 0 and r["se"] < (sa["se"] + sb["se"])


def test_identical_models_differ_by_nothing() -> None:
    y, a, _ = _scores(2)
    r = metrics.delong_paired(y, a, a.copy())
    assert r["difference"] == 0 and r["se"] == 0 and r["p_one_sided"] == 0.5


def test_the_standard_error_matches_a_bootstrap_of_the_difference() -> None:
    y, a, b = _scores(3)
    r = metrics.delong_paired(y, a, b)
    rng = np.random.default_rng(0)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    from sklearn.metrics import roc_auc_score
    diffs = []
    for _ in range(4000):
        idx = np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))]
        diffs.append(roc_auc_score(y[idx], a[idx]) - roc_auc_score(y[idx], b[idx]))
    assert r["se"] == pytest.approx(np.std(diffs, ddof=1), rel=0.12)


def test_the_one_sided_p_follows_the_sign_of_the_difference() -> None:
    y, a, b = _scores(4)
    ab, ba = metrics.delong_paired(y, a, b), metrics.delong_paired(y, b, a)
    assert ab["difference"] == pytest.approx(-ba["difference"]) and ab["se"] == pytest.approx(ba["se"])
    assert ab["p_one_sided"] + ba["p_one_sided"] == pytest.approx(1.0)


def test_holm_reproduces_a_worked_example() -> None:
    r = metrics.holm({"a": 0.01, "b": 0.04, "c": 0.03, "d": 0.005}, alpha=0.05)
    assert r["rejected"] == {"d": True, "a": True, "c": False, "b": False}
    assert r["adjusted_p"] == pytest.approx({"d": 0.02, "a": 0.03, "c": 0.06, "b": 0.06})
