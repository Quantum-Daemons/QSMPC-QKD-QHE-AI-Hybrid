"""Recompute the DeFi QCNN comparison's intervals by resampling whole accounts, not borrows.

Why: the test window's 2,253 liquidated borrows come from 226 accounts, one of which holds 29.6% of
them, so a bootstrap that resamples borrows independently understates the uncertainty and lets the
arms look ordered when, drawn by account, their differences include zero. This freezes the method
behind `docs/measurements/defi-qcnn-aave-v3-accountwise-2026-12-26.json`; the page and docs read the
record, not this script.

It reads data that does NOT live in the repo (the figshare archive and the per-seed test logits under
the workspace's `data_external/` and `tools_external/`), so the gate does not run it; it is here so
the account-wise interval can be reproduced by anyone who has the dataset. The point average
precisions and the row-wise interval are reproduced first and must match the shipped figures before
the account-wise interval is read.

Run (about two minutes, CPU only), from the repo with its venv:
    .venv/bin/python -I scripts/recount_defi_qcnn_accountwise.py
Set QSH_WORKSPACE to the directory holding data_external/ and tools_external/ if it is not the repo's
parent.
"""
from __future__ import annotations

import collections
import csv
import io
import os
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WS = Path(os.environ.get("QSH_WORKSPACE", REPO.parent))
ARCHIVE = WS / "data_external" / "aave_v3_spadea_figshare_31058368" / "data.zip"
WORK = WS / "tools_external" / "defi_qcnn_work"
HORIZON = 30 * 86400
RESAMPLES = 400
RNG_SEED = 20261226


def average_precision(y: np.ndarray, s: np.ndarray) -> float:
    """Average precision with tied scores grouped, as scikit-learn computes it."""
    order = np.argsort(-s, kind="stable")
    ys, ss = y[order], s[order]
    last = np.r_[ss[1:] != ss[:-1], True]
    tp = np.cumsum(ys)[last]
    k = np.flatnonzero(last) + 1
    return float(np.sum(np.diff(np.r_[0, tp]) * tp / k) / tp[-1])


def load_test_rows() -> list[tuple[float, float, int, str]]:
    rows = []
    with zipfile.ZipFile(ARCHIVE) as z, z.open("data/Borrow/Liquidated/data.csv") as f:
        for r in csv.DictReader(io.TextIOWrapper(f, encoding="utf-8")):
            td, st, ts = float(r["timeDiff"]), int(float(r["status"])), float(r["timestamp"])
            if td <= 0 or (td <= HORIZON and st == 0):   # censored before the horizon: unusable
                continue
            rows.append((ts, td, 1 if td <= HORIZON else 0, r["user"]))
    rows.sort(key=lambda r: r[0])
    n = len(rows)
    return rows[(70 * n) // 100 + (15 * n) // 100:]      # the test window: the last 15% in time


def groups_of(key: np.ndarray) -> list[np.ndarray]:
    order = np.argsort(key, kind="stable")
    return np.split(order, np.flatnonzero(np.diff(key[order])) + 1)


def main() -> None:
    te = load_test_rows()
    y = np.array([r[2] for r in te])
    names: dict[str, int] = {}
    user = np.array([names.setdefault(r[3], len(names)) for r in te])
    per = collections.Counter(user[y == 1].tolist())
    print(f"test rows {len(te)} positives {int(y.sum())} accounts {len(names)} "
          f"accounts with a positive {len(per)} largest share {max(per.values()) / y.sum():.4f} "
          f"liquidations {len({(a, round(r[0] + r[1])) for a, r in zip(user, te) if r[2]})}")

    sg = lambda v: 1 / (1 + np.exp(-v))
    logit = lambda arm, seed: np.load(WORK / arm / f"seed{seed}" / "test_logits.npy").astype(float)
    arms = {
        "seed19": logit("qcnn8", 19),
        "ens8": np.mean([sg(logit("qcnn8", s)) for s in range(20)], 0),
        "ens4": np.mean([sg(logit("qcnn4", s)) for s in range(20)], 0),
        "noent": np.mean([sg(logit("noent", s)) for s in range(5)], 0),
        "gbt80": np.load(WORK / "comparators" / "gradient_boosting_all_inputs_test.npy"),
        "lr": np.load(WORK / "comparators" / "logistic_regression_test.npy"),
    }
    for name, s in arms.items():
        print(f"{name} AP {average_precision(y, s):.4f}")

    day = np.array([int(r[0] // 86400) for r in te])
    week = day // 7
    rng = np.random.default_rng(RNG_SEED)
    pos, neg = np.flatnonzero(y == 1), np.flatnonzero(y == 0)
    for label, key in (("row, stratified", None), ("account", user), ("borrow day", day), ("borrow week", week)):
        g = None if key is None else groups_of(key)
        draws = {k: [] for k in arms}
        for _ in range(RESAMPLES):
            idx = (np.r_[rng.choice(pos, len(pos)), rng.choice(neg, len(neg))] if g is None
                   else np.concatenate([g[j] for j in rng.integers(0, len(g), len(g))]))
            yy = y[idx]
            if yy.sum() == 0:
                continue
            for k, s in arms.items():
                draws[k].append(average_precision(yy, s[idx]))
        a = {k: np.array(v) for k, v in draws.items()}
        q = lambda v: "%.4f to %.4f" % tuple(np.percentile(v, [2.5, 97.5]))
        clusters = "-" if g is None else len(g)
        print(f"[{label}] clusters {clusters} | seed19 {q(a['seed19'])} | "
              f"noent-ens8 {q(a['noent'] - a['ens8'])} | ens4-ens8 {q(a['ens4'] - a['ens8'])} | "
              f"gbt80-seed19 {q(a['gbt80'] - a['seed19'])}")


if __name__ == "__main__":
    main()
