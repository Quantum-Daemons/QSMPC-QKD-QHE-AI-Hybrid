#!/usr/bin/env python3
"""The single-feature leak screen's ties on its one recorded use (Round 86, batch 15, part of the AUC tie correction:
references/auc-ties-correction-2026-11-29.md, written after the results it corrects).

`prep_model_inputs._warn_single_feature_leak` ranked each column with ordinal ranks, so a tie between a row of the class
and a row of the rest was broken by the rows' order rather than counted one half. Its one recorded use is
telecom_ids.nidd's `single_feature_leak_check` in models/metrics.json, over 100,000 held-out rows drawn at random by
scripts/train/telecom_nidd.py. This re-draws those rows (the script's split and draw, seed 42), computes every
feature's best one-vs-rest AUC with the ordinal ranks and with midranks, holds the ordinal list to the recorded one,
and writes docs/measurements/telecom-nidd-leak-screen-ties-<date>.json, aggregate figures only.

    QSH_DATA_ROOT=... python scripts/check_leak_screen_ties.py
"""

from __future__ import annotations

import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))

from prep_model_inputs import LEAK_AUC_THRESHOLD  # noqa: E402

from qsh.models import datasets as D  # noqa: E402

SEED, ROWS, KEY = 42, 100_000, "telecom_ids.nidd"


def best_per_feature(X: np.ndarray, y: np.ndarray, ranks) -> list[tuple[float, int]]:
    """The screen's statistic: per column, the largest one-vs-rest max(AUC, 1 - AUC) over the classes, and its class."""
    out = []
    classes = np.unique(y)
    for j in range(X.shape[1]):
        r = ranks(X[:, j])
        best, best_cls = 0.0, int(classes[0])
        for c in classes:
            m = y == c
            n_pos, n_neg = int(m.sum()), int((~m).sum())
            if not n_pos or not n_neg:
                continue
            a = (r[m].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg)
            a = max(a, 1.0 - a)
            if a > best:
                best, best_cls = float(a), int(c)
        out.append((best, best_cls))
    return out


def main() -> int:
    from scipy.stats import rankdata
    from sklearn.model_selection import train_test_split

    x, y, feature_names, class_names = D.load_5g_nidd()
    _xtr, xte, _ytr, yte = train_test_split(x, y, test_size=0.25, random_state=SEED, stratify=y)
    idx = np.random.default_rng(SEED).choice(len(yte), size=min(ROWS, len(yte)), replace=False)
    X, Y = np.asarray(xte[idx], dtype=float), np.asarray(yte[idx], dtype=int)

    def ordinal(col):
        return np.argsort(np.argsort(col, kind="mergesort"), kind="mergesort").astype(float) + 1.0

    def midrank(col):
        return rankdata(col.astype(np.float64), method="average")

    old, new = best_per_feature(X, Y, ordinal), best_per_feature(X, Y, midrank)
    recorded = json.loads((REPO / "models" / "metrics.json").read_text())[KEY]["single_feature_leak_check"]
    rec = {(f["feature"], f["class"]): f["one_vs_rest_auc"] for f in recorded["flagged"]}
    mine = {(feature_names[j], class_names[c]): round(a, 6) for j, (a, c) in enumerate(old) if a >= LEAK_AUC_THRESHOLD}
    if mine != rec:
        raise SystemExit("the re-drawn rows do not reproduce the recorded list under ordinal ranks: write nothing")
    rows = [{"feature": feature_names[j], "ordinal": {"auc": round(o[0], 6), "class": class_names[o[1]]},
             "midrank": {"auc": round(n[0], 6), "class": class_names[n[1]]}}
            for j, (o, n) in enumerate(zip(old, new, strict=True))]
    flagged_old = sorted(r["feature"] for r in rows if r["ordinal"]["auc"] >= LEAK_AUC_THRESHOLD)
    flagged_new = sorted(r["feature"] for r in rows if r["midrank"]["auc"] >= LEAK_AUC_THRESHOLD)
    record = {"correction": "references/auc-ties-correction-2026-11-29.md", "record_checked": f"models/metrics.json {KEY}",
              "rows": int(len(Y)), "threshold": LEAK_AUC_THRESHOLD, "ordinal_reproduces_the_record": True,
              "flagged_ordinal": len(flagged_old), "flagged_midrank": len(flagged_new),
              "flagged_only_ordinal": sorted(set(flagged_old) - set(flagged_new)),
              "flagged_only_midrank": sorted(set(flagged_new) - set(flagged_old)),
              "largest_change": max(abs(r["midrank"]["auc"] - r["ordinal"]["auc"]) for r in rows), "features": rows}
    out = REPO / "docs" / "measurements" / f"telecom-nidd-leak-screen-ties-{date.today().isoformat()}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print(f"flagged {len(flagged_old)} -> {len(flagged_new)}, largest change {record['largest_change']:.6f}; wrote",
          out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
