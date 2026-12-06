"""C9: do the 5G-NIDD test flows repeat training flows, and do the figures hold without them? Run as pre-registered.

`references/telecom-nidd-copies-preregistration.md` was committed (a28d6f3c) and is frozen below at its SHA-256 before
anything here was computed (the owner's choice of 2026-12-06). This script trains nothing. On protocol P2 and the 30
inputs F30, it counts the test flows that have an exact copy with the same label among the fit flows (definition A)
and among the fit or validation flows (definition B), then scores the square network the telecom page runs (read from
the page's own file) and its pre-registered control (the batch 9 re-run's linear student, refitted and checked against
its record) on all test flows, which must reproduce their records to six decimals, and on the copy-free test flows.

    python scripts/train/telecom_nidd_copies.py           # writes docs/measurements/telecom-nidd-copies-2026-12-06.json
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "train"))

PREREG = REPO / "references" / "telecom-nidd-copies-preregistration.md"
PREREG_SHA256 = "8b34a862e51344257b24a62d1508b5d4a3519fde92a6fc6dfc36038259fc2e2e"  # committed in a28d6f3c
RECORD = REPO / "docs" / "measurements" / "telecom-nidd-copies-2026-12-06.json"
PAGE = REPO / "web" / "public" / "data" / "telecom_nidd" / "square_network.json"
HOLD, FLOOR, OVER_CONTROL = 0.01, 0.90, 0.010   # criteria 1 and 2, fixed in the pre-registration
SMALL_SUPPORT = 30                              # item 5: a copy-free class below this support is named
BOOTSTRAP, BOOTSTRAP_SEED = 2000, 0             # item 4, as the square student's record


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SQ = _module("telecom_nidd_square_student", REPO / "scripts" / "train" / "telecom_nidd_square_student.py")
C = SQ.C


def check_preregistration() -> None:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.relative_to(REPO)} hashes to {got[:12]}, not the frozen {PREREG_SHA256[:12]}: run nothing")


def keys(Xc: np.ndarray, rows: np.ndarray) -> list[bytes]:
    """Each row's 30 float32 values as bytes, compared exactly as values: -0.0 is made +0.0 first (equal as values,
    unequal as bytes); NaN is refused upstream (no value equals it)."""
    block = Xc[rows] + np.float32(0.0)
    return [r.tobytes() for r in block]


def copies(test_keys: list[bytes], y_test: np.ndarray, pool_keys: list[bytes], y_pool: np.ndarray):
    """For each test flow: a same-label copy in the pool; and, separately, a copy of its inputs under another label only."""
    same = set(zip(pool_keys, y_pool.tolist(), strict=True))
    vec = set(pool_keys)
    has_same = np.fromiter(((k, int(c)) in same for k, c in zip(test_keys, y_test.tolist(), strict=True)), bool, len(test_keys))
    has_vec = np.fromiter((k in vec for k in test_keys), bool, len(test_keys))
    return has_same, has_vec & ~has_same


def stations(station_part: np.ndarray) -> dict:
    return {f"station_{s + 1}": station_part == s for s in (0, 1)}


def report(y_true: np.ndarray, pred: np.ndarray, station_part: np.ndarray, k: int, classes: list[str]) -> dict:
    sc = C.scores(y_true, pred, k, stations(station_part))
    support = {classes[int(c)]: int(np.sum(y_true == c)) for c in np.unique(y_true)}
    small = sorted(n for n, s in support.items() if s < SMALL_SUPPORT)
    return {"flamby_metric": sc["flamby_metric"], "station_macro_f1": sc["station_macro_f1"], "macro_f1": sc["macro_f1"],
            "accuracy": sc["accuracy"], "class_f1": SQ.class_f1s(y_true, pred, classes), "support": support,
            "classes_below_support_30": small,
            "note": ("the F1 of a class named in classes_below_support_30 is not interpretable (item 5)" if small else "")}


def main() -> int:
    check_preregistration()
    X, y, feat, classes, station, fit, val, test, cols, rerun = SQ.data()   # refuses if P2 is not the re-run's
    k = len(classes)
    Xc = np.ascontiguousarray(X[:, cols])
    if np.isnan(Xc).any():
        raise SystemExit("F30 holds NaN, which no exact comparison can match: run nothing")

    # The models, unchanged. The page's square network, tied to its record by its scores on all test flows.
    w = json.loads(PAGE.read_text())
    sq_record = json.loads(SQ.RECORD.read_text())
    seed = str(sq_record["export_seed"])
    if int(w["export_seed"]) != int(seed) or [feat[c] for c in cols] != w["inputs"]:
        raise SystemExit("the page's square network is not the record's exported seed on F30: run nothing")
    pred_sq = SQ.logits64(SQ.scaled(X, test, cols, w), w).argmax(1)
    st_test = stations(station[test])
    sq_all = C.scores(y[test], pred_sq, k, st_test)
    if sq_all != sq_record["arms"]["square"][seed]["float64"]["test"]:
        raise SystemExit("the page's square network does not reproduce its record on all test flows: run nothing")
    # The control: the re-run's linear student under P2 on F30, refitted as the square student's script refits it.
    control = C.student_arm(X, y, k, cols, fit, val, test, station, weights=True)
    W, b, centre, scale = control.pop("_weights")
    recorded = rerun["student"]["F30/P2"]
    if control["test"] != recorded["test"] or control["l2"] != recorded["l2"]:
        raise SystemExit("the control is not the re-run's linear student under P2 on F30: run nothing")
    z = np.clip((X[np.ix_(test, cols)] - centre) / scale, -C.S.CLIP, C.S.CLIP)
    pred_ctrl = (z @ W.T + b).argmax(1)
    if C.scores(y[test], pred_ctrl, k, st_test) != recorded["test"]:
        raise SystemExit("the control's predictions do not reproduce its record: run nothing")

    test_keys, fit_keys, val_keys = keys(Xc, test), keys(Xc, fit), keys(Xc, val)
    y_test = y[test]
    out = {
        "preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256, "commit": "a28d6f3c"},
        "data": {"corpus": "5G-NIDD (CC BY 4.0)", "protocol": "P2", "inputs": "F30", "input_names": [feat[c] for c in cols],
                 "classes": list(classes), "rows": int(len(y)),
                 "parts": {"fit": int(len(fit)), "validation": int(len(val)), "test": int(len(test))},
                 "copy": ("the same 30 float32 values (with -0.0 taken as +0.0) and the same label; nothing trained"),
                 "from": "the re-run's loader, splits and inputs (scripts/train/telecom_nidd_clean_protocols.py)"},
        "models": {"square": {"file": str(PAGE.relative_to(REPO)), "export_seed": int(seed),
                              "all_test_reproduces": f"{SQ.RECORD.relative_to(REPO)}, arms.square.{seed}.float64.test"},
                   "control": {"what": "the batch 9 re-run's linear student under P2 on F30, refitted",
                               "l2": control["l2"], "all_test_reproduces": f"{C.RECORD.relative_to(REPO)}, student.F30/P2.test",
                               "threads": SQ.CONTROL_THREADS_NOTE, "blas": SQ.blas_threads()}},
        "distinct_test_vectors": int(len(set(test_keys))),
        "definitions": {},
    }
    for name, pool_keys, y_pool in (("A_fit", fit_keys, y[fit]),
                                    ("B_fit_or_validation", fit_keys + val_keys, np.concatenate([y[fit], y[val]]))):
        same, other = copies(test_keys, y_test, pool_keys, y_pool)
        free = ~same
        st_part = station[test]
        d = {
            "test_with_copy": int(same.sum()), "share": round(float(same.mean()), 6),
            "other_label_only": int(other.sum()),
            "per_class": {classes[int(c)]: {"with_copy": int(same[y_test == c].sum()), "of": int(np.sum(y_test == c)),
                                            "share": round(float(same[y_test == c].mean()), 6)} for c in np.unique(y_test)},
            "per_station": {f"station_{s + 1}": {"with_copy": int(same[st_part == s].sum()), "of": int(np.sum(st_part == s)),
                                                 "share": round(float(same[st_part == s].mean()), 6)} for s in (0, 1)},
            "distinct_vectors_with_copy": int(len({k for k, m in zip(test_keys, same, strict=True) if m})),
            "copy_free_flows": int(free.sum()),
            "square": {"all": report(y_test, pred_sq, st_part, k, classes),
                       "copy_free": report(y_test[free], pred_sq[free], st_part[free], k, classes)},
            "control": {"all": report(y_test, pred_ctrl, st_part, k, classes),
                        "copy_free": report(y_test[free], pred_ctrl[free], st_part[free], k, classes)},
        }
        for m in ("square", "control"):
            d[m]["difference_copy_free_minus_all"] = {
                "flamby_metric": round(d[m]["copy_free"]["flamby_metric"] - d[m]["all"]["flamby_metric"], 6),
                "macro_f1": round(d[m]["copy_free"]["macro_f1"] - d[m]["all"]["macro_f1"], 6)}
        d["square"]["copy_free_bootstrap"] = SQ.bootstrap(y_test[free], pred_sq[free], st_part[free], k)
        out["definitions"][name] = d

    a = out["definitions"]["A_fit"]
    sq_all_f, sq_free_f = a["square"]["all"]["flamby_metric"], a["square"]["copy_free"]["flamby_metric"]
    c1 = bool(sq_free_f >= sq_all_f - HOLD and a["square"]["copy_free"]["macro_f1"] >= FLOOR)
    c2 = bool(sq_free_f >= a["control"]["copy_free"]["flamby_metric"] + OVER_CONTROL)
    out["criteria"] = {
        "1_holds": c1, "1_figures": {"square_all": sq_all_f, "square_copy_free": sq_free_f, "hold": HOLD,
                                     "square_copy_free_macro_f1": a["square"]["copy_free"]["macro_f1"], "floor": FLOOR},
        "2_same_reading": c2, "2_figures": {"square_copy_free": sq_free_f,
                                            "control_copy_free": a["control"]["copy_free"]["flamby_metric"],
                                            "over_control": OVER_CONTROL},
        "what_follows": ("both hold: the figures stand; a dated sentence with the share of copies and the copy-free figures "
                         "goes to the owner first" if c1 and c2 else
                         "a criterion failed: the card's figure or sentence changes only on the owner's approval; the "
                         "model is not changed here"),
    }
    RECORD.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({"distinct_test_vectors": out["distinct_test_vectors"],
                      **{n: {"share": v["share"], "test_with_copy": v["test_with_copy"], "other_label_only": v["other_label_only"],
                             "square": [v["square"]["all"]["flamby_metric"], v["square"]["copy_free"]["flamby_metric"]],
                             "control": [v["control"]["all"]["flamby_metric"], v["control"]["copy_free"]["flamby_metric"]]}
                         for n, v in out["definitions"].items()}, "criteria": [c1, c2]}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
