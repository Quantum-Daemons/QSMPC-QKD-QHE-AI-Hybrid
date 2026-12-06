"""C9c: the 5G-NIDD square network and its linear control, retrained after removing copies before the split. As frozen.

`references/telecom-nidd-dedup-resplit-preregistration.md` was committed (b69b4c1d) and is frozen below at its SHA-256
before any model here was trained (the owner's choice of 2026-12-06, the GPU included). On F30, in the loader's row
order: keep the first row of each (vector, label) pair, then drop every row whose vector occurs under more than one
label; then P2 on what remains; then the square recipe on seeds 5 to 9 and the linear control, both unchanged. The
page's model is not replaced by this check.

    python scripts/train/telecom_nidd_dedup_resplit.py --device cuda   # writes docs/measurements/telecom-nidd-dedup-resplit-2026-12-06.json
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import platform
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "train"))

PREREG = REPO / "references" / "telecom-nidd-dedup-resplit-preregistration.md"
PREREG_SHA256 = "6208c616166da88ae432398e3add9c2501eccd50a5fe0af26a81d133367cca31"  # committed in b69b4c1d
RECORD = REPO / "docs" / "measurements" / "telecom-nidd-dedup-resplit-2026-12-06.json"
C9 = REPO / "docs" / "measurements" / "telecom-nidd-copies-2026-12-06.json"
SEEDS = (5, 6, 7, 8, 9)
OVER_CONTROL = 0.010       # criterion 1
MACRO_F1_FLOOR = 0.80      # criterion 2
SMALL_SUPPORT = 30         # a test class below this support is named, its F1 not interpretable


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SQ = _module("telecom_nidd_square_student", REPO / "scripts" / "train" / "telecom_nidd_square_student.py")
C = SQ.C
P = C.P


def check_preregistration() -> None:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.relative_to(REPO)} hashes to {got[:12]}, not the frozen {PREREG_SHA256[:12]}: run nothing")


def dedup(Xc: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, dict]:
    """Step 1: the first row of each (vector, label) pair, in row order. Step 2: drop every kept row whose vector occurs
    under more than one label. Vectors compared exactly as values (-0.0 taken as +0.0)."""
    keys = [r.tobytes() for r in (Xc + np.float32(0.0))]
    seen, first = set(), []
    for i, (kb, c) in enumerate(zip(keys, y.tolist(), strict=True)):
        if (kb, c) not in seen:
            seen.add((kb, c))
            first.append(i)
    first = np.asarray(first)
    labels_of: dict[bytes, set] = {}
    for i in first:
        labels_of.setdefault(keys[i], set()).add(int(y[i]))
    keep = np.asarray([i for i in first if len(labels_of[keys[i]]) == 1])
    return keep, {"rows": int(len(y)), "after_step_1": int(len(first)), "after_step_2": int(len(keep)),
                  "removed_step_1": int(len(y) - len(first)), "removed_step_2": int(len(first) - len(keep))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    check_preregistration()
    import torch

    X, y, feat, classes, seq, fid, station = C.load()
    k = len(classes)
    cols = C.input_sets(feat)["F30"]
    Xc = np.ascontiguousarray(X[:, cols])
    if np.isnan(Xc).any():
        raise SystemExit("F30 holds NaN, which no exact comparison can match: run nothing")
    keep, counts = dedup(Xc, y)
    per_class = {classes[c]: {"rows": int(np.sum(y == c)), "kept": int(np.sum(y[keep] == c))} for c in range(k)}
    sub_fit, sub_val, sub_test = P.p2(y[keep], fid[keep])
    fit, val, test = keep[sub_fit], keep[sub_val], keep[sub_test]
    # Nothing tested is learnt: no (vector, label) of the test part is in the fit or validation part.
    learnt = {(Xc[i] + np.float32(0.0)).tobytes() + bytes([int(y[i])]) for i in np.concatenate([fit, val])}
    overlap = sum((Xc[i] + np.float32(0.0)).tobytes() + bytes([int(y[i])]) in learnt for i in test)
    if overlap:
        raise SystemExit(f"{overlap} test rows repeat a fit or validation row after the removal: run nothing")
    parts = {name: {"rows": int(len(r)), "per_class": {classes[c]: int(np.sum(y[r] == c)) for c in range(k)}}
             for name, r in (("fit", fit), ("validation", val), ("test", test))}
    print(json.dumps({"counts": counts, "parts": {n: v["rows"] for n, v in parts.items()}}), flush=True)

    control = C.student_arm(X, y, k, cols, fit, val, test, station, weights=True)
    W, b, centre, scale = control.pop("_weights")
    z = np.clip((X[np.ix_(test, cols)] - centre) / scale, -C.S.CLIP, C.S.CLIP)
    pred_ctrl = (z @ W.T + b).argmax(1)
    control["test_class_f1"] = SQ.class_f1s(y[test], pred_ctrl, classes)
    print(f"control: test FLamby {control['test']['flamby_metric']}", flush=True)
    arms = {}
    for seed in SEEDS:
        r = C.mlp_arm(X, y, k, cols, fit, val, test, station, seed, args.device, weights=True)
        r.pop("_weights")
        pred = r.pop("_pred")
        r["test_class_f1"] = SQ.class_f1s(y[test], pred["test"], classes)
        arms[str(seed)] = r
        print(f"seed {seed}: epoch {r['epoch']}, test FLamby {r['test']['flamby_metric']}, macro-F1 {r['test']['macro_f1']}",
              flush=True)

    test_support = parts["test"]["per_class"]
    small = sorted(c for c, n in test_support.items() if 0 < n < SMALL_SUPPORT)
    sq = [arms[str(s)]["test"]["flamby_metric"] for s in SEEDS]
    ctrl = control["test"]["flamby_metric"]
    c1 = bool(float(np.mean(sq)) >= ctrl + OVER_CONTROL)
    c2 = bool(all(arms[str(s)]["test"]["macro_f1"] >= MACRO_F1_FLOOR
                  and all(f > 0 for c, f in arms[str(s)]["test_class_f1"].items() if test_support.get(c, 0) >= SMALL_SUPPORT)
                  for s in SEEDS))
    c9 = json.loads(C9.read_text())["definitions"]["A_fit"]
    record = {
        "preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256, "commit": "b69b4c1d"},
        "data": {"corpus": "5G-NIDD (CC BY 4.0)", "protocol": "P2 after removing copies", "inputs": "F30",
                 "removal": counts, "per_class": per_class, "parts": parts,
                 "test_rows_repeating_a_learnt_row": overlap},
        "device": {"requested": args.device, "torch": torch.__version__,
                   "gpu": torch.cuda.get_device_name(0) if args.device.startswith("cuda") and torch.cuda.is_available() else None,
                   "python": platform.python_version(), "blas": SQ.blas_threads()},
        "control": {"what": "the linear student's procedure on these parts", **control},
        "arms": {"square": arms},
        "classes_below_support_30": small,
        "criteria": {"1_same_reading": c1, "1_figures": {"square_mean": round(float(np.mean(sq)), 6), "square_min": min(sq),
                                                         "control": ctrl, "over_control": OVER_CONTROL},
                     "2_no_collapse": c2, "2_floor": MACRO_F1_FLOOR},
        "for_comparison_c9_copy_free": {"square": c9["square"]["copy_free"]["flamby_metric"],
                                        "control": c9["control"]["copy_free"]["flamby_metric"]},
    }
    RECORD.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({"criteria": record["criteria"], "small": small}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
