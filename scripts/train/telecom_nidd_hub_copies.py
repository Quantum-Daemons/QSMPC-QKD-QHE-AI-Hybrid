"""C9b: do the Hub's 5G-NIDD models' test rows repeat their training rows, and do their figures hold? Run as frozen.

`references/telecom-nidd-hub-copies-preregistration.md` was committed (66552883) and is frozen below at its SHA-256
before anything here was computed (the owner's choice of 2026-12-06). Nothing is trained. For the gradient-boosted
classifier (`telecom_ids.nidd`, its 46 inputs, read from its pinned ONNX graph) and the federated detector
(`telecom_ids.nidd_federated`, its 36 inputs, read from its pinned weights file), both on the random split, it counts
the test rows with an exact same-label copy among the rows the model was fitted on (definition A) and among those or
its validation rows (definition B), checks that each model reproduces its recorded figure on all test rows, and scores
it on the copy-free rows.

One fact the frozen text states for both models but is true of one only: the classifier's script fits on the whole
75 percent training part with no validation part (`scripts/train/telecom_nidd.py`), so for it definitions A and B are
the same set; the federated detector has the 10 percent validation part the text names. The record says so.

    QSH_PUBLISHED_GRAPHS=<checkout with the pinned graphs> python scripts/train/telecom_nidd_hub_copies.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "train"))

from qsh.models import datasets as D  # noqa: E402

PREREG = REPO / "references" / "telecom-nidd-hub-copies-preregistration.md"
PREREG_SHA256 = "f57e9bb0235e0eb8d22d47238eaaad85c4fc2d248285984bf779e70ba7d8724c"  # committed in 66552883
RECORD = REPO / "docs" / "measurements" / "telecom-nidd-hub-copies-2026-12-06.json"
HOLD, FLOOR = 0.01, 0.90                 # the criterion, fixed in the pre-registration
SMALL_SUPPORT = 30
BOOTSTRAP, BOOTSTRAP_SEED = 2000, 0


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _module("telecom_nidd_clean_protocols", REPO / "scripts" / "train" / "telecom_nidd_clean_protocols.py")


def check_preregistration() -> None:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.relative_to(REPO)} hashes to {got[:12]}, not the frozen {PREREG_SHA256[:12]}: run nothing")


def pinned(key: str, rel: str) -> Path:
    """A published file from the checkout that holds it, refused unless its digest is the pin's."""
    base = Path(os.environ.get("QSH_PUBLISHED_GRAPHS") or REPO)
    hashes = json.loads((REPO / "models" / "hub_file_hashes.json").read_text())[key]
    folder = {"telecom_ids.nidd": "models/telecom_nidd", "telecom_ids.nidd_federated": "models/telecom_nidd_federated"}[key]
    path = base / folder / rel
    got = hashlib.sha256(path.read_bytes()).hexdigest()
    if got != hashes["files"][rel]:
        raise SystemExit(f"{key}'s {rel} hashes to {got[:12]}, not the pin's {hashes['files'][rel][:12]}: run nothing")
    return path


def keys(a: np.ndarray) -> list[bytes]:
    return [r.tobytes() for r in (np.ascontiguousarray(a.astype(np.float32)) + np.float32(0.0))]


def copies(test_keys, y_test, pool_keys, y_pool):
    same = set(zip(pool_keys, y_pool.tolist(), strict=True))
    vec = set(pool_keys)
    has_same = np.fromiter(((k, int(c)) in same for k, c in zip(test_keys, y_test.tolist(), strict=True)), bool, len(test_keys))
    has_vec = np.fromiter((k in vec for k in test_keys), bool, len(test_keys))
    return has_same, has_vec


def macro_present(y_true: np.ndarray, pred: np.ndarray, k: int) -> float:
    tc, pc = np.bincount(y_true, minlength=k), np.bincount(pred, minlength=k)
    tp = np.bincount(y_true[y_true == pred], minlength=k)
    present = tc > 0
    return float(np.mean(2 * tp[present] / (tc[present] + pc[present])))


def figure(kind: str, y_true: np.ndarray, pred: np.ndarray, station: np.ndarray, k: int) -> float:
    if kind == "macro_f1":
        return macro_present(y_true, pred, k)
    return float(np.mean([macro_present(y_true[station == s], pred[station == s], k) for s in (0, 1) if (station == s).any()]))


def bootstrap(kind, y_true, pred, station, k) -> dict:
    rng = np.random.default_rng(BOOTSTRAP_SEED)
    m = len(y_true)
    vals = np.empty(BOOTSTRAP)
    for b in range(BOOTSTRAP):
        idx = rng.integers(0, m, m)
        vals[b] = figure(kind, y_true[idx], pred[idx], station[idx], k)
    lo, hi = np.percentile(vals, [2.5, 97.5])
    return {"resamples": BOOTSTRAP, "seed": BOOTSTRAP_SEED, "low": round(float(lo), 6), "high": round(float(hi), 6)}


def report(kind, y_true, pred, station, k, classes) -> dict:
    support = {classes[int(c)]: int(np.sum(y_true == c)) for c in np.unique(y_true)}
    small = sorted(n for n, s in support.items() if s < SMALL_SUPPORT)
    return {"figure": round(figure(kind, y_true, pred, station, k), 6), "macro_f1": round(macro_present(y_true, pred, k), 6),
            "class_f1": {classes[int(c)]: round(C.class_f1(y_true, pred, int(c)), 6) for c in np.unique(y_true)},
            "support": support, "classes_below_support_30": small,
            "note": ("the F1 of a class named in classes_below_support_30 is not interpretable" if small else "")}


def main() -> int:
    check_preregistration()
    import onnxruntime as ort
    from sklearn.model_selection import train_test_split

    x, y, names, classes = D.load_5g_nidd()
    k = len(classes)
    station = (np.arange(len(y)) >= D.NIDD_SECOND_FILE_STARTS_AT_CLEANED).astype(int)
    metrics = json.loads((REPO / "models" / "metrics.json").read_text())
    itr, ite = train_test_split(np.arange(len(y)), test_size=0.25, random_state=42, stratify=y)
    fi, vi = train_test_split(np.arange(len(itr)), test_size=0.10, random_state=0, stratify=y[itr])
    numeric = [i for i, n in enumerate(D.NIDD_FEATURES) if n not in D.NIDD_CATEGORICAL]
    y_te, st_te = y[ite], station[ite]

    # The classifier: its pinned graph on its 46 inputs; fitted on the whole training part.
    sess = ort.InferenceSession(str(pinned("telecom_ids.nidd", "onnx/model.onnx")), providers=["CPUExecutionProvider"])
    prob = sess.run(["probabilities"], {"input": x[ite].astype(np.float32)})[0]
    pred_gbm = prob.argmax(1)
    rec_gbm = metrics["telecom_ids.nidd"]
    # The federated detector: its pinned weights on its 36 inputs.
    w = json.loads(pinned("telecom_ids.nidd_federated", "weights.json").read_text())
    mean, scale = np.asarray(w["input"]["mean"]), np.asarray(w["input"]["scale"], dtype=np.float64)
    scale[scale == 0] = 1.0
    z = np.clip((x[np.ix_(ite, numeric)] - mean) / scale, -w["input"]["clip"], w["input"]["clip"])
    pred_fed = (z @ np.asarray(w["W"]).T + np.asarray(w["b"])).argmax(1)
    rec_fed = metrics["telecom_ids.nidd_federated"]

    out = {"preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256, "commit": "66552883"},
           "data": {"corpus": "5G-NIDD (CC BY 4.0)", "rows": int(len(y)), "split": "P0: 75/25 stratified at seed 42; "
                    "10 percent of the training part at seed 0 (the federated detector's validation)",
                    "test": int(len(ite)), "copy": "the same inputs (float32, -0.0 taken as +0.0) and the same label"},
           "models": {}}
    reproduced = {}
    for key, pred, kind, inputs, fit_rows, val_rows, recorded in (
            ("telecom_ids.nidd", pred_gbm, "macro_f1", list(range(x.shape[1])), itr, np.array([], dtype=int),
             rec_gbm["macro_f1"]),
            ("telecom_ids.nidd_federated", pred_fed, "flamby_macro_f1", numeric, itr[fi], itr[vi],
             rec_fed["flamby_macro_f1"])):
        all_fig = round(figure(kind, y_te, pred, st_te, k), 6)
        reproduced[key] = all_fig == recorded
        entry = {"inputs": len(inputs), "figure_name": kind, "recorded": recorded, "all_test_figure": all_fig,
                 "reproduces_its_record": reproduced[key]}
        if key == "telecom_ids.nidd":
            entry["fit_part"] = "the whole 75 percent training part, no validation part: definitions A and B coincide"
        if not reproduced[key]:
            entry["stopped"] = "its all-test figure is not its record to six decimals, so nothing further is reported"
            out["models"][key] = entry
            continue
        tk = keys(x[np.ix_(ite, inputs)])
        fk = keys(x[np.ix_(fit_rows, inputs)])
        defs = {"A_fit": (fk, y[fit_rows])}
        if len(val_rows):
            vk = keys(x[np.ix_(val_rows, inputs)])
            defs["B_fit_or_validation"] = (fk + vk, np.concatenate([y[fit_rows], y[val_rows]]))
        else:
            defs["B_fit_or_validation"] = defs["A_fit"]
        for dname, (pk, py) in defs.items():
            same, has_vec = copies(tk, y_te, pk, py)
            free = ~same
            d = {"test_with_copy": int(same.sum()), "share": round(float(same.mean()), 6),
                 "vector_only_share": round(float(has_vec.mean()), 6),
                 "per_class": {classes[int(c)]: {"with_copy": int(same[y_te == c].sum()), "of": int(np.sum(y_te == c)),
                                                 "share": round(float(same[y_te == c].mean()), 6)} for c in np.unique(y_te)},
                 "per_station": {f"station_{s + 1}": {"with_copy": int(same[st_te == s].sum()), "of": int(np.sum(st_te == s))}
                                 for s in (0, 1)},
                 "distinct_test_vectors": int(len(set(tk))),
                 "distinct_vectors_with_copy": int(len({kk for kk, m in zip(tk, same, strict=True) if m})),
                 "copy_free_rows": int(free.sum()),
                 "all": report(kind, y_te, pred, st_te, k, classes),
                 "copy_free": report(kind, y_te[free], pred[free], st_te[free], k, classes)}
            d["difference_copy_free_minus_all"] = round(d["copy_free"]["figure"] - d["all"]["figure"], 6)
            d["copy_free_bootstrap"] = bootstrap(kind, y_te[free], pred[free], st_te[free], k)
            entry[dname] = d
        a = entry["A_fit"]
        entry["criterion"] = {"holds": bool(a["copy_free"]["figure"] >= a["all"]["figure"] - HOLD
                                            and a["copy_free"]["macro_f1"] >= FLOOR),
                              "hold": HOLD, "floor": FLOOR}
        out["models"][key] = entry
    gbm = out["models"]["telecom_ids.nidd"]
    if gbm.get("reproduces_its_record"):
        gbm["vector_only_as_recorded_2026_11_09"] = {
            "recorded": rec_gbm["test_rows_unseen_in_training"]["share_of_test_rows_with_a_vector_also_in_training"],
            "recomputed": gbm["A_fit"]["vector_only_share"]}
    RECORD.write_text(json.dumps(out, indent=1) + "\n")
    print(json.dumps({kk: {"reproduces": v.get("reproduces_its_record"), "share_A": v.get("A_fit", {}).get("share"),
                           "all": v.get("all_test_figure"), "copy_free": v.get("A_fit", {}).get("copy_free", {}).get("figure"),
                           "criterion": v.get("criterion")} for kk, v in out["models"].items()}, indent=1))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
