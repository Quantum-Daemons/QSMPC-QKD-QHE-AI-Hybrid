#!/usr/bin/env python3
"""SAGE-5GC's own code on 5G-Attacks, as published and without the IP fields, as pre-registered (Round 86, batch 15):
references/telecom-sage5gc-own-code-preregistration.md.

Runs under the isolated environment built for it (scikit-learn 1.7.2, PyOD 2.0), not this project's: it imports nothing
from this repository. QSH_SAGE5GC_DIR names the checkout of github.com/pralab/sage-5gc at commit 7920128 (its data and
code, fetched file by file with a manifest of their git blob hashes). Writes
docs/measurements/telecom-sage5gc-own-code-<date>.json.

    QSH_SAGE5GC_DIR=... <sage venv>/bin/python scripts/check_sage5gc_own_code.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PREREG = REPO / "references" / "telecom-sage5gc-own-code-preregistration.md"
PREREG_SHA256 = "d98b80c6fdeb3fb071200d489b3e747d4752bd64ab7df8bb86c6b00561ce4760"
COMMIT = "792012807b56b1eb68df6b6e55a2aacfc51747f8"
MODELS = ("HBOS", "IForest", "KNN")
REPORTED = {"HBOS": 0.989, "IForest": 0.952, "KNN": 0.717}       # its Table 3, with RobustScaler
LABEL = "ip.opt.time_stamp"


def verify(sage: Path) -> dict:
    m = json.loads((sage / "FETCH_MANIFEST.json").read_text())
    if m["commit"] != COMMIT or not m["all_blobs_equal_github_tree"]:
        raise SystemExit("the SAGE-5GC checkout is not the pinned commit's files: run nothing")
    for path, f in m["files"].items():
        b = (sage / path).read_bytes()
        if hashlib.sha1(b"blob %d\x00" % len(b) + b).hexdigest() != f["git_blob_sha1"]:
            raise SystemExit(f"{path} changed since it was fetched: run nothing")
    return m


def run_models(TM, df_train, df_test, sage: Path) -> dict:
    """train_models.py's steps for the three detectors: its validation split, its Preprocessor, its grids and its
    selection by validation AUC, then the refit and the test half's metrics."""
    from sklearn.metrics import f1_score, precision_score, recall_score, roc_auc_score
    from sklearn.model_selection import ParameterGrid, train_test_split

    scaler = sage / "preprocessing" / "models_preprocessing" / "scaler.pkl"
    if scaler.exists():
        scaler.unlink()                                   # no arm reads another's scaler
    X_tr = df_train.drop(columns=[LABEL], errors="ignore")
    X_ts = df_test.drop(columns=[LABEL], errors="ignore")
    y_ts = TM._convert_labels_to_binary(df_test[LABEL])
    cls = df_test[LABEL].to_numpy()
    X_val, X_ts, y_val, y_ts, _c_val, c_ts = train_test_split(X_ts, y_ts, cls, test_size=1 - TM.VAL_SIZE, stratify=y_ts,
                                                              random_state=42)
    processor = TM.Preprocessor()
    X_tr = processor.train(X_tr)
    X_ts = processor.test(X_ts)
    X_val = processor.test(X_val)
    out = {"train_packets": int(len(X_tr)), "validation_packets": int(len(X_val)), "test_packets": int(len(X_ts)),
           "inputs": int(X_tr.shape[1]), "ip_inputs": int(sum(c.startswith("ip.") for c in X_tr.columns)), "models": {}}
    for name in MODELS:
        t0 = time.time()
        cls_ = getattr(TM, name)
        best, best_params = -1.0, None
        for p in ParameterGrid(TM.PARAM_GRID_MODELS[name]):
            score, params = TM._evaluate_single_config(cls_, p, X_tr, X_val, y_val)
            if score > best:
                best, best_params = score, params
        det = TM.Detector(detector_class=cls_, **best_params)
        det.fit(X_tr, skip_preprocess=True)
        s = det.decision_function(X_ts, skip_preprocess=True)
        pred = det.predict(X_ts, skip_preprocess=True)
        benign = s[np.isnan(c_ts.astype(float))]
        per = {}
        for c in sorted({float(x) for x in c_ts if not np.isnan(float(x))}):
            sc = s[c_ts.astype(float) == c]
            per[str(int(c))] = {"packets": int(len(sc)), "auc_against_benign": float(roc_auc_score(
                np.r_[np.ones(len(sc)), np.zeros(len(benign))], np.r_[sc, benign]))}
        out["models"][name] = {"best_params": {k: (v if isinstance(v, (int, float, str, bool)) or v is None else str(v))
                                               for k, v in best_params.items()},
                               "validation_auc": float(best), "roc_auc": float(roc_auc_score(y_ts, s)),
                               "f1": float(f1_score(y_ts, pred)), "precision": float(precision_score(y_ts, pred)),
                               "recall": float(recall_score(y_ts, pred)), "per_class": per,
                               "seconds": round(time.time() - t0, 1)}
        print(f"  {name}: AUC {out['models'][name]['roc_auc']:.3f} (validation {best:.3f}), {time.time() - t0:.0f} s", flush=True)
    return out


def build_without_ip(U, sage: Path):
    """create_datasets.py's steps, with its own functions, every ip. column but the label and ip.proto dropped first and
    ip.proto dropped after its TCP and ICMP filter."""
    import pandas as pd

    raw = {k: pd.read_csv(sage / "data" / "raw_datasets" / f"dataset_{k}_cleaned.csv", sep=";", low_memory=False)
           for k in (1, 2, 3)}
    raw = {k: v.drop(columns=[c for c in v.columns if c.startswith("ip.") and c not in (LABEL, "ip.proto")]) for k, v in raw.items()}
    df_train = pd.concat([raw[1], raw[2][raw[2][LABEL].isna()]], ignore_index=True)
    df_test = pd.concat([raw[2][~raw[2][LABEL].isna()], raw[3]], ignore_index=True)
    sets = []
    for df in (df_train, df_test):
        df = df[~df["ip.proto"].isin([1, 6])].copy()
        df.drop(columns=[c for c in df.columns if c.startswith("tcp.")] + ["ip.proto"], inplace=True)
        sets.append(df)
    df_train, df_test = sets
    labels_train, labels_test = df_train[LABEL].copy(), df_test[LABEL].copy()
    df_train = U.drop_constant_columns(U.drop_useless_columns(df_train.drop(columns=[LABEL])))
    df_test = U.drop_constant_columns(U.drop_useless_columns(df_test.drop(columns=[LABEL])))
    tr, cat_tr = U.convert_to_numeric(df_train.copy())
    ts, cat_ts = U.convert_to_numeric(df_test.copy())
    simple, iterative = U.load_imputers(random_state=42)
    for frame, proc, fit in ((df_train, tr, True), (df_test, ts, False)):
        cat = proc.select_dtypes(include=["category"]).columns
        num = proc.select_dtypes(exclude=["category"]).columns
        if fit:
            frame[cat] = simple.fit_transform(proc[cat])
            frame[num] = iterative.fit_transform(proc[num])
        else:
            frame[cat] = simple.transform(proc[cat])
            frame[num] = iterative.transform(proc[num])
    round_cols = ["pfcp.duration_measurement", "pfcp.ie_type", "pfcp.msg_type", "pfcp.pdr_id", "pfcp.response_to",
                  "pfcp.volume_measurement.dlnop", "pfcp.volume_measurement.dlvol", "pfcp.volume_measurement.tonop",
                  "pfcp.volume_measurement.tovol"]
    for frame in (df_train, df_test):
        for c in round_cols:
            if c in frame.columns:
                frame[c] = frame[c].round().astype(float)
    df_train = U.restore_categoric_columns(df_train, cat_tr)
    df_test = U.restore_categoric_columns(df_test, cat_ts)
    df_train[LABEL], df_test[LABEL] = labels_train, labels_test
    return df_train, df_test


def main() -> int:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")
    sage = Path(os.environ["QSH_SAGE5GC_DIR"]).resolve()
    manifest = verify(sage)
    sys.path.insert(0, str(sage))
    spec = importlib.util.spec_from_file_location("train_models", sage / "reproducibility" / "train_models.py")
    TM = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(TM)
    import pandas as pd
    import pyod
    import sklearn
    from preprocessing import utils as U

    train = pd.read_csv(TM.TRAIN_PATH, sep=";")
    test = pd.read_csv(TM.TEST_PATH, sep=";")
    arms = {}
    print("P1 as published", flush=True)
    arms["P1_as_published"] = run_models(TM, train, test, sage)
    keep = [c for c in train.columns if not c.startswith("ip.") or c == LABEL]
    print("P2 without ip. after imputation", flush=True)
    arms["P2_ip_dropped_after_imputation"] = run_models(TM, train[keep], test[[c for c in keep if c in test.columns]], sage)
    print("P3 without ip. before imputation", flush=True)
    t3, s3 = build_without_ip(U, sage)
    arms["P3_ip_dropped_before_imputation"] = run_models(TM, t3, s3, sage)
    record = {"preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
              "sage5gc": {"repository": manifest["repository"], "commit": COMMIT, "licence": "MIT",
                          "files_verified": len(manifest["files"]), "reported_auc_with_robust_scaler": REPORTED},
              "label_kept_in_P2": "the label column ip.opt.time_stamp is the target, which train_models.py separates first",
              "environment": {"python": sys.version.split()[0], "scikit-learn": sklearn.__version__, "pyod": pyod.__version__,
                              "pandas": pd.__version__, "numpy": np.__version__},
              "arms": arms}
    out = REPO / "docs" / "measurements" / f"telecom-sage5gc-own-code-{date.today().isoformat()}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
