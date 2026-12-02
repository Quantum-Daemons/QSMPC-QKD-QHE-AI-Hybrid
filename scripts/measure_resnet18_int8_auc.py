#!/usr/bin/env python
"""The medical page's ResNet-18 as the browser runs it: the int8 graph's test AUC beside the fp32 graph's (Round 86).

The page loads `onnx/model_int8.onnx` of `medical_fl.resnet18`, while the card and the registry state the fp32 model's
AUC (0.9147) and the export recorded only the int8 graph's argmax agreement (0.9936 on the 156 test images; the
open-items sweep of 2026-11-23). This scores both graphs, each checked against the SHA-256 that
`models/hub_file_hashes.json` pins, on BreastMNIST's official test split with the card's preprocessing (pixel/255, then
(x - 0.5)/0.5), and refuses to write anything unless the fp32 graph gives back the registry's AUC first.

    .venv/bin/python scripts/measure_resnet18_int8_auc.py [--graphs models/medical_breastmnist_resnet18]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from qsh.models import datasets, metrics  # noqa: E402

KEY = "medical_fl.resnet18"
GRAPHS = {"fp32": "onnx/model.onnx", "int8": "onnx/model_int8.onnx"}


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _scores(path: Path, x: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    name = sess.get_inputs()[0].name
    logits = np.concatenate([sess.run(None, {name: x[i:i + 1]})[0] for i in range(len(x))])
    z = logits - logits.max(axis=1, keepdims=True)
    return np.exp(z) / np.exp(z).sum(axis=1, keepdims=True)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--graphs", type=Path, default=REPO / "models" / "medical_breastmnist_resnet18",
                    help="the folder holding onnx/model.onnx and onnx/model_int8.onnx at the pinned revision")
    ap.add_argument("--out", type=Path, default=REPO / "docs" / "measurements" / "medical-resnet18-int8-auc-2026-12-02.json")
    args = ap.parse_args(argv)

    pins = json.loads((REPO / "models" / "hub_file_hashes.json").read_text(encoding="utf-8"))[KEY]
    record_auc = json.loads((REPO / "models" / "metrics.json").read_text(encoding="utf-8"))[KEY]["auc"]
    for path in GRAPHS.values():
        got = _sha256(args.graphs / path)
        if got != pins["files"][path]:
            print(f"{path}: SHA-256 {got[:16]}... is not the pinned {pins['files'][path][:16]}...", file=sys.stderr)
            return 1

    imgs, labels = datasets.breastmnist("test", size=28)
    x = ((np.asarray(imgs, dtype=np.float32) / 255.0 - 0.5) / 0.5).reshape(-1, 1, 28, 28).astype(np.float32)
    y = np.asarray(labels).ravel().astype(int)

    out: dict = {"model": KEY, "hf_revision": pins["revision"], "split": "BreastMNIST official test split",
                 "n": int(len(y)), "preprocessing": "pixel/255 then (x-0.5)/0.5", "graphs": {}}
    preds = {}
    for name, path in GRAPHS.items():
        p = _scores(args.graphs / path, x)
        preds[name] = p.argmax(axis=1)
        out["graphs"][name] = {"file": path, "sha256": pins["files"][path], "auc": round(metrics.auroc(y, p), 6),
                               "accuracy": round(float((preds[name] == y).mean()), 6)}
    # The registry's AUC was computed from the PyTorch model at training time; the fp32 graph agrees with it to its export
    # error (1.5e-5), which can turn one tied pair into an ordered one. One pair is worth 1 / (positives x negatives) of
    # AUC, so anything within one pair is the same model and anything beyond is a different pipeline.
    pair = 1.0 / (int((y == 1).sum()) * int((y == 0).sum()))
    diff = out["graphs"]["fp32"]["auc"] - record_auc
    if abs(diff) > pair:
        print(f"the fp32 graph scores AUC {out['graphs']['fp32']['auc']}, not the registry's {record_auc} within one pair "
              f"({pair:.6f}): the pipeline differs, so nothing is written", file=sys.stderr)
        return 1
    out["fp32_against_the_registry"] = {"difference": round(diff, 6), "one_pair": round(pair, 6),
                                        "in_pairs": round(diff / pair, 2)}
    out["argmax_agreement"] = round(float((preds["fp32"] == preds["int8"]).mean()), 6)
    out["registry_auc"] = record_auc
    import onnxruntime as ort

    out["environment"] = {"onnxruntime": ort.__version__, "provider": "CPUExecutionProvider", "date": date.today().isoformat()}
    args.out.write_text(json.dumps(out, indent=2) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in out.items() if k in ("graphs", "argmax_agreement")}))
    return 0


if __name__ == "__main__":
    sys.exit(main())
