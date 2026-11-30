#!/usr/bin/env python3
"""R1b of the medical encoder-head second pre-registration, as the folder its Hub repository is published from (Round 86,
batch 19; the owner's choice of 2026-11-30: to the Hub, privately first, and to the medical page).

R1b is a 1.2 M-parameter CNN fitted to the teacher's pooled features by function matching (`onnx/encoder.onnx`, which
the client runs in the clear) and a square head on its 128 standardised latents (`weights.json`, which the page
evaluates under CKKS by its square module). `onnx/model.onnx` is the two joined into one plaintext graph, with the head
appended as ONNX operators, so the page's published-model re-scoring runs it as it runs every other model.

Before anything is written, the work directory's files are held to the record
(docs/measurements/medical-encoder-head-second-2026-11-30.json): the encoder graph must hash to the exported seed's
recorded SHA-256, the head must give that seed's recorded test AUCs on the judging set and on all 156 images, and the
joined graph's logits must equal the encoder and head computed apart to 1e-4.

    python -I scripts/export_medical_encoder_square_head.py --work <the second pre-registration's work directory>
"""

from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
KEY = "medical_fl.encoder_square_head"
OUT = REPO / "models" / "medical_breastmnist_encoder_square_head"
RECORD = REPO / "docs" / "measurements" / "medical-encoder-head-second-2026-11-30.json"
NEARDUP = REPO / "docs" / "measurements" / "breastmnist-near-duplicates-2026-11-30.json"
TOL = 1e-4


def head_logits(w: dict, z: np.ndarray) -> np.ndarray:
    zs = np.clip((z - np.array(w["centre"])) / np.array(w["scale"]), -w["clip"], w["clip"])
    h = zs @ np.array(w["w1"]).T + np.array(w["b1"])
    return (h * h) @ np.array(w["w2"]).T + np.array(w["b2"])


def joined_graph(encoder_path: Path, w: dict, out_path: Path) -> None:
    """The encoder's graph with the head appended: standardise, dense, square, dense, as float32 ONNX operators."""
    import onnx
    from onnx import TensorProto, helper, numpy_helper

    m = onnx.load(str(encoder_path))
    g = m.graph
    latent = g.output[0].name
    f32 = lambda a, name: numpy_helper.from_array(np.asarray(a, dtype=np.float32), name)       # noqa: E731
    g.initializer.extend([f32(w["centre"], "head_centre"), f32(w["scale"], "head_scale"),
                          f32(np.array(w["w1"]).T, "head_w1"), f32(w["b1"], "head_b1"),
                          f32(np.array(w["w2"]).T, "head_w2"), f32(w["b2"], "head_b2")])
    g.node.extend([
        helper.make_node("Sub", [latent, "head_centre"], ["head_shift"]),
        helper.make_node("Div", ["head_shift", "head_scale"], ["head_z"]),
        helper.make_node("MatMul", ["head_z", "head_w1"], ["head_h0"]),
        helper.make_node("Add", ["head_h0", "head_b1"], ["head_h"]),
        helper.make_node("Mul", ["head_h", "head_h"], ["head_sq"]),
        helper.make_node("MatMul", ["head_sq", "head_w2"], ["head_l0"]),
        helper.make_node("Add", ["head_l0", "head_b2"], ["logits"]),
    ])
    del g.output[:]
    g.output.append(helper.make_tensor_value_info("logits", TensorProto.FLOAT, ["n", 2]))
    onnx.checker.check_model(m)
    onnx.save(m, str(out_path))


def main() -> int:
    import onnxruntime as ort
    from sklearn.metrics import roc_auc_score

    from qsh.models.datasets import raw

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    rec = json.loads(RECORD.read_text())
    if rec["page_choice"]["chosen"] != "R1b":
        raise SystemExit("the record's page choice is not R1b: export nothing")
    seed = int(rec["arms"]["R1b"]["exported_seed"])
    enc = args.work / f"r1_e1_seed{seed}.onnx"
    head = args.work / f"r1b_head_seed{seed}.json"
    want = rec["arms"]["R1a"]["encoders"][str(seed)]["onnx_sha256"]          # the R1 encoders are recorded once
    if hashlib.sha256(enc.read_bytes()).hexdigest() != want:
        raise SystemExit(f"{enc.name} is not the record's encoder for seed {seed}: export nothing")
    w = json.loads(head.read_text())
    d = np.load(raw("medmnist", "breastmnist.npz"))
    x = ((d["test_images"].astype(np.float32) / 255.0 - 0.5) / 0.5)[:, None]
    y = d["test_labels"].ravel().astype(int)
    judging = np.array(json.loads(NEARDUP.read_text())["judging_set"]["test_indices"])
    z = ort.InferenceSession(str(enc), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0].astype(np.float64)
    lg = head_logits(w, z)
    score = lg[:, 1] - lg[:, 0]
    got = {"judging": float(roc_auc_score(y[judging], score[judging])), "all_156": float(roc_auc_score(y, score))}
    seed_rec = rec["arms"]["R1b"]["seeds"][str(seed)]
    if abs(got["judging"] - seed_rec["test_auc_judging"]) > 1e-6 or abs(got["all_156"] - seed_rec["test_auc_all_156"]) > 1e-6:
        raise SystemExit(f"the head gives {got}, not the record's seed {seed}: export nothing")

    (OUT / "onnx").mkdir(parents=True, exist_ok=True)
    shutil.copy(enc, OUT / "onnx" / "encoder.onnx")
    joined_graph(enc, w, OUT / "onnx" / "model.onnx")
    full = ort.InferenceSession(str(OUT / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"]).run(None, {"input": x})[0]
    joined_err = float(np.max(np.abs(full.astype(np.float64) - lg)))
    if joined_err > TOL:
        raise SystemExit(f"the joined graph's logits are {joined_err:.2e} from the encoder and head apart: export nothing")
    n_enc = int(sum(int(np.prod(t.dims)) for t in __import__("onnx").load(str(enc)).graph.initializer))
    n_head = int(np.size(w["w1"]) + np.size(w["b1"]) + np.size(w["w2"]) + np.size(w["b2"]))
    weights = {**w, "note": ("R1b of references/medical-encoder-head-second-preregistration.md: the square head the page "
                             "evaluates under CKKS, on the 128 latents of onnx/encoder.onnx, which the client runs in the "
                             "clear. Standardise each latent by `centre` and `scale`, then dense to 16, square, dense to "
                             "2. The encoder was fitted to the teacher's pooled features (medical_fl.resnet18) by function "
                             "matching on unlabelled breast ultrasound; the head on the teacher's soft labels."),
               "teacher_key": "medical_fl.resnet18", "student_key": KEY,
               "encoder": {"file": "onnx/encoder.onnx", "output": "latent", "latent": int(z.shape[1]),
                           "input": {"shape": [1, 1, 28, 28], "preprocessing": ["pixel / 255", "(x - 0.5) / 0.5"]}},
               "n_parameters": {"encoder": n_enc, "head": n_head}}
    (OUT / "weights.json").write_text(json.dumps(weights) + "\n")
    pred, margin = lg.argmax(1), np.sort(lg, 1)[:, -1] - np.sort(lg, 1)[:, -2]
    attribution = ("Yang, Shi, Wei, Liu, Zhao, Ke, Pfister & Ni, 'MedMNIST v2 - A large-scale lightweight benchmark for 2D "
                   "and 3D biomedical image classification', Scientific Data 10:41 (2023), and Yang, Shi & Ni, 'MedMNIST "
                   "Classification Decathlon: A Lightweight AutoML Benchmark for Medical Image Analysis', IEEE ISBI 2021; "
                   "CC BY 4.0. BreastMNIST is derived from Al-Dhabyani, Gomaa, Khaled & Fahmy, 'Dataset of breast "
                   "ultrasound images', Data in Brief 28:104863 (2020).")
    sample = {
        "task": "classification",
        "provenance": ("MedMNIST v2 BreastMNIST ultrasound images: the official test split, all 156, at 28x28. "
                       + attribution + " Licence: CC-BY-4.0 asserted by MedMNIST; the BUSI authors publish no licence; "
                       "see DATA_LICENSES.md. The pre-registration judges on the 104 of them without a near-duplicate "
                       "among the training and validation images (docs/measurements/breastmnist-near-duplicates-"
                       "2026-11-30.json); all 156 are here so the page can show both."),
        "split": "the official BreastMNIST test split, whole, at 28x28",
        "licence": "CC-BY-4.0 asserted by MedMNIST; the BUSI authors publish no licence",
        "licence_url": "https://creativecommons.org/licenses/by/4.0/",
        "attribution": attribution,
        "modifications": "The official BreastMNIST test split, all 156 images, normalised and rounded to 6 decimals, with "
                         "the published labels.",
        "input": {"shape": [1, 1, 28, 28], "dtype": "float32", "preprocessing": [],
                  "layout": "samples[i] is one 28x28 image, row-major, already normalised"},
        "classes": {"0": "malignant", "1": "normal/benign"},
        "samples": [[round(float(v), 6) for v in img.ravel()] for img in x],
        "labels": [int(v) for v in y],
        "judging_set": [int(i) for i in judging],
        "expected": {
            "graph": "model.onnx", "accuracy": float(np.mean(pred == y)), "majority_baseline": float(np.mean(y == 1)),
            "declared_metric_not_verifiable": "auc",
            "note": "The whole official test split; the record's test AUCs on the judging set and on all 156 are this "
                    "file's rows scored by this graph.",
            "per_row": {"rows": int(len(y)), "read_from": "logits", "tolerance": 1e-3, "graph": "model.onnx",
                        "predicted": [int(v) for v in pred], "margin": [round(float(v), 7) for v in margin],
                        "margin_is": "the top output minus the runner-up, on the graph's own output",
                        "note": "Each row's class by the page's rule and its margin to the decision boundary, from this "
                                "file's samples and the joined graph with onnxruntime."}},
    }
    # The rows are rounded: the record above is re-derived from the rounded samples, so the file describes itself.
    xs = np.asarray(sample["samples"], dtype=np.float32).reshape(-1, 1, 28, 28)
    lr = ort.InferenceSession(str(OUT / "onnx" / "model.onnx"), providers=["CPUExecutionProvider"]).run(None, {"input": xs})[0]
    sample["expected"]["per_row"]["predicted"] = [int(v) for v in lr.argmax(1)]
    sample["expected"]["per_row"]["margin"] = [round(float(v), 7) for v in (np.sort(lr, 1)[:, -1] - np.sort(lr, 1)[:, -2])]
    sample["expected"]["accuracy"] = float(np.mean(lr.argmax(1) == y))
    (OUT / "eval_sample.json").write_text(json.dumps(sample) + "\n")
    enc_rec = rec["arms"]["R1a"]["encoders"][str(seed)]
    (OUT / "manifest.json").write_text(json.dumps({
        "key": KEY, "seed": seed, "preregistration": rec["preregistration"],
        "record": str(RECORD.relative_to(REPO)), "arm": "R1b",
        "encoder": {"objective": "function matching to the teacher's standardised pooled features", "kept_epoch":
                    enc_rec["kept_epoch"], "validation_feature_loss": enc_rec["validation_feature_loss"],
                    "transfer_set": "the unlabelled breast pool, docs/measurements/breast-ultrasound-pool-2026-11-30.json"},
        "head": {"objective": "KL to the teacher's soft labels at temperature 4", "best_epoch": enc_rec["head_best_epoch"]
                 if "head_best_epoch" in enc_rec else None},
        "metrics": {"test_auc_judging": seed_rec["test_auc_judging"], "test_auc_all_156": seed_rec["test_auc_all_156"],
                    "val_auc": seed_rec["val_auc"], "mean_test_auc_judging_five_seeds": rec["arms"]["R1b"]["mean_test_auc_judging"]},
        "environment": rec["environment"]}, indent=2) + "\n")
    (OUT / "export_report.json").write_text(json.dumps({
        "fp32_path": "onnx/model.onnx", "encoder_path": "onnx/encoder.onnx",
        "fp32_bytes": (OUT / "onnx" / "model.onnx").stat().st_size, "encoder_bytes": (OUT / "onnx" / "encoder.onnx").stat().st_size,
        "int8_path": None, "int8_skipped_reason": "not produced: the encrypted path reads the float32 encoder and head",
        "opset": 17, "joined_vs_apart_max_abs_logit": joined_err, "n_fixtures": int(len(y)), "passed": True,
        "onnx_domains": ["ai.onnx"], "browser_runnable": True}, indent=2) + "\n")
    print(f"exported R1b seed {seed} to {OUT.relative_to(REPO)}: AUC judging {got['judging']:.6f}, all 156 "
          f"{got['all_156']:.6f}; joined graph within {joined_err:.1e}; encoder {n_enc} and head {n_head} parameters")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
