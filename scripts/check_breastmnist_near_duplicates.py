#!/usr/bin/env python3
"""BreastMNIST's test images that have a near-duplicate among the images a model trains or validates on (Round 86,
batch 19).

BreastMNIST (MedMNIST v2) is built from BUSI, whose published duplicate list, less 19 images in groups with conflicting
labels, forms 145 groups (Al Shafi et al.,
arXiv:2603.01295v3), and MedMNIST splits it image by image. This finds, for each of the 156 test images at 28 x 28, the
training or validation image with the largest Pearson correlation over the 784 grey levels, and its mean absolute
grey-level difference. A test image is a near-duplicate when that correlation is at least 0.98, the threshold Al Shafi
et al. use for thumbnails. The test images left form the judging set of
references/medical-encoder-head-second-preregistration.md (on the owner's choice of 2026-11-30). For context it scores the
teacher (ResNet-18, `models/medical_breastmnist_resnet18`) and the page's square student
(`models/medical_breastmnist_square_student`) on all 156 test images and on that set; nothing is fitted.

    QSH_DATA_ROOT=<data-full> python scripts/check_breastmnist_near_duplicates.py [--check]

Writes docs/measurements/breastmnist-near-duplicates-2026-11-30.json, or with --check recomputes and compares.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts" / "train"))

RECORD = REPO / "docs" / "measurements" / "breastmnist-near-duplicates-2026-11-30.json"
#: MedMNIST+ on Zenodo (record 10519652, v3.0, CC BY 4.0) lists breastmnist.npz with this MD5.
NPZ_MD5 = "750601b1f35ba3300ea97c75c52ff8f6"
THRESHOLD = 0.98
TEACHER_ONNX = REPO / "models" / "medical_breastmnist_resnet18" / "onnx" / "model.onnx"
SQUARE_WEIGHTS = REPO / "models" / "medical_breastmnist_square_student" / "weights.json"


def _unit(a: np.ndarray) -> np.ndarray:
    a = a.reshape(len(a), -1).astype(np.float64)
    a = a - a.mean(1, keepdims=True)
    return a / np.linalg.norm(a, axis=1, keepdims=True)


def near_duplicates(train: np.ndarray, val: np.ndarray, test: np.ndarray) -> dict:
    """For each test image: the seen image (train, then validation, by index) of largest Pearson r, r and the mean
    absolute grey-level difference to it."""
    seen = np.concatenate([train, val]).astype(np.float64)
    r = _unit(test) @ _unit(seen).T
    best = r.argmax(1)
    mad = np.abs(test.astype(np.float64)[:, None] - seen[None]).reshape(len(test), len(seen), -1).mean(2)
    return {"r": r.max(1), "closest": best, "mad_to_closest": mad[np.arange(len(test)), best],
            "smallest_mad": mad.min(1), "n_train": len(train)}


def _square_student_scores(x_test: np.ndarray) -> np.ndarray:
    import medical_square_student as SQ
    from qsh.ai.cnn_layers import downsample

    w = json.loads(SQUARE_WEIGHTS.read_text())
    p = {"conv_w": np.array(w["conv"]["weight"], dtype=np.float64).reshape(4, 9),
         "conv_b": np.array(w["conv"]["bias"], dtype=np.float64),
         "fc_w": np.array(w["dense"][0]["weight"], dtype=np.float64),
         "fc_b": np.array(w["dense"][0]["bias"], dtype=np.float64)}
    x14 = np.asarray(downsample(x_test, 14), dtype=np.float64)[:, 0]
    logits = np.stack([SQ.plain_logits(im, p) for im in x14])
    return logits[:, 1] - logits[:, 0]


def _teacher_scores(x_test: np.ndarray) -> np.ndarray:
    import onnxruntime as ort

    sess = ort.InferenceSession(str(TEACHER_ONNX), providers=["CPUExecutionProvider"])
    logits = sess.run(None, {sess.get_inputs()[0].name: x_test})[0].astype(np.float64)
    return logits[:, 1] - logits[:, 0]


def compute() -> dict:
    from sklearn.metrics import roc_auc_score

    from qsh.models.datasets import raw

    path = raw("medmnist", "breastmnist.npz")
    md5 = hashlib.md5(path.read_bytes()).hexdigest()
    if md5 != NPZ_MD5:
        raise SystemExit(f"{path} has MD5 {md5}, not MedMNIST+'s {NPZ_MD5}")
    d = np.load(path)
    tr, va, te = d["train_images"], d["val_images"], d["test_images"]
    ytr, yva, yte = (d[f"{s}_labels"].ravel().astype(int) for s in ("train", "val", "test"))
    nd = near_duplicates(tr, va, te)
    flagged = nd["r"] >= THRESHOLD
    keep = np.flatnonzero(~flagged)
    seen_labels = np.concatenate([ytr, yva])
    x = ((te.astype(np.float32)[:, None] / 255.0 - 0.5) / 0.5).astype(np.float32)
    scores = {"teacher_resnet18": _teacher_scores(x), "square_student": _square_student_scores(x)}
    auc = {name: {"all_156": round(float(roc_auc_score(yte, s)), 6),
                  "judging_set": round(float(roc_auc_score(yte[keep], s[keep])), 6),
                  "near_duplicates_only": round(float(roc_auc_score(yte[flagged], s[flagged])), 6)}
           for name, s in scores.items()}
    counts = {str(t): int((nd["r"] >= t).sum()) for t in (0.999, 0.995, 0.99, 0.98, 0.97, 0.95)}
    train_only = int((_unit(te) @ _unit(tr).T).max(1).__ge__(THRESHOLD).sum())
    moves = max(abs(a["all_156"] - a["judging_set"]) for a in auc.values())
    within_train = (_unit(tr) @ _unit(tr).T)
    np.fill_diagonal(within_train, -1)
    return {
        "data": {"file": "raw/medmnist/breastmnist.npz", "md5": md5, "source": "MedMNIST v2 BreastMNIST (from BUSI), "
                 "the official image-level splits: 546 train, 78 validation, 156 test",
                 "labels": "0 = malignant, 1 = normal or benign", "test_malignant": int((yte == 0).sum())},
        "method": {"space": "28 x 28 grey levels, each image centred and scaled to unit norm",
                   "seen": "the 546 training and 78 validation images", "statistic": "largest Pearson r over the seen images",
                   "threshold": THRESHOLD, "threshold_source": "Al Shafi et al., arXiv:2603.01295v3 (2026-10-30), thumbnails"},
        "test_images_at_or_above": counts,
        "flagged": {"count": int(flagged.sum()), "malignant": int((yte[flagged] == 0).sum()),
                    "label_agrees_with_closest_seen": round(float((seen_labels[nd["closest"][flagged]] == yte[flagged]).mean()), 4),
                    "mean_abs_difference_under_2": int((nd["mad_to_closest"][flagged] < 2).sum()),
                    "items": [{"test_index": int(i), "r": round(float(nd["r"][i]), 6),
                               "closest_seen": {"split": "train" if nd["closest"][i] < nd["n_train"] else "val",
                                                "index": int(nd["closest"][i] if nd["closest"][i] < nd["n_train"]
                                                             else nd["closest"][i] - nd["n_train"])},
                               "mean_abs_difference": round(float(nd["mad_to_closest"][i]), 4)}
                              for i in np.flatnonzero(flagged)]},
        "judging_set": {"count": int(len(keep)), "malignant": int((yte[keep] == 0).sum()),
                        "test_indices": [int(i) for i in keep]},
        "training_images_with_another_at_or_above_threshold": int((within_train.max(1) >= THRESHOLD).sum()),
        "published_models_auc": auc,
        "flagged_against_training_images_alone": train_only,
        "reading": f"{int(flagged.sum())} of the 156 test images have a near-duplicate among the seen images "
                   f"({train_only} among the training images alone), {int((yte[flagged] == 0).sum())} of them malignant; "
                   f"without them the two published models' AUCs move by at most {moves:.4f}, so the duplicates do not "
                   f"inflate these figures materially. The {len(keep)} left are the new pre-registration's judging set.",
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="recompute and compare with the record")
    args = ap.parse_args()
    rec = compute()
    if args.check:
        old = json.loads(RECORD.read_text())
        if old != rec:
            print("the record differs from a recomputation", file=sys.stderr)
            return 1
        print("the record matches")
        return 0
    RECORD.write_text(json.dumps(rec, indent=1) + "\n")
    print(f"wrote {RECORD.relative_to(REPO)}: {rec['flagged']['count']} flagged, judging set "
          f"{rec['judging_set']['count']} ({rec['judging_set']['malignant']} malignant)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
