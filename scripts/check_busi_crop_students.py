#!/usr/bin/env python3
"""The two BreastMNIST students retrained on BUSI's lesion crops and tested on two other sites, as pre-registered
(Round 86, batch 14): references/medical-busi-crop-students-preregistration.md.

De-duplicates BUSI's benign and malignant images by a difference hash, splits them 80/20 by image, trains each
student's published architecture by the published recipe on ground-truth labels (seeds 0 to 4, CPU only), scores every
seed on BUSI's validation part, BUS-BRA and BrEaST crops and BreastMNIST's test split beside the published students on
the same inputs, runs each export seed through the page's CKKS modules on every BrEaST crop, and writes
docs/measurements/medical-busi-crop-students-<date>.json, aggregate figures only. Checkpoints stay in --work.

    QSH_DATA_ROOT=... QSH_PUBLISHED_GRAPHS=<checkout> python scripts/check_busi_crop_students.py --work DIR
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""            # CPU only, as pre-registered: no GPU is visible to this process

import argparse  # noqa: E402
import importlib.util  # noqa: E402
import io  # noqa: E402
import json  # noqa: E402
import re  # noqa: E402
import zipfile  # noqa: E402
from datetime import date  # noqa: E402
from pathlib import Path  # noqa: E402

import numpy as np  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
PREREG = REPO / "references" / "medical-busi-crop-students-preregistration.md"
PREREG_SHA256 = "e167dbc0227404d5f0ba87fa34f8b960e5ab41f75159d11e17d9c1d3988e008c"
BUSI_SHA256 = "7fffc86a517934da55021f66641d81383058d26a30adb0ffab3780ca7e52d57d"
FOLLOW_UP = REPO / "docs" / "measurements" / "medical-breast-framing-normalisation-second-site-2026-11-28.json"
MARGIN, HASH_BITS, SEEDS, FIT_SHARE = 0.12, 2, (0, 1, 2, 3, 4), 0.8
GAIN, CKKS_LIMIT = 0.05, 1e-3
STUDENTS = {"medical_fl.student": "medical_breastmnist_student", "medical_fl.square_student": "medical_breastmnist_square_student"}


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


F = _load("check_breast_framing_normalisation_second_site", REPO / "scripts" / "check_breast_framing_normalisation_second_site.py")
B = F.B                                             # the first external test's helpers; src/ is on the path
SQ = _load("medical_square_student", REPO / "scripts" / "train" / "medical_square_student.py")
from qsh.models import datasets as D  # noqa: E402

MALIGNANT = B.MALIGNANT


# ------------------------------------------------------------------------------------------------------------ BUSI
def dhash(img) -> int:
    """64 bits: the grayscale image resized to 9x8 by Lanczos, one bit per horizontal neighbour pair, left brighter."""
    from PIL import Image

    a = np.asarray(img.convert("L").resize((9, 8), Image.LANCZOS), dtype=np.int16)
    bits = (a[:, :-1] > a[:, 1:]).ravel()
    return int("".join("1" if b else "0" for b in bits), 2)


def load_busi(path: Path) -> dict:
    from PIL import Image

    if B.sha256(path) != BUSI_SHA256:
        raise SystemExit(f"{path.name} is not the archive the pre-registration names: run nothing")
    with zipfile.ZipFile(path) as z:
        names = sorted(n for n in z.namelist() if n.endswith(".png") and "_mask" not in n
                       and ("/benign/" in n or "/malignant/" in n))
        masks: dict[str, list[str]] = {}
        for n in z.namelist():
            if n.endswith(".png") and "_mask" in n:
                masks.setdefault(re.sub(r"_mask(_\d+)?\.png$", ".png", n), []).append(n)
        grays, boxes, labels, hashes = [], [], [], []
        for n in names:
            im = Image.open(io.BytesIO(z.read(n)))
            hashes.append(dhash(im))
            g = np.asarray(im.convert("L"), dtype=np.float64)
            on = None
            for m in sorted(masks.get(n, [])):
                mk = np.asarray(Image.open(io.BytesIO(z.read(m))).convert("L")) > 127
                on = mk if on is None else (on | mk)
            box = None
            if on is not None and on.any():
                ys, xs = np.nonzero(on)
                box = (float(xs.min()), float(ys.min()), float(xs.max() - xs.min() + 1), float(ys.max() - ys.min() + 1))
            grays.append(g)
            boxes.append(box)
            labels.append(MALIGNANT if "/malignant/" in n else 1 - MALIGNANT)
    return {"names": names, "gray": grays, "box": boxes, "label": np.array(labels), "hash": hashes}


def deduplicate(busi: dict) -> tuple[list[int], dict]:
    """Groups linked by a hash distance of at most 2 bits; a one-label group keeps its first image, a mixed one goes."""
    n = len(busi["names"])
    parent = list(range(n))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for i in range(n):
        for j in range(i + 1, n):
            if bin(busi["hash"][i] ^ busi["hash"][j]).count("1") <= HASH_BITS:
                parent[find(i)] = find(j)
    groups: dict[int, list[int]] = {}
    for i in range(n):
        groups.setdefault(find(i), []).append(i)
    keep, dropped_mixed, removed_same = [], 0, 0
    for members in groups.values():
        members.sort()
        labs = {int(busi["label"][i]) for i in members}
        if len(labs) > 1:
            dropped_mixed += len(members)
            continue
        keep.append(members[0])
        removed_same += len(members) - 1
    keep.sort()
    return keep, {"images": n, "groups_of_more_than_one": sum(len(m) > 1 for m in groups.values()),
                  "removed_as_duplicates": removed_same, "dropped_in_mixed_label_groups": dropped_mixed,
                  "kept": len(keep), "no_mask_or_empty_mask": sum(busi["box"][i] is None for i in keep)}


def split(keep: list[int], label: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    fit, val = [], []
    for lab in sorted({int(label[i]) for i in keep}):
        idx = [i for i in keep if int(label[i]) == lab]          # sorted path order, as kept
        order = np.random.default_rng(0).permutation(len(idx))
        cut = int(np.floor(FIT_SHARE * len(idx)))
        fit += [idx[j] for j in order[:cut]]
        val += [idx[j] for j in order[cut:]]
    return np.array(sorted(fit)), np.array(sorted(val))


def crops14(grays, boxes) -> np.ndarray:
    x28 = B.normalise(np.stack([F._to28(F._crop(g, b, MARGIN)) for g, b in zip(grays, boxes, strict=True)]))
    return B.to14(x28)


# ------------------------------------------------------------------------------------------------------------ models
def build(key: str):
    from qsh.ai.cnn_layers import small_medmnist_cnn

    if key == "medical_fl.student":
        return small_medmnist_cnn(in_ch=1, n_classes=2, img_size=14, channels=(4,), hidden=16)
    return SQ.square_student()


def logits(model, x14: np.ndarray) -> np.ndarray:
    import torch

    model.eval()
    with torch.no_grad():
        return np.concatenate([model(torch.from_numpy(x14[i:i + 512].astype(np.float32))).numpy()
                               for i in range(0, len(x14), 512)]).astype(np.float64)


def weights_json(key: str, model, published: dict, work: Path) -> dict:
    """The export seed in the page's weights.json form, as each student's own exporter writes it."""
    if key == "medical_fl.student":
        from qsh.models import distil

        out = work / "student_export"
        out.mkdir(parents=True, exist_ok=True)
        distil.save_cnn_student_weights(model, out, teacher_key="none (BUSI ground-truth labels)", student_key=key,
                                        img_size=14, classes=published.get("classes"))
        return json.loads((out / "weights.json").read_text())
    w = SQ.folded(model)
    return {**{k: published[k] for k in ("kind", "input", "pool", "classes", "ckks")},
            "conv": {"in_ch": 1, "out_ch": 4, "kernel": 3, "padding": 1, "activation": "square", "batch_norm": "folded",
                     "weight": w["conv_w"].reshape(4, 1, 3, 3).tolist(), "bias": w["conv_b"].tolist()},
            "dense": [{"in": 196, "out": 2, "weight": w["fc_w"].tolist(), "bias": w["fc_b"].tolist(), "activation": "none"}],
            "n_parameters": int(w["conv_w"].size + w["conv_b"].size + w["fc_w"].size + w["fc_b"].size)}


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, required=True, help="a directory outside the repository for checkpoints and node")
    args = ap.parse_args()
    got = B.sha256(PREREG)
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")
    if REPO in args.work.resolve().parents or args.work.resolve() == REPO:
        raise SystemExit("--work must be outside the repository")
    args.work.mkdir(parents=True, exist_ok=True)
    import onnxruntime as ort
    import torch
    from torch.utils.data import DataLoader, TensorDataset

    from qsh.models import metrics, train

    if torch.cuda.is_available():
        raise SystemExit("a GPU is visible to this process; the pre-registration says CPU only: run nothing")
    pinned = B.pins()
    sessions, published = {}, {}
    for key, directory in STUDENTS.items():
        p = B.graph_path(directory, "model.onnx")
        if B.sha256(p) != pinned[key]["onnx/model.onnx"]:
            raise SystemExit(f"{key}: model.onnx is not the pinned file: run nothing")
        w = REPO / "models" / directory / "weights.json"
        if B.sha256(w) != pinned[key]["weights.json"]:
            raise SystemExit(f"{key}: weights.json is not the pinned file: run nothing")
        sessions[key] = (ort.InferenceSession(str(p), providers=["CPUExecutionProvider"]), 14)
        published[key] = json.loads(w.read_text())

    raw = Path(D.data_root()) / "raw"
    busi = load_busi(raw / "busi" / "breast-ultrasound-images-dataset.zip")
    keep, dedup = deduplicate(busi)
    fit, val = split(keep, busi["label"])
    x_busi = crops14(busi["gray"], busi["box"])
    y = busi["label"]
    sets = {"busbra": F.load_busbra(raw / "bus-bra" / "BUSBRA.zip"), "breast": F.load_breast(raw / "breast-lesions-usg")}
    ext = {k: {"x": crops14(v["gray"], v["box"]), "label": v["label"], "patient": v["patient"]} for k, v in sets.items()}
    bm = {}
    for key, directory in STUDENTS.items():
        sample = json.loads((REPO / "models" / directory / "eval_sample.json").read_text())
        bm[key] = (np.array(sample["samples"], dtype=np.float32).reshape(-1, 1, 14, 14), np.array(sample["labels"]).ravel())

    # The published students on the same crops, held to the follow-up's record (its arm F at this margin).
    follow = json.loads(FOLLOW_UP.read_text())["datasets"]
    record: dict = {"preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
                    "busi": {"archive_sha256": BUSI_SHA256, "source": "Kaggle aryashah2k/breast-ultrasound-images-dataset",
                             "licence": "none published by the authors; the re-upload's CC0-1.0 tag is its uploader's",
                             "dedup": dedup, "fit_images": int(len(fit)), "validation_images": int(len(val)),
                             "fit_malignant": int((y[fit] == MALIGNANT).sum()), "validation_malignant": int((y[val] == MALIGNANT).sum())},
                    "external": {k: {"images": int(len(v["label"])), "malignant": int((v["label"] == MALIGNANT).sum())} for k, v in ext.items()},
                    "students": {}}
    for key in STUDENTS:
        pub: dict = {}
        for k, v in ext.items():
            sess, _ = sessions[key]
            lgk = sess.run(None, {sess.get_inputs()[0].name: v["x"].astype(np.float32)})[0].astype(np.float64)
            pub[k] = B.figures(lgk, v["label"], v["patient"])
            want = follow[k]["arm_f"][f"m={MARGIN}"][key]["auc"]
            if abs(pub[k]["auc"] - want) > 1e-9:
                raise SystemExit(f"{key} on {k} crops scores {pub[k]['auc']}, the follow-up recorded {want}: run nothing")
        record["students"][key] = {"published_on_the_same_crops": pub, "seeds": {}}

    for key in STUDENTS:
        counts = np.bincount(y[fit], minlength=2).astype(np.float64)
        weight = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)), dtype=torch.float32)
        for seed in SEEDS:
            train.seed_everything(seed)
            model = build(key)
            res = train.train_torch(
                f"{key}.busi_crops", model,
                DataLoader(TensorDataset(torch.from_numpy(x_busi[fit].astype(np.float32)), torch.from_numpy(y[fit].astype(np.int64))),
                           batch_size=32, shuffle=True),
                DataLoader(TensorDataset(torch.from_numpy(x_busi[val].astype(np.float32)), torch.from_numpy(y[val].astype(np.int64))),
                           batch_size=256),
                metric_fn=lambda yt, ys: metrics.auroc(yt, ys), metric_name="auc",
                loss_fn=torch.nn.CrossEntropyLoss(weight=weight),
                cfg=train.TrainConfig(epochs=120, batch_size=32, lr=2e-3, patience=25, seed=seed),
                out_dir=args.work / f"{key.split('.')[-1]}_seed{seed}")
            from safetensors.torch import load_file

            model.load_state_dict(load_file(res.checkpoint))
            entry = {"best_epoch": res.best_epoch, "validation_auc_selected": res.best_metric,
                     "busi_validation": B.figures(logits(model, x_busi[val]), y[val], None),
                     "breastmnist_test": B.figures(logits(model, bm[key][0]), bm[key][1], None)}
            for k, v in ext.items():
                entry[k] = B.figures(logits(model, v["x"]), v["label"], v["patient"])
            record["students"][key]["seeds"][str(seed)] = entry
            print(f"{key} seed {seed}: val {entry['busi_validation']['auc']:.3f}, BUS-BRA {entry['busbra']['auc']:.3f}, "
                  f"BrEaST {entry['breast']['auc']:.3f}, BreastMNIST {entry['breastmnist_test']['auc']:.3f}", flush=True)

    for key in STUDENTS:
        s = record["students"][key]
        seeds = s["seeds"]

        def spread(field: str, metric: str = "auc", seeds: dict = seeds) -> dict:
            vals = [seeds[k][field][metric] for k in seeds]
            return {"mean": float(np.mean(vals)), "min": float(np.min(vals)), "max": float(np.max(vals))}

        s["over_seeds"] = {f: spread(f) for f in ("busi_validation", "busbra", "breast", "breastmnist_test")}
        export = min(seeds, key=lambda k: (-seeds[k]["validation_auc_selected"], int(k)))
        s["export_seed"] = int(export)
        model = build(key)
        from safetensors.torch import load_file

        model.load_state_dict(load_file(args.work / f"{key.split('.')[-1]}_seed{export}" / "model.safetensors"))
        model.eval()
        w = weights_json(key, model, published[key], args.work)
        x14 = ext["breast"]["x"][:, 0]
        plain = B.numpy_student(x14, w)
        torch_out = logits(model, ext["breast"]["x"])
        s["weights_json_vs_module_largest_abs_logit_difference"] = float(np.abs(plain - torch_out).max())
        (args.work / "ckks_student").mkdir(parents=True, exist_ok=True)
        (args.work / "ckks_square").mkdir(parents=True, exist_ok=True)
        if key == "medical_fl.student":
            rows = B.ckks(x14, w, published["medical_fl.square_student"], args.work / "ckks_student")
            agree = {"page_context": B.agreement(np.array([r["student"]["logits"] for r in rows]), plain)}
        else:
            rows = B.ckks(x14, published["medical_fl.student"], w, args.work / "ckks_square")
            agree = {k: B.agreement(np.array([r[k]["logits"] for r in rows]), plain) for k in sorted(w["ckks"])}
        if [r["i"] for r in rows] != list(range(len(x14))):
            raise SystemExit("the CKKS stage did not return every crop once, in order")
        s["export_seed_ckks_on_breast_crops"] = agree
        pub = s["published_on_the_same_crops"]
        s["criteria"] = {"1_busbra_gain": s["over_seeds"]["busbra"]["mean"] >= pub["busbra"]["auc"] + GAIN,
                         "2_breast_gain": s["over_seeds"]["breast"]["mean"] >= pub["breast"]["auc"] + GAIN,
                         "3_ckks": all(v["meets_the_page_rule"] for v in agree.values())}
        s["recommend_publication_to_the_owner"] = all(s["criteria"].values())
        print(f"{key}: over seeds BUS-BRA {s['over_seeds']['busbra']['mean']:.3f} (published {pub['busbra']['auc']:.3f}), "
              f"BrEaST {s['over_seeds']['breast']['mean']:.3f} (published {pub['breast']['auc']:.3f}); export seed {export}; "
              f"criteria {s['criteria']}", flush=True)

    import onnxruntime
    import PIL
    import skimage
    import sklearn

    record["tools"] = {"torch": torch.__version__, "onnxruntime": onnxruntime.__version__, "scikit-image": skimage.__version__,
                       "pillow": PIL.__version__, "scikit-learn": sklearn.__version__, "numpy": np.__version__,
                       "device": "cpu"}
    out = REPO / "docs" / "measurements" / f"medical-busi-crop-students-{date.today().isoformat()}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
