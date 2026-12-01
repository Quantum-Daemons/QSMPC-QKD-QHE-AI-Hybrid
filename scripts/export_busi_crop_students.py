#!/usr/bin/env python3
"""The two BUSI-crop students' model folders, for a private Hub staging (Round 86, batch 14; the owner's choice of
2026-11-29: new crop models on the Hub, the page unchanged, private until the owner approves public).

For each student's export seed in `docs/measurements/medical-busi-crop-students-2026-11-29.json`: the checkpoint from
the training work directory is reloaded and must reproduce the record's AUC on BUS-BRA and BrEaST crops to 1e-9, or
nothing is written; then the graph is exported through the project's export gate (fixtures: BUS-BRA crops, kept local),
and `weights.json`, `model_summary.json`, `manifest.json`, `export_report.json` and the model card `README.md` are
written to `models/medical_busi_crop_student/` and `models/medical_busi_crop_square_student/`. Every figure on a card is
the record's. No BUSI image or crop is written anywhere.

`weights.json` holds weights trained on BUSI, whose authors publish no licence: it is written under `private/`, the one
folder git ignores (the owner's choices of 2026-12-01), and stays on the machine that exported it and on the Hub,
private. `model_summary.json` is the same document without the trained parameters, tracked beside the card, so a
checkout without the weights still checks each card against it.

    QSH_DATA_ROOT=... QSH_PUBLISHED_GRAPHS=<checkout> python scripts/export_busi_crop_students.py --work DIR
    python scripts/export_busi_crop_students.py --check        # exit 1 if a card is not what the record gives
"""

from __future__ import annotations

import os

os.environ["CUDA_VISIBLE_DEVICES"] = ""

import argparse  # noqa: E402
import copy  # noqa: E402
import hashlib  # noqa: E402
import importlib.util  # noqa: E402
import json  # noqa: E402
from pathlib import Path  # noqa: E402

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "docs" / "measurements" / "medical-busi-crop-students-2026-11-29.json"
PREREG = "references/medical-busi-crop-students-preregistration.md"
OUT = {"medical_fl.student": REPO / "models" / "medical_busi_crop_student",
       "medical_fl.square_student": REPO / "models" / "medical_busi_crop_square_student"}
HUB = {"medical_fl.student": "qsh-medical-busi-crop-ckks-student",
       "medical_fl.square_student": "qsh-medical-busi-crop-ckks-square-student"}
NAME = {"medical_fl.student": "CKKS student", "medical_fl.square_student": "square student (fully encrypted)"}
#: The folder git ignores, for files that are not published (`.gitignore`: `/private`).
PRIVATE = REPO / "private" / "models"


def local(key: str, rel: str) -> Path:
    """Where this machine keeps a file of the model's Hub folder: `weights.json` under `private/`, the rest beside the
    card in `models/` (the ONNX graphs there too, which the general `*.onnx` rule keeps out of git)."""
    return PRIVATE / OUT[key].name / rel if rel == "weights.json" else OUT[key] / rel


def _load(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def f3(v: float) -> str:
    return f"{v:.3f}"


def card(key: str, rec: dict) -> str:
    s = rec["students"][key]
    seed = str(s["export_seed"])
    e, pub, over = s["seeds"][seed], s["published_on_the_same_crops"], s["over_seeds"]
    b = rec["busi"]
    ck = s["export_seed_ckks_on_breast_crops"]
    ckks = "; ".join(f"{k}: largest logit difference {v['largest_abs_logit_difference']:.1e}, "
                     f"{v['decisions_changed']} decisions changed" for k, v in ck.items())
    arch = ("1 conv block (1->4 channels, 3x3, padding 1), ReLU, 2x2 average pool, dense 196->16, ReLU, dense 16->2; "
            "14x14 input" if key == "medical_fl.student" else
            "1 conv block (1->4 channels, 3x3, padding 1, batch norm folded), square, 2x2 average pool, dense 196->2; "
            "14x14 input, end to end under CKKS")
    return f"""---
license: other
license_name: training-data-without-a-licence
tags:
- breast-ultrasound
- ckks
- homomorphic-encryption
- research-only
---

# BUSI lesion-crop {NAME[key]} (research only)

**Not for clinical use.** A tiny CNN for benign/malignant classification of breast-ultrasound **lesion crops**, small
enough to run under CKKS homomorphic encryption. It is the architecture of the QSH project's published BreastMNIST
{NAME[key]} (`{key}`), retrained on lesion crops of BUSI instead of BreastMNIST's whole frames, as pre-registered in
`{PREREG}` (QSH repository, Round 86, batch 14).

## Training data and its licence

BUSI (Al-Dhabyani, Gomaa, Khaled and Fahmy, Data in Brief 28:104863, 2020, doi:10.1016/j.dib.2019.104863), fetched from
the Kaggle re-upload `aryashah2k/breast-ultrasound-images-dataset`. **BUSI's authors publish no licence.** The re-upload is
tagged CC0-1.0 by its uploader, who is not an author, so that tag grants no rights the uploader does not hold. These
weights are staged privately for that reason; publishing them is the project owner's decision. BUSI is known to carry
duplicate images, axillary images and overlays (Pawlowska et al., Data in Brief 48:109247, 2023). Its data card, with
the EDA: `references/medical-busi-data-card.md` in the QSH repository.

Benign and malignant images only. Each lesion is the union of its masks, its box widened by 0.12 of its size on each
side, the crop resized to 28x28 by cubic spline, scaled to [-1, 1], then area-resized to 14x14. Before any split, images
whose 64-bit difference hashes differ in at most 2 bits were grouped: {b['dedup']['removed_as_duplicates']} duplicates
were removed and {b['dedup']['dropped_in_mixed_label_groups']} images in groups carrying both labels were dropped, leaving
{b['dedup']['kept']}; {b['fit_images']} were fitted on ({b['fit_malignant']} malignant) and {b['validation_images']}
validated ({b['validation_malignant']} malignant), split by image (BUSI has no patient identifier).

## Recipe

{arch}. Cross-entropy weighted by the fitting part's label counts, `TrainConfig(epochs=120, batch_size=32, lr=2e-3,
patience=25)`, the epoch kept by validation AUC, seeds 0 to 4 on the CPU; this is seed {seed}, the best by validation
AUC. No threshold is folded into the head: the decision is the argmax, class 0 malignant, class 1 normal or benign.

## Measured, malignant-class AUC

| Test set | This seed | 95 percent interval | Five seeds, mean | Lowest seed | Highest seed |
|---|---|---|---|---|---|
| BUSI validation (internal) | {f3(e['busi_validation']['auc'])} | - | {f3(over['busi_validation']['mean'])} | {f3(over['busi_validation']['min'])} | {f3(over['busi_validation']['max'])} |
| BUS-BRA lesion crops, 1,875 images | {f3(e['busbra']['auc'])} | {f3(e['busbra']['auc_ci95'][0])} to {f3(e['busbra']['auc_ci95'][1])} | {f3(over['busbra']['mean'])} | {f3(over['busbra']['min'])} | {f3(over['busbra']['max'])} |
| BrEaST-Lesions-USG lesion crops, 256 images | {f3(e['breast']['auc'])} | {f3(e['breast']['auc_ci95'][0])} to {f3(e['breast']['auc_ci95'][1])} | {f3(over['breast']['mean'])} | {f3(over['breast']['min'])} | {f3(over['breast']['max'])} |
| BreastMNIST test split, 156 whole frames | {f3(e['breastmnist_test']['auc'])} | - | {f3(over['breastmnist_test']['mean'])} | {f3(over['breastmnist_test']['min'])} | {f3(over['breastmnist_test']['max'])} |

Intervals are 95 percent, from 2,000 patient resamples. The external sites were never fitted on. **On whole frames it
falls**, so it is for lesion crops only; the QSH medical page keeps its whole-frame students.

## Beside the published student

The published BreastMNIST {NAME[key]}, trained on whole frames, scores {f3(pub['busbra']['auc'])} on the same BUS-BRA
crops and {f3(pub['breast']['auc'])} on the same BrEaST crops. All three pre-registered criteria held: both external
gains at least 0.05, and the CKKS check below.

## Under CKKS

Its `weights.json` through the QSH page's own CKKS modules (node-seal) on every BrEaST crop: {ckks}.

## Credits

BUS-BRA: W. Gomez-Flores, M. J. Gregorio-Calas and W. C. de Albuquerque Pereira, Medical Physics 51(4):3110-3123 (2024),
doi:10.1002/mp.16812, CC BY 4.0. BrEaST-Lesions-USG: A. Pawlowska et al., The Cancer Imaging Archive (2024),
doi:10.7937/9WKK-Q141, CC BY 4.0. Record: `docs/measurements/medical-busi-crop-students-2026-11-29.json` in the QSH
repository.
"""


def annotate(key: str, w: dict) -> dict:
    """This model's own key and note: the layout is the page's student's, so the page's CKKS modules can evaluate it,
    but the QSH page does not run it."""
    w["student_key"] = f"{key}.busi_crops"
    w["teacher_key"] = "none (trained on BUSI's ground-truth labels)"
    w["note"] = (f"The BUSI lesion-crop retraining of the QSH page's {NAME[key]}, in that student's layout, so the page's "
                 "CKKS modules can evaluate it as they evaluate the student; the QSH page does not run this model. Inputs "
                 "are 14x14 lesion crops (the box widened by 0.12 of its size on each side), not whole frames. Not for "
                 "clinical use; BUSI's authors publish no licence.")
    return w


# The trained parameters in `weights.json`: the convolution's kernels and biases and every dense layer.
TRAINED = (("conv", "weight"), ("conv", "bias"), ("dense",))


def summary(w: dict) -> dict:
    """`weights.json` without its trained parameters (`TRAINED`): the kind, the layout's sizes, the CKKS sets, the keys,
    the note and the metrics, which is everything the card states about the model."""
    s = copy.deepcopy(w)
    for path in TRAINED:
        node = s
        for k in path[:-1]:
            node = node.get(k, {})
        node.pop(path[-1], None)
    return s


def write_summary(out: Path, s: dict) -> None:
    (out / "model_summary.json").write_text(json.dumps(s, indent=1) + "\n")


def metrics(key: str, rec: dict) -> dict:
    """The record's figures for this export seed and its five seeds, the numbers the card's measured table prints."""
    s = rec["students"][key]
    e, over = s["seeds"][str(s["export_seed"])], s["over_seeds"]
    out: dict = {"export_seed": s["export_seed"], "record": str(RECORD.relative_to(REPO))}
    for k in ("busi_validation", "busbra", "breast", "breastmnist_test"):
        out[f"{k}_auc"] = e[k]["auc"]
        if e[k].get("auc_ci95"):
            out[f"{k}_auc_ci95_low"], out[f"{k}_auc_ci95_high"] = e[k]["auc_ci95"]
        out[f"five_seeds_{k}_auc"] = dict(over[k])
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--work", type=Path, help="the training work directory holding <student>_seed<N>/model.safetensors")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--cards", action="store_true",
                    help="rewrite each README.md and the metrics of weights.json (where present) and model_summary.json "
                         "from the record only")
    args = ap.parse_args()
    rec = json.loads(RECORD.read_text())
    if args.cards:
        for k, d in OUT.items():
            (d / "README.md").write_text(card(k, rec))
            if local(k, "weights.json").exists():
                w = annotate(k, json.loads(local(k, "weights.json").read_text()))
                w["metrics"] = metrics(k, rec)
                local(k, "weights.json").write_text(json.dumps(w) + "\n")
                s = summary(w)
            else:  # under private/: only the machine that exported the model has it
                s = annotate(k, json.loads((d / "model_summary.json").read_text()))
                s["metrics"] = metrics(k, rec)
            write_summary(d, s)
        print("cards and metrics rewritten from the record")
        return 0
    if args.check:
        bad = []
        for k, d in OUT.items():
            s = json.loads((d / "model_summary.json").read_text())
            w = local(k, "weights.json")
            if ((d / "README.md").read_text() != card(k, rec) or s.get("metrics") != metrics(k, rec)
                    or (w.exists() and summary(json.loads(w.read_text())) != s)):
                bad.append(k)
        print("cards match the record" if not bad else f"cards not the record's: {bad}")
        return 1 if bad else 0
    if args.work is None:
        raise SystemExit("--work is required to export")
    C = _load("check_busi_crop_students", REPO / "scripts" / "check_busi_crop_students.py")
    from safetensors.torch import load_file

    from qsh.models import datasets as D
    from qsh.models import export

    raw = Path(D.data_root()) / "raw"
    sets = {"busbra": C.F.load_busbra(raw / "bus-bra" / "BUSBRA.zip"), "breast": C.F.load_breast(raw / "breast-lesions-usg")}
    ext = {k: {"x": C.crops14(v["gray"], v["box"]), "label": v["label"], "patient": v["patient"]} for k, v in sets.items()}
    published = {k: json.loads((REPO / "models" / C.STUDENTS[k] / "weights.json").read_text()) for k in C.STUDENTS}
    for key, out in OUT.items():
        s = rec["students"][key]
        seed = s["export_seed"]
        ckpt = args.work / f"{key.split('.')[-1]}_seed{seed}" / "model.safetensors"
        model = C.build(key)
        model.load_state_dict(load_file(str(ckpt)))
        model.eval()
        for k, v in ext.items():
            auc = C.B.figures(C.logits(model, v["x"]), v["label"], v["patient"])["auc"]
            want = s["seeds"][str(seed)][k]["auc"]
            if abs(auc - want) > 1e-9:
                raise SystemExit(f"{key} seed {seed} scores {auc} on {k} crops, the record says {want}: write nothing")
        out.mkdir(parents=True, exist_ok=True)
        report = export.verify_and_quantize(model, ext["busbra"]["x"][:256], out, kind="torch", int8_required=False)
        w = annotate(key, C.weights_json(key, model, published[key], args.work))
        w["metrics"] = metrics(key, rec)
        local(key, "weights.json").parent.mkdir(parents=True, exist_ok=True)
        local(key, "weights.json").write_text(json.dumps(w) + "\n")
        write_summary(out, summary(w))
        manifest = json.loads((ckpt.parent / "manifest.json").read_text())
        manifest.update({"key": f"{key}.busi_crops", "dataset": "BUSI lesion crops (no licence from its authors)",
                         "checkpoint_sha256": hashlib.sha256(ckpt.read_bytes()).hexdigest(),
                         "record": str(RECORD.relative_to(REPO)), "preregistration": PREREG, "hub_repo": HUB[key]})
        (out / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
        (out / "README.md").write_text(card(key, rec))
        print(f"{key}: seed {seed} exported to {out.relative_to(REPO)} (fp32 {report.fp32_bytes} bytes, "
              f"int8 {'not kept: ' + report.int8_skipped_reason if report.int8_skipped_reason else 'kept'})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
