#!/usr/bin/env python3
"""The medical encoder-head second pre-registration, run as frozen (Round 86, batch 19).

references/medical-encoder-head-second-preregistration.md: four client encoders for the medical page's encrypted
BreastMNIST head, judged on the 104 test images without a near-duplicate
(docs/measurements/breastmnist-near-duplicates-2026-11-30.json):

- R1a, a small CNN fitted to the teacher's pooled features by function matching, with the teacher's own classifier as
  one affine head on the page's linear CKKS path;
- R1b, the same encoders with a square head on the teacher's soft labels;
- R2, a label-free SimCLR ResNet-18 at 64 x 64 on the unlabelled breast pool (docs/measurements/breast-ultrasound-
  pool-2026-11-30.json), with a square head;
- R3, R2 distilled without labels into the small CNN, with a square head;
- R2g, reported only: R2 on the breast and general pools together.

The script refuses to run unless the pre-registration hashes to PREREG_SHA256. Each stage writes into the work
directory and the record, and later stages check what earlier ones wrote.

    QSH_DATA_ROOT=<data-full> QSH_PUBLISHED_GRAPHS=<checkout> \\
        python scripts/check_medical_encoder_head_second.py STAGE --work DIR

STAGE is control, r1, r2, r3, r2g, evaluate, ckks or browser, in that order.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import math
import os
import platform
import subprocess
import sys
import tempfile
import time
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
sys.path.insert(0, str(REPO / "src"))

PREREG = REPO / "references" / "medical-encoder-head-second-preregistration.md"
PREREG_SHA256 = "c3ef98464e4507d2817b21bb4bdc2a48c88b266e0f3d7d2c0ee5448b6ef16692"
MEAS = REPO / "docs" / "measurements"
NEARDUP = MEAS / "breastmnist-near-duplicates-2026-11-30.json"
POOLREC = MEAS / "breast-ultrasound-pool-2026-11-30.json"
SEEDS, FLOOR, RANKME_FLOOR, ALPHA = (1, 2, 3, 4, 5), 0.60, 4.0, 0.05
JUDGED = ("R1a", "R1b", "R2", "R3")
#: Criterion 1(b), the paired DeLong test under Holm, is part of the judgement (the owner's choice before freezing).
C1B_JUDGED = True
LATENT_E1, WIDTH, TEMP = 128, 16, 4.0
SETS = {"A2": {"N": 8192, "coeff_mod_bits": [48, 34, 34, 34, 52], "scale_bits": 34},     # the square module's two sets
        "B": {"N": 16384, "coeff_mod_bits": [60, 40, 40, 40, 60], "scale_bits": 40}}
RUNS, LIMIT, BROWSER_RUNS, BROWSER_MS, BROWSER_BYTES, ONNX_BYTES = 30, 1e-3, 3, 30_000, 1.5e9, 50_000_000
R1 = {"epochs": 3000, "warmup": 50, "lr": 2e-3, "wd": 5e-4, "batch": 256, "every": 25}
R2 = {"epochs": 800, "warmup": 10, "lr": 2e-3, "wd": 1e-4, "batch": 512, "every": 25, "tau": 0.2}
R3 = {"epochs": 1000, "warmup": 50, "lr": 2e-3, "wd": 5e-4, "batch": 256, "every": 25}
R2G = {**R2, "epochs": 200}
HEAD = {"epochs": 120, "patience": 25, "lr": 2e-3, "batch": 32}


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SQ = _module("medical_square_student", REPO / "scripts" / "train" / "medical_square_student.py")
MB = _module("medical_breastmnist", REPO / "scripts" / "train" / "medical_breastmnist.py")


def check_preregistration() -> None:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")


def record_path(work: Path) -> Path:
    return Path((work / "record_path.txt").read_text().strip())


def load_record(work: Path) -> dict:
    return json.loads(record_path(work).read_text())


def save_record(work: Path, record: dict) -> None:
    record_path(work).write_text(json.dumps(record, indent=1) + "\n")


def published(*parts: str) -> Path:
    here = REPO.joinpath(*parts)
    if here.exists():
        return here
    other = os.environ.get("QSH_PUBLISHED_GRAPHS")
    if other and Path(other).joinpath(*parts).exists():
        return Path(other).joinpath(*parts)
    raise SystemExit(f"{'/'.join(parts)} is neither here nor under QSH_PUBLISHED_GRAPHS: run nothing")


# ---- data --------------------------------------------------------------------------------------------------------

def norm(u8: np.ndarray) -> np.ndarray:
    return ((u8.astype(np.float32) / 255.0 - 0.5) / 0.5)[:, None]


def breastmnist() -> dict:
    from qsh.models.datasets import raw

    d28, d64 = np.load(raw("medmnist", "breastmnist.npz")), np.load(raw("medmnist", "breastmnist_64.npz"))
    if hashlib.md5(raw("medmnist", "breastmnist.npz").read_bytes()).hexdigest() != "750601b1f35ba3300ea97c75c52ff8f6":
        raise SystemExit("breastmnist.npz is not MedMNIST+'s file: run nothing")
    if hashlib.md5(raw("medmnist", "breastmnist_64.npz").read_bytes()).hexdigest() != "742edef2a1fd1524b2efff4bd7ba9364":
        raise SystemExit("breastmnist_64.npz is not MedMNIST+'s file: run nothing")
    out = {}
    for s in ("train", "val", "test"):
        y = d28[f"{s}_labels"].ravel().astype(np.int64)
        if not np.array_equal(y, d64[f"{s}_labels"].ravel()):
            raise SystemExit(f"the 64 px {s} labels differ from the 28 px ones: run nothing")
        out[s] = {"x28": norm(d28[f"{s}_images"]), "x64": norm(d64[f"{s}_images"]), "y": y}
    if (len(out["train"]["y"]), len(out["val"]["y"]), len(out["test"]["y"]), int((out["test"]["y"] == 0).sum())) != (546, 78, 156, 42):
        raise SystemExit("BreastMNIST is not the 546/78/156 split with 42 malignant test images: run nothing")
    nd = json.loads(NEARDUP.read_text())
    out["judging"] = np.array(nd["judging_set"]["test_indices"])
    if len(out["judging"]) != 104 or int((out["test"]["y"][out["judging"]] == 0).sum()) != 36:
        raise SystemExit("the judging set is not the record's 104 test images with 36 malignant: run nothing")
    return out


def pool(name: str, size: int) -> np.ndarray:
    from qsh.models.datasets import artifacts

    rec = json.loads(POOLREC.read_text())[f"{name}_pool"]["cache"][str(size)]
    d = np.load(artifacts("breast_us_pool", Path(rec["file"]).name))
    if hashlib.sha256(d["images"].tobytes() + d["source"].tobytes()).hexdigest() != rec["sha256_of_arrays"]:
        raise SystemExit(f"the {name} pool at {size} px is not the EDA record's: run nothing")
    return norm(d["images"])


# ---- networks ----------------------------------------------------------------------------------------------------

def e1():
    from torch import nn

    def block(i, o, s):
        return [nn.Conv2d(i, o, 3, s, 1, bias=False), nn.BatchNorm2d(o), nn.ReLU()]

    class E1(nn.Module):
        def __init__(self):
            super().__init__()
            self.f = nn.Sequential(*block(1, 64, 1), *block(64, 64, 1), *block(64, 128, 2), *block(128, 128, 1),
                                   *block(128, 256, 2), *block(256, 256, 1), nn.AdaptiveAvgPool2d(1), nn.Flatten())
            self.d = nn.Linear(256, LATENT_E1)

        def forward(self, x):
            return self.d(self.f(x))

    return E1()


def e2():
    import torchvision
    from torch import nn

    class E2(nn.Module):
        def __init__(self):
            super().__init__()
            m = torchvision.models.resnet18(weights=None)
            m.conv1 = nn.Conv2d(1, 64, 7, 2, 3, bias=False)
            m.fc = nn.Identity()
            self.m = m

        def forward(self, x):
            return self.m(x)

    return E2()


def square_head(n_in: int):
    from torch import nn

    class Square(nn.Module):
        def forward(self, a):
            return a * a

    return nn.Sequential(nn.Linear(n_in, WIDTH), Square(), nn.Linear(WIDTH, 2))


def teacher():
    """The page's ResNet-18 in PyTorch, eval mode, and a function from images to (pooled features, logits)."""
    import torch
    from safetensors.torch import load_file

    model = MB.build_resnet("resnet18", 2, pretrained=False)
    model.load_state_dict(load_file(str(published("models", "medical_breastmnist_resnet18", "model.safetensors"))))
    model.eval()
    fc = model.fc
    model.fc = torch.nn.Identity()

    def run(x):
        f = model(x)
        return f, fc(f)

    return model, fc, run


def penultimate_onnx(x: np.ndarray) -> np.ndarray:
    import onnx
    import onnxruntime as ort

    m = onnx.load(str(published("models", "medical_breastmnist_resnet18", "onnx", "model.onnx")))
    last = [n for n in m.graph.node if n.op_type in ("Gemm", "MatMul")][-1]
    m.graph.output.append(onnx.helper.make_tensor_value_info(last.input[0], onnx.TensorProto.FLOAT, None))
    s = ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"])
    return s.run([last.input[0]], {"input": x})[0].reshape(len(x), -1)


# ---- augmentation (on the device, a batch at a time) ---------------------------------------------------------------

def augment(x, gen, *, area=(0.6, 1.0), aspect=(0.8, 1.25), rot=12.0, bc=0.15, gamma=(0.85, 1.15), blur=0.0,
            speckle=0.0):
    """Random resized crop, rotation and horizontal flip as one affine resampling, then brightness, contrast and gamma,
    optional Gaussian blur and multiplicative speckle. No vertical flip, no colour. Input and output are normalised."""
    import torch
    import torch.nn.functional as F

    b, _, h, w = x.shape
    dev = x.device

    def u(lo, hi):
        return lo + (hi - lo) * torch.rand(b, generator=gen, device="cpu").to(dev)

    s = torch.sqrt(u(*area))
    r = torch.exp(u(math.log(aspect[0]), math.log(aspect[1])))
    sx, sy = s * torch.sqrt(r), s / torch.sqrt(r)
    sx, sy = sx.clamp(max=1.0), sy.clamp(max=1.0)
    th = u(-rot, rot) * math.pi / 180
    flip = torch.where(torch.rand(b, generator=gen).to(dev) < 0.5, -1.0, 1.0)
    tx, ty = u(-1, 1) * (1 - sx), u(-1, 1) * (1 - sy)
    cos, sin = torch.cos(th), torch.sin(th)
    theta = torch.stack([torch.stack([sx * cos * flip, -sy * sin, tx], 1), torch.stack([sx * sin * flip, sy * cos, ty], 1)], 1)
    grid = F.affine_grid(theta, (b, 1, h, w), align_corners=False)
    v = F.grid_sample((x + 1) / 2, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    v = v + u(-bc, bc).view(b, 1, 1, 1)
    mean = v.mean(dim=(2, 3), keepdim=True)
    v = ((v - mean) * u(1 - bc, 1 + bc).view(b, 1, 1, 1) + mean).clamp(0, 1)
    v = v.clamp_min(1e-6) ** u(*gamma).view(b, 1, 1, 1)
    if blur > 0:
        sig = u(0.1, blur)
        k = torch.arange(-2, 3, device=dev, dtype=v.dtype)
        g = torch.exp(-(k[None] ** 2) / (2 * sig[:, None] ** 2))
        g = g / g.sum(1, keepdim=True)
        kern = (g[:, :, None] * g[:, None, :])[:, None]
        apply = (torch.rand(b, generator=gen).to(dev) < 0.5).view(b, 1, 1, 1)
        blurred = F.conv2d(v.view(1, b, h, w), kern, padding=2, groups=b).view(b, 1, h, w)
        v = torch.where(apply, blurred, v)
    if speckle > 0:
        shape = 1.0 / speckle ** 2
        noise = torch.distributions.Gamma(torch.full((b, 1, h, w), shape, device=dev),
                                          torch.full((b, 1, h, w), shape, device=dev)).sample()
        v = (v * noise).clamp(0, 1)
    return v * 2 - 1


def cosine_lr(opt, base, epoch, warmup, total):
    lr = base * (epoch + 1) / warmup if epoch < warmup else 0.5 * base * (1 + math.cos(math.pi * (epoch - warmup) / max(1, total - warmup)))
    for g in opt.param_groups:
        g["lr"] = lr
    return lr


def rankme(feat: np.ndarray) -> float:
    """Garrido et al. (ICML 2023): exp of the entropy of the normalised singular values."""
    s = np.linalg.svd(feat.astype(np.float64), compute_uv=False)
    p = s / s.sum() + 1e-7
    return float(np.exp(-(p * np.log(p)).sum()))


# ---- metrics ------------------------------------------------------------------------------------------------------

def auc(y: np.ndarray, score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    return round(float(roc_auc_score(y, score)), 6)


def hanley_mcneil_se(a: float, n_abnormal: int, n_normal: int) -> float:
    q1, q2 = a / (2 - a), 2 * a * a / (1 + a)
    return math.sqrt((a * (1 - a) + (n_abnormal - 1) * (q1 - a * a) + (n_normal - 1) * (q2 - a * a)) / (n_abnormal * n_normal))


def summarise(scores: dict, data: dict, teacher_test: np.ndarray) -> dict:
    """Per seed: validation AUC (truth), test AUC on the judging set and on all 156, both classes predicted, agreement
    with the teacher's decisions on the judging set."""
    j = data["judging"]
    yv, yt = data["val"]["y"], data["test"]["y"]
    out = {}
    for seed, (sv, st) in scores.items():
        pred = (st > 0).astype(int)
        out[str(seed)] = {"val_auc": auc(yv, sv), "test_auc_judging": auc(yt[j], st[j]), "test_auc_all_156": auc(yt, st),
                          "predicts_both_classes": bool(len(set(pred[j].tolist())) == 2),
                          "agrees_with_teacher_judging": round(float(np.mean(pred[j] == (teacher_test[j] > 0))), 6)}
    return out


# ---- training ------------------------------------------------------------------------------------------------------

def fit_square_head(seed, encode, centre, scale, data, teacher_run, size, work_name, dev):
    """The square head on standardised latents, on the teacher's soft labels (KL at temperature 4, times 16) of fresh
    augmented views of the 546 training images through the frozen encoder; early stopping on validation AUC against
    the truth labels. `encode(x)` maps a normalised batch at `size` px to latents on the device."""
    import torch
    import torch.nn.functional as F

    from qsh.models import train

    train.seed_everything(seed)
    gen = torch.Generator().manual_seed(seed)
    head = square_head(len(centre)).to(dev)
    opt = torch.optim.Adam(head.parameters(), lr=HEAD["lr"])
    c, s = torch.tensor(centre, device=dev, dtype=torch.float32), torch.tensor(scale, device=dev, dtype=torch.float32)
    xtr = torch.tensor(data["train"][f"x{size}"], device=dev)
    zva = torch.tensor((data["val"]["z"] - centre) / scale, device=dev, dtype=torch.float32)
    best, best_epoch, state, since = -1.0, 0, None, 0
    for epoch in range(1, HEAD["epochs"] + 1):
        head.train()
        perm = torch.randperm(len(xtr), generator=gen).to(dev)
        for i in range(0, len(xtr), HEAD["batch"]):
            xb = augment(xtr[perm[i:i + HEAD["batch"]]], gen)
            with torch.no_grad():
                z = (encode(xb) - c) / s
                t28 = xb if size == 28 else F.interpolate(xb, size=(28, 28), mode="area")
                soft = F.softmax(teacher_run(t28)[1] / TEMP, dim=1)
            opt.zero_grad()
            loss = F.kl_div(F.log_softmax(head(z) / TEMP, dim=1), soft, reduction="batchmean") * TEMP * TEMP
            loss.backward()
            opt.step()
        head.eval()
        with torch.no_grad():
            lv = head(zva).cpu().numpy()
        v = auc(data["val"]["y"], lv[:, 1] - lv[:, 0])
        if v > best:
            best, best_epoch, since = v, epoch, 0
            state = {k: t.detach().clone() for k, t in head.state_dict().items()}
        else:
            since += 1
            if since >= HEAD["patience"]:
                break
    head.load_state_dict(state)
    head.eval()
    return head, {"head_best_epoch": best_epoch, "head_epochs_run": epoch}


def head_weights(head, centre, scale) -> dict:
    return {"kind": "dense-bn-square-dense", "n_in": len(centre), "width": WIDTH, "centre": [float(v) for v in centre],
            "scale": [float(v) for v in scale], "clip": 1e9,
            "w1": head[0].weight.detach().cpu().double().numpy().tolist(), "b1": head[0].bias.detach().cpu().double().numpy().tolist(),
            "w2": head[2].weight.detach().cpu().double().numpy().tolist(), "b2": head[2].bias.detach().cpu().double().numpy().tolist(),
            "classes": ["malignant", "normal/benign"], "ckks": SETS}


def square_scores(w: dict, z: np.ndarray) -> np.ndarray:
    zs = np.clip((z - np.array(w["centre"])) / np.array(w["scale"]), -w["clip"], w["clip"])
    h = zs @ np.array(w["w1"]).T + np.array(w["b1"])
    lg = (h * h) @ np.array(w["w2"]).T + np.array(w["b2"])
    return lg[:, 1] - lg[:, 0]


def export_onnx(model, size: int, path: Path) -> None:
    import torch

    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 1, size, size), str(path), input_names=["input"], output_names=["latent"],
                      dynamic_axes={"input": {0: "n"}, "latent": {0: "n"}}, opset_version=17, dynamo=False)


def onnx_latents(path: Path, xs: dict) -> dict:
    import onnxruntime as ort

    s = ort.InferenceSession(str(path), providers=["CPUExecutionProvider"])
    return {k: s.run(None, {"input": x})[0].astype(np.float64) for k, x in xs.items()}


def set_latents(data: dict, lat: dict) -> None:
    for k in ("train", "val", "test"):
        data[k]["z"] = lat[k]


def stage_control(work: Path) -> int:
    import onnxruntime as ort
    import torch
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader, TensorDataset

    from qsh.ai.cnn_layers import downsample
    from qsh.models import metrics, train

    check_preregistration()
    work.mkdir(parents=True, exist_ok=True)
    data = breastmnist()
    to14 = lambda x: np.asarray(downsample(x, 14), dtype=np.float32)                # noqa: E731
    x14 = {k: to14(data[k]["x28"]) for k in ("train", "val", "test")}
    sess = ort.InferenceSession(str(published("models", "medical_breastmnist_resnet18", "onnx", "model.onnx")),
                                providers=["CPUExecutionProvider"])
    tlog = {k: sess.run(None, {"input": data[k]["x28"]})[0] for k in ("train", "val", "test")}
    t_tr, t_va = tlog["train"].argmax(1), tlog["val"].argmax(1)
    counts = np.bincount(t_tr, minlength=2).astype(np.float64)
    weight = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)), dtype=torch.float32)
    sq_rec = json.loads(SQ.RECORD.read_text())
    scores = {}
    for seed in SEEDS:
        train.seed_everything(seed)
        model = SQ.square_student()
        res = train.train_torch(
            "medical_square_student.square", model,
            DataLoader(TensorDataset(torch.tensor(x14["train"]), torch.tensor(t_tr)), batch_size=32, shuffle=True),
            DataLoader(TensorDataset(torch.tensor(x14["val"]), torch.tensor(t_va)), batch_size=256),
            metric_fn=lambda y, p: metrics.auroc(y, p), metric_name="auc",
            loss_fn=torch.nn.CrossEntropyLoss(weight=weight.to(train._device())),
            cfg=train.TrainConfig(epochs=120, batch_size=32, lr=2e-3, patience=25, seed=seed),
            out_dir=work / f"control_seed{seed}", extra_manifest={"role": f"control refit, seed {seed}"})
        model.load_state_dict(load_file(res.checkpoint))
        model.cpu().eval()                  # the trainer leaves it on the GPU; the scores are taken on the CPU
        with torch.no_grad():
            lv = model(torch.tensor(x14["val"])).numpy()
            lt = model(torch.tensor(x14["test"])).numpy()
        scores[seed] = (lv[:, 1] - lv[:, 0], lt[:, 1] - lt[:, 0])
    exp = int(sq_rec["criteria"]["export_seed"])
    recorded = sq_rec["arms"]["square"][str(exp)]["test_auc"]
    got = auc(data["test"]["y"], scores[exp][1])
    if abs(got - recorded) > 1e-6:
        raise SystemExit(f"the control refitted scores {got} on its exported seed {exp}, not the record's {recorded}: stop")
    teacher_test = tlog["test"][:, 1] - tlog["test"][:, 0]
    control = summarise(scores, data, teacher_test)
    c = float(np.mean([control[str(s)]["test_auc_judging"] for s in SEEDS]))
    m = hanley_mcneil_se(c, 36, 68)
    np.savez(work / "control_scores.npz", **{f"val_{s}": scores[s][0] for s in SEEDS}, **{f"test_{s}": scores[s][1] for s in SEEDS},
             teacher_test=teacher_test)
    out = MEAS / f"medical-encoder-head-second-{date.today().isoformat()}.json"
    (work / "record_path.txt").write_text(str(out) + "\n")
    tj = data["judging"]
    record = {
        "preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
        "judging_set": {"record": str(NEARDUP.relative_to(REPO)), "images": int(len(tj)),
                        "malignant": int((data["test"]["y"][tj] == 0).sum())},
        "pools": {"record": str(POOLREC.relative_to(REPO))},
        "teacher": {"test_auc_judging": auc(data["test"]["y"][tj], teacher_test[tj]),
                    "test_auc_all_156": auc(data["test"]["y"], teacher_test)},
        "control": {"seeds": control, "exported_seed": exp, "exported_test_auc_all_156": got,
                    "recorded_exported_test_auc_all_156": recorded, "mean_test_auc_judging": c,
                    "margin_hanley_mcneil": m, "threshold": c + m},
        "arms": {}, "criteria": {}, "c1b_judged": C1B_JUDGED,
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None}}
    save_record(work, record)
    print(f"control: mean {c:.4f} on the judging set, margin {m:.4f}, threshold {c + m:.4f}", flush=True)
    return 0


def full_fp32() -> None:
    """TF32 off for convolutions and matrix products: with it on, the teacher's pooled features on this GPU are 1.2e-2
    from its ONNX graph's (the 1e-4 check stops the run); off, 8.3e-5. The arms' stages run in full float32; the
    control's refit keeps its trainer's own settings, under which it reproduced its record."""
    import torch

    torch.backends.cudnn.allow_tf32 = False
    torch.backends.cuda.matmul.allow_tf32 = False


def _teacher_on(dev):
    import torch

    model, fc, run = teacher()
    model.to(dev)
    fc.to(dev)

    def go(x):
        with torch.no_grad():
            return run(x)

    return model, fc, go


def stage_r1(work: Path) -> int:
    import torch
    import torch.nn.functional as F

    from qsh.models import train

    check_preregistration()
    full_fp32()
    record = load_record(work)
    data = breastmnist()
    dev = train._device()
    tmodel, fc, trun = _teacher_on(dev)
    ftr_torch = trun(torch.tensor(data["train"]["x28"], device=dev))[0].cpu().numpy()
    ftr_onnx = penultimate_onnx(data["train"]["x28"])
    torch_vs_onnx = float(np.max(np.abs(ftr_torch - ftr_onnx)))
    if torch_vs_onnx > 1e-4:
        raise SystemExit(f"the teacher's PyTorch features are {torch_vs_onnx:.2e} from its ONNX graph's: run nothing")
    mu, sd = ftr_torch.astype(np.float64).mean(0), ftr_torch.astype(np.float64).std(0)
    sd[sd == 0] = 1.0

    def confidence(logits):
        out = {}
        for t in (1.0, TEMP):
            p = F.softmax(logits / t, dim=1)
            out[f"temperature_{t:g}"] = {"mean_max_probability": round(float(p.max(1).values.mean()), 6),
                                         "mean_entropy_nats": round(float(-(p * p.clamp_min(1e-12).log()).sum(1).mean()), 6)}
        return out

    gen0 = torch.Generator().manual_seed(0)
    xtr_d = torch.tensor(data["train"]["x28"], device=dev)
    aug_logits = torch.cat([trun(augment(xtr_d, gen0))[1] for _ in range(10)])
    teacher_confidence = {"train": confidence(trun(xtr_d)[1]),
                          "val": confidence(trun(torch.tensor(data["val"]["x28"], device=dev))[1]),
                          "augmented_train_ten_views": confidence(aug_logits)}
    mu_t, sd_t = torch.tensor(mu, device=dev, dtype=torch.float32), torch.tensor(sd, device=dev, dtype=torch.float32)
    transfer = torch.tensor(pool("breast", 28), device=dev)
    xva = torch.tensor(data["val"]["x28"], device=dev)
    with torch.no_grad():
        fva = (trun(xva)[0] - mu_t) / sd_t
    teacher_test = np.load(work / "control_scores.npz")["teacher_test"]
    W_t, b_t = fc.weight.detach().cpu().double().numpy(), fc.bias.detach().cpu().double().numpy()
    scores_a, scores_b, seeds_info = {}, {}, {}
    for seed in SEEDS:
        started = time.time()
        train.seed_everything(seed)
        gen = torch.Generator().manual_seed(seed)
        enc, proj = e1().to(dev), torch.nn.Linear(LATENT_E1, 512).to(dev)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(proj.parameters()), lr=R1["lr"], weight_decay=R1["wd"])
        best, kept, state, curve = float("inf"), 0, None, []
        for epoch in range(R1["epochs"]):
            cosine_lr(opt, R1["lr"], epoch, R1["warmup"], R1["epochs"])
            enc.train(); proj.train()
            perm = torch.randperm(len(transfer), generator=gen).to(dev)
            for i in range(0, len(transfer), R1["batch"]):
                xb = augment(transfer[perm[i:i + R1["batch"]]], gen)
                lam = torch.rand(len(xb), generator=gen).to(dev).view(-1, 1, 1, 1)
                xb = lam * xb + (1 - lam) * xb[torch.randperm(len(xb), generator=gen).to(dev)]
                with torch.no_grad():
                    target = (trun(xb)[0] - mu_t) / sd_t
                opt.zero_grad()
                F.mse_loss(proj(enc(xb)), target).backward()
                opt.step()
            if (epoch + 1) % R1["every"] == 0:
                enc.eval(); proj.eval()
                with torch.no_grad():
                    v = float(F.mse_loss(proj(enc(xva)), fva).item())
                curve.append([epoch + 1, round(v, 8)])
                if v < best:
                    best, kept = v, epoch + 1
                    state = ({k: t.detach().clone() for k, t in enc.state_dict().items()},
                             {k: t.detach().clone() for k, t in proj.state_dict().items()})
        enc.load_state_dict(state[0]); proj.load_state_dict(state[1])
        path = work / f"r1_e1_seed{seed}.onnx"
        export_onnx(enc, 28, path)
        lat = onnx_latents(path, {k: data[k]["x28"] for k in ("train", "val", "test")})
        # R1a: the teacher's classifier composed with the projector and the standardisation, one affine map
        P_W, P_b = proj.weight.detach().cpu().double().numpy(), proj.bias.detach().cpu().double().numpy()
        A = W_t @ (sd[:, None] * P_W)
        cvec = W_t @ (sd * P_b + mu) + b_t
        (work / f"r1a_head_seed{seed}.json").write_text(json.dumps({"kind": "linear", "n_in": LATENT_E1, "W": A.tolist(),
                                                                     "b": cvec.tolist()}))
        la = {k: lat[k] @ A.T + cvec for k in ("val", "test")}
        scores_a[seed] = (la["val"][:, 1] - la["val"][:, 0], la["test"][:, 1] - la["test"][:, 0])
        # R1b: the square head on soft labels through the frozen encoder
        enc.to(dev).eval()
        set_latents(data, lat)
        centre, scale = lat["train"].mean(0), lat["train"].std(0)
        scale[scale == 0] = 1.0
        head, hinfo = fit_square_head(seed, lambda x: enc(x), centre, scale, data, trun, 28, "r1b", dev)
        w = head_weights(head, centre, scale)
        (work / f"r1b_head_seed{seed}.json").write_text(json.dumps(w))
        scores_b[seed] = (square_scores(w, lat["val"]), square_scores(w, lat["test"]))
        seeds_info[str(seed)] = {"kept_epoch": kept, "validation_feature_loss": best, "curve": curve, **hinfo,
                                 "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                                 "onnx_bytes": path.stat().st_size, "seconds": round(time.time() - started, 1)}
        print(f"  R1 seed {seed}: kept epoch {kept}, feature loss {best:.4f}; R1a test (judging) "
              f"{auc(data['test']['y'][data['judging']], scores_a[seed][1][data['judging']]):.4f}, R1b "
              f"{auc(data['test']['y'][data['judging']], scores_b[seed][1][data['judging']]):.4f}", flush=True)
    record["teacher"]["torch_vs_onnx_features_max_abs"] = torch_vs_onnx
    record["environment"]["arms_tf32"] = False
    record["teacher"]["confidence"] = teacher_confidence
    record["arms"]["R1a"] = {"encoder": "E1", "head": "the teacher's classifier composed with P (linear)",
                             "seeds": summarise(scores_a, data, teacher_test), "encoders": seeds_info}
    record["arms"]["R1b"] = {"encoder": "E1 (the R1 encoders)", "head": "square, soft labels",
                             "seeds": summarise(scores_b, data, teacher_test)}
    np.savez(work / "r1_scores.npz", **{f"a_val_{s}": scores_a[s][0] for s in SEEDS}, **{f"a_test_{s}": scores_a[s][1] for s in SEEDS},
             **{f"b_val_{s}": scores_b[s][0] for s in SEEDS}, **{f"b_test_{s}": scores_b[s][1] for s in SEEDS})
    save_record(work, record)
    return 0


def nt_xent(z1, z2, tau):
    import torch
    import torch.nn.functional as F

    z = F.normalize(torch.cat([z1, z2]), dim=1)
    sim = z @ z.T / tau
    n = len(z1)
    sim.fill_diagonal_(float("-inf"))
    target = torch.cat([torch.arange(n, 2 * n), torch.arange(0, n)]).to(z.device)
    return F.cross_entropy(sim, target)


def simclr_encoder(seed, images64, cfg, data, dev, tag):
    import torch
    from torch import nn

    from qsh.models import train

    train.seed_everything(seed)
    gen = torch.Generator().manual_seed(seed)
    enc = e2().to(dev)
    proj = nn.Sequential(nn.Linear(512, 512), nn.BatchNorm1d(512), nn.ReLU(), nn.Linear(512, 128)).to(dev)
    opt = torch.optim.AdamW(list(enc.parameters()) + list(proj.parameters()), lr=cfg["lr"], weight_decay=cfg["wd"])
    x = torch.tensor(images64, device=dev)
    xva = torch.tensor(data["val"]["x64"], device=dev)
    best, kept, state, curve = -1.0, 0, None, []
    steps = len(x) // cfg["batch"]
    for epoch in range(cfg["epochs"]):
        cosine_lr(opt, cfg["lr"], epoch, cfg["warmup"], cfg["epochs"])
        enc.train(); proj.train()
        perm = torch.randperm(len(x), generator=gen).to(dev)
        for i in range(steps):
            xb = x[perm[i * cfg["batch"]:(i + 1) * cfg["batch"]]]
            v1 = augment(xb, gen, area=(0.35, 1.0), rot=15.0, blur=1.0, speckle=0.1)
            v2 = augment(xb, gen, area=(0.35, 1.0), rot=15.0, blur=1.0, speckle=0.1)
            opt.zero_grad()
            nt_xent(proj(enc(v1)), proj(enc(v2)), cfg["tau"]).backward()
            opt.step()
        if (epoch + 1) % cfg["every"] == 0:
            enc.eval()
            with torch.no_grad():
                rk = rankme(enc(xva).cpu().numpy())
            curve.append([epoch + 1, round(rk, 4)])
            if rk > best:
                best, kept = rk, epoch + 1
                state = {k: t.detach().clone() for k, t in enc.state_dict().items()}
    enc.load_state_dict(state)
    enc.eval()
    return enc, {"kept_epoch": kept, "rankme": best, "curve": curve}


def _label_free_arm(work: Path, name: str, images64: np.ndarray, cfg: dict) -> int:
    from qsh.models import train

    full_fp32()
    record = load_record(work)
    data = breastmnist()
    dev = train._device()
    _, _, trun = _teacher_on(dev)
    teacher_test = np.load(work / "control_scores.npz")["teacher_test"]
    scores, info = {}, {}
    for seed in SEEDS:
        started = time.time()
        enc, einfo = simclr_encoder(seed, images64, cfg, data, dev, name)
        from safetensors.torch import save_file

        state_path = work / f"{name.lower()}_e2_seed{seed}.safetensors"
        save_file({k: t.detach().cpu().contiguous() for k, t in enc.state_dict().items()}, str(state_path))
        einfo["state_sha256"] = hashlib.sha256(state_path.read_bytes()).hexdigest()
        path = work / f"{name.lower()}_e2_seed{seed}.onnx"
        export_onnx(enc, 64, path)
        lat = onnx_latents(path, {k: data[k]["x64"] for k in ("train", "val", "test")})
        set_latents(data, lat)
        centre, scale = lat["train"].mean(0), lat["train"].std(0)
        scale[scale == 0] = 1.0
        enc.to(dev).eval()
        head, hinfo = fit_square_head(seed, lambda x: enc(x), centre, scale, data, trun, 64, name, dev)
        w = head_weights(head, centre, scale)
        (work / f"{name.lower()}_head_seed{seed}.json").write_text(json.dumps(w))
        scores[seed] = (square_scores(w, lat["val"]), square_scores(w, lat["test"]))
        info[str(seed)] = {**einfo, **hinfo, "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                           "onnx_bytes": path.stat().st_size, "seconds": round(time.time() - started, 1)}
        print(f"  {name} seed {seed}: kept epoch {einfo['kept_epoch']}, RankMe {einfo['rankme']:.2f}; test (judging) "
              f"{auc(data['test']['y'][data['judging']], scores[seed][1][data['judging']]):.4f}", flush=True)
    record["arms"][name] = {"encoder": "E2 (ResNet-18, 64 x 64), SimCLR", "head": "square, soft labels",
                            "seeds": summarise(scores, data, teacher_test), "encoders": info}
    np.savez(work / f"{name.lower()}_scores.npz", **{f"val_{s}": scores[s][0] for s in SEEDS},
             **{f"test_{s}": scores[s][1] for s in SEEDS})
    save_record(work, record)
    return 0


def stage_r2(work: Path) -> int:
    check_preregistration()
    return _label_free_arm(work, "R2", pool("breast", 64), R2)


def stage_r2g(work: Path) -> int:
    check_preregistration()
    return _label_free_arm(work, "R2g", np.concatenate([pool("breast", 64), pool("general", 64)]), R2G)


def exported_seed(arm: dict) -> int:
    return max(SEEDS, key=lambda s: (arm["seeds"][str(s)]["val_auc"], -s))


def stage_r3(work: Path) -> int:
    import onnxruntime as ort
    import torch
    import torch.nn.functional as F

    from qsh.models import train

    check_preregistration()
    full_fp32()
    record = load_record(work)
    if "R2" not in record["arms"]:
        raise SystemExit("R3 needs R2's exported seed: run r2 first")
    data = breastmnist()
    dev = train._device()
    _, _, trun = _teacher_on(dev)
    teacher_test = np.load(work / "control_scores.npz")["teacher_test"]
    r2_seed = exported_seed(record["arms"]["R2"])
    r2_path = work / f"r2_e2_seed{r2_seed}.onnx"
    if hashlib.sha256(r2_path.read_bytes()).hexdigest() != record["arms"]["R2"]["encoders"][str(r2_seed)]["onnx_sha256"]:
        raise SystemExit("R2's exported encoder is not the record's: run nothing")
    # R2's exported encoder in PyTorch on the device, from its saved state, held to its ONNX graph first.
    from safetensors.torch import load_file

    state_path = work / f"r2_e2_seed{r2_seed}.safetensors"
    if hashlib.sha256(state_path.read_bytes()).hexdigest() != record["arms"]["R2"]["encoders"][str(r2_seed)]["state_sha256"]:
        raise SystemExit("R2's exported state is not the record's: run nothing")
    t_enc = e2()
    t_enc.load_state_dict(load_file(str(state_path)))
    t_enc.to(dev).eval()
    sess = ort.InferenceSession(str(r2_path), providers=["CPUExecutionProvider"])
    g_tr = sess.run(None, {"input": data["train"]["x64"]})[0].astype(np.float64)
    with torch.no_grad():
        g_torch = t_enc(torch.tensor(data["train"]["x64"], device=dev)).cpu().numpy()
    r2_torch_vs_onnx = float(np.max(np.abs(g_torch - g_tr)))
    if r2_torch_vs_onnx > 1e-3:
        raise SystemExit(f"R2's PyTorch encoder is {r2_torch_vs_onnx:.2e} from its ONNX graph: run nothing")
    gmu, gsd = g_tr.mean(0), g_tr.std(0)
    gsd[gsd == 0] = 1.0
    gmu_t, gsd_t = torch.tensor(gmu, device=dev, dtype=torch.float32), torch.tensor(gsd, device=dev, dtype=torch.float32)
    transfer = torch.tensor(pool("breast", 64), device=dev)
    xva64 = torch.tensor(data["val"]["x64"], device=dev)

    def teach(x64):
        with torch.no_grad():
            return t_enc(x64)

    gva = (teach(xva64) - gmu_t) / gsd_t
    xva28 = F.interpolate(xva64, size=(28, 28), mode="area")
    scores, info = {}, {}
    for seed in SEEDS:
        started = time.time()
        train.seed_everything(seed)
        gen = torch.Generator().manual_seed(seed)
        enc, proj = e1().to(dev), torch.nn.Linear(LATENT_E1, 512).to(dev)
        opt = torch.optim.AdamW(list(enc.parameters()) + list(proj.parameters()), lr=R3["lr"], weight_decay=R3["wd"])
        best, kept, state, curve = float("inf"), 0, None, []
        for epoch in range(R3["epochs"]):
            cosine_lr(opt, R3["lr"], epoch, R3["warmup"], R3["epochs"])
            enc.train(); proj.train()
            perm = torch.randperm(len(transfer), generator=gen).to(dev)
            for i in range(0, len(transfer), R3["batch"]):
                v64 = augment(transfer[perm[i:i + R3["batch"]]], gen)
                target = (teach(v64) - gmu_t) / gsd_t
                opt.zero_grad()
                (1 - F.cosine_similarity(proj(enc(F.interpolate(v64, size=(28, 28), mode="area"))), target).mean()).backward()
                opt.step()
            if (epoch + 1) % R3["every"] == 0:
                enc.eval(); proj.eval()
                with torch.no_grad():
                    v = float((1 - F.cosine_similarity(proj(enc(xva28)), gva)).mean().item())
                curve.append([epoch + 1, round(v, 8)])
                if v < best:
                    best, kept = v, epoch + 1
                    state = {k: t.detach().clone() for k, t in enc.state_dict().items()}
        enc.load_state_dict(state)
        path = work / f"r3_e1_seed{seed}.onnx"
        export_onnx(enc, 28, path)
        lat = onnx_latents(path, {k: data[k]["x28"] for k in ("train", "val", "test")})
        set_latents(data, lat)
        centre, scale = lat["train"].mean(0), lat["train"].std(0)
        scale[scale == 0] = 1.0
        enc.to(dev).eval()
        head, hinfo = fit_square_head(seed, lambda x: enc(x), centre, scale, data, trun, 28, "r3", dev)
        w = head_weights(head, centre, scale)
        (work / f"r3_head_seed{seed}.json").write_text(json.dumps(w))
        scores[seed] = (square_scores(w, lat["val"]), square_scores(w, lat["test"]))
        rk = rankme(lat["val"])
        info[str(seed)] = {"kept_epoch": kept, "validation_cosine_loss": best, "curve": curve, "rankme": rk, **hinfo,
                           "onnx_sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "onnx_bytes": path.stat().st_size,
                           "seconds": round(time.time() - started, 1)}
        print(f"  R3 seed {seed}: kept epoch {kept}, cosine loss {best:.4f}; test (judging) "
              f"{auc(data['test']['y'][data['judging']], scores[seed][1][data['judging']]):.4f}", flush=True)
    record["arms"]["R3"] = {"encoder": "E1, distilled from R2's exported seed without labels", "teacher_seed": r2_seed,
                            "teacher_torch_vs_onnx_max_abs": r2_torch_vs_onnx,
                            "head": "square, soft labels", "seeds": summarise(scores, data, teacher_test), "encoders": info}
    np.savez(work / "r3_scores.npz", **{f"val_{s}": scores[s][0] for s in SEEDS}, **{f"test_{s}": scores[s][1] for s in SEEDS})
    save_record(work, record)
    return 0


def _scores_of(work: Path, arm: str, seed: int) -> np.ndarray:
    if arm in ("R1a", "R1b"):
        return np.load(work / "r1_scores.npz")[f"{'a' if arm == 'R1a' else 'b'}_test_{seed}"]
    return np.load(work / f"{arm.lower()}_scores.npz")[f"test_{seed}"]


def stage_evaluate(work: Path) -> int:
    from qsh.models import metrics

    check_preregistration()
    record = load_record(work)
    data = breastmnist()
    j, yj = data["judging"], data["test"]["y"][data["judging"]]
    missing = [a for a in (*JUDGED, "R2g") if a not in record["arms"]]
    if missing:
        raise SystemExit(f"arms not yet run: {missing}")
    ctl = np.load(work / "control_scores.npz")[f"test_{record['control']['exported_seed']}"]
    thr = record["control"]["threshold"]
    pvals, crit = {}, {}
    for arm in (*JUDGED, "R2g"):
        a = record["arms"][arm]
        a["mean_test_auc_judging"] = float(np.mean([a["seeds"][str(s)]["test_auc_judging"] for s in SEEDS]))
        a["mean_test_auc_all_156"] = float(np.mean([a["seeds"][str(s)]["test_auc_all_156"] for s in SEEDS]))
        a["mean_val_auc"] = float(np.mean([a["seeds"][str(s)]["val_auc"] for s in SEEDS]))
        a["exported_seed"] = exported_seed(a)
        d = metrics.delong_paired(yj, _scores_of(work, arm, a["exported_seed"])[j], ctl[j])
        a["paired_delong_vs_control"] = d
        if arm in JUDGED:
            pvals[arm] = d["p_one_sided"]
    h = metrics.holm(pvals, ALPHA)
    for arm in JUDGED:
        a = record["arms"][arm]
        c1a = bool(a["mean_test_auc_judging"] >= thr)
        c1b = bool(h["rejected"][arm])
        rk_ok = True
        if arm in ("R2", "R3"):
            rk_ok = all(a["encoders"][str(s)]["rankme"] >= RANKME_FLOOR for s in SEEDS)
        c2 = bool(all(a["seeds"][str(s)]["test_auc_judging"] >= FLOOR and a["seeds"][str(s)]["predicts_both_classes"]
                      for s in SEEDS) and rk_ok)
        c3 = bool((LATENT_E1 if arm != "R2" else 512) <= SETS["A2"]["N"] // 2)
        crit[arm] = {"1a_mean_at_least_the_threshold": c1a, "1b_paired_delong_rejected_by_holm": c1b,
                     "1_closer_to_the_teacher": bool(c1a and (c1b or not C1B_JUDGED)), "2_no_collapse": c2,
                     "3_latent_fits_the_slots": c3, "holm_adjusted_p": h["adjusted_p"][arm]}
    record["criteria"] = {"threshold": thr, "holm": h, "arms": crit}
    save_record(work, record)
    for arm in (*JUDGED, "R2g"):
        a = record["arms"][arm]
        print(f"{arm}: mean judging {a['mean_test_auc_judging']:.4f} (all 156 {a['mean_test_auc_all_156']:.4f}), "
              f"exported seed {a['exported_seed']}, one-sided p {a['paired_delong_vs_control']['p_one_sided']:.4f}",
              crit.get(arm, "reported"), flush=True)
    return 0


def _exported_files(work: Path, record: dict, arm: str) -> tuple[Path, Path, int]:
    s = record["arms"][arm]["exported_seed"]
    enc = {"R1a": f"r1_e1_seed{s}.onnx", "R1b": f"r1_e1_seed{s}.onnx", "R2": f"r2_e2_seed{s}.onnx",
           "R3": f"r3_e1_seed{s}.onnx"}[arm]
    head = {"R1a": f"r1a_head_seed{s}.json", "R1b": f"r1b_head_seed{s}.json", "R2": f"r2_head_seed{s}.json",
            "R3": f"r3_head_seed{s}.json"}[arm]
    return work / enc, work / head, 64 if arm == "R2" else 28


SQUARE_HARNESS = r"""
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
const [WEB, OUT, FILE, SET, RUNS] = process.argv.slice(2);
const { build } = createRequire(WEB + "/package.json")("esbuild");
const wasm = resolve(WEB, "node_modules/node-seal/dist/seal_throws.wasm");
await build({
  stdin: { contents: `export * from ${JSON.stringify(resolve(WEB, "src/lib/clientFHESquareTabular"))};`,
           resolveDir: WEB, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: OUT, logLevel: "error",
  plugins: [{ name: "wasm-url", setup(b) {
    b.onResolve({ filter: /seal_throws\.wasm\?url$/ }, () => ({ path: "sealwasm", namespace: "wasmurl" }));
    b.onLoad({ filter: /.*/, namespace: "wasmurl" },
             () => ({ contents: `export default ${JSON.stringify(wasm)};`, loader: "js" }));
  } }],
});
const m = await import(`file://${OUT}`);
const f = JSON.parse(readFileSync(FILE, "utf8"));
const w = f.weights, raw = f.raw, k = w.b2.length;
const z = new Float64Array(raw.length * w.n_in);
raw.forEach((x, r) => z.set(m.scaleRow(w, x), r * w.n_in));
for (let run = 0; run < Number(RUNS); run++) {
  const r = await m.runSquareTabular(w, z, raw.length, SET);
  let wide = 0;
  for (let i = 0; i < r.rows; i++) {
    const margin = Math.abs(r.plain[k * i + 1] - r.plain[k * i]);
    const differ = m.argmaxAt(r.logits, k * i, k) !== m.argmaxAt(r.plain, k * i, k);
    if (differ && margin > 2 * r.maxAbsError) wide++;
  }
  console.log(JSON.stringify({ set: SET, run, rows: r.rows, maxAbsError: r.maxAbsError, decisionsDiffer: r.decisionsDiffer,
                               widerMarginChanged: wide }));
}
"""

LINEAR_HARNESS = r"""
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
const [WEB, OUT, FILE, RUNS] = process.argv.slice(2);
const { build } = createRequire(WEB + "/package.json")("esbuild");
const wasm = resolve(WEB, "node_modules/node-seal/dist/seal_throws.wasm");
await build({
  stdin: { contents: `export { encryptedLinearBatch } from ${JSON.stringify(resolve(WEB, "src/lib/clientFHE"))};`,
           resolveDir: WEB, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: OUT, logLevel: "error", loader: { ".json": "json" },
  define: { "import.meta.env": '{"BASE_URL":"/"}' },
  plugins: [{ name: "wasm-url", setup(b) {
    b.onResolve({ filter: /seal_throws\.wasm\?url$/ }, () => ({ path: "sealwasm", namespace: "wasmurl" }));
    b.onLoad({ filter: /.*/, namespace: "wasmurl" },
             () => ({ contents: `export default ${JSON.stringify(wasm)};`, loader: "js" }));
  } }],
});
const f = JSON.parse(readFileSync(FILE, "utf8"));
const w = f.weights, raw = f.raw, n = raw.length;
for (let run = 0; run < Number(RUNS); run++) {
  // a fresh module instance a run: the linear path keeps one SEAL context a module, so this is a fresh key set
  const m = await import(`file://${OUT}?run=${run}`);
  const perCt = Math.max(1, Math.floor(4096 / (1 << Math.ceil(Math.log2(Math.max(w.n_in, 2))))));
  const r = await m.encryptedLinearBatch(w.W, w.b, raw, { maxCiphertexts: Math.ceil(n / perCt) });
  let maxAbsError = 0, differ = 0, wide = 0;
  for (let i = 0; i < r.rows; i++) for (let j = 0; j < 2; j++) maxAbsError = Math.max(maxAbsError, Math.abs(r.logits[i][j] - r.plainLogits[i][j]));
  for (let i = 0; i < r.rows; i++) {
    const p = r.plainLogits[i][1] > r.plainLogits[i][0], c = r.logits[i][1] > r.logits[i][0];
    if (p !== c) { differ++; if (Math.abs(r.plainLogits[i][1] - r.plainLogits[i][0]) > 2 * maxAbsError) wide++; }
  }
  console.log(JSON.stringify({ set: "linear", run, rows: r.rows, maxAbsError, decisionsDiffer: differ, widerMarginChanged: wide }));
}
"""


def stage_ckks(work: Path) -> int:
    check_preregistration()
    record = load_record(work)
    data = breastmnist()
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        for arm in JUDGED:
            enc, head, size = _exported_files(work, record, arm)
            w = json.loads(head.read_text())
            raw = onnx_latents(enc, {"test": data["test"][f"x{size}"]})["test"]
            file = Path(tmp, f"{arm}.json")
            file.write_text(json.dumps({"weights": w, "raw": raw.tolist()}))
            sets = {}
            for name in (["linear"] if w["kind"] == "linear" else list(SETS)):
                harness, bundle = Path(tmp, f"h_{arm}_{name}.mjs"), Path(tmp, f"b_{arm}_{name}.mjs")
                harness.write_text(LINEAR_HARNESS if name == "linear" else SQUARE_HARNESS)
                args = [str(WEB), str(bundle), str(file), str(RUNS)] if name == "linear" else [str(WEB), str(bundle), str(file), name, str(RUNS)]
                res = subprocess.run(["node", str(harness), *args], cwd=WEB, capture_output=True, text=True, timeout=7200)
                if res.returncode:
                    raise SystemExit(f"{arm}: the CKKS harness failed under {name}: {res.stderr[-600:]}")
                runs = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
                if len(runs) != RUNS or any(r["rows"] != len(raw) for r in runs):
                    raise SystemExit(f"{arm} {name}: {len(runs)} runs, not {RUNS} of {len(raw)} rows")
                errs = [r["maxAbsError"] for r in runs]
                sets[name] = {"runs": RUNS, "rows": len(raw), "largest_logit_error": max(errs),
                              "median_logit_error": float(np.median(errs)), "runs_over_limit": sum(e > LIMIT for e in errs),
                              "decisions_changed_beyond_twice_the_error": sum(r["widerMarginChanged"] for r in runs),
                              "decisions_differ_any_margin": sum(r["decisionsDiffer"] for r in runs)}
                print(arm, name, sets[name], flush=True)
            out[arm] = sets
            record["criteria"]["arms"][arm]["4_fidelity_from_run_to_run"] = {
                n: bool(s["runs_over_limit"] == 0 and s["decisions_changed_beyond_twice_the_error"] == 0) for n, s in sets.items()}
    record["ckks"] = out
    save_record(work, record)
    return 0


def stage_browser(work: Path) -> int:
    check_preregistration()
    record = load_record(work)
    load = os.getloadavg()
    if load[0] > 1.5:
        raise SystemExit(f"the machine is not quiet (load average {load[0]:.2f}); criterion 5 is timed, so wait")
    data = breastmnist()
    out = {}
    for arm in JUDGED:
        enc, head, size = _exported_files(work, record, arm)
        x = data["test"][f"x{size}"].astype(np.float32)
        lat = onnx_latents(enc, {"test": x})["test"].astype(np.float32)
        (work / f"{arm}_images.f32").write_bytes(x.tobytes())
        (work / f"{arm}_latents.f32").write_bytes(lat.tobytes())
        res_path = work / f"{arm}_browser.json"
        r = subprocess.run(["node", str(WEB / "scripts" / "measure_medical_encoder_second_browser.mjs"), str(enc), str(head),
                            str(work / f"{arm}_images.f32"), str(work / f"{arm}_latents.f32"), str(len(x)), str(size),
                            str(res_path), str(BROWSER_RUNS), "timing"], cwd=WEB, capture_output=True, text=True, timeout=3600)
        print(r.stdout, end="")
        if r.returncode:
            raise SystemExit(f"{arm}: the browser harness failed: {r.stderr[-2000:]}")
        b = json.loads(res_path.read_text())
        sets = {}
        for name, s in b["sets"].items():
            runs = s["runs"]
            sets[name] = {"runs": runs, "slowest_total_ms": max(x["total_ms"] for x in runs),
                          "largest_memory_bytes": max(x["memory_bytes"] for x in runs),
                          "criterion_5": bool(all(x["total_ms"] <= BROWSER_MS and x["memory_bytes"] <= BROWSER_BYTES
                                                  and x["rows"] == len(lat) for x in runs) and enc.stat().st_size <= ONNX_BYTES)}
        out[arm] = {"browser": b["browser"], "encoder_bytes": enc.stat().st_size, "sets": sets}
        record["criteria"]["arms"][arm]["5_fit_for_the_page"] = {n: s["criterion_5"] for n, s in sets.items()}
    params = {"R1a": "E1", "R1b": "E1", "R2": "E2", "R3": "E1"}
    passing = []
    for arm in JUDGED:
        c = record["criteria"]["arms"][arm]
        sets_ok = [n for n in c.get("4_fidelity_from_run_to_run", {}) if c["4_fidelity_from_run_to_run"][n]
                   and c.get("5_fit_for_the_page", {}).get(n)]
        if c["1_closer_to_the_teacher"] and c["2_no_collapse"] and c["3_latent_fits_the_slots"] and sets_ok:
            passing.append({"arm": arm, "sets": sets_ok, "mean_val_auc": record["arms"][arm]["mean_val_auc"],
                            "encoder": params[arm]})
    passing.sort(key=lambda a: (-a["mean_val_auc"], 0 if a["encoder"] == "E1" else 1))
    record["page_choice"] = {"passing": passing, "chosen": passing[0]["arm"] if passing else None,
                             "rule": "the passing arm of the highest mean validation AUC; on a tie, fewer encoder parameters"}
    record["browser"] = {"runs_per_set": BROWSER_RUNS, "budget": {"total_ms": BROWSER_MS, "memory_bytes": BROWSER_BYTES,
                                                                 "onnx_bytes": ONNX_BYTES},
                         "threads": 1, "machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical cores, headless",
                         "arms": out}
    save_record(work, record)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("control", "r1", "r2", "r3", "r2g", "evaluate", "ckks", "browser"))
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    return {"control": stage_control, "r1": stage_r1, "r2": stage_r2, "r3": stage_r3, "r2g": stage_r2g,
            "evaluate": stage_evaluate, "ckks": stage_ckks, "browser": stage_browser}[args.stage](args.work)


if __name__ == "__main__":
    raise SystemExit(main())
