#!/usr/bin/env python3
"""A client-side encoder and an encrypted square head for the medical page's BreastMNIST students, as pre-registered
(Round 86, batch 19): references/medical-encoder-head-preregistration.md, frozen before any model below is fitted, and run
on the GPU on the owner's approval of 2026-11-30.

The page's square student's data, teacher and recipe are imported from scripts/train/medical_square_student.py: MedMNIST v2
BreastMNIST's official splits, pixel / 255 then (x - 0.5) / 0.5, the published ResNet-18's argmax as the label every arm
learns, `qsh.models.train.train_torch` with its configuration, `qsh.models.metrics.auroc`.

Three stages, each writing its part of the record and its criteria:

    QSH_DATA_ROOT=<data-full> python scripts/check_medical_encoder_head.py train --work W   # GPU; criteria 1 to 3
    python scripts/check_medical_encoder_head.py ckks --work W      # node, 30 runs a set on the 156 test latents; 4
    python scripts/check_medical_encoder_head.py browser --work W   # headless Chrome, onnxruntime-web and CKKS; 5

`train` stops, writing nothing, unless the control refitted by its own recipe gives the exported seed's recorded test AUC
to within 1e-6. Writes docs/measurements/medical-encoder-head-<the train stage's date>.json.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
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

PREREG = REPO / "references" / "medical-encoder-head-preregistration.md"
PREREG_SHA256 = "14aa1a9817513e6302e0764b84ec2f15ffe18530e5895078c5a20ed54a68facb"
MEAS = REPO / "docs" / "measurements"
SEEDS, LATENT, WIDTH, MARGIN, FLOOR = (1, 2, 3, 4, 5), 64, 16, 0.044, 0.60
AE_EPOCHS, AE_LR, AE_BATCH, AE_SEED = 200, 1e-3, 64, 0
SETS = {"A2": {"N": 8192, "coeff_mod_bits": [48, 34, 34, 34, 52], "scale_bits": 34},     # the square module's two sets
        "B": {"N": 16384, "coeff_mod_bits": [60, 40, 40, 40, 60], "scale_bits": 40}}
RUNS, LIMIT, BROWSER_RUNS, BROWSER_MS, BROWSER_BYTES = 30, 1e-3, 3, 30_000, 1.5e9


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


SQ = _module("medical_square_student", REPO / "scripts" / "train" / "medical_square_student.py")


def check_preregistration() -> None:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")


def record_path(work: Path) -> Path:
    return Path((work / "record_path.txt").read_text().strip())


def autoencoder():
    """28 x 28 -> 64 -> 28 x 28: two stride-2 convolutions and a dense layer to the latent, mirrored back, tanh out
    (the inputs lie in [-1, 1])."""
    from torch import nn

    class AE(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.enc = nn.Sequential(nn.Conv2d(1, 16, 3, stride=2, padding=1), nn.ReLU(),
                                     nn.Conv2d(16, 32, 3, stride=2, padding=1), nn.ReLU(), nn.Flatten(),
                                     nn.Linear(32 * 7 * 7, LATENT))
            self.dec = nn.Sequential(nn.Linear(LATENT, 32 * 7 * 7), nn.ReLU(), nn.Unflatten(1, (32, 7, 7)),
                                     nn.ConvTranspose2d(32, 16, 4, stride=2, padding=1), nn.ReLU(),
                                     nn.ConvTranspose2d(16, 1, 4, stride=2, padding=1), nn.Tanh())

        def forward(self, x):
            return self.dec(self.enc(x))

    return AE()


def square_head(n_in: int):
    from torch import nn

    class Square(nn.Module):
        def forward(self, a):
            return a * a

    return nn.Sequential(nn.Linear(n_in, WIDTH), Square(), nn.Linear(WIDTH, 2))


def penultimate_session(onnx_path: Path):
    """The teacher's graph with the input of its last Gemm (the pooled 512 features) added as an output."""
    import onnx
    import onnxruntime as ort

    m = onnx.load(str(onnx_path))
    last = [n for n in m.graph.node if n.op_type in ("Gemm", "MatMul")][-1]
    feat = last.input[0]
    m.graph.output.append(onnx.helper.make_tensor_value_info(feat, onnx.TensorProto.FLOAT, None))
    return ort.InferenceSession(m.SerializeToString(), providers=["CPUExecutionProvider"]), feat


def stage_train(work: Path) -> int:
    import onnxruntime as ort
    import torch
    from safetensors.torch import load_file
    from torch.utils.data import DataLoader, TensorDataset

    from qsh.ai.cnn_layers import downsample
    from qsh.models import datasets, metrics, train

    check_preregistration()
    started = time.time()
    work.mkdir(parents=True, exist_ok=True)

    def split(name):
        imgs, labels = datasets.breastmnist(name, size=28)
        x = (np.asarray(imgs, dtype=np.float32)[:, None] / 255.0 - 0.5) / 0.5
        return x, np.asarray(labels).ravel().astype(np.int64)

    (xtr, ytr), (xva, yva), (xte, yte) = split("train"), split("val"), split("test")
    if (len(xtr), len(xva), len(xte), int((yte == 0).sum())) != (546, 78, 156, 42):     # MedMNIST: 0 is malignant
        raise SystemExit("BreastMNIST is not the 546/78/156 split with 42 malignant test images named: run nothing")
    to14 = lambda x: np.asarray(downsample(x, 14), dtype=np.float32)                # noqa: E731
    x14tr, x14va, x14te = to14(xtr), to14(xva), to14(xte)
    sess = ort.InferenceSession(str(SQ.TEACHER_ONNX), providers=["CPUExecutionProvider"])
    teach = lambda x: sess.run(None, {"input": x})[0].argmax(1)                    # noqa: E731
    t_tr, t_va = teach(xtr), teach(xva)
    sq_rec = json.loads(SQ.RECORD.read_text())
    counts = np.bincount(t_tr, minlength=2).astype(np.float64)
    weight = torch.tensor(counts.sum() / (2.0 * np.maximum(counts, 1)), dtype=torch.float32)

    def fit(name, model, Xtr, Xva, Xte, seed):
        res = train.train_torch(
            name, model,
            DataLoader(TensorDataset(torch.tensor(Xtr), torch.tensor(t_tr)), batch_size=32, shuffle=True),
            DataLoader(TensorDataset(torch.tensor(Xva), torch.tensor(t_va)), batch_size=256),
            metric_fn=lambda y, p: metrics.auroc(y, p), metric_name="auc",
            loss_fn=torch.nn.CrossEntropyLoss(weight=weight.to(train._device())),
            cfg=train.TrainConfig(epochs=120, batch_size=32, lr=2e-3, patience=25, seed=seed),
            out_dir=work / f"{name.split('.')[-1]}_seed{seed}",
            extra_manifest={"role": f"pre-registered {name}, seed {seed}"})
        model.load_state_dict(load_file(res.checkpoint))
        model.eval()
        scores = np.asarray(train.predict_loader(model, DataLoader(
            TensorDataset(torch.tensor(Xte), torch.tensor(yte)), batch_size=256))[1])
        pred = scores.argmax(1)
        return model, {"val_auc": round(float(res.best_metric), 6), "test_auc": round(metrics.auroc(yte, scores), 6),
                       "best_epoch": int(res.best_epoch), "epochs_run": int(res.epochs_run),
                       "predicts_both_classes": bool(len(set(pred.tolist())) == 2)}

    # ---- the control: the page's square student refitted by its own recipe, held to its record -------------------
    control = {}
    for seed in SEEDS:
        train.seed_everything(seed)
        _, control[str(seed)] = fit("medical_square_student.square", SQ.square_student(), x14tr, x14va, x14te, seed)
        print(f"  control seed {seed}: {control[str(seed)]}", flush=True)
    exp = str(sq_rec["criteria"]["export_seed"])
    recorded = sq_rec["arms"]["square"][exp]["test_auc"]
    if abs(control[exp]["test_auc"] - recorded) > 1e-6:
        raise SystemExit(f"the control refitted scores {control[exp]['test_auc']} on its exported seed {exp}, not the "
                         f"record's {recorded}: the run stops")

    # ---- the candidate's encoder: trained on the training images alone, without labels ----------------------------
    train.seed_everything(AE_SEED)
    dev = train._device()
    ae = autoencoder().to(dev)
    opt = torch.optim.Adam(ae.parameters(), lr=AE_LR)
    gen = torch.Generator().manual_seed(AE_SEED)
    Xg, Xv = torch.tensor(xtr, device=dev), torch.tensor(xva, device=dev)
    best, kept, state, curve = float("inf"), 0, None, []
    for epoch in range(1, AE_EPOCHS + 1):
        ae.train()
        perm = torch.randperm(len(xtr), generator=gen).to(dev)
        for i in range(0, len(xtr), AE_BATCH):
            idx = perm[i:i + AE_BATCH]
            opt.zero_grad()
            torch.nn.functional.mse_loss(ae(Xg[idx]), Xg[idx]).backward()
            opt.step()
        ae.eval()
        with torch.no_grad():
            v = float(torch.nn.functional.mse_loss(ae(Xv), Xv).item())
        curve.append(round(v, 8))
        if v < best:
            best, kept, state = v, epoch, {k: t.detach().clone() for k, t in ae.state_dict().items()}
    ae.load_state_dict(state)
    ae.eval().cpu()
    enc_path = work / "encoder.onnx"
    torch.onnx.export(ae.enc, torch.zeros(1, 1, 28, 28), str(enc_path), input_names=["input"], output_names=["latent"],
                      dynamic_axes={"input": {0: "n"}, "latent": {0: "n"}}, opset_version=17, dynamo=False)
    enc = ort.InferenceSession(str(enc_path), providers=["CPUExecutionProvider"])
    lat = {name: enc.run(None, {"input": x})[0] for name, x in (("train", xtr), ("val", xva), ("test", xte))}
    with torch.no_grad():
        torch_test = ae.enc(torch.tensor(xte)).numpy()
    onnx_vs_torch = float(np.max(np.abs(lat["test"] - torch_test)))
    mu = lat["train"].astype(np.float64).mean(axis=0)
    sd = lat["train"].astype(np.float64).std(axis=0)
    sd[sd == 0] = 1.0
    zs = {k: ((v.astype(np.float64) - mu) / sd).astype(np.float32) for k, v in lat.items()}

    candidate, heads = {}, {}
    for seed in SEEDS:
        train.seed_everything(seed)
        heads[seed], candidate[str(seed)] = fit("medical_encoder_head.head", square_head(LATENT), zs["train"], zs["val"],
                                                zs["test"], seed)
        print(f"  candidate seed {seed}: {candidate[str(seed)]}", flush=True)

    # ---- the reference, never for the page: the same head on the teacher's pooled features ------------------------
    psess, feat_name = penultimate_session(SQ.TEACHER_ONNX)
    pf = {k: psess.run([feat_name], {"input": x})[0].reshape(len(x), -1) for k, x in (("train", xtr), ("val", xva),
                                                                                       ("test", xte))}
    pmu, psd = pf["train"].astype(np.float64).mean(axis=0), pf["train"].astype(np.float64).std(axis=0)
    psd[psd == 0] = 1.0
    pz = {k: ((v.astype(np.float64) - pmu) / psd).astype(np.float32) for k, v in pf.items()}
    reference = {}
    for seed in SEEDS:
        train.seed_everything(seed)
        _, reference[str(seed)] = fit("medical_encoder_head.reference", square_head(pf["train"].shape[1]), pz["train"],
                                      pz["val"], pz["test"], seed)
        print(f"  reference seed {seed}: {reference[str(seed)]}", flush=True)

    mean = lambda arm: float(np.mean([arm[str(s)]["test_auc"] for s in SEEDS]))    # noqa: E731
    c1 = bool(mean(candidate) >= mean(control) + MARGIN)
    c2 = bool(all(candidate[str(s)]["test_auc"] >= FLOOR and candidate[str(s)]["predicts_both_classes"] for s in SEEDS))
    c3 = bool(LATENT <= SETS["A2"]["N"] // 2)
    exported = max(SEEDS, key=lambda s: (candidate[str(s)]["val_auc"], -s))
    head = heads[exported]
    weights = {"kind": "dense-bn-square-dense", "n_in": LATENT, "width": WIDTH, "centre": mu.tolist(),
               "scale": sd.tolist(), "clip": 1e9,
               "w1": head[0].weight.detach().cpu().double().numpy().tolist(),
               "b1": head[0].bias.detach().cpu().double().numpy().tolist(),
               "w2": head[2].weight.detach().cpu().double().numpy().tolist(),
               "b2": head[2].bias.detach().cpu().double().numpy().tolist(),
               "classes": ["malignant", "normal/benign"], "ckks": SETS}                       # the page student's order
    (work / "weights.json").write_text(json.dumps(weights))
    np.save(work / "test_images.npy", xte)
    np.save(work / "test_latents.npy", lat["test"])
    out = MEAS / f"medical-encoder-head-{date.today().isoformat()}.json"
    (work / "record_path.txt").write_text(str(out) + "\n")
    record = {
        "preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
        "data": {"corpus": "MedMNIST v2 BreastMNIST (CC BY 4.0), the official splits", "train": 546, "validation": 78,
                 "test": 156, "test_malignant": 42, "input": "28 x 28, pixel / 255 then (x - 0.5) / 0.5; 14 x 14 for the control"},
        "teacher": {"onnx": str(SQ.TEACHER_ONNX.relative_to(REPO)),
                    "agrees_with_truth_train": float(np.mean(t_tr == ytr)), "agrees_with_truth_val": float(np.mean(t_va == yva)),
                    "record_agrees_with_truth_train": sq_rec["teacher"]["agrees_with_truth_train"]},
        "interpretation": [
            "the control is the square arm of references/medical-square-student-preregistration.md refitted by that "
            "trainer's own call, seeds 1 to 5; 'the control's mean' in criterion 1 is the mean of these refitted test AUCs",
            "the encoder trains in float32 on the GPU from seed 0, a fresh permutation an epoch, batch 64; the epoch kept is "
            "the one of the lowest validation reconstruction error, the earliest on a tie",
            "the head reads the ONNX encoder's latents (the graph the page would run), standardised by the training "
            "latents' mean and population deviation",
            "the exported seed is the candidate seed with the best validation AUC, the smaller seed on a tie",
            "criterion 5 runs onnxruntime-web's wasm build on one thread in the worker, the conservative setting"],
        "control": {"seeds": control, "mean_test_auc": mean(control), "recorded_exported_seed": int(exp),
                    "recorded_exported_test_auc": recorded},
        "candidate": {"encoder": {"latent": LATENT, "epochs_at_most": AE_EPOCHS, "kept_epoch": kept,
                                  "validation_mse": best, "validation_mse_by_epoch": curve,
                                  "onnx_sha256": hashlib.sha256(enc_path.read_bytes()).hexdigest(),
                                  "onnx_vs_torch_max_abs": onnx_vs_torch},
                      "seeds": candidate, "mean_test_auc": mean(candidate), "exported_seed": exported,
                      "exported_weights_sha256": hashlib.sha256((work / "weights.json").read_bytes()).hexdigest()},
        "reference_teacher_features": {"features": int(pf["train"].shape[1]), "seeds": reference,
                                       "mean_test_auc": mean(reference)},
        "criteria": {"1_closer_to_the_teacher": c1, "1_threshold": mean(control) + MARGIN, "2_no_collapse": c2,
                     "3_latent_fits_the_slots": c3},
        "environment": {"python": platform.python_version(), "torch": torch.__version__,
                        "gpu": torch.cuda.get_device_name(0) if torch.cuda.is_available() else None,
                        "train_stage_seconds": round(time.time() - started, 1)}}
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("criteria", record["criteria"], "; wrote", out.relative_to(REPO), flush=True)
    return 0


HARNESS = r"""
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


def stage_ckks(work: Path) -> int:
    check_preregistration()
    path = record_path(work)
    record = json.loads(path.read_text())
    if hashlib.sha256((work / "weights.json").read_bytes()).hexdigest() != record["candidate"]["exported_weights_sha256"]:
        raise SystemExit("the work directory's weights are not the record's exported seed: run nothing")
    w = json.loads((work / "weights.json").read_text())
    raw = np.load(work / "test_latents.npy").astype(np.float64)
    sets = {}
    with tempfile.TemporaryDirectory() as tmp:
        harness, bundle, file = Path(tmp, "h.mjs"), Path(tmp, "b.mjs"), Path(tmp, "w.json")
        harness.write_text(HARNESS)
        file.write_text(json.dumps({"weights": w, "raw": raw.tolist()}))
        for name in SETS:
            res = subprocess.run(["node", str(harness), str(WEB), str(bundle), str(file), name, str(RUNS)], cwd=WEB,
                                 capture_output=True, text=True, timeout=3600, env={**os.environ})
            if res.returncode:
                raise SystemExit(f"the CKKS harness failed under {name}: {res.stderr[-400:]}")
            runs = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
            if len(runs) != RUNS or any(r["rows"] != len(raw) for r in runs):
                raise SystemExit(f"{name}: {len(runs)} runs, not {RUNS} of {len(raw)} rows")
            errs = [r["maxAbsError"] for r in runs]
            sets[name] = {"runs": RUNS, "rows": len(raw), "largest_logit_error": max(errs),
                          "median_logit_error": float(np.median(errs)), "runs_over_limit": sum(e > LIMIT for e in errs),
                          "decisions_changed_beyond_twice_the_error": sum(r["widerMarginChanged"] for r in runs),
                          "decisions_differ_any_margin": sum(r["decisionsDiffer"] for r in runs)}
            print(name, sets[name], flush=True)
    record["ckks"] = {"inputs": "the 156 test images' latents from the ONNX encoder, raw, scaled by the module", "sets": sets}
    record["criteria"]["4_fidelity_from_run_to_run"] = {
        name: bool(s["runs_over_limit"] == 0 and s["decisions_changed_beyond_twice_the_error"] == 0) for name, s in sets.items()}
    path.write_text(json.dumps(record, indent=1) + "\n")
    return 0


def stage_browser(work: Path) -> int:
    check_preregistration()
    path = record_path(work)
    record = json.loads(path.read_text())
    if hashlib.sha256((work / "weights.json").read_bytes()).hexdigest() != record["candidate"]["exported_weights_sha256"]:
        raise SystemExit("the work directory's weights are not the record's exported seed: run nothing")
    load = os.getloadavg()
    if load[0] > 1.5:
        raise SystemExit(f"the machine is not quiet (load average {load[0]:.2f}); criterion 5 is timed, so wait")
    xte = np.load(work / "test_images.npy").astype(np.float32)
    (work / "images.f32").write_bytes(xte.tobytes())
    (work / "latents.f32").write_bytes(np.load(work / "test_latents.npy").astype(np.float32).tobytes())
    out = work / "browser.json"
    r = subprocess.run(["node", str(WEB / "scripts" / "measure_medical_encoder_head_browser.mjs"), str(work / "encoder.onnx"),
                        str(work / "weights.json"), str(work / "images.f32"), str(work / "latents.f32"), str(len(xte)),
                        str(out), str(BROWSER_RUNS)],
                       cwd=WEB, capture_output=True, text=True, timeout=3600)
    print(r.stdout, end="")
    if r.returncode:
        raise SystemExit(f"the browser harness failed: {r.stderr[-2000:]}")
    b = json.loads(out.read_text())
    ref = np.load(work / "test_latents.npy").astype(np.float64)
    sets = {}
    for name, runs in b["sets"].items():
        sets[name] = {"runs": runs, "slowest_total_ms": max(x["total_ms"] for x in runs),
                      "largest_memory_bytes": max(x["memory_bytes"] for x in runs),
                      "latents_match_python_max_abs": max(x["latent_max_abs_vs_python"] for x in runs),
                      "criterion_5": all(x["total_ms"] <= BROWSER_MS and x["memory_bytes"] <= BROWSER_BYTES
                                         and x["rows"] == len(ref) for x in runs)}
        print(f"  {name}: slowest {sets[name]['slowest_total_ms'] / 1000:.2f} s, memory "
              f"{sets[name]['largest_memory_bytes'] / 1e9:.3f} GB", flush=True)
    record["browser"] = {"browser": b["browser"], "user_agent": b["user_agent"], "runs_per_set": BROWSER_RUNS,
                         "budget": {"total_ms": BROWSER_MS, "memory_bytes": BROWSER_BYTES}, "threads": 1, "sets": sets,
                         "machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical cores, headless"}
    record["criteria"]["5_fit_for_the_page"] = {name: s["criterion_5"] for name, s in sets.items()}
    path.write_text(json.dumps(record, indent=1) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "ckks", "browser"))
    ap.add_argument("--work", type=Path, required=True)
    args = ap.parse_args()
    return {"train": stage_train, "ckks": stage_ckks, "browser": stage_browser}[args.stage](args.work)


if __name__ == "__main__":
    raise SystemExit(main())
