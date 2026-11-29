#!/usr/bin/env python3
"""A square network for the medical page's WDBC model against its logistic regression, as pre-registered (Round 86,
batch 17): references/medical-wdbc-square-network-preregistration.md, frozen before any model below is fitted.

The page's eight WDBC columns standardised by rows 0 to 397's moments; both arms fitted on rows 0 to 317, chosen on
rows 318 to 397, refitted on rows 0 to 397 at their choices, and scored once on rows 398 to 568. Criterion 3 runs the
page's own square module (`runSquareTabular`, web/src/lib/clientFHESquareTabular.ts) in node with the real node-seal,
30 runs with fresh keys under each parameter set. Writes docs/measurements/medical-wdbc-square-network-<date>.json.

    python scripts/check_medical_wdbc_square_network.py
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
import tempfile
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
PREREG = REPO / "references" / "medical-wdbc-square-network-preregistration.md"
PREREG_SHA256 = "5bd209d89c4ca41f545f871f2c6b75d6499e4c86938b34915d843364f985e65e"
NAMES = ["mean_radius", "mean_texture", "mean_perimeter", "mean_area", "mean_smoothness", "worst_radius",
         "worst_concavity", "worst_symmetry"]                       # build_medical's MED_NAMES
CUT, VAL_FROM = 398, 318                                           # rows 0-397 fit the scaler; 318-397 validate
C_GRID, H_GRID, SEEDS, EPOCHS, LR = (0.01, 0.1, 1, 10, 100), (4, 8), (1, 2, 3, 4, 5), 500, 1e-2
SETS = {"A2": {"N": 8192, "coeff_mod_bits": [48, 34, 34, 34, 52], "scale_bits": 34},
        "B": {"N": 16384, "coeff_mod_bits": [60, 40, 40, 40, 60], "scale_bits": 40}}
RUNS, LIMIT = 30, 1e-3


def data():
    from sklearn.datasets import load_breast_cancer

    ds = load_breast_cancer()
    names = [n.replace(" ", "_") for n in ds.feature_names]
    X = np.asarray(ds.data, dtype=np.float64)[:, [names.index(n) for n in NAMES]]
    y = (np.asarray(ds.target) == 0).astype(int)                   # 1 = malignant, as the page codes it
    mu, sd = X[:CUT].mean(axis=0), X[:CUT].std(axis=0)
    return X, (X - mu) / sd, y, mu, sd


def log_loss(p1: np.ndarray, y: np.ndarray) -> float:
    p = np.clip(p1, 1e-12, 1 - 1e-12)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def control(Z, y) -> dict:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import roc_auc_score

    fit, val, held = np.arange(VAL_FROM), np.arange(VAL_FROM, CUT), np.arange(CUT, len(y))
    losses = {}
    for c in C_GRID:
        m = LogisticRegression(C=c, class_weight="balanced", max_iter=5000).fit(Z[fit], y[fit])
        losses[c] = log_loss(m.predict_proba(Z[val])[:, 1], y[val])
    best = min(C_GRID, key=lambda c: (round(losses[c], 12), c))       # a tie goes to the larger penalty
    m = LogisticRegression(C=best, class_weight="balanced", max_iter=5000).fit(Z[:CUT], y[:CUT])
    s = m.decision_function(Z[held])
    shipped = LogisticRegression(max_iter=500, class_weight="balanced").fit(Z[:CUT], y[:CUT])   # build_medical's
    s0 = shipped.decision_function(Z[held])
    return {"validation_log_loss": {str(c): v for c, v in losses.items()}, "chosen_C": best,
            "held_out_errors": int(np.sum((s > 0).astype(int) != y[held])), "held_out_auc": float(roc_auc_score(y[held], s)),
            "shipped_refit": {"C": 1.0, "held_out_errors": int(np.sum((s0 > 0).astype(int) != y[held])),
                              "held_out_accuracy": float(np.mean((s0 > 0).astype(int) == y[held])),
                              "held_out_auc": float(roc_auc_score(y[held], s0))}}


def train_square(Z, y, rows, h: int, seed: int, epochs: int, val_rows=None):
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], h), torch.nn.Identity(), torch.nn.Linear(h, 2)).double()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    x, t = torch.tensor(Z[rows]), torch.tensor(y[rows])
    counts = np.bincount(y[rows], minlength=2)
    weight = torch.tensor(len(rows) / (2.0 * counts))               # balanced, as the control's class weights
    lossf = torch.nn.CrossEntropyLoss(weight=weight)
    best, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        hid = net[0](x)
        out = net[2](hid * hid)
        loss = lossf(out, t)
        loss.backward()
        opt.step()
        if val_rows is not None:
            with torch.no_grad():
                hv = net[0](torch.tensor(Z[val_rows]))
                pv = torch.softmax(net[2](hv * hv), dim=1)[:, 1].numpy()
            v = log_loss(pv, y[val_rows])
            if v < best:
                best, best_epoch = v, epoch
                best_state = {k: p.detach().clone() for k, p in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best, best_epoch


def logits(net, Z) -> np.ndarray:
    import torch

    with torch.no_grad():
        hid = net[0](torch.tensor(Z))
        return net[2](hid * hid).numpy()


def square(Z, y) -> dict:
    from sklearn.metrics import roc_auc_score

    fit, val, held = np.arange(VAL_FROM), np.arange(VAL_FROM, CUT), np.arange(CUT, len(y))
    by_h = {}
    for h in H_GRID:
        by_h[h] = {s: train_square(Z, y, fit, h, s, EPOCHS, val)[1:] for s in SEEDS}
    mean_val = {h: float(np.mean([by_h[h][s][0] for s in SEEDS])) for h in H_GRID}
    h = min(H_GRID, key=lambda k: (mean_val[k], k))                 # one width for every seed, the smaller on a tie
    seeds = {}
    for s in SEEDS:
        val_loss, epoch = by_h[h][s]
        net, _, _ = train_square(Z, y, np.arange(CUT), h, s, epoch)   # refit for the kept epoch count
        lg = logits(net, Z[held])
        score = lg[:, 1] - lg[:, 0]
        seeds[s] = {"validation_log_loss": val_loss, "kept_epoch": epoch, "net": net,
                    "held_out_errors": int(np.sum((score > 0).astype(int) != y[held])),
                    "held_out_auc": float(roc_auc_score(y[held], score))}
    return {"mean_validation_log_loss_by_width": {str(k): v for k, v in mean_val.items()}, "width": h, "seeds": seeds}


def export(net, mu, sd, h: int) -> dict:
    w1, b1 = net[0].weight.detach().numpy(), net[0].bias.detach().numpy()
    w2, b2 = net[2].weight.detach().numpy(), net[2].bias.detach().numpy()
    return {"kind": "dense-bn-square-dense", "n_in": len(NAMES), "width": h, "centre": mu.tolist(), "scale": sd.tolist(),
            "clip": 1e9, "w1": w1.tolist(), "b1": b1.tolist(), "w2": w2.tolist(), "b2": b2.tolist(),
            "classes": ["benign", "malignant"], "ckks": SETS}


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
const w = f.weights, raw = f.raw, k = 2;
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


def ckks_runs(weights: dict, raw: np.ndarray) -> dict:
    out = {}
    with tempfile.TemporaryDirectory() as tmp:
        harness, bundle, file = Path(tmp, "h.mjs"), Path(tmp, "b.mjs"), Path(tmp, "w.json")
        harness.write_text(HARNESS)
        file.write_text(json.dumps({"weights": weights, "raw": raw.tolist()}))
        for name in SETS:
            res = subprocess.run(["node", str(harness), str(WEB), str(bundle), str(file), name, str(RUNS)], cwd=WEB,
                                 capture_output=True, text=True, timeout=3600, env={**os.environ})
            if res.returncode:
                raise SystemExit(f"the CKKS harness failed under {name}: {res.stderr[-400:]}")
            runs = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
            if len(runs) != RUNS:
                raise SystemExit(f"{name}: {len(runs)} runs, not {RUNS}")
            errs = [r["maxAbsError"] for r in runs]
            out[name] = {"runs": RUNS, "largest_logit_error": max(errs), "median_logit_error": float(np.median(errs)),
                         "runs_over_limit": sum(e > LIMIT for e in errs),
                         "decisions_changed_beyond_twice_the_error": sum(r["widerMarginChanged"] for r in runs),
                         "decisions_differ_any_margin": sum(r["decisionsDiffer"] for r in runs)}
            print(name, out[name], flush=True)
    return out


def main() -> int:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")
    X, Z, y, mu, sd = data()
    if len(y) != 569 or int(y[CUT:].sum()) != 39:
        raise SystemExit("WDBC is not the 569 rows with 39 malignant held-out rows the pre-registration names: run nothing")
    ctl = control(Z, y)
    print("control", {k: v for k, v in ctl.items() if k != "validation_log_loss"}, flush=True)
    sq = square(Z, y)
    errors = [sq["seeds"][s]["held_out_errors"] for s in SEEDS]
    aucs = [sq["seeds"][s]["held_out_auc"] for s in SEEDS]
    exported = min(SEEDS, key=lambda s: (sq["seeds"][s]["validation_log_loss"], s))
    weights = export(sq["seeds"][exported]["net"], mu, sd, sq["width"])
    print("square", {"width": sq["width"], "errors": errors, "aucs": [round(a, 4) for a in aucs], "exported": exported}, flush=True)
    ck = ckks_runs(weights, X[CUT:])
    c1 = float(np.median(errors)) < ctl["held_out_errors"]
    c2 = float(np.mean(aucs)) >= ctl["held_out_auc"]
    c3 = all(v["runs_over_limit"] == 0 and v["decisions_changed_beyond_twice_the_error"] == 0 for v in ck.values())
    record = {"preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
              "data": {"dataset": "WDBC (UCI 17, CC BY 4.0), scikit-learn's load_breast_cancer", "columns": NAMES,
                       "rows": int(len(y)), "fit_rows": "0-317", "validation_rows": "318-397", "refit_rows": "0-397",
                       "held_out_rows": "398-568", "held_out_malignant": int(y[CUT:].sum())},
              "interpretation": "the width h is chosen once for every seed, by the mean over seeds 1 to 5 of each seed's best "
                                "validation log loss; validation log loss is unweighted",
              "control": ctl,
              "square": {"width": sq["width"], "mean_validation_log_loss_by_width": sq["mean_validation_log_loss_by_width"],
                         "seeds": {str(s): {k: v for k, v in d.items() if k != "net"} for s, d in sq["seeds"].items()},
                         "median_held_out_errors": float(np.median(errors)), "mean_held_out_auc": float(np.mean(aucs)),
                         "exported_seed": exported},
              "ckks": ck,
              "criteria": {"1_fewer_errors": c1, "2_auc_at_least": c2, "3_fidelity_from_run_to_run": c3},
              "environment": {"python": sys.version.split()[0]}}
    out = REPO / "docs" / "measurements" / f"medical-wdbc-square-network-{date.today().isoformat()}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("criteria", record["criteria"], "; wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
