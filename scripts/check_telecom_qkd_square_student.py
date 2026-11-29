#!/usr/bin/env python3
"""A square network for the telecom page's QKD-layer student against its linear distillation, as pre-registered (Round
86, batch 17): references/telecom-qkd-square-student-preregistration.md, frozen before either arm below is fitted.

The student's data and teacher as scripts/train/telecom_ids.py makes them: generate(n_per_class=300, seed=42), the
stratified 75/25 split at seed 42, the 200-tree forest at seed 42, unchanged. A stratified 15 percent of the 1,800
training rows (random_state 0) is the validation part; both arms are distilled from the forest's probabilities, fitted
on the other 85 percent, chosen on the validation part, refitted on all 1,800 at their choices and scored once on the
600 test rows. Criterion 2 runs the page's own square module (`runSquareTabular`, web/src/lib/clientFHESquareTabular.ts)
in node with the real node-seal, 30 runs with fresh keys under each of its parameter sets. Criterion 3, the extended
one-row path, is run only if criterion 1 holds (the pre-registration's rule), by its own harness after this record; the
record says so either way. Writes docs/measurements/telecom-qkd-square-student-<date>.json.

    python scripts/check_telecom_qkd_square_student.py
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
sys.path.insert(0, str(REPO / "src"))

from qsh.qml_ids.attacks import ATTACKS, FEATURES, generate  # noqa: E402

PREREG = REPO / "references" / "telecom-qkd-square-student-preregistration.md"
PREREG_SHA256 = "c3767540a5befb4ca24ac09008ceebb3e55b1dc53c2e6a6f4f2ace2c40e0f2fe"
SHIPPED = REPO / "models" / "telecom_ids_student" / "weights.json"
C_GRID, SEEDS, EPOCHS, LR, WIDTH = (0.1, 1, 10, 100), (1, 2, 3, 4, 5), 500, 1e-2, 16
SETS = {"A2": {"N": 8192, "coeff_mod_bits": [48, 34, 34, 34, 52], "scale_bits": 34},     # the square module's two sets
        "B": {"N": 16384, "coeff_mod_bits": [60, 40, 40, 40, 60], "scale_bits": 40}}
RUNS, LIMIT = 30, 1e-3


def soft_log_loss(p: np.ndarray, q: np.ndarray) -> float:
    """The cross-entropy of the model's probabilities p against the forest's q, averaged over rows."""
    return float(-np.mean(np.sum(q * np.log(np.clip(p, 1e-12, 1.0)), axis=1)))


def linear(Z, q, c: float):
    """The shipped distillation (scripts/train/telecom_ids.py distil_linear_student) at penalty C = c: each row
    replicated once a class, weighted by the forest's probability for it, which is cross-entropy against the soft target."""
    from sklearn.linear_model import LogisticRegression

    k = q.shape[1]
    rep_X, rep_y, rep_w = np.repeat(Z, k, axis=0), np.tile(np.arange(k), len(Z)), q.reshape(-1)
    keep = rep_w > 1e-6
    return LogisticRegression(max_iter=4000, C=c, random_state=42).fit(rep_X[keep], rep_y[keep], sample_weight=rep_w[keep])


def linear_scores(m, Z) -> np.ndarray:
    return Z @ m.coef_.T + m.intercept_                               # what the page's CKKS path computes


def train_square(Z, q, seed: int, epochs: int, Zv=None, qv=None):
    """7 -> 16 -> x^2 -> 8, soft cross-entropy against the forest's probabilities, full-batch Adam at 1e-2; with a
    validation part, the epoch of the lowest validation soft log loss is kept (the earliest on a tie)."""
    import torch

    torch.manual_seed(seed)
    np.random.seed(seed)
    net = torch.nn.Sequential(torch.nn.Linear(Z.shape[1], WIDTH), torch.nn.Identity(),
                              torch.nn.Linear(WIDTH, q.shape[1])).double()
    opt = torch.optim.Adam(net.parameters(), lr=LR)
    x, t = torch.tensor(Z, dtype=torch.float64), torch.tensor(q, dtype=torch.float64)
    xv = None if Zv is None else torch.tensor(Zv, dtype=torch.float64)
    best, best_epoch, best_state = float("inf"), 0, None
    for epoch in range(1, epochs + 1):
        opt.zero_grad()
        hid = net[0](x)
        loss = -(t * torch.log_softmax(net[2](hid * hid), dim=1)).sum(dim=1).mean()
        loss.backward()
        opt.step()
        if xv is not None:
            with torch.no_grad():
                hv = net[0](xv)
                v = soft_log_loss(torch.softmax(net[2](hv * hv), dim=1).numpy(), qv)
            if v < best:
                best, best_epoch = v, epoch
                best_state = {k: p.detach().clone() for k, p in net.state_dict().items()}
    if best_state is not None:
        net.load_state_dict(best_state)
    return net, best, best_epoch


def square_logits(net, Z) -> np.ndarray:
    import torch

    with torch.no_grad():
        hid = net[0](torch.tensor(Z, dtype=torch.float64))
        return net[2](hid * hid).numpy()


def export(net, mu, sd) -> dict:
    return {"kind": "dense-bn-square-dense", "n_in": len(FEATURES), "width": WIDTH, "centre": mu.tolist(),
            "scale": sd.tolist(), "clip": 1e9,
            "w1": net[0].weight.detach().numpy().tolist(), "b1": net[0].bias.detach().numpy().tolist(),
            "w2": net[2].weight.detach().numpy().tolist(), "b2": net[2].bias.detach().numpy().tolist(),
            "classes": list(ATTACKS), "ckks": SETS}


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
  let wide = 0, smallest = Infinity;
  for (let i = 0; i < r.rows; i++) {
    const row = Array.from(r.plain.slice(k * i, k * i + k)).sort((a, b) => b - a);
    const margin = row[0] - row[1];                                   // the two largest plaintext logits
    smallest = Math.min(smallest, margin);
    const differ = m.argmaxAt(r.logits, k * i, k) !== m.argmaxAt(r.plain, k * i, k);
    if (differ && margin > 2 * r.maxAbsError) wide++;
  }
  console.log(JSON.stringify({ set: SET, run, rows: r.rows, maxAbsError: r.maxAbsError, decisionsDiffer: r.decisionsDiffer,
                               widerMarginChanged: wide, smallestTopTwoMargin: smallest }));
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
            if len(runs) != RUNS or any(r["rows"] != len(raw) for r in runs):
                raise SystemExit(f"{name}: {len(runs)} runs, not {RUNS} of {len(raw)} rows")
            errs = [r["maxAbsError"] for r in runs]
            out[name] = {"runs": RUNS, "rows": len(raw), "largest_logit_error": max(errs),
                         "median_logit_error": float(np.median(errs)), "runs_over_limit": sum(e > LIMIT for e in errs),
                         "decisions_changed_beyond_twice_the_error": sum(r["widerMarginChanged"] for r in runs),
                         "decisions_differ_any_margin": sum(r["decisionsDiffer"] for r in runs),
                         "smallest_top_two_plaintext_margin": min(r["smallestTopTwoMargin"] for r in runs)}
            print(name, out[name], flush=True)
    return out


def main() -> int:
    import sklearn
    import torch
    from sklearn.ensemble import RandomForestClassifier
    from sklearn.metrics import f1_score
    from sklearn.model_selection import train_test_split

    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")
    torch.set_num_threads(1)                                          # the square arm's arithmetic, machine to machine
    X, y, names = generate(n_per_class=300, seed=42)
    if list(names) != list(ATTACKS) or len(y) != 2400 or np.bincount(y).tolist() != [300] * len(ATTACKS):
        raise SystemExit("generate() is not the 2,400 rows of 8 classes the pre-registration names: run nothing")
    Xtr, Xte, ytr, yte = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    rf = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=8).fit(Xtr, ytr)
    q_all = rf.predict_proba(Xtr)
    teacher_pred = rf.predict(Xte)

    # The control keeps the shipped recipe's standardisation (float32, as generate() returns the rows), so that at C = 10
    # it is the shipped student; the square arm standardises the same rows in float64, as the page's scaleRow does.
    mean, scale = Xtr.mean(axis=0), Xtr.std(axis=0)
    scale[scale == 0] = 1.0
    Ztr, Zte = (Xtr - mean) / scale, (Xte - mean) / scale
    X64tr, X64te = Xtr.astype(np.float64), Xte.astype(np.float64)
    mu, sd = X64tr.mean(axis=0), X64tr.std(axis=0)
    sd[sd == 0] = 1.0
    S_tr, S_te = (X64tr - mu) / sd, (X64te - mu) / sd

    shipped = json.loads(SHIPPED.read_text())
    refit = linear(Ztr, q_all, 10.0)
    refit_pred = linear_scores(refit, Zte).argmax(axis=1)
    shipped_check = {"C": 10.0, "test_macro_f1": float(f1_score(yte, refit_pred, average="macro")),
                     "test_errors": int(np.sum(refit_pred != yte)),
                     "max_abs_difference_from_the_shipped_weights": float(max(
                         np.max(np.abs(refit.coef_ - np.asarray(shipped["W"]))),
                         np.max(np.abs(refit.intercept_ - np.asarray(shipped["b"])))))}
    print("teacher", round(float(f1_score(yte, teacher_pred, average="macro")), 4), "; shipped recipe", shipped_check, flush=True)

    fit, val = train_test_split(np.arange(len(ytr)), test_size=0.15, random_state=0, stratify=ytr)
    losses = {c: soft_log_loss(linear(Ztr[fit], q_all[fit], c).predict_proba(Ztr[val]), q_all[val]) for c in C_GRID}
    best_c = min(C_GRID, key=lambda c: (round(losses[c], 12), c))      # a tie goes to the larger penalty (smaller C)
    ctl = linear(Ztr, q_all, best_c)
    ctl_pred = linear_scores(ctl, Zte).argmax(axis=1)
    control = {"validation_soft_log_loss": {str(c): v for c, v in losses.items()}, "chosen_C": best_c,
               "test_macro_f1": float(f1_score(yte, ctl_pred, average="macro")),
               "test_errors": int(np.sum(ctl_pred != yte)), "classes_predicted": int(len(np.unique(ctl_pred)))}
    print("control", {k: v for k, v in control.items() if k != "validation_soft_log_loss"}, flush=True)

    seeds = {}
    for s in SEEDS:
        _, v, epoch = train_square(S_tr[fit], q_all[fit], s, EPOCHS, S_tr[val], q_all[val])
        net, _, _ = train_square(S_tr, q_all, s, epoch)               # refit on all 1,800 for the kept epoch count
        pred = square_logits(net, S_te).argmax(axis=1)
        seeds[s] = {"validation_soft_log_loss": v, "kept_epoch": epoch, "net": net,
                    "test_macro_f1": float(f1_score(yte, pred, average="macro")),
                    "test_errors": int(np.sum(pred != yte)), "classes_predicted": int(len(np.unique(pred))),
                    "agreement_with_the_teacher": float(np.mean(pred == teacher_pred))}
        print("seed", s, {k: v for k, v in seeds[s].items() if k != "net"}, flush=True)
    f1s = [seeds[s]["test_macro_f1"] for s in SEEDS]
    c1 = bool(float(np.mean(f1s)) >= control["test_macro_f1"]
              and all(seeds[s]["classes_predicted"] == len(ATTACKS) for s in SEEDS))

    exported = min(SEEDS, key=lambda s: (seeds[s]["validation_soft_log_loss"], s))
    ck = ckks_runs(export(seeds[exported]["net"], mu, sd), X64te)
    c2 = all(v["runs_over_limit"] == 0 and v["decisions_changed_beyond_twice_the_error"] == 0 for v in ck.values())
    record = {
        "preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
        "data": {"generator": "src/qsh/qml_ids/attacks.py generate(n_per_class=300, seed=42), Apache-2.0",
                 "features": list(FEATURES), "classes": list(ATTACKS), "rows": int(len(y)), "train_rows": int(len(ytr)),
                 "test_rows": int(len(yte)), "fit_rows": int(len(fit)), "validation_rows": int(len(val))},
        "interpretation": [
            "validation log loss is, for both arms, the cross-entropy against the forest's probabilities on the validation "
            "rows (the pre-registration names the forest's probabilities for the control and soft targets for the square arm)",
            "the square arm's epoch is the one of its lowest validation loss, the earliest on a tie; it is refitted on all "
            "1,800 training rows from the same seed for that many epochs",
            "the exported seed is the one of the lowest validation loss, the smaller seed on a tie",
            "the control is standardised in float32 as the shipped recipe is, so that its C = 10 fit is the shipped "
            "student; the square arm in float64, as the page's scaleRow standardises a row",
            "criterion 2's decision rule takes the gap between the two largest plaintext logits of each row"],
        "teacher_test_macro_f1": float(f1_score(yte, teacher_pred, average="macro")),
        "teacher_test_errors": int(np.sum(teacher_pred != yte)),
        "shipped_recipe_refitted": shipped_check,
        "control": control,
        "square": {"width": WIDTH, "seeds": {str(s): {k: v for k, v in d.items() if k != "net"} for s, d in seeds.items()},
                   "mean_test_macro_f1": float(np.mean(f1s)), "exported_seed": exported},
        "ckks": ck,
        "criteria": {"1_decisions": c1, "2_fidelity_from_run_to_run": c2,
                     "3_one_row_path": ("pending: the extended one-row path, run after this record" if c1 else
                                        "not run: criterion 1 failed, so the page keeps the linear student and the "
                                        "one-row path is not extended")},
        "environment": {"python": sys.version.split()[0], "torch": torch.__version__, "torch_threads": 1,
                        "scikit_learn": sklearn.__version__, "numpy": np.__version__}}
    out = REPO / "docs" / "measurements" / f"telecom-qkd-square-student-{date.today().isoformat()}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("criteria", record["criteria"], "; wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
