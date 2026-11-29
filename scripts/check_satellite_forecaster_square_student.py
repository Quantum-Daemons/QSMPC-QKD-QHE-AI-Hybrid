#!/usr/bin/env python3
"""A square network for the satellite page's encrypted forecaster against its ridge student, as pre-registered (Round 86,
batch 17): references/satellite-forecaster-square-student-preregistration.md, frozen before any network below is
fitted, and run on the GPU on the owner's approval of 2026-11-29.

The ridge's data and selection (scripts/train/satellite_student_forecaster.py, whose functions this imports): ESA-ADB
Mission1 channels 41 to 46, the zero-order hold, the last 8 z-scored rows of 6 channels (48 inputs), the Telemanom
teacher's step-1 forecasts as targets on its unlabelled training windows, the validation months for selection and the
test half for every figure; Telemanom's thresholding at the teacher's floor, ESA-ADB's corrected event-wise F0.5 on
anomalies, the forecast MAE on the test half's unlabelled windows.

Four stages, each writing its part of the record and its criterion:

    QSH_DATA_ROOT=<data-full> python scripts/check_satellite_forecaster_square_student.py train --work W   # GPU; 1, 2
    python scripts/check_satellite_forecaster_square_student.py ckks --work W     # node, 30 runs a set; criterion 3
    python scripts/check_satellite_forecaster_square_student.py browser --work W  # headless Chrome; criterion 4

`train` stops, writing nothing, unless the ridge refitted by its own recipe equals the published student's weights to
1e-9. The exported seed's weights are the page square module's layout (web/src/lib/squareTabularMath.ts), the inputs
already standardised (centre 0, scale 1), one output a channel. Writes
docs/measurements/satellite-forecaster-square-student-<the train stage's date>.json.
"""

from __future__ import annotations

import argparse
import copy
import hashlib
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
sys.path.insert(0, str(REPO / "scripts"))

from train import satellite_student_forecaster as S  # noqa: E402
from train import satellite_telemanom as T  # noqa: E402

from qsh.models import registry, telemanom_threshold  # noqa: E402
from qsh.models.esa_scores import esa_event_wise  # noqa: E402

PREREG = REPO / "references" / "satellite-forecaster-square-student-preregistration.md"
PREREG_SHA256 = "e3772d84f816f66843e2f6ca139b72fcbe70404272fa0093cb28f664ec689f2b"
MEAS = REPO / "docs" / "measurements"
TEACHER, STUDENT = S.TEACHER, S.STUDENT
STRETCH = REPO / registry.ARTIFACT_DIRS[STUDENT] / "eval_sample.json"   # the page's stretch, unchanged
WIDTH, SEEDS, EPOCHS, LR, BATCH = 16, (1, 2, 3, 4, 5), 10, 1e-3, 4096
SETS = {"A2": {"N": 8192, "coeff_mod_bits": [48, 34, 34, 34, 52], "scale_bits": 34},     # the square module's two sets
        "B": {"N": 16384, "coeff_mod_bits": [60, 40, 40, 40, 60], "scale_bits": 40}}
RUNS, LIMIT = 30, 1e-3
BROWSER_RUNS, BROWSER_RATIO, BROWSER_BYTES = 3, 3.0, 1.5e9
MAE_SLACK = 0.01


def check_preregistration() -> None:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")


def record_path(work: Path) -> Path:
    return Path((work / "record_path.txt").read_text().strip())


def square_forward(net, X, dev, chunk: int = 1 << 18) -> np.ndarray:
    """The network in float64 on the rows of X, (rows, 6)."""
    import torch

    out = []
    with torch.no_grad():
        for i in range(0, len(X), chunk):
            x = torch.as_tensor(X[i:i + chunk], dtype=torch.float64, device=dev)
            h = net[0](x)
            out.append(net[2](h * h).cpu().numpy())
    return np.concatenate(out)


# --------------------------------------------------------------------------------------------------------------------
def stage_train(work: Path, device: str) -> int:
    import torch
    from safetensors.torch import load_file

    check_preregistration()
    started = time.time()
    rec = registry.achieved(TEACHER) or {}
    student_rec = registry.achieved(STUDENT) or {}
    split = rec["split"]
    floor = rec["esa_scores"]["plain_zero_order_hold"]["floor_chosen_on_validation"]
    published = json.loads((REPO / registry.ARTIFACT_DIRS[STUDENT] / "weights.json").read_text())
    prep = T.prepare(rec["resample"], split["test_from"], split["validation_from"], hold="last")
    z = prep.zscore(prep.raw_plain).astype(np.float64)
    cut, vstart, sigma = prep.cut, prep.vstart, prep.sigma

    teacher_dir = REPO / registry.ARTIFACT_DIRS[TEACHER]
    horizon = int(json.loads((teacher_dir / "manifest.json").read_text())["horizon"])
    model = T.TelemanomLSTM.build(z.shape[1], horizon=horizon)
    model.load_state_dict(load_file(str(teacher_dir / "model.safetensors")))

    train_rows = T.clean_starts(prep.any_label, 0, vstart, T.SEQ_LEN + T.HORIZON) + T.SEQ_LEN
    print(f"  {len(train_rows):,} unlabelled training windows; the teacher's forecasts ...", flush=True)
    X, Y = S.features(z, train_rows), S._teacher_at(model, z, train_rows)
    v_rows = np.arange(vstart + T.SEQ_LEN, cut)
    Xv, Yv = S.features(z, v_rows), S._teacher_at(model, z, v_rows)

    # ---- the control: the ridge by its own recipe, which must be the published student -----------------------------
    table, fits = [], {}
    for alpha in S.RIDGE_GRID:
        W_, b_ = S.ridge(X, Y, alpha)
        table.append({"alpha": alpha, "validation_mse": round(float(np.mean((S.forecast(W_, b_, Xv) - Yv) ** 2)), 9)})
        fits[alpha] = (W_, b_)
    alpha = min(table, key=lambda r: (r["validation_mse"], r["alpha"]))["alpha"]
    W, b = fits[alpha]
    diff = float(max(np.max(np.abs(W - np.asarray(published["W"]))), np.max(np.abs(b - np.asarray(published["b"])))))
    print(f"  the ridge refitted: alpha {alpha}, largest difference from the published weights {diff:.3e}", flush=True)
    if diff > 1e-9:
        raise SystemExit(f"the ridge refitted differs from the published student by {diff:.3e} > 1e-9: the run stops")

    # ---- the test half ---------------------------------------------------------------------------------------------
    times = prep.df.index[cut:]
    st = prep.labels_all["StartTime"].dt.tz_localize(None)
    en = prep.labels_all["EndTime"].dt.tz_localize(None)
    t_labels = prep.labels_all[(st >= times[0]) & (en <= times[-1])]
    full = (times[0], times[-1])
    rows = np.arange(cut + T.SEQ_LEN, len(z))
    Xt = S.features(z, rows)
    actual, vals = z[cut:], prep.raw_plain[cut:]
    cfg = telemanom_threshold.TelemanomConfig(min_error_value=floor)
    bad = np.r_[0, np.cumsum(prep.any_label.astype(np.int64))]
    clean = (bad[rows + 1] - bad[rows - T.SEQ_LEN]) == 0

    def scored(pred: np.ndarray) -> dict:
        err = np.abs(S._padded(pred) - actual) * sigma
        _, flagged = telemanom_threshold.flag(err, vals, cfg)
        a = esa_event_wise(times, flagged.astype(int), t_labels, select=T.ANOMALIES, full_range=full)
        e = esa_event_wise(times, flagged.astype(int), t_labels, select=T.ALL_EVENTS, full_range=full)
        return {"corrected_event_wise_f0_5": float(a["f_0.50"]), "tp": int(a["tp"]), "fp": int(a["fp"]),
                "fn": int(a["fn"]), "all_events_corrected_event_wise_f0_5": float(e["f_0.50"]),
                "flagged_rows": int(flagged.sum()),
                "forecast_mae_unlabelled_windows": float(np.abs(pred[clean] - z[rows][clean]).mean())}

    teacher = scored(S._teacher_at(model, z, rows))
    if abs(teacher["corrected_event_wise_f0_5"] - rec["corrected_event_wise_f0_5"]) > 1e-6:
        raise SystemExit(f"the teacher's pipeline gives {teacher['corrected_event_wise_f0_5']}; its record says "
                         f"{rec['corrected_event_wise_f0_5']}")
    control = {"ridge_alpha": alpha, "ridge_validation_table": table,
               "largest_difference_from_the_published_weights": diff, **scored(S.forecast(W, b, Xt))}
    published_figures = {"corrected_event_wise_f0_5": student_rec["esa_scores"]["student"]["corrected_event_wise_f0_5"],
                         "forecast_mae_unlabelled_windows": student_rec["forecast_mae_unlabelled_windows"]["student"]}
    control["the_published_records_figures"] = published_figures
    control["reproduces_the_published_record"] = bool(
        abs(control["corrected_event_wise_f0_5"] - published_figures["corrected_event_wise_f0_5"]) <= 5e-6
        and abs(control["forecast_mae_unlabelled_windows"] - published_figures["forecast_mae_unlabelled_windows"]) <= 5e-7)
    print("  teacher", teacher, "\n  control", {k: v for k, v in control.items() if k != "ridge_validation_table"},
          flush=True)
    del model

    # ---- the square arm --------------------------------------------------------------------------------------------
    dev = torch.device(device)
    Xg, Yg = torch.as_tensor(X, device=dev), torch.as_tensor(Y, device=dev)
    Xvg, Yvg = torch.as_tensor(Xv, device=dev), torch.as_tensor(Yv, device=dev)
    n = len(Xg)
    seeds, nets = {}, {}
    for s in SEEDS:
        t0 = time.time()
        torch.manual_seed(s)
        np.random.seed(s)
        net = torch.nn.Sequential(torch.nn.Linear(X.shape[1], WIDTH), torch.nn.Identity(),
                                  torch.nn.Linear(WIDTH, Y.shape[1])).double().to(dev)
        opt = torch.optim.Adam(net.parameters(), lr=LR)
        gen = torch.Generator().manual_seed(s)
        best, kept, state, curve = math.inf, 0, None, []
        for epoch in range(1, EPOCHS + 1):
            perm = torch.randperm(n, generator=gen).to(dev)
            for i in range(0, n, BATCH):
                idx = perm[i:i + BATCH]
                opt.zero_grad()
                h = net[0](Xg[idx])
                loss = torch.nn.functional.mse_loss(net[2](h * h), Yg[idx])
                loss.backward()
                opt.step()
            with torch.no_grad():
                hv = net[0](Xvg)
                v = float(torch.mean((net[2](hv * hv) - Yvg) ** 2).item())
            curve.append(v)
            if v < best:
                best, kept, state = v, epoch, copy.deepcopy(net.state_dict())
        net.load_state_dict(state)
        nets[s] = net
        seeds[s] = {"validation_mse_by_epoch": curve, "kept_epoch": kept, "validation_mse": best,
                    **scored(square_forward(net, Xt, dev)), "train_seconds": round(time.time() - t0, 1)}
        print(f"  seed {s}:", {k: v for k, v in seeds[s].items() if k != "validation_mse_by_epoch"}, flush=True)

    f05 = [seeds[s]["corrected_event_wise_f0_5"] for s in SEEDS]
    mae = [seeds[s]["forecast_mae_unlabelled_windows"] for s in SEEDS]
    c1 = bool(float(np.mean(f05)) >= control["corrected_event_wise_f0_5"])
    c2 = bool(float(np.mean(mae)) <= control["forecast_mae_unlabelled_windows"] + MAE_SLACK)
    exported = min(SEEDS, key=lambda s: (seeds[s]["validation_mse"], s))
    net = nets[exported]
    weights = {"kind": "dense-bn-square-dense", "n_in": int(X.shape[1]), "width": WIDTH,
               "centre": [0.0] * X.shape[1], "scale": [1.0] * X.shape[1], "clip": 1e9,
               "w1": net[0].weight.detach().cpu().numpy().tolist(), "b1": net[0].bias.detach().cpu().numpy().tolist(),
               "w2": net[2].weight.detach().cpu().numpy().tolist(), "b2": net[2].bias.detach().cpu().numpy().tolist(),
               "classes": list(prep.df.columns), "ckks": SETS}
    work.mkdir(parents=True, exist_ok=True)
    (work / "weights.json").write_text(json.dumps(weights) + "\n")
    out = MEAS / f"satellite-forecaster-square-student-{date.today().isoformat()}.json"
    (work / "record_path.txt").write_text(str(out) + "\n")
    import torch as _t
    record = {
        "preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
        "data": {"corpus": "ESA-ADB Mission1, channels 41 to 46 (CC BY 3.0 IGO)", "resample": rec["resample"],
                 "test_from": split["test_from"], "validation_from": split["validation_from"],
                 "training_windows": int(len(train_rows)), "validation_rows": int(len(v_rows)),
                 "test_rows": int(len(rows)), "test_unlabelled_windows": int(clean.sum()), "floor": floor},
        "interpretation": [
            "the square arm is trained and evaluated in float64 on the GPU, a fresh permutation of the training windows "
            "an epoch from a generator seeded by the seed; the epoch kept is the one of the lowest validation MSE "
            "against the teacher's forecasts, the earliest on a tie; nothing is refitted, as the ridge is not",
            "the exported seed is the one of the lowest validation MSE, the smaller seed on a tie",
            "the forecast MAE is the ridge record's: on the test half's windows that touch no label, standardised units",
            "criterion 3 compares the flags of each run's decrypted forecasts with the plaintext forecasts' flags on the "
            "page's stretch; a changed flag is excused only where, for a channel whose flag changed, the plaintext "
            "smoothed error (or its reflection) lies within twice the run's largest error, in raw units, of a threshold "
            "of a window that decides that row (its epsilon, or the window's floor of 0.05 times the spread); a row "
            "flipped by Telemanom's widening of a neighbour's crossing is not excused",
            "criterion 4's ridge time is the median of three runs of the page's ridge path (encryptedLinearBatch on the "
            "same 8,640 rows, keys to the last decryption, in a fresh worker); each square run is timed the same way"],
        "teacher": teacher,
        "control": control,
        "square": {"width": WIDTH, "epochs_at_most": EPOCHS, "batch": BATCH, "lr": LR,
                   "seeds": {str(s): d for s, d in seeds.items()}, "mean_corrected_event_wise_f0_5": float(np.mean(f05)),
                   "mean_forecast_mae_unlabelled_windows": float(np.mean(mae)), "exported_seed": exported,
                   "exported_weights_sha256": hashlib.sha256((work / "weights.json").read_bytes()).hexdigest()},
        "criteria": {"1_events": c1, "2_forecast": c2},
        "environment": {"python": sys.version.split()[0], "torch": _t.__version__, "device": str(dev),
                        "gpu": _t.cuda.get_device_name(0) if dev.type == "cuda" else None,
                        "train_stage_seconds": round(time.time() - started, 1)}}
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("criteria", record["criteria"], "; wrote", out.relative_to(REPO), flush=True)
    return 0


# --------------------------------------------------------------------------------------------------------------------
HARNESS = r"""
import { createRequire } from "node:module";
import { readFileSync, writeFileSync } from "node:fs";
import { resolve } from "node:path";
const [WEB, OUT, FILE, SET, RUNS, DIR] = process.argv.slice(2);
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
const w = f.weights, x = f.x;
const z = new Float64Array(x.length * w.n_in);
x.forEach((row, r) => z.set(m.scaleRow(w, row), r * w.n_in));
for (let run = 0; run < Number(RUNS); run++) {
  const r = await m.runSquareTabular(w, z, x.length, SET);
  writeFileSync(`${DIR}/${SET}-${run}.f64`, Buffer.from(r.logits.buffer, r.logits.byteOffset, r.logits.byteLength));
  if (run === 0) writeFileSync(`${DIR}/${SET}-plain.f64`, Buffer.from(r.plain.buffer, r.plain.byteOffset, r.plain.byteLength));
  console.log(JSON.stringify({ set: SET, run, rows: r.rows, blocks: r.blocks, maxAbsError: r.maxAbsError }));
}
"""


def stretch_inputs() -> tuple[dict, np.ndarray, np.ndarray]:
    f = json.loads(STRETCH.read_text())
    rows, k, n = np.asarray(f["rows"], dtype=np.float64), int(f["stretch"]["history_rows"]), int(f["stretch"]["rows"])
    X = np.stack([rows[t:t + k].ravel() for t in range(n)])          # x[i * 6 + c]: channel c at row t - k + i
    return f, X, rows[k:]


def deciding_thresholds(e_s: np.ndarray, values: np.ndarray, cfg) -> list[list[tuple[float, float, float, float]]]:
    """For each row of one channel, (mean, epsilon, reflected epsilon, floor) of every window that decides it, as
    telemanom_threshold.flag_channel forms them on the plaintext run."""
    n, bs = len(e_s), cfg.batch_size
    out: list[list[tuple[float, float, float, float]]] = [[] for _ in range(n)]
    n_windows = int(np.ceil(n / bs))
    ignore = 0 if n < 1800 else cfg.window_size if n < 2500 else 2 * cfg.window_size
    for w in range(n_windows):
        lo = w * bs
        hi = n if w == n_windows - 1 else min(n, cfg.smoothing_window_size * bs + w * bs)
        win, y = e_s[lo:hi], values[lo:hi]
        mean, sd = float(win.mean()), float(win.std())
        inter = float(np.subtract(*np.percentile(y, [95, 5])))
        if not (sd > 0.05 * float(y.std()) or win.max() > 0.05 * inter) or len(win) < cfg.error_buffer \
                or not win.max() > cfg.min_error_value:
            continue
        eps = telemanom_threshold._find_epsilon(win, mean, sd, cfg)
        eps_r = telemanom_threshold._find_epsilon(mean + (mean - win), mean, sd, cfg)
        decided = range(lo + ignore, hi) if w == 0 else range(max(lo, hi - bs), hi)
        for r in decided:
            out[r].append((mean, eps, eps_r, 0.05 * inter))
    return out


def stage_ckks(work: Path) -> int:
    check_preregistration()
    path = record_path(work)
    record = json.loads(path.read_text())
    if hashlib.sha256((work / "weights.json").read_bytes()).hexdigest() != record["square"]["exported_weights_sha256"]:
        raise SystemExit("the work directory's weights are not the record's exported seed: run nothing")
    w = json.loads((work / "weights.json").read_text())
    published = json.loads((REPO / registry.ARTIFACT_DIRS[STUDENT] / "weights.json").read_text())
    mu, sd = np.asarray(published["input"]["mean"]), np.asarray(published["input"]["std"])
    cfg = telemanom_threshold.TelemanomConfig(**published["thresholding"])
    f, X, actual = stretch_inputs()
    n, k = len(X), len(w["classes"])
    W1, B1, W2, B2 = (np.asarray(w[key]) for key in ("w1", "b1", "w2", "b2"))
    ref = ((X @ W1.T + B1) ** 2) @ W2.T + B2

    def flags(pred: np.ndarray):
        e = np.abs(pred - actual) * sd
        per, anyf = telemanom_threshold.flag(e, actual * sd + mu, cfg)
        return per, anyf, telemanom_threshold.smooth_errors(e, cfg)

    per_p, any_p, es_p = flags(ref)
    thresholds = None
    sets = {}
    with tempfile.TemporaryDirectory() as tmp:
        harness, bundle, file = Path(tmp, "h.mjs"), Path(tmp, "b.mjs"), Path(tmp, "w.json")
        harness.write_text(HARNESS)
        file.write_text(json.dumps({"weights": w, "x": X.tolist()}))
        for name in SETS:
            res = subprocess.run(["node", str(harness), str(WEB), str(bundle), str(file), name, str(RUNS), tmp],
                                 cwd=WEB, capture_output=True, text=True, timeout=7200, env={**os.environ})
            if res.returncode:
                raise SystemExit(f"the CKKS harness failed under {name}: {res.stderr[-400:]}")
            runs = [json.loads(line) for line in res.stdout.splitlines() if line.startswith("{")]
            if len(runs) != RUNS or any(r["rows"] != n for r in runs):
                raise SystemExit(f"{name}: {len(runs)} runs, not {RUNS} of {n} rows")
            plain = np.fromfile(Path(tmp, f"{name}-plain.f64"), dtype=np.float64).reshape(n, k)
            per_run = []
            for r in runs:
                dec = np.fromfile(Path(tmp, f"{name}-{r['run']}.f64"), dtype=np.float64).reshape(n, k)
                err = float(np.max(np.abs(dec - plain)))
                per_e, any_e, _ = flags(dec)
                changed = np.flatnonzero(any_e != any_p)
                beyond = 0
                if changed.size:
                    if thresholds is None:
                        thresholds = [deciding_thresholds(es_p[:, c], actual[:, c] * sd[c] + mu[c], cfg)
                                      for c in range(k)]
                    for row in changed:
                        excused = False
                        for c in np.flatnonzero(per_e[row] != per_p[row]):
                            e_ = es_p[row, c]
                            near = [min(abs(e_ - eps), abs((2 * m - e_) - eps_r), abs(e_ - fl), abs((2 * m - e_) - fl))
                                    for m, eps, eps_r, fl in thresholds[c][row]]
                            if near and min(near) <= 2 * err * sd[c]:
                                excused = True
                        beyond += not excused
                per_run.append({"run": r["run"], "largest_forecast_error": err, "module_max_abs_error": r["maxAbsError"],
                                "flags_changed": int(changed.size), "flags_changed_beyond_twice_the_error": int(beyond)})
            errs = [p["largest_forecast_error"] for p in per_run]
            sets[name] = {"runs": RUNS, "rows": n, "blocks": runs[0]["blocks"],
                          "js_plain_matches_numpy_max_abs": float(np.max(np.abs(plain - ref))),
                          "largest_forecast_error": max(errs), "median_forecast_error": float(np.median(errs)),
                          "runs_over_limit": sum(e > LIMIT for e in errs),
                          "flags_changed": sum(p["flags_changed"] for p in per_run),
                          "flags_changed_beyond_twice_the_error": sum(p["flags_changed_beyond_twice_the_error"]
                                                                       for p in per_run),
                          "per_run": per_run}
            print(name, {key: v for key, v in sets[name].items() if key != "per_run"}, flush=True)
    times = [f["stretch"]["start_ms"] + t * f["stretch"]["step_ms"] for t in range(n)]
    record["ckks"] = {"stretch": {"file": str(STRETCH.relative_to(REPO)),
                                  "sha256": hashlib.sha256(STRETCH.read_bytes()).hexdigest(), "rows": n,
                                  "plaintext_flagged_rows": int(any_p.sum()),
                                  "plaintext_flags_sha256": hashlib.sha256(np.packbits(any_p.astype(np.uint8))
                                                                           .tobytes()).hexdigest(),
                                  "first_ms": times[0], "last_ms": times[-1]},
                      "sets": sets}
    record["criteria"]["3_fidelity_from_run_to_run"] = all(
        s["runs_over_limit"] == 0 and s["flags_changed_beyond_twice_the_error"] == 0 for s in sets.values())
    path.write_text(json.dumps(record, indent=1) + "\n")
    print("criterion 3", record["criteria"]["3_fidelity_from_run_to_run"], flush=True)
    return 0


# --------------------------------------------------------------------------------------------------------------------
def stage_browser(work: Path) -> int:
    check_preregistration()
    path = record_path(work)
    record = json.loads(path.read_text())
    if hashlib.sha256((work / "weights.json").read_bytes()).hexdigest() != record["square"]["exported_weights_sha256"]:
        raise SystemExit("the work directory's weights are not the record's exported seed: run nothing")
    load = os.getloadavg()
    if load[0] > 1.5:
        raise SystemExit(f"the machine is not quiet (load average {load[0]:.2f}); criterion 4 is timed, so wait")
    published = json.loads((REPO / registry.ARTIFACT_DIRS[STUDENT] / "weights.json").read_text())
    _, X, _ = stretch_inputs()
    (work / "rows.json").write_text(json.dumps({"x": X.tolist()}) + "\n")
    (work / "ridge.json").write_text(json.dumps({"W": published["W"], "b": published["b"]}) + "\n")
    out = work / "browser.json"
    r = subprocess.run(["node", str(WEB / "scripts" / "measure_satellite_square_browser.mjs"), str(work / "weights.json"),
                        str(work / "ridge.json"), str(work / "rows.json"), str(out), str(BROWSER_RUNS)],
                       cwd=WEB, capture_output=True, text=True, timeout=3600)
    print(r.stdout, end="")
    if r.returncode:
        raise SystemExit(f"the browser harness failed: {r.stderr[-2000:]}")
    b = json.loads(out.read_text())
    ridge_ms = float(np.median([run["total_ms"] for run in b["ridge"]]))
    sets = {}
    for name, runs in b["square"].items():
        meets = [run["total_ms"] <= BROWSER_RATIO * ridge_ms and run["wasm_memory_bytes"] is not None
                 and run["wasm_memory_bytes"] <= BROWSER_BYTES for run in runs]
        sets[name] = {"runs": runs, "slowest_total_ms": max(run["total_ms"] for run in runs),
                      "largest_wasm_memory_bytes": max(run["wasm_memory_bytes"] for run in runs),
                      "slowest_over_ridge": max(run["total_ms"] for run in runs) / ridge_ms, "criterion_4": all(meets)}
        print(f"  {name}: slowest {sets[name]['slowest_total_ms'] / 1000:.2f} s, {sets[name]['slowest_over_ridge']:.2f} "
              f"times the ridge, memory {sets[name]['largest_wasm_memory_bytes'] / 1e9:.3f} GB", flush=True)
    record["browser"] = {"browser": b["browser"], "user_agent": b["user_agent"], "runs": BROWSER_RUNS,
                         "budget": {"times_the_ridge": BROWSER_RATIO, "wasm_memory_bytes": BROWSER_BYTES},
                         "ridge": {"runs": b["ridge"], "median_total_ms": ridge_ms}, "square": sets,
                         "machine": f"{platform.processor() or platform.machine()}, {os.cpu_count()} logical cores, "
                                    "headless, no other job"}
    record["criteria"]["4_page"] = {name: s["criterion_4"] for name, s in sets.items()}
    path.write_text(json.dumps(record, indent=1) + "\n")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "ckks", "browser"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.stage == "train":
        return stage_train(args.work, args.device)
    if args.stage == "ckks":
        return stage_ckks(args.work)
    return stage_browser(args.work)


if __name__ == "__main__":
    raise SystemExit(main())
