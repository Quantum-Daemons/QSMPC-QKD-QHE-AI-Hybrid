#!/usr/bin/env python3
"""A square network federated over 5G-NIDD's two base stations by the page's pairwise-masked FedAvg, as pre-registered
(Round 86, batch 17): references/telecom-nidd-federated-square-preregistration.md, frozen before any network below is
fitted, and its 15 trainings run on the GPU on the owner's approval of 2026-11-29.

Everything the leakage-aware re-run fixed is imported from scripts/train/telecom_nidd_clean_protocols.py: the loader,
P2, F30, the scores (FLamby's metric among them), the stations (each its capture file), the standardisation from each
station's count and moments (as `federation_arm` combines them), the clip, and the square MLP's recipe for each station
alone (`mlp_arm` on that station's rows). The masks are the page's (`qsh.ai.federated.SecureAggregator` through the
linear federation's checked channel), fresh X25519 keys for each seed. The pooled arm is the page's square network's
record, not refitted.

Three stages, each writing its part of the record and its criteria:

    QSH_DATA_ROOT=<data-full> python scripts/check_telecom_nidd_federated_square.py train --work W  # GPU; 1, 2, 3
    python scripts/check_telecom_nidd_federated_square.py ckks --work W    # node, 30 runs a set on the 2,048 flows; 4
    python scripts/check_telecom_nidd_federated_square.py page --work W    # the page's replay in node, the worker; 5

Writes docs/measurements/telecom-nidd-federated-square-<the train stage's date>.json.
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

from qsh.ai.federated import SECAGG_SCALE, max_share  # noqa: E402

PREREG = REPO / "references" / "telecom-nidd-federated-square-preregistration.md"
PREREG_SHA256 = "1a52d9d4f730a8e28ea67f20d99854225b63fba51a7d2acb86c93844b28d9cab"
MEAS = REPO / "docs" / "measurements"
POOLED = MEAS / "telecom-nidd-square-student-2026-11-28.json"          # the page's square network, seeds 5 to 9
SHIPPED = WEB / "public" / "data" / "telecom_nidd" / "square_network.json"   # the 2,048 flows the page ships
SEEDS, ROUNDS, WIDTH, LR, BATCH = (5, 6, 7, 8, 9), 30, 64, 1e-3, 512
SETS = {"A2": {"N": 8192, "coeff_mod_bits": [48, 34, 34, 34, 52], "scale_bits": 34},     # the square module's two sets
        "B": {"N": 16384, "coeff_mod_bits": [60, 40, 40, 40, 60], "scale_bits": 40}}
POOLED_SLACK, RUNS, LIMIT, BROWSER_RUNS, BROWSER_MS = 0.005, 30, 1e-3, 3, 30_000


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


C = _module("telecom_nidd_clean_protocols", REPO / "scripts" / "train" / "telecom_nidd_clean_protocols.py")
F = C.F                                                         # the linear federation's checked channel


def check_preregistration() -> None:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")


def record_path(work: Path) -> Path:
    return Path((work / "record_path.txt").read_text().strip())


def counts(y_true: np.ndarray, pred: np.ndarray, k: int) -> np.ndarray:
    """Per-class true positives, false positives and false negatives, as one integer vector of 3 k."""
    tp = np.bincount(y_true[y_true == pred], minlength=k)
    fp = np.bincount(pred, minlength=k) - tp
    fn = np.bincount(y_true, minlength=k) - tp
    return np.concatenate([tp, fp, fn]).astype(np.int64)


def macro_f1_from_counts(c: np.ndarray, k: int) -> float:
    """Macro-F1 over the classes present (tp + fn > 0), as `C.scores` computes it."""
    tp, fp, fn = c[:k], c[k:2 * k], c[2 * k:]
    present = (tp + fn) > 0
    return float(np.mean(2 * tp[present] / (2 * tp[present] + fp[present] + fn[present])))


def flat(sd: dict) -> np.ndarray:
    return np.concatenate([sd["0.weight"].ravel(), sd["0.bias"], sd["2.weight"].ravel(), sd["2.bias"]]).astype(np.float64)


def unflat(v: np.ndarray, d: int, k: int) -> dict:
    a, b_, c_ = WIDTH * d, WIDTH * d + WIDTH, WIDTH * d + WIDTH + k * WIDTH
    return {"0.weight": v[:a].reshape(WIDTH, d), "0.bias": v[a:b_], "2.weight": v[b_:c_].reshape(k, WIDTH), "2.bias": v[c_:]}


class CheckedChannel:
    """The linear federation's channel (`F.Channel`: each message masked under the run's X25519 seeds, summed modulo
    2^32 and checked against the plain sum of the quantised contributions), with each message's largest contribution
    and its largest distance from the float sum recorded for criterion 3."""

    def __init__(self) -> None:
        self.ch = F.Channel()
        self.largest_contribution = 0.0
        self.largest_weight_error = 0.0
        self.count_messages_exact = True

    def weights(self, contributions: list[np.ndarray]) -> np.ndarray:
        self.largest_contribution = max(self.largest_contribution, max(float(np.max(np.abs(c))) for c in contributions))
        out = self.ch.sum(contributions)
        self.largest_weight_error = max(self.largest_weight_error, float(np.max(np.abs(out - sum(contributions)))))
        return out

    def integers(self, parts: list[np.ndarray]) -> np.ndarray:
        """Integer counts under the same masks: each count c enters the ring as c itself (c / 2^20 quantised)."""
        out = self.ch.sum([p.astype(np.float64) / SECAGG_SCALE for p in parts]) * SECAGG_SCALE
        exact = np.round(out).astype(np.int64)
        if not (np.array_equal(exact, out) and np.array_equal(exact, sum(parts))):
            self.count_messages_exact = False
            raise SystemExit("the masked counts are not the plain counts: run nothing more")
        return exact


# --------------------------------------------------------------------------------------------------------------------
def stage_train(work: Path, device: str) -> int:
    import torch

    check_preregistration()
    started = time.time()
    X, y, feat, classes, seq, fid, station = C.load()
    fit, val, test = C.protocols(y, seq, fid, station)["P2"]
    cols = C.input_sets(feat)["F30"]
    pooled_rec = json.loads(POOLED.read_text())
    if [int(len(a)) for a in (fit, val, test)] != pooled_rec["data"]["parts"]:
        raise SystemExit("P2 computed here is not the square network record's: run nothing")
    k, d = len(classes), len(cols)
    st_fit = [fit[station[fit] == s] for s in (0, 1)]
    st_val = [val[station[val] == s] for s in (0, 1)]
    st_test = {f"station_{s + 1}": station[test] == s for s in (0, 1)}

    # ---- the federated standardisation: each station's count and moments, combined by the parallel formula ---------
    n = np.array([len(r) for r in st_fit], dtype=np.float64)
    mu = [X[np.ix_(r, cols)].astype(np.float64).mean(axis=0) for r in st_fit]
    var = [X[np.ix_(r, cols)].astype(np.float64).var(axis=0) for r in st_fit]
    centre = (n[0] * mu[0] + n[1] * mu[1]) / n.sum()
    scale = np.sqrt((n[0] * (var[0] + (mu[0] - centre) ** 2) + n[1] * (var[1] + (mu[1] - centre) ** 2)) / n.sum())
    scale[scale == 0] = 1.0
    union = X[np.ix_(fit, cols)].astype(np.float64)
    ref_scale = union.std(axis=0)
    ref_scale[ref_scale == 0] = 1.0
    deviation = float(max(np.max(np.abs(centre - union.mean(axis=0)) / ref_scale), np.max(np.abs(scale / ref_scale - 1))))
    if deviation > F.STANDARDISATION_TOLERANCE:
        raise SystemExit(f"the stations' combined standardisation is {deviation:.2e} from the union's: run nothing")
    dev = torch.device(device)
    z = lambda r: torch.tensor(np.clip((X[np.ix_(r, cols)] - centre) / scale, -C.S.CLIP, C.S.CLIP),  # noqa: E731
                               dtype=torch.float32, device=dev)
    Zf, Zv, Zt = [z(r) for r in st_fit], [z(r) for r in st_val], z(test)
    Yf = [torch.tensor(y[r], dtype=torch.long, device=dev) for r in st_fit]
    w_fit = n / n.sum()

    class Square(torch.nn.Module):
        def forward(self, a):
            return a * a

    def network():
        return torch.nn.Sequential(torch.nn.Linear(d, WIDTH), Square(), torch.nn.Linear(WIDTH, k)).to(dev)

    def predict(net, Z) -> np.ndarray:
        with torch.no_grad():
            return net(Z).argmax(1).cpu().numpy()

    federated, kept_models = {}, {}
    for seed in SEEDS:
        t0 = time.time()
        torch.manual_seed(seed)
        glob = network()                                         # the round-0 global weights, from the seed
        theta = flat({key: t.detach().cpu().double().numpy() for key, t in glob.state_dict().items()})
        nets = [network() for _ in (0, 1)]
        opts = [torch.optim.Adam(nets[s].parameters(), lr=LR) for s in (0, 1)]   # each station keeps its own state
        gens = [torch.Generator().manual_seed(1000 * seed + s) for s in (0, 1)]
        channel = CheckedChannel()
        best, rounds = (-1.0, 0, None, None), []
        for rnd in range(1, ROUNDS + 1):
            local = []
            for s in (0, 1):
                state = unflat(theta, d, k)
                with torch.no_grad():
                    for key, t in nets[s].state_dict().items():
                        t.copy_(torch.as_tensor(state[key], dtype=t.dtype, device=dev))
                nets[s].train()
                perm = torch.randperm(len(st_fit[s]), generator=gens[s]).to(dev)
                for i in range(0, len(st_fit[s]), BATCH):
                    idx = perm[i:i + BATCH]
                    opts[s].zero_grad()
                    torch.nn.functional.cross_entropy(nets[s](Zf[s][idx]), Yf[s][idx]).backward()
                    opts[s].step()
                nets[s].eval()
                local.append(flat({key: t.detach().cpu().double().numpy() for key, t in nets[s].state_dict().items()}))
            theta = channel.weights([w_fit[s] * local[s] for s in (0, 1)])
            with torch.no_grad():
                for key, t in glob.state_dict().items():
                    t.copy_(torch.as_tensor(unflat(theta, d, k)[key], dtype=t.dtype, device=dev))
            glob.eval()
            summed = channel.integers([counts(y[st_val[s]], predict(glob, Zv[s]), k) for s in (0, 1)])
            v = macro_f1_from_counts(summed, k)
            rounds.append({"round": rnd, "pooled_validation_macro_f1": round(v, 6)})
            if v > best[0]:
                best = (v, rnd, theta.copy(), [lv.copy() for lv in local])
        v, rnd, theta, local = best
        with torch.no_grad():
            for key, t in glob.state_dict().items():
                t.copy_(torch.as_tensor(unflat(theta, d, k)[key], dtype=t.dtype, device=dev))
        pv = np.concatenate([predict(glob, Zv[s]) for s in (0, 1)])
        yv = np.concatenate([y[st_val[s]] for s in (0, 1)])
        sv = {f"station_{s + 1}": np.concatenate([np.full(len(st_val[t]), t == s) for t in (0, 1)]) for s in (0, 1)}
        federated[str(seed)] = {
            "round_kept": rnd, "pooled_validation_macro_f1": round(v, 6), "rounds": rounds,
            "validation": C.scores(yv, pv, k, sv), "test": C.scores(y[test], predict(glob, Zt), k, st_test),
            "masks": {"messages": channel.ch.messages, "largest_contribution": channel.largest_contribution,
                      "ring_limit": max_share(2) / SECAGG_SCALE,
                      "largest_weight_sum_minus_float_sum": channel.largest_weight_error,
                      "counts_exact": channel.count_messages_exact},
            "train_seconds": round(time.time() - t0, 1)}
        kept_models[seed] = (theta, local)
        print(f"  federated seed {seed}: round {rnd}, pooled validation macro-F1 {v:.4f}, test FLamby "
              f"{federated[str(seed)]['test']['flamby_metric']}", flush=True)

    alone = {}
    for s in (0, 1):
        for seed in SEEDS:
            r = C.mlp_arm(X, y, k, cols, st_fit[s], st_val[s], test, station, seed, device)
            alone.setdefault(f"station_{s + 1}", {})[str(seed)] = r
            print(f"  station {s + 1} alone, seed {seed}: epoch {r['epoch']}, test FLamby {r['test']['flamby_metric']}",
                  flush=True)

    fed_mean = float(np.mean([federated[str(s)]["test"]["flamby_metric"] for s in SEEDS]))
    pooled = [pooled_rec["arms"]["square"][str(s)]["test"]["flamby_metric"] for s in SEEDS]
    alone_mean = {st: float(np.mean([alone[st][str(s)]["test"]["flamby_metric"] for s in SEEDS])) for st in alone}
    masks_hold = all(f["masks"]["counts_exact"] and f["masks"]["largest_contribution"] < f["masks"]["ring_limit"]
                     and f["masks"]["largest_weight_sum_minus_float_sum"] <= 1 / SECAGG_SCALE for f in federated.values())
    criteria = {"1_close_to_pooling": bool(fed_mean >= float(np.mean(pooled)) - POOLED_SLACK),
                "2_better_than_either_station_alone": bool(all(fed_mean > m for m in alone_mean.values())),
                "3_masks_hold": bool(masks_hold)}
    export = max(SEEDS, key=lambda s: (federated[str(s)]["validation"]["flamby_metric"], -s))
    theta, local = kept_models[export]
    sd = unflat(theta, d, k)
    weights = {"kind": "dense-bn-square-dense", "n_in": d, "width": WIDTH, "centre": centre.tolist(),
               "scale": scale.tolist(), "clip": float(C.S.CLIP), "w1": sd["0.weight"].tolist(), "b1": sd["0.bias"].tolist(),
               "w2": sd["2.weight"].tolist(), "b2": sd["2.bias"].tolist(), "classes": list(classes), "ckks": SETS,
               "inputs": [feat[c] for c in cols], "export_seed": int(export)}
    work.mkdir(parents=True, exist_ok=True)
    (work / "weights.json").write_text(json.dumps(weights))
    (work / "last_round.json").write_text(json.dumps({"weights": w_fit.tolist(), "local": [lv.tolist() for lv in local],
                                                      "global": theta.tolist()}))
    out = MEAS / f"telecom-nidd-federated-square-{date.today().isoformat()}.json"
    (work / "record_path.txt").write_text(str(out) + "\n")
    record = {
        "preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
        "data": {"corpus": "5G-NIDD (CC BY 4.0)", "protocol": "P2", "inputs": "F30", "classes": list(classes),
                 "parts": [int(len(fit)), int(len(val)), int(len(test))],
                 "rows_by_station": {f"station_{s + 1}": {"fit": int(len(st_fit[s])), "validation": int(len(st_val[s])),
                                                          "test": int(st_test[f"station_{s + 1}"].sum())} for s in (0, 1)},
                 "standardisation_max_relative_difference_from_the_union": deviation},
        "interpretation": [
            "each station's epoch draws its own permutation from a generator seeded 1000 seed + station index; the "
            "round-0 global weights are the seed's initialisation; each round overwrites each station's weights with the "
            "global ones and keeps its Adam state",
            "the federated network trains in float32 on the GPU as the pooled recipe does; the weights cross the masks in "
            "float64, and the round's global weights are the masked sum",
            "the round kept is the first with the best pooled validation macro-F1 from the masked counts",
            "the exported seed is the one with the best pooled validation FLamby metric of its kept round, computed in the "
            "clear, the smaller seed on a tie",
            "the station-alone arms are mlp_arm on that station's fit and validation rows, scored on the whole test part"],
        "federated": {"seeds": federated, "mean_test_flamby_metric": fed_mean, "export_seed": int(export),
                      "exported_weights_sha256": hashlib.sha256((work / "weights.json").read_bytes()).hexdigest(),
                      "last_round_sha256": hashlib.sha256((work / "last_round.json").read_bytes()).hexdigest()},
        "alone": {st: {"seeds": a, "mean_test_flamby_metric": alone_mean[st]} for st, a in alone.items()},
        "pooled": {"record": str(POOLED.relative_to(REPO)), "seeds_test_flamby_metric": pooled,
                   "mean_test_flamby_metric": float(np.mean(pooled))},
        "criteria": criteria,
        "environment": {"python": platform.python_version(), "torch": torch.__version__, "device": str(dev),
                        "gpu": torch.cuda.get_device_name(0) if dev.type == "cuda" else None,
                        "train_stage_seconds": round(time.time() - started, 1)}}
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("criteria", criteria, "; wrote", out.relative_to(REPO), flush=True)
    return 0


# --------------------------------------------------------------------------------------------------------------------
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
    const row = Array.from(r.plain.slice(k * i, k * i + k)).sort((a, b) => b - a);
    const differ = m.argmaxAt(r.logits, k * i, k) !== m.argmaxAt(r.plain, k * i, k);
    if (differ && row[0] - row[1] > 2 * r.maxAbsError) wide++;
  }
  console.log(JSON.stringify({ set: SET, run, rows: r.rows, maxAbsError: r.maxAbsError, decisionsDiffer: r.decisionsDiffer,
                               widerMarginChanged: wide }));
}
"""

REPLAY = r"""
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
const [WEB, OUT, FILE] = process.argv.slice(2);
const { build } = createRequire(WEB + "/package.json")("esbuild");
await build({
  stdin: { contents: `export * from ${JSON.stringify(resolve(WEB, "src/lib/clientQFL"))};`, resolveDir: WEB, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: OUT, logLevel: "error",
  define: { "import.meta.env": '{"BASE_URL":"/"}' }, loader: { ".json": "json" },
});
const m = await import(`file://${OUT}`);
const f = JSON.parse(readFileSync(FILE, "utf8"));
const keyPairs = m.secaggKeyPairs(2);
const publicKeys = keyPairs.map((kp) => kp.publicKey);
const pairSeeds = await Promise.all(keyPairs.map((kp, c) => m.secaggClientSeeds(c, kp.privateKey, publicKeys)));
const { aggregate } = m.secureAggregate(f.local, f.weights, pairSeeds, 0);
const exact = aggregate.filter((v, i) => v === f.global[i]).length;
console.log(JSON.stringify({ coordinates: f.global.length, bitExact: exact,
                             publicKeys: publicKeys.map((pk) => Buffer.from(pk).toString("hex").slice(0, 16)) }));
"""


def shipped_flows(names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    held = json.loads(SHIPPED.read_text())["held_out"]
    if list(held["feature_names"]) != list(names):
        raise SystemExit("the shipped flows' inputs are not the federated network's, in its order: run nothing")
    return np.asarray(held["raw"], dtype=np.float64), np.asarray(held["labels"], dtype=np.int64)


def stage_ckks(work: Path) -> int:
    check_preregistration()
    path = record_path(work)
    record = json.loads(path.read_text())
    if hashlib.sha256((work / "weights.json").read_bytes()).hexdigest() != record["federated"]["exported_weights_sha256"]:
        raise SystemExit("the work directory's weights are not the record's exported seed: run nothing")
    w = json.loads((work / "weights.json").read_text())
    raw, labels = shipped_flows(w["inputs"])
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
    record["ckks"] = {"flows": {"file": str(SHIPPED.relative_to(REPO)), "rows": int(len(raw)),
                                "sha256": hashlib.sha256(SHIPPED.read_bytes()).hexdigest()}, "sets": sets}
    record["criteria"]["4_fidelity_from_run_to_run"] = {
        name: bool(s["runs_over_limit"] == 0 and s["decisions_changed_beyond_twice_the_error"] == 0)
        for name, s in sets.items()}
    path.write_text(json.dumps(record, indent=1) + "\n")
    return 0


def stage_page(work: Path) -> int:
    check_preregistration()
    path = record_path(work)
    record = json.loads(path.read_text())
    if hashlib.sha256((work / "last_round.json").read_bytes()).hexdigest() != record["federated"]["last_round_sha256"]:
        raise SystemExit("the work directory's last round is not the record's: run nothing")
    load = os.getloadavg()
    if load[0] > 1.5:
        raise SystemExit(f"the machine is not quiet (load average {load[0]:.2f}); criterion 5 is timed, so wait")
    with tempfile.TemporaryDirectory() as tmp:
        Path(tmp, "r.mjs").write_text(REPLAY)
        res = subprocess.run(["node", str(Path(tmp, "r.mjs")), str(WEB), str(Path(tmp, "b.mjs")), str(work / "last_round.json")],
                             cwd=WEB, capture_output=True, text=True, timeout=600)
        if res.returncode:
            raise SystemExit(f"the replay failed: {res.stderr[-400:]}")
        replay = json.loads(res.stdout.strip().splitlines()[-1])
    w = json.loads((work / "weights.json").read_text())
    raw, labels = shipped_flows(w["inputs"])
    (work / "rows.json").write_text(json.dumps({"samples": raw.tolist(), "feature_names": w["inputs"],
                                                "input_space": "raw", "labels": labels.tolist()}))
    out = work / "browser.json"
    r = subprocess.run(["node", str(WEB / "scripts" / "measure_square_tabular_browser.mjs"), str(work / "weights.json"),
                        str(work / "rows.json"), str(out), str(BROWSER_RUNS)],
                       cwd=WEB, capture_output=True, text=True, timeout=3600)
    print(r.stdout, end="")
    if r.returncode:
        raise SystemExit(f"the browser harness failed: {r.stderr[-2000:]}")
    b = json.loads(out.read_text())
    sets = {}
    for name, runs in b["sets"].items():
        if any(run["rows"] != len(raw) for run in runs):
            raise SystemExit(f"{name}: the worker scored fewer than the {len(raw)} flows")
        sets[name] = {"runs": [{key: v for key, v in run.items() if key not in ("plain", "decided")} for run in runs],
                      "slowest_total_ms": max(run["total_ms"] for run in runs),
                      "largest_wasm_memory_bytes": max(run["wasm_memory_bytes"] for run in runs),
                      "within_budget": all(run["total_ms"] <= BROWSER_MS for run in runs)}
        print(f"  {name}: slowest {sets[name]['slowest_total_ms'] / 1000:.2f} s", flush=True)
    record["page"] = {"replay": replay, "browser": {"browser": b["browser"], "user_agent": b["user_agent"],
                                                    "runs_per_set": b["runs_per_set"], "budget_ms": BROWSER_MS,
                                                    "sets": sets}}
    passed = replay["bitExact"] == replay["coordinates"]
    record["criteria"]["5_fit_for_the_page"] = {name: bool(passed and s["within_budget"]) for name, s in sets.items()}
    path.write_text(json.dumps(record, indent=1) + "\n")
    print("replay", replay, "; criterion 5", record["criteria"]["5_fit_for_the_page"], flush=True)
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=("train", "ckks", "page"))
    ap.add_argument("--work", type=Path, required=True)
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    if args.stage == "train":
        return stage_train(args.work, args.device)
    if args.stage == "ckks":
        return stage_ckks(args.work)
    return stage_page(args.work)


if __name__ == "__main__":
    raise SystemExit(main())
