#!/usr/bin/env python3
"""QSDC extension A: Zaunders et al.'s squeezed-light closed forms, checked as pre-registered (Round 86, batch 42).

Runs the checks of `references/satellite-qsdc-zaunders-preregistration.md`, which is frozen at the SHA-256 below, with
`qsh.qkd.cv_squeezed` and its TypeScript twin `web/src/lib/cvSqueezed.ts` (bundled with esbuild and run in node), and
writes `docs/measurements/satellite-qsdc-zaunders.json`. `--check` compares that record with what this would write.

    python scripts/qsdc_zaunders_check.py [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qsh.qkd import cv_squeezed as z  # noqa: E402

PREREG = ROOT / "references" / "satellite-qsdc-zaunders-preregistration.md"
PREREG_SHA256 = "29d75607c3862516964acb42e9eddafe99c0d4082ccc29b4b37c1bc9a56421e1"
RECORD = ROOT / "docs" / "measurements" / "satellite-qsdc-zaunders.json"
WEB = ROOT / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"

ETA = 0.001934
SQUEEZING_DB = (6.0, 6.2)
STATED_CAPACITY, STATED_CAPACITY_SD = 4.25e-4, 0.12e-4
STATED_GAUSSIAN_CAPACITY = 0.0569
RAPTOR_ETA = 0.1
STATED_REPETITION, STATED_BLOCK = 65519, 133268
APPARENT_N, APPARENT_SEEDS = 100_000, 200
GATE_N, GATE_SEED = 100_000, 1
GATE_XI = {"none": 0.0, "refused_if_0.05": 0.05, "recorded_0.01": 0.01}


def twin_values() -> dict:
    """Checks 1 to 4 in Python, the values check 7 compares."""
    e_from_c = z.bit_error_from_capacity(STATED_CAPACITY)
    out = {
        "capacity_at_eta": {f"{s}": z.capacity(z.bit_error(ETA, s)) for s in SQUEEZING_DB},
        "mutual_information_at_raptor_eta": {f"{s}": z.mutual_information(RAPTOR_ETA, s) for s in SQUEEZING_DB},
        "block_from_stated_repetition": z.block_size(STATED_REPETITION),
        "bit_error_from_stated_capacity": e_from_c,
        "repetition_from_stated_capacity": z.smallest_odd_repetition(e_from_c),
        "theory": {},
    }
    for s in SQUEEZING_DB:
        e = z.bit_error(ETA, s)
        n_c = z.smallest_odd_repetition(e)
        out["theory"][f"{s}"] = {"bit_error": e, "repetition": n_c, "block": z.block_size(n_c)}
    return out


def ts_values() -> dict | None:
    """The same values from the TypeScript twin, or None where esbuild or node is absent."""
    if not ESBUILD.exists():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        bundle, runner = d / "bundle.mjs", d / "run.mjs"
        entry = f"export * from {json.dumps(str(WEB / 'src/lib/cvSqueezed'))};\n"
        subprocess.run([str(ESBUILD), "--bundle", "--loader=ts", "--format=esm", "--platform=node", f"--outfile={bundle}",
                        "--log-level=error"], cwd=WEB, check=True, capture_output=True, input=entry.encode())
        runner.write_text(f"import * as z from {json.dumps(bundle.as_uri())};\n" + f"""
const S = {json.dumps(list(SQUEEZING_DB))}, key = (s) => s.toFixed(1);
const eFromC = z.bitErrorFromCapacity({STATED_CAPACITY});
const out = {{
  capacity_at_eta: Object.fromEntries(S.map((s) => [key(s), z.capacity(z.bitError({ETA}, s))])),
  mutual_information_at_raptor_eta: Object.fromEntries(S.map((s) => [key(s), z.mutualInformation({RAPTOR_ETA}, s)])),
  block_from_stated_repetition: z.blockSize({STATED_REPETITION}),
  bit_error_from_stated_capacity: eFromC,
  repetition_from_stated_capacity: z.smallestOddRepetition(eFromC),
  theory: Object.fromEntries(S.map((s) => {{ const e = z.bitError({ETA}, s); const n = z.smallestOddRepetition(e);
    return [key(s), {{ bit_error: e, repetition: n, block: z.blockSize(n) }}]; }})),
}};
console.log(JSON.stringify(out));
""")
        return json.loads(subprocess.run(["node", str(runner)], check=True, capture_output=True, text=True).stdout)


def _flat(d: dict, prefix: str = "") -> dict:
    out = {}
    for k, v in d.items():
        if isinstance(v, dict):
            out.update(_flat(v, f"{prefix}{k}."))
        else:
            out[f"{prefix}{k}"] = v
    return out


def twins_agree(py: dict, ts: dict | None) -> dict:
    if ts is None:
        return {"compared": False, "why": "esbuild or node absent"}
    a, b = _flat(py), _flat(ts)
    worst, mismatched = 0.0, []
    for k in sorted(a):
        x, y = a[k], b.get(k)
        if y is None:
            mismatched.append(k)
        elif isinstance(x, int):
            if x != y:
                mismatched.append(k)
        else:
            rel = abs(x - y) / max(abs(x), 1e-300)
            worst = max(worst, rel)
            if rel > 1e-9:
                mismatched.append(k)
    return {"compared": True, "values": len(a), "largest_relative_difference": worst, "mismatched": mismatched,
            "passes": not mismatched and set(a) == set(b)}


def apparent() -> dict:
    caps = []
    for seed in range(APPARENT_SEEDS):
        rng = np.random.default_rng(seed)
        alice = rng.integers(0, 2, APPARENT_N)
        eve = rng.integers(0, 2, APPARENT_N)
        caps.append(z.capacity(float(np.mean(alice != eve))))
    mean = float(np.mean(caps))
    se = float(np.std(caps, ddof=1)) / math.sqrt(APPARENT_SEEDS)
    expected = z.apparent_capacity(APPARENT_N)
    return {"samples": APPARENT_N, "seeds": APPARENT_SEEDS, "mean": mean, "standard_error": se, "expected": expected,
            "within_five_se": abs(mean - expected) <= 5.0 * se}


def gate() -> dict:
    out = {}
    for name, xi in GATE_XI.items():
        record = np.random.default_rng(GATE_SEED).standard_normal(GATE_N) * math.sqrt(1.0 + xi)
        g = z.shot_noise_gate(record.tolist())
        out[name] = {"excess_noise": xi, "passed": g.passed, "variance": g.variance, "half_width": g.half_width}
    return out


def build() -> dict:
    digest = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if digest != PREREG_SHA256:
        sys.exit(f"the pre-registration changed after it was frozen: {digest} != {PREREG_SHA256}")
    py = twin_values()
    lo, hi = STATED_CAPACITY - STATED_CAPACITY_SD, STATED_CAPACITY + STATED_CAPACITY_SD
    caps, mis = py["capacity_at_eta"], py["mutual_information_at_raptor_eta"]
    n_c = py["repetition_from_stated_capacity"]
    g = gate()
    checks = {
        "1_capacity_within_stated_sd": all(lo <= c <= hi for c in caps.values()),
        "2_gaussian_capacity_between_squeezings": min(mis.values()) <= STATED_GAUSSIAN_CAPACITY <= max(mis.values()),
        "3_block_from_stated_repetition_exact": py["block_from_stated_repetition"] == STATED_BLOCK,
        "4_repetition_from_stated_capacity_recorded": isinstance(n_c, int),
        "5_apparent_capacity_within_five_se": None,
        "6_gate_passes_shot_noise_and_refuses_0.05": g["none"]["passed"] and not g["refused_if_0.05"]["passed"],
        "7_twins_agree": None,
    }
    app = apparent()
    checks["5_apparent_capacity_within_five_se"] = app["within_five_se"]
    agree = twins_agree(py, ts_values())
    checks["7_twins_agree"] = agree.get("passes") if agree["compared"] else None
    return {
        "what": ("Zaunders et al.'s squeezed-light direct communication (arXiv:2612.07575, CC BY 4.0): its closed forms "
                 "recomputed from its stated inputs, under its passive-eavesdropper model; no hardware, no channel, no "
                 "latency and no bit rate"),
        "preregistration": str(PREREG.relative_to(ROOT)), "preregistration_sha256": PREREG_SHA256,
        "source": {"arxiv": "2612.07575", "version_read": "v2 (2026-12-08)", "licence": "CC BY 4.0",
                   "url": "https://arxiv.org/abs/2612.07575"},
        "model": {"eavesdropper": "passive only (pure loss, entangling cloner with W = 1)",
                  "loss": "a variable attenuator (half-wave plate and polarising beam splitter), not a channel",
                  "highest_measured_loss_db": z.HIGHEST_MEASURED_LOSS_DB, "epsilon": z.EPSILON},
        "inputs": {"eta": ETA, "squeezing_db": list(SQUEEZING_DB), "stated_capacity": STATED_CAPACITY,
                   "stated_capacity_sd": STATED_CAPACITY_SD, "stated_gaussian_capacity": STATED_GAUSSIAN_CAPACITY,
                   "raptor_eta": RAPTOR_ETA, "stated_repetition": STATED_REPETITION, "stated_block": STATED_BLOCK},
        "values": py,
        "known_difference": {"stated_repetition": STATED_REPETITION, "computed_repetition": n_c,
                             "relative": (n_c - STATED_REPETITION) / STATED_REPETITION},
        "effective_rate_from_stated_block": 1.0 / STATED_BLOCK,
        "apparent_capacity": app,
        "gate": g,
        "twins": agree,
        "checks": checks,
        "all_checks_pass": all(v is True for v in checks.values()),
    }


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--check", action="store_true", help="exit 1 if the record is not what this writes")
    args = ap.parse_args()
    text = json.dumps(build(), indent=1) + "\n"
    if args.check:
        same = RECORD.exists() and RECORD.read_text() == text
        print(f"{RECORD.relative_to(ROOT)} {'is' if same else 'is NOT'} what this writes")
        return 0 if same else 1
    RECORD.write_text(text)
    print(f"wrote {RECORD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
