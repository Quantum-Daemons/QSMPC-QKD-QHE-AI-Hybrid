#!/usr/bin/env python3
"""QSDC extension B: Zhang et al. 2022's Eq. 10 against their Tables 1 and 2, checked as pre-registered (Round 86, batch 42).

Runs the checks of `references/satellite-qsdc-zhang2022-preregistration.md`, frozen at the SHA-256 below, with
`qsh.qkd.qmf_qsdc` and its TypeScript twin `web/src/lib/qmfQsdc.ts` (bundled with esbuild and run in node), and writes
`docs/measurements/satellite-qsdc-zhang2022.json`. `--check` compares that record with what this would write.

    python scripts/qsdc_zhang2022_check.py [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qsh.qkd import qmf_qsdc as q  # noqa: E402

PREREG = ROOT / "references" / "satellite-qsdc-zhang2022-preregistration.md"
PREREG_SHA256 = "54a758d4eda09f8c331ab2039308b9b287a1e04f62c78ffd4057e0ba9ad2fc73"
RECORD = ROOT / "docs" / "measurements" / "satellite-qsdc-zhang2022.json"
WEB = ROOT / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"

#: Table 2, "This work": loss in dB and the printed value as (mantissa, power of ten).
TABLE2 = ((0.0, (1.1, -2)), (2.0, (4.2, -3)), (5.1, (9.9, -4)), (10.0, (9.3, -5)), (14.0, (1.1, -5)), (18.0, (2.3, -7)))
TABLE2_ERRORS = (0.001, 0.0003)  # read as Table 1's 6 dB row
#: Table 1: loss in dB, e_x, e_z and the stated R_s in bits per second.
TABLE1 = {"6 dB (30 km)": (6.0, 0.001, 0.0003, 22.4e3), "15.8 dB (100 km)": (15.8, 0.025, 0.0004, 0.54)}
STATED_TOLERANCE_DB, TOLERANCE_ROUNDING = 18.4, (18.35, 18.45)


def twin_values() -> dict:
    ex, ez = TABLE2_ERRORS
    return {
        "table2_capacity": {f"{loss}": q.secrecy_capacity(loss, ex, ez) for loss, _ in TABLE2},
        "zero_capacity_loss_db": q.zero_capacity_loss(ex, ez),
        "table1_rate_bound_bps": {name: q.secure_rate_bound(loss, a, b) for name, (loss, a, b, _) in TABLE1.items()},
        "at_15_8_db": {"page_eq8_bracket": q.page_eq8_bracket(15.8, 0.025, 0.0004, g=10.0 ** 1.58),
                       "eq10_rate_bound_bps": q.secure_rate_bound(15.8, 0.025, 0.0004)},
    }


def ts_values() -> dict | None:
    if not ESBUILD.exists():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        bundle, runner = d / "bundle.mjs", d / "run.mjs"
        entry = f"export * from {json.dumps(str(WEB / 'src/lib/qmfQsdc'))};\n"
        subprocess.run([str(ESBUILD), "--bundle", "--loader=ts", "--format=esm", "--platform=node", f"--outfile={bundle}",
                        "--log-level=error"], cwd=WEB, check=True, capture_output=True, input=entry.encode())
        losses = [loss for loss, _ in TABLE2]
        keys = [f"{loss}" for loss in losses]
        rows = {name: [loss, a, b] for name, (loss, a, b, _) in TABLE1.items()}
        runner.write_text(f"import * as q from {json.dumps(bundle.as_uri())};\n" + f"""
const L = {json.dumps(losses)}, K = {json.dumps(keys)}, R = {json.dumps(rows)};
const [ex, ez] = {json.dumps(list(TABLE2_ERRORS))};
console.log(JSON.stringify({{
  table2_capacity: Object.fromEntries(L.map((l, i) => [K[i], q.secrecyCapacity(l, ex, ez)])),
  zero_capacity_loss_db: q.zeroCapacityLoss(ex, ez),
  table1_rate_bound_bps: Object.fromEntries(Object.entries(R).map(([n, [l, a, b]]) => [n, q.secureRateBound(l, a, b)])),
  at_15_8_db: {{ page_eq8_bracket: q.pageEq8Bracket(15.8, 0.025, 0.0004, 10 ** 1.58), eq10_rate_bound_bps: q.secureRateBound(15.8, 0.025, 0.0004) }},
}}));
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
        if x is None or y is None:
            if x is not y:
                mismatched.append(k)
            continue
        rel = abs(x - y) / max(abs(x), 1e-300)
        worst = max(worst, rel)
        if rel > 1e-9:
            mismatched.append(k)
    return {"compared": True, "values": len(a), "largest_relative_difference": worst, "mismatched": mismatched,
            "passes": not mismatched and set(a) == set(b)}


def build() -> dict:
    digest = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if digest != PREREG_SHA256:
        sys.exit(f"the pre-registration changed after it was frozen: {digest} != {PREREG_SHA256}")
    py = twin_values()
    points = []
    for loss, (m, k) in TABLE2:
        value = py["table2_capacity"][f"{loss}"]
        printed, lo, hi = float(f"{m}e{k}"), float(f"{m - 0.05:.2f}e{k}"), float(f"{m + 0.05:.2f}e{k}")
        points_bounds = (lo, hi)
        points.append({"loss_db": loss, "printed": printed, "printed_rounding": list(points_bounds), "computed": value,
                       "ratio": value / printed, "within_printed_rounding": lo <= value <= hi})
    rows = {name: {"loss_db": loss, "e_x": a, "e_z": b, "stated_rate_bps": rs,
                   "rate_bound_bps": py["table1_rate_bound_bps"][name],
                   "stated_at_or_below_bound": py["table1_rate_bound_bps"][name] is not None and rs <= py["table1_rate_bound_bps"][name]}
            for name, (loss, a, b, rs) in TABLE1.items()}
    at = py["at_15_8_db"]
    zero = py["zero_capacity_loss_db"]
    checks = {
        "1_table2_within_printed_rounding": all(p["within_printed_rounding"] for p in points),
        "2_zero_capacity_within_18_4_rounding": TOLERANCE_ROUNDING[0] <= zero <= TOLERANCE_ROUNDING[1],
        "3_table1_rates_at_or_below_the_bound": all(r["stated_at_or_below_bound"] for r in rows.values()),
        "4_page_eq8_negative_where_eq10_is_not": at["page_eq8_bracket"] < 0.0 and at["eq10_rate_bound_bps"] is not None
                                                 and at["eq10_rate_bound_bps"] >= 0.54,
        "5_twins_agree": None,
    }
    agree = twins_agree(py, ts_values())
    checks["5_twins_agree"] = agree.get("passes") if agree["compared"] else None
    return {
        "what": ("Zhang et al. 2022's two-way QSDC secrecy capacity (Light Sci. Appl. 11, 83; CC BY 4.0), Eq. 10 recomputed "
                 "from their stated parameters with an INFERRED gain and gap, against their Tables 1 and 2; collective "
                 "attacks on single photons, asymptotic, no decoy states, fibre only"),
        "preregistration": str(PREREG.relative_to(ROOT)), "preregistration_sha256": PREREG_SHA256,
        "source": {"doi": "10.1038/s41377-022-00769-w", "licence": "CC BY 4.0",
                   "url": "https://www.nature.com/articles/s41377-022-00769-w"},
        "model": {"direction": "two-way, plug-and-play", "attack": "collective attacks on single photons (Gram matrix)",
                  "codes": "infinite length (asymptotic)", "decoy_states": False,
                  "inferred": "Q_Bob = mu eta_Alice eta_Bob T^2 and g = 1 / (T eta_Bob), T = 10^(-L/10)",
                  "device": {"mu": q.MU, "eta_alice": q.ETA_ALICE, "eta_bob": q.ETA_BOB, "clock_hz": q.CLOCK_HZ}},
        "values": py,
        "table2": points,
        "table2_errors": {"e_x": TABLE2_ERRORS[0], "e_z": TABLE2_ERRORS[1]},
        "table1": rows,
        "stated_tolerance_db": STATED_TOLERANCE_DB,
        "twins": agree,
        "checks": checks,
        "known_failure": "check 1 at 5.1 dB, known before registration and reported as failing",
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
