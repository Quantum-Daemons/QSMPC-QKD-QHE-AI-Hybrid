#!/usr/bin/env python3
"""QSDC extension C: quantum-memory-free QSDC's frames and key pool on synthetic series, as pre-registered (Round 86, batch 42).

Runs the checks of `references/satellite-qsdc-qmf-frames-preregistration.md`, frozen at the SHA-256 below, with
`qsh.qkd.qmf_frames` and its TypeScript twin `web/src/lib/qmfFrames.ts` (bundled with esbuild and run in node), and writes
`docs/measurements/satellite-qsdc-qmf-frames.json`. `--check` compares that record with what this would write.

    python scripts/qsdc_qmf_frames_check.py [--check]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import subprocess
import sys
import tempfile
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qsh.qkd import qmf_frames as f  # noqa: E402

PREREG = ROOT / "references" / "satellite-qsdc-qmf-frames-preregistration.md"
PREREG_SHA256 = "70125e7773ff3ffb154ddd60b76c2ba8c031c40e69cb4b28ebd889a4b1b75efe"
RECORD = ROOT / "docs" / "measurements" / "satellite-qsdc-qmf-frames.json"
WEB = ROOT / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
SERIES = ("flat", "worse", "better")
#: Written after the results (references/satellite-qsdc-qmf-frames-addendum.md): reported, deciding nothing, not on the page.
ADDENDUM = ROOT / "references" / "satellite-qsdc-qmf-frames-addendum.md"
POST_HOC_LOSSES = [15.8 - 9.8 * i / 39 for i in range(40)]


def python_frames() -> dict[str, list[dict]]:
    out = {name: f.as_dicts(f.run(f.series(name))) for name in SERIES}
    out["post_hoc_better_from_15_8"] = f.as_dicts(f.run(POST_HOC_LOSSES))
    return out


def _camel(name: str) -> str:
    return re.sub(r"_([a-z0-9])", lambda m: m.group(1).upper(), name)


def ts_frames() -> dict[str, list[dict]] | None:
    if not ESBUILD.exists():
        return None
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        bundle, runner = d / "bundle.mjs", d / "run.mjs"
        entry = f"export * from {json.dumps(str(WEB / 'src/lib/qmfFrames'))};\n"
        subprocess.run([str(ESBUILD), "--bundle", "--loader=ts", "--format=esm", "--platform=node", f"--outfile={bundle}",
                        "--log-level=error"], cwd=WEB, check=True, capture_output=True, input=entry.encode())
        runner.write_text(f"import * as m from {json.dumps(bundle.as_uri())};\n"
                          f"const S = {json.dumps(list(SERIES))}, P = {json.dumps(POST_HOC_LOSSES)};\n"
                          "const out = Object.fromEntries(S.map((s) => [s, m.run(m.series(s))]));\n"
                          "out.post_hoc_better_from_15_8 = m.run(P);\n"
                          "console.log(JSON.stringify(out));\n")
        return json.loads(subprocess.run(["node", str(runner)], check=True, capture_output=True, text=True).stdout)


def twins_agree(py: dict[str, list[dict]], ts: dict[str, list[dict]] | None) -> dict:
    if ts is None:
        return {"compared": False, "why": "esbuild or node absent"}
    worst, mismatched, values = 0.0, [], 0
    for name, frames in py.items():
        other = ts.get(name, [])
        if len(other) != len(frames):
            mismatched.append(f"{name}: {len(frames)} frames against {len(other)}")
            continue
        for a, b in zip(frames, other, strict=True):
            for key, x in a.items():
                y = b.get(_camel(key))
                values += 1
                if isinstance(x, bool) or isinstance(x, int) or isinstance(x, str):
                    if x != y:
                        mismatched.append(f"{name}[{a['index']}].{key}")
                else:
                    rel = abs(x - y) / max(abs(x), 1e-300) if x != y else 0.0
                    worst = max(worst, rel)
                    if rel > 1e-9:
                        mismatched.append(f"{name}[{a['index']}].{key}")
    return {"compared": True, "values": values, "largest_relative_difference": worst, "mismatched": mismatched[:20],
            "passes": not mismatched}


def checks_for(frames: list[dict]) -> dict:
    sent = [x for x in frames if x["state"] != "stopped"]
    l_bits = f.FRAME_BITS
    # 1. (11) and (12) with the previous frame's values, in exact rational arithmetic on the floats used.
    eq_ok = all(Fraction(x["k"]) <= l_bits - x["n"] * Fraction(x["i_ae_previous"])
                and Fraction(l_bits, x["n"]) <= Fraction(x["i_ab_previous"]) for x in sent)
    # 2. No message bit in a preparing frame; no frame uses more than the pool holds.
    pool_ok = all((x["state"] != "preparing" or (x["delivered_bits"] == 0 and x["key_used_bits"] == 0))
                  and x["key_used_bits"] <= x["pool_before_bits"] for x in sent)
    # 3. Conservation, frame by frame and in total.
    conserved = all(x["pool_after_bits"] == x["pool_before_bits"] + x["key_added_bits"] - x["key_used_bits"] for x in frames) \
        and frames[-1]["pool_after_bits"] == sum(x["key_added_bits"] for x in frames) - sum(x["key_used_bits"] for x in frames) \
        and all(a["pool_after_bits"] == b["pool_before_bits"] for a, b in zip(frames, frames[1:], strict=False))
    # 4. Frame 0 prepares.
    first = frames[0]["state"] == "preparing"
    # 5. A stop only by the closed form, at its first occurrence, and nothing after it.
    stop = next((x["index"] for x in frames if x["state"] == "stopped"), None)
    if stop is None:
        stop_ok = all(x["i_ab_previous"] > x["i_ae_previous"] for x in frames)
    else:
        s = frames[stop]
        stop_ok = (s["i_ab_previous"] <= s["i_ae_previous"]
                   and all(x["i_ab_previous"] > x["i_ae_previous"] for x in frames[:stop])
                   and all(x["state"] == "stopped" and x["key_used_bits"] == 0 and x["key_added_bits"] == 0
                           and x["delivered_bits"] == 0 for x in frames[stop:]))
    return {"1_eq11_and_eq12_with_previous_values": eq_ok, "2_no_message_while_short_and_no_overdraw": pool_ok,
            "3_pool_conserved": conserved, "4_frame_0_prepares": first, "5_stops_only_by_the_closed_form": stop_ok}


def build() -> dict:
    digest = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if digest != PREREG_SHA256:
        sys.exit(f"the pre-registration changed after it was frozen: {digest} != {PREREG_SHA256}")
    py = python_frames()
    per_series = {name: checks_for(py[name]) for name in SERIES}
    checks = {key: all(per_series[name][key] for name in SERIES) for key in per_series[SERIES[0]]}
    agree = twins_agree(py, ts_frames())
    checks["7_twins_agree"] = agree.get("passes") if agree["compared"] else None
    return {
        "what": ("Zhang et al. 2022's quantum-memory-free QSDC frame rules (Eqs. 11 and 12, the preparing and communication "
                 "states and the FIFO key pool) kept as bookkeeping on three synthetic loss series; no frame is measured"),
        "preregistration": str(PREREG.relative_to(ROOT)), "preregistration_sha256": PREREG_SHA256,
        "source": {"doi": "10.1038/s41377-022-00769-w", "licence": "CC BY 4.0"},
        "assumed": {"gain_and_gap": "extension B's inferred Q_Bob and g",
                    "error_rates": "linear in loss between Table 1's rows, held outside them",
                    "communication_key_length": "the preparing state's length, inferred",
                    "frame_0": "its own values as the previous ones, a pilot", "code": "ideal: decodes iff l / n_i <= I_i(A:B)"},
        "frame_bits": f.FRAME_BITS, "frames_per_series": f.FRAMES,
        "summary": {name: f.summary(f.run(f.series(name))) for name in SERIES},
        "check_4_not_passing_because": ("the better series starts at 18 dB, where I(A:B) <= I(A:E) at Table 1's 15.8 dB "
                                        "error rates, so the closed form stops it at frame 0 before it prepares"),
        "post_hoc": {"addendum": str(ADDENDUM.relative_to(ROOT)),
                     "addendum_sha256": hashlib.sha256(ADDENDUM.read_bytes()).hexdigest(),
                     "written": "after the pre-registered checks ran; deciding nothing; not on the page",
                     "series": "better, from 15.8 dB to 6 dB",
                     "summary": f.summary(f.run(POST_HOC_LOSSES)),
                     "leakage_over_budget_bits": sum(max(0.0, x["leakage_bits"] - x["budget_bits"])
                                                     for x in py["post_hoc_better_from_15_8"] if x["state"] == "communication")},
        "checks_by_series": per_series,
        "checks": {**checks, "6_reported": True},
        "twins": agree,
        "frames": py,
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
