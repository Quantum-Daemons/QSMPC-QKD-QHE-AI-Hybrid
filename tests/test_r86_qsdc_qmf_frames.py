"""QSDC extension C: quantum-memory-free QSDC's frames and key pool on synthetic series, as pre-registered (Round 86, batch 42).

The owner's choice of 2026-12-10. `references/satellite-qsdc-qmf-frames-preregistration.md` is frozen at its SHA-256 in
`scripts/qsdc_qmf_frames_check.py`; the record `docs/measurements/satellite-qsdc-qmf-frames.json` is what that script
writes, with a post-hoc series (`references/satellite-qsdc-qmf-frames-addendum.md`) beside it. Held here: the pin, the
record against a recomputation, check 4's failure on the better series kept as a failure with its reason, the other
checks, the bookkeeping's invariants on series nobody chose, and the TypeScript twin equal to the Python one.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import random
import subprocess
import tempfile
from pathlib import Path

import pytest

from qsh.qkd import qmf_frames as f

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
PREREG = REPO / "references" / "satellite-qsdc-qmf-frames-preregistration.md"
RECORD = REPO / "docs" / "measurements" / "satellite-qsdc-qmf-frames.json"
FROZEN = "70125e7773ff3ffb154ddd60b76c2ba8c031c40e69cb4b28ebd889a4b1b75efe"


def _script():
    spec = importlib.util.spec_from_file_location("qsdc_qmf_frames_check", REPO / "scripts" / "qsdc_qmf_frames_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record() -> dict:
    return json.loads(RECORD.read_text())


def test_the_preregistration_is_the_frozen_one() -> None:
    assert hashlib.sha256(PREREG.read_bytes()).hexdigest() == FROZEN == _script().PREREG_SHA256
    assert _record()["preregistration_sha256"] == FROZEN


def test_the_record_is_a_recomputation() -> None:
    s, r = _script(), _record()
    assert r["frames"] == s.python_frames()
    assert r["summary"] == {name: f.summary(f.run(f.series(name))) for name in s.SERIES}
    assert r["checks_by_series"] == {name: s.checks_for(r["frames"][name]) for name in s.SERIES}


def test_check_four_fails_on_the_better_series_only_and_says_why() -> None:
    r = _record()
    assert r["checks"]["4_frame_0_prepares"] is False
    assert {k: v["4_frame_0_prepares"] for k, v in r["checks_by_series"].items()} == {"flat": True, "worse": True, "better": False}
    assert r["summary"]["better"]["stopped_at"] == 0 and r["summary"]["better"]["sent"] == 0
    assert "stops it at frame 0" in r["check_4_not_passing_because"]
    assert all(r["checks"][k] is True for k in r["checks"] if not k.startswith("4_"))


def test_what_each_series_shows() -> None:
    s = _record()["summary"]
    assert s["flat"]["not_decoded"] == 0 and s["flat"]["eq11_fails_at_own_value"] == 0
    # A channel that gets worse every frame: an estimate from the frame before is too optimistic for an ideal code.
    assert s["worse"]["decoded"] == 1 and s["worse"]["delivered_bits"] == 0 and s["worse"]["stopped_at"] == 36
    # The post-hoc series that starts where the scheme can run: (11) fails at the frame's own value in every
    # communication frame, the lag the pre-registration meant to show. Reported, deciding nothing.
    p = _record()["post_hoc"]
    assert p["summary"]["eq11_fails_at_own_value"] == p["summary"]["communication"] == 35 and p["leakage_over_budget_bits"] > 0
    assert p["written"].startswith("after the pre-registered checks ran")


def test_the_invariants_hold_on_series_nobody_chose() -> None:
    s = _script()
    rng = random.Random(20261210)
    for _ in range(12):
        loss = rng.uniform(4.0, 12.0)
        losses = []
        for _ in range(30):
            loss = min(20.0, max(0.0, loss + rng.uniform(-1.0, 1.0)))
            losses.append(loss)
        checks = s.checks_for(f.as_dicts(f.run(losses)))
        assert all(v for k, v in checks.items() if not k.startswith("4_")), (losses, checks)


@pytest.fixture(scope="module")
def browser() -> list[dict]:
    if not ESBUILD.exists():
        pytest.skip("web/node_modules/.bin/esbuild is absent; run `npm ci` in web/")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        bundle, runner = d / "bundle.mjs", d / "run.mjs"
        entry = f"export * from {json.dumps(str(WEB / 'src/lib/qmfFrames'))};\n"
        subprocess.run([str(ESBUILD), "--bundle", "--loader=ts", "--format=esm", "--platform=node", f"--outfile={bundle}",
                        "--log-level=error"], cwd=WEB, check=True, capture_output=True, input=entry.encode())
        runner.write_text(f"import * as m from {json.dumps(bundle.as_uri())};\n"
                          "console.log(JSON.stringify(m.run([9, 9.5, 8.7, 12.1, 11, 6.3, 18.2, 7])));\n")
        return json.loads(subprocess.run(["node", str(runner)], check=True, capture_output=True, text=True).stdout)


def test_the_twins_agree(browser) -> None:
    r = _record()
    assert r["twins"]["compared"] is True and r["twins"]["passes"] is True and r["twins"]["mismatched"] == []
    py = f.run([9, 9.5, 8.7, 12.1, 11, 6.3, 18.2, 7])
    assert [x["state"] for x in browser] == [x.state for x in py]
    assert [(x["n"], x["k"], x["poolAfterBits"]) for x in browser] == [(x.n, x.k, x.pool_after_bits) for x in py]
