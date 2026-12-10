"""QSDC extension A: Zaunders et al.'s squeezed-light closed forms, as pre-registered (Round 86, batch 42).

The owner's choice of 2026-12-10. `references/satellite-qsdc-zaunders-preregistration.md` is frozen at its SHA-256 in
`scripts/qsdc_zaunders_check.py`; the record `docs/measurements/satellite-qsdc-zaunders.json` is what that script writes.
Held here: the pin, the record against a recomputation, the stated numbers reproduced and the known difference kept as
it is, the TypeScript twin equal to the Python one, and the closed-form refusals (no value above the paper's highest
measured loss, so no satellite).
"""

from __future__ import annotations

import hashlib
import json
import subprocess
import tempfile
from pathlib import Path

import pytest

from qsh.qkd import cv_squeezed as z

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
PREREG = REPO / "references" / "satellite-qsdc-zaunders-preregistration.md"
RECORD = REPO / "docs" / "measurements" / "satellite-qsdc-zaunders.json"
FROZEN = "29d75607c3862516964acb42e9eddafe99c0d4082ccc29b4b37c1bc9a56421e1"


def _script():
    import importlib.util

    spec = importlib.util.spec_from_file_location("qsdc_zaunders_check", REPO / "scripts" / "qsdc_zaunders_check.py")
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
    assert r["values"] == s.twin_values()
    assert r["apparent_capacity"] == s.apparent()
    assert r["gate"] == s.gate()


def test_every_check_passes_and_the_known_difference_stays() -> None:
    r = _record()
    assert r["all_checks_pass"] is True and all(v is True for v in r["checks"].values())
    v = r["values"]
    assert 4.13e-4 <= v["capacity_at_eta"]["6.0"] <= 4.37e-4 and 4.13e-4 <= v["capacity_at_eta"]["6.2"] <= 4.37e-4
    assert v["mutual_information_at_raptor_eta"]["6.0"] <= 0.0569 <= v["mutual_information_at_raptor_eta"]["6.2"]
    assert v["block_from_stated_repetition"] == 133268 and r["effective_rate_from_stated_block"] == 1 / 133268
    # Not fitted: the stated 65,519 is not what equation (32) gives from the stated capacity.
    assert v["repetition_from_stated_capacity"] == 61047 and r["known_difference"]["relative"] == pytest.approx(-0.0683, abs=5e-5)
    # The gate misses 1% excess noise at this N: recorded, deciding nothing.
    assert r["gate"]["recorded_0.01"]["passed"] is True and r["gate"]["refused_if_0.05"]["passed"] is False


def test_the_searches_settle_where_the_equations_say() -> None:
    e = z.bit_error_from_capacity(4.25e-4)
    n_c = z.smallest_odd_repetition(e)
    assert z.majority_error(n_c, e) <= 1e-9 < z.majority_error(n_c - 2, e)
    n = z.block_size(65519)
    assert z.block_failure(n, 65519) <= 1e-9 < z.block_failure(n - 1, 65519)
    assert z.smallest_odd_repetition(0.0) == 1 and z.capacity(z.bit_error_from_capacity(0.3)) == pytest.approx(0.3, abs=1e-12)


def test_the_closed_forms_refuse_what_the_model_does_not_cover() -> None:
    assert z.point(27.14, 6.2).repetition_length > 0
    for bad in (lambda: z.point(27.15, 6.2), lambda: z.point(40.0, 6.2), lambda: z.bit_error(0.0, 6.0),
                lambda: z.bit_error(1.5, 6.0), lambda: z.v_sqz(0.0), lambda: z.smallest_odd_repetition(0.5),
                lambda: z.smallest_odd_repetition(0.4, eps=1.0), lambda: z.shot_noise_gate([1.0])):
        with pytest.raises(z.Refused):
            bad()


@pytest.fixture(scope="module")
def browser() -> dict:
    if not ESBUILD.exists():
        pytest.skip("web/node_modules/.bin/esbuild is absent; run `npm ci` in web/")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        bundle, runner = d / "bundle.mjs", d / "run.mjs"
        entry = f"export * from {json.dumps(str(WEB / 'src/lib/cvSqueezed'))};\n"
        subprocess.run([str(ESBUILD), "--bundle", "--loader=ts", "--format=esm", "--platform=node", f"--outfile={bundle}",
                        "--log-level=error"], cwd=WEB, check=True, capture_output=True, input=entry.encode())
        runner.write_text(f"import * as z from {json.dumps(bundle.as_uri())};\n" + """
const refused = (f) => { try { f(); return false; } catch (e) { return e instanceof z.Refused; } };
const g = (xs) => z.shotNoiseGate(xs);
console.log(JSON.stringify({
  point: z.point(27.14, 6.2),
  refusals: [refused(() => z.point(27.15, 6.2)), refused(() => z.bitError(0, 6)), refused(() => z.smallestOddRepetition(0.5)),
             refused(() => z.vSqz(0)), refused(() => z.shotNoiseGate([1]))],
  gate: g([1.2, -0.7, 0.3, -1.1, 0.9, 0.05, -0.4, 1.6]),
}));
""")
        return json.loads(subprocess.run(["node", str(runner)], check=True, capture_output=True, text=True).stdout)


def test_the_twins_agree(browser) -> None:
    r = _record()
    assert r["twins"]["compared"] is True and r["twins"]["passes"] is True and r["twins"]["mismatched"] == []
    p, t = z.point(27.14, 6.2), browser["point"]
    assert t["repetitionLength"] == p.repetition_length and t["blockSize"] == p.block_size
    for a, b in ((p.eta, t["eta"]), (p.bit_error, t["bitError"]), (p.capacity, t["capacity"]),
                 (p.mutual_information, t["mutualInformation"]), (p.effective_rate, t["effectiveRate"])):
        assert a == pytest.approx(b, rel=1e-9)
    assert browser["refusals"] == [True] * 5
    g = z.shot_noise_gate([1.2, -0.7, 0.3, -1.1, 0.9, 0.05, -0.4, 1.6])
    assert browser["gate"]["passed"] == g.passed and browser["gate"]["variance"] == pytest.approx(g.variance, rel=1e-12)
