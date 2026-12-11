"""QSDC extension B: Zhang et al. 2022's Eq. 10 against their Tables 1 and 2, as pre-registered (Round 86, batch 42).

The owner's choice of 2026-12-10. `references/satellite-qsdc-zhang2022-preregistration.md` is frozen at its SHA-256 in
`scripts/qsdc_zhang2022_check.py`; the record `docs/measurements/satellite-qsdc-zhang2022.json` is what that script writes.
Held here: the pin, the record against a recomputation, check 1's known failure at 5.1 dB kept as a failure, the other
checks, the TypeScript twin equal to the Python one, and the refusals (no rate where C_s <= 0, so nothing past 18.4 dB).
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import subprocess
import tempfile
from pathlib import Path

import pytest

from qsh.qkd import qmf_qsdc as q

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
PREREG = REPO / "references" / "satellite-qsdc-zhang2022-preregistration.md"
RECORD = REPO / "docs" / "measurements" / "satellite-qsdc-zhang2022.json"
FROZEN = "54a758d4eda09f8c331ab2039308b9b287a1e04f62c78ffd4057e0ba9ad2fc73"


def _script():
    spec = importlib.util.spec_from_file_location("qsdc_zhang2022_check", REPO / "scripts" / "qsdc_zhang2022_check.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def _record() -> dict:
    return json.loads(RECORD.read_text())


def test_the_preregistration_is_the_frozen_one() -> None:
    assert hashlib.sha256(PREREG.read_bytes()).hexdigest() == FROZEN == _script().PREREG_SHA256
    assert _record()["preregistration_sha256"] == FROZEN


def test_the_record_is_a_recomputation() -> None:
    assert _record()["values"] == _script().twin_values()


def test_check_one_fails_where_it_was_known_to_and_nowhere_else() -> None:
    r = _record()
    assert r["checks"]["1_table2_within_printed_rounding"] is False
    outside = [p["loss_db"] for p in r["table2"] if not p["within_printed_rounding"]]
    assert outside == [5.1]
    assert all(0.969 <= p["ratio"] <= 1.003 for p in r["table2"])
    assert r["known_failure"].startswith("check 1 at 5.1 dB")


def test_the_other_checks_pass() -> None:
    r = _record()
    assert {k: v for k, v in r["checks"].items() if not k.startswith("1_")} == {
        "2_zero_capacity_within_18_4_rounding": True, "3_table1_rates_at_or_below_the_bound": True,
        "4_page_eq8_negative_where_eq10_is_not": True, "5_twins_agree": True}
    assert 18.35 <= r["values"]["zero_capacity_loss_db"] <= 18.45
    assert r["values"]["at_15_8_db"]["page_eq8_bracket"] < 0 < r["values"]["at_15_8_db"]["eq10_rate_bound_bps"]


def test_no_rate_where_the_capacity_is_not_positive() -> None:
    zero = q.zero_capacity_loss(0.001, 0.0003)
    assert q.secure_rate_bound(zero - 0.01, 0.001, 0.0003) > 0 and q.secure_rate_bound(zero + 0.01, 0.001, 0.0003) is None
    assert q.secure_rate_bound(32.2, 0.001, 0.0003) is None  # a satellite downlink's loss: nothing
    for bad in (lambda: q.secrecy_capacity(6.0, 0.6, 0.0), lambda: q.secrecy_capacity(-1.0, 0.001, 0.0),
                lambda: q.Device(mu=0.0), lambda: q.Device(eta_bob=1.5)):
        with pytest.raises(q.Refused):
            bad()


@pytest.fixture(scope="module")
def browser() -> dict:
    if not ESBUILD.exists():
        pytest.skip("web/node_modules/.bin/esbuild is absent; run `npm ci` in web/")
    with tempfile.TemporaryDirectory() as tmp:
        d = Path(tmp)
        bundle, runner = d / "bundle.mjs", d / "run.mjs"
        entry = f"export * from {json.dumps(str(WEB / 'src/lib/qmfQsdc'))};\n"
        subprocess.run([str(ESBUILD), "--bundle", "--loader=ts", "--format=esm", "--platform=node", f"--outfile={bundle}",
                        "--log-level=error"], cwd=WEB, check=True, capture_output=True, input=entry.encode())
        runner.write_text(f"import * as q from {json.dumps(bundle.as_uri())};\n" + """
const refused = (f) => { try { f(); return false; } catch (e) { return e instanceof q.Refused; } };
console.log(JSON.stringify({
  past: q.secureRateBound(32.2, 0.001, 0.0003),
  at6: q.secrecyCapacity(6, 0.001, 0.0003),
  refusals: [refused(() => q.secrecyCapacity(6, 0.6, 0)), refused(() => q.secrecyCapacity(-1, 0.001, 0)),
             refused(() => q.gainBob(6, { mu: 0, etaAlice: 0.398, etaBob: 0.275 }))],
}));
""")
        return json.loads(subprocess.run(["node", str(runner)], check=True, capture_output=True, text=True).stdout)


def test_the_twins_agree(browser) -> None:
    r = _record()
    assert r["twins"]["compared"] is True and r["twins"]["passes"] is True and r["twins"]["mismatched"] == []
    assert browser["past"] is None and browser["refusals"] == [True] * 3
    assert browser["at6"] == pytest.approx(q.secrecy_capacity(6.0, 0.001, 0.0003), rel=1e-12)
