"""Published QSDC and quasi-QSDC points against this project's two formulas (Round 86, batches 41 and 42).

The pre-registration (`references/satellite-qsdc-published-points-preregistration.md`) fixes the rules and asks for
"a test fixing each verdict and the 'no assumed value' rule". The record is re-derived from the script's own points
and must match byte for byte. The model branch of rule 4, which Pan et al.'s three points use, must equal the
decoy-state function the satellite page's STIKE stage runs.
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import math
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("qsdc_points", REPO / "scripts" / "qsdc_published_points_check.py")
qp = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = qp  # its dataclasses look their module up
_spec.loader.exec_module(qp)

RECORD = json.loads(qp.RECORD.read_text())

#: Each verdict, fixed. P1 to P3 waited for Pan et al.'s supplement in batch 41; it was read in batch 42.
EXPECTED = {
    "P1": "placed, at or below its bound",
    "P2": "placed, at or below its bound",
    "P3": "placed, at or below its bound",
    "P4": "placed, at or below its bound",
    "P5": "not placed",
    "P6": "not placed",
    "P7": "not placed",
}


def test_the_preregistration_is_the_frozen_one() -> None:
    assert hashlib.sha256(qp.PREREG.read_bytes()).hexdigest() == qp.PREREG_SHA256 == RECORD["preregistration_sha256"]


def test_every_point_has_its_fixed_verdict() -> None:
    got = {r["key"]: r["verdict"] for r in RECORD["points"]}
    assert tuple(got) == qp.FIXED_POINTS
    assert got == EXPECTED
    assert all(v in qp.VERDICTS for v in got.values())


def test_the_record_is_what_the_points_give() -> None:
    rows = [qp.verdict(p) for p in qp.POINTS]
    assert rows == RECORD["points"]


def test_no_value_is_assumed() -> None:
    with pytest.raises(ValueError):
        qp.Stated(1.0, "  ")
    for row in RECORD["points"]:
        for name, s in row["stated"].items():
            assert s["where"].strip(), (row["key"], name)


def test_the_model_branch_is_the_stike_stages_function() -> None:
    from qsh.qkd.bb84 import _decoy_secure_fraction

    for row in RECORD["points"][:3]:
        assert row["decoy_estimates_from"] == "the stated model inputs (rule 4, second branch)"
        st = {k: v["value"] for k, v in row["stated"].items()}
        eta = 10.0 ** (-row["loss_db"] / 10.0)
        assert st["nu2"] == 0.0  # the vacuum is sent, so the vacuum + weak estimate applies
        stike, _, _ = _decoy_secure_fraction(eta, st["mu"], st["nu"], st["e_det"], st["y0"], st["f_ec"],
                                             st["basis_factor"], vacuum=True)
        assert row["bound_bit_per_pulse"] == pytest.approx(stike, rel=1e-12), row["key"]
    assert RECORD["points"][3]["decoy_estimates_from"] == "the stated measured gains and error rates"


def test_pans_points_use_the_supplements_stated_inputs() -> None:
    for row in RECORD["points"][:3]:
        st = row["stated"]
        assert st["e_det"]["value"] == 0.013 and "Table S1" in st["e_det"]["where"]
        assert st["y0"]["value"] == pytest.approx(2 * st["dark_count"]["value"])
        # Rule 3 (b): the channel (length times attenuation), Bob's 6.5 dB and the 20% detector efficiency.
        loss = st["length_km"]["value"] * 0.2 + 6.5 + 10 * math.log10(1 / 0.2)
        assert row["loss_db"] == pytest.approx(loss, abs=1e-9)
        assert row["bit_per_pulse"] == pytest.approx(st["rate_bps"]["value"] / 1.25e9)
        assert row["bit_per_pulse"] < row["bound_bit_per_pulse"]
