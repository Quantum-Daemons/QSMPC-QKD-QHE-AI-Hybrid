"""This project's side of the dp-accounting cross-check (Round 86, batch 46, plan item P26).

`references/dp-accounting-crosscheck-2026-12-17.md` records 33 (rho, delta) pairs on which `qsh.ai.dp.cdp_to_dp`
and Google's `dp-accounting` 0.7.0 agree: this project never above Google's figure, at most 1.34e-5 below it, the
gap being that `cdp_to_dp` minimises over the order continuously while an `RdpAccountant` takes the best of a fixed
list.

`dp-accounting` is not installed here and cannot be: it requires `attrs<24` and `typing-extensions~=4.9.0` against
this project's `attrs==26.1.0` and `typing-extensions==4.16.0`, which torch needs. So Google's column is a dated
external observation and CI does not re-run it. What CI can do, and does here, is hold THIS project's column to the
figures that were compared -- a change to `cdp_to_dp` that drifted away from Google's would fail below, and the
record would then be re-read rather than quietly outgrown.
"""

from __future__ import annotations

import json
import math
from pathlib import Path

import pytest

from qsh.ai import dp

RECORD = Path(__file__).resolve().parents[1] / "references" / "dp-accounting-crosscheck-2026-12-17.json"


def _record() -> dict:
    return json.loads(RECORD.read_text(encoding="utf-8"))


def test_the_record_is_the_one_the_markdown_describes() -> None:
    record = _record()
    assert record["dp_accounting_version"] == "0.7.0", "the record names the version it was read from"
    assert record["read"] == "2026-12-17"
    assert len(record["rows"]) == 33, "30 drawn pairs and the three figures the pages publish"
    text = (RECORD.with_suffix(".md")).read_text(encoding="utf-8")
    assert "dp-accounting` 0.7.0" in text and "94.8% below" in text, "the trap stays written down"


def test_this_project_still_gives_the_figures_that_were_compared() -> None:
    """Every row recomputed. Exact equality: same expression, same inputs, same machine arithmetic."""
    for row in _record()["rows"]:
        again = dp.cdp_to_dp(row["rho"], row["delta"])
        assert again == pytest.approx(row["qsh"], rel=1e-15), (
            f"cdp_to_dp({row['rho']!r}, {row['delta']!r}) was {row['qsh']!r} when dp-accounting was read, now {again!r}"
        )


def test_this_project_is_never_the_looser_of_the_two() -> None:
    """Never above Google's epsilon, and never far below it.

    Above would mean this project reports more privacy loss than another implementation of the same conversion
    finds necessary; far below would mean it reports less than the conversion supports, which is the unsound
    direction. The recorded worst case is -5.8e-11 above and -1.34e-05 below.
    """
    for row in _record()["rows"]:
        # the live figure against their recorded one, not the recorded pair against itself: this has to fail if
        # cdp_to_dp moves, not only if the record is internally inconsistent
        ours, theirs = dp.cdp_to_dp(row["rho"], row["delta"]), row["dp_accounting"]
        if theirs <= 0:
            continue
        relative = (ours - theirs) / theirs
        assert relative <= 1e-9, f"above dp-accounting at rho={row['rho']!r} delta={row['delta']!r}: {relative:+.3e}"
        assert relative >= -1e-4, f"far below dp-accounting at rho={row['rho']!r} delta={row['delta']!r}: {relative:+.3e}"


def test_the_order_the_trap_turns_on() -> None:
    """The optimal order really is far outside a short list, which is what made the first comparison misleading.

    1 + sqrt(log(1/delta)/rho) at the pair that misread is about 1.6e4, while the list given to the accountant
    stopped at 400. This is arithmetic, not a measurement, but it is the arithmetic the record's warning rests on.
    """
    rho, delta = 1.01263e-07, 3.29e-12
    assert 1 + math.sqrt(math.log(1 / delta) / rho) == pytest.approx(1.6e4, rel=0.05)
    # and the conversion's own range reaches it: u = log(a - 1) up to 16
    assert 1 + math.exp(dp.CONVERSION_SEARCH[1]) > 1e6


def test_against_dp_accounting_itself_when_it_is_installed() -> None:
    """Re-runs Google's column when `dp-accounting` happens to be importable. It is not, here or in CI."""
    dp_accounting = pytest.importorskip("dp_accounting", reason="dp-accounting conflicts with this project's pins")
    from dp_accounting import rdp

    orders = sorted({1 + math.exp(-12 + 28 * k / 3000) for k in range(3001)})
    for row in _record()["rows"]:
        accountant = rdp.RdpAccountant(orders=orders)
        accountant.compose(dp_accounting.ZCDpEvent(row["rho"]))
        assert accountant.get_epsilon(row["delta"]) == pytest.approx(row["dp_accounting"], rel=1e-9)


def test_the_epsilon_dp_auditorium_was_run_against() -> None:
    """`references/dp-auditorium-mechanism-audit-2026-12-18.md` audited one scalar release as a black box.

    DP-Auditorium needs TensorFlow, JAX and google-vizier (2.7 GB) and is not installed here, so that audit is a
    dated external observation too. What binds it to the code is the epsilon it was run against: if the accounting
    moved, the figure in the record would no longer be the one the mechanism claims, and the audit would have to be
    re-read rather than left standing.
    """
    audited = dp.epsilon_of(30, 1, 1.0, 5, 1, 1e-6)       # V=30 per party, one release, D2=1, n=5, d=1
    assert audited == pytest.approx(0.34661359833744165, rel=1e-12), (
        f"the audit was run against 0.34661359833744165; the accounting now gives {audited!r}"
    )
    # The tester was configured with 0.346614126, which differs from the accounting's own figure by 1.5e-6
    # relative. That is recorded rather than smoothed over, and is immaterial here: the audit's resolution,
    # measured in the record, is a 3.5-FOLD overclaim, eleven thousand times coarser than this gap.
    assert abs(0.346614126 - audited) / audited < 2e-6
    record = RECORD.parent / "dp-auditorium-mechanism-audit-2026-12-18.md"
    text = record.read_text(encoding="utf-8")
    assert "0.346614" in text, "the record still names the epsilon audited"
    # the calibration is the point of the record: a pass from a blind auditor would mean nothing
    assert "3.5-fold or worse, and nothing finer" in text
    assert "negative control" in text and "6.2-fold overclaim" in text
