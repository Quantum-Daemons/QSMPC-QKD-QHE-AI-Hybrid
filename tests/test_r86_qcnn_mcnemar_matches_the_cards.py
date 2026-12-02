"""The QCNN cards' exact McNemar figures follow from the counts the cards state (Round 86, 2026-12-02).

WHY THIS EXISTS. The telecom QCNN cards print an exact McNemar p-value for the circuit against logistic regression on
the held-out rows, and the medical card says the test has nothing to test. The checklist rows behind them (QC36, QC43)
cited a script outside the repository (`repro/stats.py`, from an audit's scratch folder), so nothing here recomputed a
printed figure (the open-items sweep of 2026-11-23, re-read 2026-12-02).

WHAT IS ASSERTED. Each card names the discordant rows: logistic regression right where the circuit is wrong on n rows
and never the reverse. The exact two-sided McNemar test is then a binomial test of n against 0 at one half, so
p = min(1, 2 * 0.5**n), and the printed value is that p at the precision printed. The medical card's two models agree
on every row, so there is no discordant row and no p-value to print. The held-out predictions themselves are not
shipped (logistic regression's never were), so what this holds is that each printed p is the test of the printed
counts; the counts come from the trainer's run, as the card says.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]

#: Each card's sentence with its discordant count n and the p-value it prints, as written.
CARDS = {
    "models/qcnn_telecom/README.md": re.compile(
        r"right where this circuit is wrong on (\d+) rows and never the other way round \(exact\s+McNemar p = ([0-9.e-]+)\)"),
    "models/qcnn_telecom_q7/README.md": re.compile(
        r"right where the circuit is wrong on (\d+) held-out rows\s+and never the reverse, exact McNemar p = ([0-9.e-]+)"),
}


def _exact_mcnemar_one_sided_discordance(n: int) -> float:
    """Two-sided exact McNemar p with n discordant rows one way and none the other: P(X <= 0 or X >= n), X ~ Bin(n, 1/2)."""
    return min(1.0, 2 * 0.5**n)


def _printed(value: float, as_printed: str) -> str:
    """The value formatted the way the card prints it: two significant digits in e-notation, or the decimals shown."""
    if "e" in as_printed:
        digits = len(as_printed.split("e")[0].replace(".", "").lstrip("0")) - 1
        return f"{value:.{digits}e}"
    decimals = len(as_printed.split(".")[1]) if "." in as_printed else 0
    return f"{value:.{decimals}f}"


def test_each_printed_mcnemar_p_is_the_test_of_its_printed_counts() -> None:
    for card, pattern in CARDS.items():
        text = " ".join((REPO / card).read_text(encoding="utf-8").split())
        m = pattern.search(text)
        assert m, f"{card}: the McNemar sentence is not where the test expects it"
        n, printed = int(m.group(1)), m.group(2)
        assert _printed(_exact_mcnemar_one_sided_discordance(n), printed) == printed, (card, n, printed)


def test_the_medical_card_prints_no_p_value_where_nothing_is_discordant() -> None:
    text = " ".join((REPO / "models/qcnn_medical/README.md").read_text(encoding="utf-8").split())
    assert "make the same prediction on all 86 held-out rows" in text
    assert "exact McNemar on the discordant rows has nothing to test" in text
    assert not re.search(r"McNemar p = ", text), "a p-value printed where no row is discordant"
