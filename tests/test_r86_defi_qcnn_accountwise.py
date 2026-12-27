"""The DeFi QCNN's test-average-precision intervals, widened to resample whole accounts (2026-12-26).

The shipped 95% intervals resample the borrows independently, but the test window's liquidated borrows
cluster into few accounts (one account holds 30% of them), so that bootstrap understates the
uncertainty and makes the arms look ordered. The account-wise recount is frozen in
`docs/measurements/defi-qcnn-aave-v3-accountwise-2026-12-26.json` by `scripts/recount_defi_qcnn_accountwise.py`
(it reads the figshare archive and the per-seed logits, which are not in the repo, so it is not run here).
This holds the record, the page file and the card consistent: the page states an account-wise interval and
withdraws the row-wise ordering, and says the change was made after the results were known.
"""
from __future__ import annotations

import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "docs" / "measurements" / "defi-qcnn-aave-v3-accountwise-2026-12-26.json"
CMP = REPO / "web" / "public" / "data" / "defi" / "qcnn_comparison.json"
CARD = REPO / "web" / "src" / "components" / "DefiQcnnCard.tsx"
DOCS = REPO / "docs" / "models-and-benchmarks.md"
SCRIPT = REPO / "scripts" / "recount_defi_qcnn_accountwise.py"


def test_the_record_is_an_account_wise_recount_made_after_the_results() -> None:
    r = json.loads(RECORD.read_text())
    assert r["after_results_known"] is True and r["when"] == "2026-12-26"
    assert SCRIPT.exists() and r["script"] == "scripts/recount_defi_qcnn_accountwise.py"
    cl = r["clustering"]
    assert cl["test_positive"] == 2253 and cl["accounts_with_a_liquidation"] == 226 and cl["liquidations"] == 304
    assert abs(cl["largest_account_share_of_positives"] - 0.296) < 5e-4
    acc = r["intervals_ci95"]["account_wise"]
    lo, hi = acc["qcnn8_shipped_seed19"]
    row_lo = r["intervals_ci95"]["row_wise_borrows_independent"]["qcnn8_shipped_seed19"][0]
    assert hi - lo > 0.05 and hi - lo > 0.02, "account-wise interval should be wider than the row-wise one"
    assert lo < row_lo, "account-wise lower bound falls below the row-wise one"
    for name in acc["differences_including_zero"]:
        d_lo, d_hi = acc[name]
        assert d_lo < 0 < d_hi, (name, d_lo, d_hi)
    assert "noent_minus_ens8" in acc["differences_including_zero"]        # the one the card names
    assert r["point_average_precision"]["equals_page_and_sklearn"] is True


def test_the_page_file_carries_the_account_wise_block() -> None:
    c = json.loads(CMP.read_text())
    assert "row-wise" in c["interval_basis"]
    cl = c["account_clustering"]
    assert cl["accounts_with_a_liquidation"] == 226 and cl["liquidations"] == 304
    assert abs(cl["largest_account_share_of_positives"] - 0.296) < 5e-4
    aw = c["accountwise"]
    assert aw["after_results_known"] is True
    assert aw["record"] == "docs/measurements/defi-qcnn-aave-v3-accountwise-2026-12-26.json" and RECORD.exists()
    assert aw["noent_minus_ens8_includes_zero"] is True
    assert "0.019" in aw["shipped_seed_ci95_rounded"]
    # the shipped point value and its row-wise interval are unchanged
    ship = next(r for r in c["rows"] if r["key"] == "qcnn8_shipped")
    assert ship["test_ap"] == 0.064208 and ship["ap_ci95"] == [0.059233, 0.069894]


def test_the_card_states_the_clustering_and_drops_the_row_wise_ordering() -> None:
    card = CARD.read_text()
    assert "d.accountwise" in card and "d.account_clustering" in card
    assert "resample the borrows independently" in card
    assert "includes zero" in card and "no ordering of the arms is claimed" in card
    assert "after the results were known" in card
    # the entanglement comparison no longer asserts a bare ranking: it names the row-wise basis
    assert "when the borrows are resampled independently" in card
    # the table header names the interval's basis
    assert "borrows resampled independently" in card


def test_the_docs_carry_the_account_note_and_the_two_leakage_notes() -> None:
    docs = DOCS.read_text()
    assert "widened below when drawn by account" in docs
    assert "Drawn by whole\naccounts" in docs and "after the results were known" in docs
    assert "scripts/recount_defi_qcnn_accountwise.py" in docs
    # AMLworld interval named row-wise
    assert "bootstrap interval over rows, like the DeFi card's" in docs
    # UCI Heart Long Beach duplicate
    assert "Long Beach test rows duplicates a Long Beach training row" in docs
