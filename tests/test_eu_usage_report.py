"""The report from the EU usage counter's day files (Round 86, batch 29).

docs/deployment.md says every report from these counts carries DB-IP's attribution and that counts below 5 are not
published; `scripts/eu_usage_report.py` is the report. Held here: it sums the day files a range names, by class and by
EU or not, lists the EU countries the panel's fetches came from, prints a count below 5 (and a share computed from one)
only with --all, carries the attribution, and stops on a row that is not the collector's shape or that holds anything
shaped like an address.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "scripts"))
import eu_usage_report as R  # noqa: E402

HEAD = "date\tclass\tcountry\teu\tcount\n"


def _days(tmp_path: Path, days: dict[str, str]) -> Path:
    for day, body in days.items():
        (tmp_path / f"{day}.tsv").write_text(HEAD + body)
    return tmp_path


@pytest.fixture
def counts(tmp_path: Path) -> Path:
    return _days(tmp_path, {
        "2026-12-04": "2026-12-04\tA1\tDE\tyes\t7\n2026-12-04\tA1\tJP\tno\t12\n2026-12-04\tP\tDE\tyes\t40\n"
                      "2026-12-04\tP\tJP\tno\t90\n2026-12-04\tA2\tFR\tyes\t2\n",
        "2026-12-05": "2026-12-05\tA1\tDE\tyes\t3\n2026-12-05\tP\tUS\tno\t10\n",
        "2026-12-06": "2026-12-06\tA1\tIT\tyes\t9\n",
    })


def test_it_sums_the_range_by_class_and_by_eu(counts: Path) -> None:
    out = R.report(R.read(counts, "2026-12-04", "2026-12-05"))
    assert "2026-12-04 to 2026-12-05 (UTC), 2 day file(s)" in out
    assert "| A1 | Transformers.js | 10 | 12 | 45.5% |" in out          # 7 + 3 from DE, 12 from JP
    assert "| P | page loads | 40 | 100 | 28.6% |" in out
    assert "- DE: 10" in out and "IT" not in out                       # 2026-12-06 is outside the range


def test_a_count_below_five_is_not_printed_unless_asked(counts: Path) -> None:
    out = R.report(R.read(counts, "2026-12-04", "2026-12-04"))
    assert "| A2 | WebLLM | fewer than 5 | fewer than 5 | not shown (a count below 5) |" in out
    assert "- FR: fewer than 5" in out
    full = R.report(R.read(counts, "2026-12-04", "2026-12-04"), show_all=True)
    assert "| A2 | WebLLM | 2 | 0 | 100.0% |" in full and "- FR: 2" in full


def test_every_report_carries_the_attribution(counts: Path) -> None:
    assert R.report(R.read(counts)).rstrip().endswith("IP Geolocation by DB-IP (https://db-ip.com)")
    assert R.report([]).rstrip().endswith("IP Geolocation by DB-IP (https://db-ip.com)")


@pytest.mark.parametrize("row", [
    "2026-12-04\tA1\t203.0.113.7\tno\t1\n",            # an address in place of a country
    "2026-12-04\tA1\tJP\tno\t1\t2001:db8::5\n",          # an extra field holding an address
    "2026-12-04\tA9\tJP\tno\t1\n",                       # a class the collector does not write
    "2026-12-05\tA1\tJP\tno\t1\n",                       # a date other than the file's
    "2026-12-04\tA1\tJP\tmaybe\t1\n",
])
def test_a_row_that_is_not_the_collectors_shape_stops_the_report(tmp_path: Path, row: str) -> None:
    _days(tmp_path, {"2026-12-04": row})
    with pytest.raises(SystemExit):
        R.read(tmp_path)


def test_the_deployment_guide_names_the_report() -> None:
    guide = (REPO / "docs" / "deployment.md").read_text()
    assert "scripts/eu_usage_report.py" in guide
