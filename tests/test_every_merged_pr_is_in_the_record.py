"""A merged pull request has a line in the register (Round 86, the audit).

Round 48 merged without writing its record, and `tests/test_the_register_records_every_round_that_shipped.py` was written so that could not
recur. It reads the round number from merged branch names, so once every branch was `round86-*` it saw nothing: six pull requests (#7 to #12) carried a new
student model, a Web Worker and four Hub republishes and touched neither the register nor the log. This reads the pull requests themselves.

A shallow clone has no merges, so there the check skips loudly rather than passes. Pull-request numbers restarted at 1
with the second and the third history rewrites; each numbering is read against its own table.
"""

from __future__ import annotations

import re
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
REGISTER = REPO / "docs" / "deliverable-verification.md"

#: Pull-request numbers restarted at 1 with the second history rewrite (2026-11-06) and again with the third
#: (2026-12-01, the repository re-created without the BUSI-crop weights at 21:00 JST, after #111's merge at 09:56), so
#: each numbering's merges, by date, are checked against its own table: the first table after its heading.
NUMBERINGS = (
    ("2026-11-07T00:00:00+09:00", "2026-12-01T21:00:00+09:00", "**What merged since the second rewrite**"),
    ("2026-12-01T21:00:00+09:00", None, "**What merged since the third rewrite**"),
)
_MERGE = re.compile(r"^Merge pull request #(\d+) from ", re.M)


def _merged(since: str, until: str | None) -> list[int]:
    args = ["git", "log", "--merges", "--first-parent", "main", f"--since={since}", "--format=%s"]
    if until:
        args.append(f"--until={until}")
    out = subprocess.run(args, cwd=REPO, capture_output=True, text=True, check=False).stdout
    return sorted({int(n) for n in _MERGE.findall(out)})


def _table(text: str, heading: str) -> str:
    """The rows of the first table after `heading`."""
    rows: list[str] = []
    for line in text[text.index(heading):].splitlines()[1:]:
        if line.startswith("|"):
            rows.append(line)
        elif rows:
            break
    return "\n".join(rows)


def test_each_numbering_has_its_table() -> None:
    text = REGISTER.read_text()
    for _, _, heading in NUMBERINGS:
        assert text.count(heading) == 1, f"the register should carry {heading!r} once"
        assert _table(text, heading).startswith("| PR | What it did |"), heading


def test_every_merged_pull_request_has_a_line_in_the_register() -> None:
    text = REGISTER.read_text()
    seen = False
    for since, until, heading in NUMBERINGS:
        merged = _merged(since, until)
        seen = seen or bool(merged)
        table = _table(text, heading)
        missing = [n for n in merged if not re.search(rf"^\| #{n} \|", table, re.M)]
        assert not missing, (
            f"merged pull requests with no line in the register's table under {heading}: {missing}. Add one row "
            "each to that table before this branch merges.")
    if not seen:
        pytest.skip("no merge commits are visible (shallow clone or export): unchecked, not satisfied")
