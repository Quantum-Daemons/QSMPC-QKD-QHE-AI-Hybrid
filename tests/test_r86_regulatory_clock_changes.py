"""The regulatory clock's monthly change table says only what the rows say (Round 86, batch 49; the owner's choice of
2026-12-20).

WHY THIS EXISTS

On 2026-12-20 the owner chose a script that lists a month's changes to the regulatory clock, the rows being CC0 1.0, as a
draft the owner reads before any PQC Ledger post. The table must not become a place where the project writes advice or a
summary of its own: every cell is a row's value, a field's name, or the old and new values of a row's date, whom it binds
and its firmness, and the only sentence the script writes is one fixed line. These tests hold that, the added, changed and
removed rows, the rows from before 2026-12-03 that carry no id, and a run of the script itself (CI's checkout is shallow,
so it compares the working tree with HEAD).
"""

from __future__ import annotations

import importlib.util
import re
import subprocess
import sys
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "regulatory_clock_changes.py"
spec = importlib.util.spec_from_file_location("regulatory_clock_changes", SCRIPT)
mod = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mod)


def row(rid: str | None, **kw) -> dict:
    base = {"id": rid, "changed": "2026-12-03", "lane": "UK", "short": f"label {rid}", "when": "2028", "t": 2028.0,
            "instrument": "NCSC timelines", "binds": "UK organisations", "what": "discovery done", "firmness": "target",
            "sources": [{"label": "NCSC timelines", "url": "https://www.ncsc.gov.uk/guidance/pqc-migration-timelines"}]}
    base.update(kw)
    if rid is None:
        del base["id"], base["changed"]
    return base


def test_added_changed_and_removed_rows_are_found():
    before = [row("a"), row("b"), row("c")]
    now = [row("a"), row("b", when="2029", t=2029.0, changed="2026-12-19"), row("d", t=2027.0)]
    found = mod.changes(before, now)
    assert [r["id"] for r in found["added"]] == ["d"]
    assert [r["id"] for r in found["removed"]] == ["c"]
    assert [(o["id"], f) for o, _, f in found["changed"]] == [("b", ["when"])]


def test_a_row_whose_sources_change_is_changed():
    src = [{"label": "Other", "url": "https://example.org/"}]
    found = mod.changes([row("a")], [row("a", sources=src, changed="2026-12-19")])
    assert [f for _, _, f in found["changed"]] == [["sources"]]


def test_rows_without_an_id_are_matched_by_lane_and_label():
    before = [row(None, lane="UK", short="label a"), row(None, lane="EU", short="gone")]
    now = [row("a", lane="UK", short="label a")]
    assert mod.match_ids(before, now) == 2
    assert before[0]["id"] == "a"
    assert before[1]["id"].startswith("(no id: EU, gone)")
    found = mod.changes(before, now)
    assert found["changed"] == [] and [r["short"] for r in found["removed"]] == ["gone"]


def test_the_table_says_only_what_the_rows_say():
    before = [row("a"), row("b")]
    now = [row("a", binds="UK | public bodies", changed="2026-12-19"), row("e", what="new\nline")]
    text = mod.render("2026-12", mod.changes(before, now), "abc12345", "def67890 (2026-11-24)", 2)
    assert "UK \\| public bodies" in text and "new line" in text
    assert "binds: UK organisations → UK \\| public bodies" in text
    prose = [line for line in text.splitlines() if line and not line.startswith(("|", "#"))]
    assert prose[0].startswith("QSH's regulatory clock (web/src/lib/regulatoryClock.ts, CC0 1.0) at abc12345")
    assert prose[1:] == [mod.NOTE]
    template = SCRIPT.read_text(encoding="utf-8").split('if __name__ == "__main__":')[0]
    for word in ("recommend", "should", "advise", "consult", "must "):
        assert word not in mod.NOTE.lower()
        assert not re.search(rf'f?"[^"\n]*\b{word.strip()}\b[^"\n]*"', template, re.I), word


def test_the_script_runs_on_this_tree():
    if not (REPO / "web" / "node_modules" / ".bin" / "esbuild").exists():
        pytest.skip("web/node_modules is not installed")
    out = subprocess.run([sys.executable, str(SCRIPT), "--month", "2026-12", "--baseline-ref", "HEAD"], check=True,
                         capture_output=True, text=True, cwd=REPO).stdout
    n_rows = len(re.findall(r'^\s*\{ id: "', (REPO / mod.CLOCK_PATH).read_text(encoding="utf-8"), re.M))
    assert "rows in all." in out and f"; {n_rows} rows in all." in out
    dirty = subprocess.run(["git", "status", "--porcelain", "--", mod.CLOCK_PATH], capture_output=True, text=True,
                           cwd=REPO).stdout.strip()
    if not dirty:
        assert ": 0 added, 0 changed, 0 removed;" in out
