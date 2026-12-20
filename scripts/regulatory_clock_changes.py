#!/usr/bin/env python3
"""The regulatory clock's changes in one month, as a Markdown table (Round 86, batch 49; the owner's choice of 2026-12-20).

Reads web/src/lib/regulatoryClock.ts as the page builds it, once from the working tree and once as it stood at the
last commit before the month began (Japan time), and lists the rows added, changed and removed between the two: for a
changed row, which of its fields changed, with the old and new values of its date, whom it binds and its firmness.
Every word in a table cell comes from the rows, which are CC0 1.0; the script adds column names and one fixed line,
writes no summary and gives no advice. Its output is a draft for the owner to read; nothing here publishes it.

    python scripts/regulatory_clock_changes.py --month 2026-12
    python scripts/regulatory_clock_changes.py --month 2026-12 --baseline-ref <commit>   # compare with that commit
    python scripts/regulatory_clock_changes.py --month 2026-12 --out changes.md
"""

from __future__ import annotations

import argparse
import json
import re
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
CLOCK_PATH = "web/src/lib/regulatoryClock.ts"
sys.path.insert(0, str(Path(__file__).resolve().parent))
from regulatory_clock_fingerprints import fingerprint  # noqa: E402

#: The fields a changed row is compared on, in the order the table names them.
FIELDS = ("lane", "short", "when", "instrument", "binds", "what", "firmness", "sources")
#: The fields whose old and new values the table prints; for the rest it names the field only.
SHOWN = ("when", "binds", "firmness")
#: The one line of text the script writes itself, beside the column names.
NOTE = "Each row says what its primary sources say and whom they bind; it is not advice."


def rows_from_source(text: str) -> list[dict]:
    """CLOCK from one version of regulatoryClock.ts, bundled by esbuild and read by node. The module imports
    nothing, so any version of it bundles on its own."""
    with tempfile.TemporaryDirectory() as d:
        src, bundle = Path(d) / "regulatoryClock.ts", Path(d) / "clock.mjs"
        src.write_text(text, encoding="utf-8")
        subprocess.run([str(ESBUILD), str(src), "--bundle", "--format=esm", "--platform=node", f"--outfile={bundle}",
                        "--log-level=error"], check=True, cwd=WEB)
        code = f"const m = await import({json.dumps(bundle.as_uri())}); process.stdout.write(JSON.stringify(m.CLOCK));"
        out = subprocess.run(["node", "--input-type=module", "-e", code], check=True, capture_output=True, text=True,
                             cwd=WEB)
    return json.loads(out.stdout)


def git(*args: str) -> str:
    return subprocess.run(["git", *args], check=True, capture_output=True, text=True, cwd=REPO).stdout.strip()


def month_start(month: str) -> str:
    if not re.fullmatch(r"\d{4}-(0[1-9]|1[0-2])", month):
        raise SystemExit(f"--month takes YYYY-MM, not {month!r}")
    return f"{month}-01"


def baseline(month: str) -> str:
    """The last commit before the month's first day, Japan time, that touched the clock."""
    ref = git("rev-list", "-1", f"--before={month_start(month)} 00:00:00 +0900", "HEAD", "--", CLOCK_PATH)
    if not ref:
        raise SystemExit(f"no commit changed {CLOCK_PATH} before {month_start(month)}; pass --baseline-ref")
    return ref


def match_ids(before: list[dict], now: list[dict]) -> int:
    """Rows from before 2026-12-03 carry no `id` (N1 added them): give each the id of the row now with the same lane and
    label, or a name of its own when there is none. Returns how many rows needed it."""
    by_label = {(r["lane"], r["short"]): r["id"] for r in now}
    missing = [r for r in before if "id" not in r]
    for r in missing:
        r["id"] = by_label.get((r["lane"], r["short"]), f"(no id: {r['lane']}, {r['short']})")
        r.setdefault("changed", "")
    return len(missing)


def changes(before: list[dict], now: list[dict]) -> dict[str, list]:
    """Rows added (in `now` only), removed (in `before` only) and changed (in both, saying something else)."""
    old, new = {r["id"]: r for r in before}, {r["id"]: r for r in now}
    changed = []
    for rid in new.keys() & old.keys():
        if fingerprint(new[rid]) != fingerprint(old[rid]):
            fields = [f for f in FIELDS if _value(old[rid], f) != _value(new[rid], f)]
            changed.append((old[rid], new[rid], fields))
    return {
        "added": sorted((new[i] for i in new.keys() - old.keys()), key=_order),
        "changed": sorted(changed, key=lambda c: _order(c[1])),
        "removed": sorted((old[i] for i in old.keys() - new.keys()), key=_order),
    }


def _order(row: dict) -> tuple:
    return (row["t"], row["id"])


def _value(row: dict, field: str):
    if field == "sources":
        return [(s["label"], s["url"]) for s in row["sources"]]
    return row[field]


def _cell(text: str) -> str:
    return str(text).replace("\\", "\\\\").replace("|", "\\|").replace("\n", " ")


def _sources(row: dict) -> str:
    return "; ".join(f"[{_cell(s['label'])}]({s['url']})" for s in row["sources"])


def _row_cells(row: dict) -> list[str]:
    return [_cell(row["lane"]), _cell(row["short"]), _cell(row["when"]), _cell(row["instrument"]), _cell(row["binds"]),
            _cell(row["firmness"]), _cell(row["what"]), _sources(row), _cell(row.get("changed", ""))]


HEAD = ["Lane", "Label", "Date", "Instrument", "Binds", "Firmness", "What", "Sources", "Row changed"]


def _table(head: list[str], body: list[list[str]]) -> list[str]:
    return ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)] + ["| " + " | ".join(r) + " |" for r in body]


def render(month: str, found: dict[str, list], now_label: str, before_label: str, total: int, matched: int = 0) -> str:
    n_add, n_chg, n_rem = (len(found[k]) for k in ("added", "changed", "removed"))
    out = [f"# The regulatory clock: changes in {month}", "",
           f"QSH's regulatory clock ({CLOCK_PATH}, CC0 1.0) at {now_label}, compared with {before_label}, the last "
           f"version before {month_start(month)}: {n_add} added, {n_chg} changed, {n_rem} removed; {total} rows in all."]
    if matched:
        out.append(f"The earlier version's {matched} rows carried no id; each is matched to the row with the same lane "
                   "and label.")
    out += ["", NOTE, ""]
    if found["added"]:
        out += ["## Added", ""] + _table(HEAD, [_row_cells(r) for r in found["added"]]) + [""]
    if found["changed"]:
        body = []
        for old, new, fields in found["changed"]:
            what_changed = "; ".join(f"{f}: {_cell(_value(old, f))} → {_cell(_value(new, f))}" if f in SHOWN else f
                                     for f in fields)
            body.append(_row_cells(new) + [what_changed])
        out += ["## Changed", ""] + _table(HEAD + ["Fields changed"], body) + [""]
    if found["removed"]:
        out += ["## Removed", ""] + _table(HEAD, [_row_cells(r) for r in found["removed"]]) + [""]
    return "\n".join(out)


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--month", required=True, help="YYYY-MM")
    ap.add_argument("--baseline-ref", help="the commit to compare with (default: the last one before the month)")
    ap.add_argument("--out", type=Path, help="write the Markdown here instead of standard output")
    args = ap.parse_args()
    ref = args.baseline_ref or baseline(args.month)
    before = rows_from_source(git("show", f"{ref}:{CLOCK_PATH}"))
    now = rows_from_source((REPO / CLOCK_PATH).read_text(encoding="utf-8"))
    matched = match_ids(before, now)
    head = git("rev-parse", "--short=8", "HEAD")
    dirty = bool(git("status", "--porcelain", "--", CLOCK_PATH))
    now_label = f"{head}{' with uncommitted edits' if dirty else ''}"
    before_label = f"{git('rev-parse', '--short=8', ref)} ({git('show', '-s', '--format=%cs', ref)})"
    text = render(args.month, changes(before, now), now_label, before_label, len(now), matched)
    if args.out:
        args.out.write_text(text + "\n", encoding="utf-8")
    else:
        sys.stdout.write(text + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
