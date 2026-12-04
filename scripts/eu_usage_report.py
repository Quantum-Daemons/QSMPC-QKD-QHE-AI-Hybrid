#!/usr/bin/env python
"""A report from the EU usage counter's day files (Round 86, batch 29).

`docker/eu-usage/collector.py` writes one tab-separated file a day, `date, class, country, eu, count`, and nothing about
a visitor (docs/deployment.md, "Counting the Agentic AI panel's fetches by country"). This reads a directory of those
files, or the ones a date range names, and prints, as Markdown:

  * per class, the fetches from the European Union and from elsewhere, and the EU's share;
  * the EU countries the panel's fetches came from (classes A1, A2 and A3), each with its count;
  * the attribution every report from these counts carries.

Counts below 5 are printed as "fewer than 5" (the owner's rule of 2026-12-04: counts below 5 are not published), and so
is a share computed from them; --all prints every count, for the owner's own reading. A row that does not have the
collector's shape, or holds anything shaped like an address, stops the report: the files must hold counts only.

    python scripts/eu_usage_report.py DIR [--from YYYY-MM-DD] [--to YYYY-MM-DD] [--all]
"""

from __future__ import annotations

import argparse
import re
import sys
from collections import Counter
from pathlib import Path

ATTRIBUTION = "IP Geolocation by DB-IP (https://db-ip.com)"
PANEL = ("A1", "A2", "A3")
NAMES = {"A1": "Transformers.js", "A2": "WebLLM", "A3": "a WebLLM model library", "P": "page loads"}
FLOOR = 5
_DATE = re.compile(r"\d{4}-\d{2}-\d{2}")
_CLASS = re.compile(r"(A1|A2|A3|P)(-304)?")
_COUNTRY = re.compile(r"[A-Z]{2}")
_ADDRESS = re.compile(r"\b\d{1,3}(?:\.\d{1,3}){3}\b|(?:[0-9A-Fa-f]{1,4}:){2,}[0-9A-Fa-f:]*")


def read(directory: Path, start: str | None = None, end: str | None = None) -> list[tuple[str, str, str, bool, int]]:
    """Every row of every day file in [start, end], checked against the collector's shape."""
    rows = []
    for path in sorted(directory.glob("*.tsv")):
        day = path.stem
        if not _DATE.fullmatch(day) or (start and day < start) or (end and day > end):
            continue
        for n, line in enumerate(path.read_text().splitlines(), 1):
            if n == 1 and line.startswith("date\t"):
                continue
            if not line.strip():
                continue
            if _ADDRESS.search(line):
                raise SystemExit(f"{path.name}:{n} holds something shaped like an address: the files must hold counts only")
            fields = line.split("\t")
            if len(fields) != 5:
                raise SystemExit(f"{path.name}:{n} does not have the collector's five fields")
            date, cls, country, eu, count = fields
            if (date != day or not _CLASS.fullmatch(cls) or not _COUNTRY.fullmatch(country) or eu not in ("yes", "no")
                    or not count.isdigit()):
                raise SystemExit(f"{path.name}:{n} does not have the collector's shape")
            rows.append((date, cls, country, eu == "yes", int(count)))
    return rows


def _n(value: int, show_all: bool) -> str:
    return str(value) if show_all or value >= FLOOR else f"fewer than {FLOOR}"


def report(rows: list[tuple[str, str, str, bool, int]], show_all: bool = False) -> str:
    days = sorted({r[0] for r in rows})
    span = f"{days[0]} to {days[-1]} (UTC), {len(days)} day file(s)" if days else "no day files in the range"
    eu, other = Counter(), Counter()
    by_country: Counter = Counter()
    for _date, cls, country, is_eu, count in rows:
        (eu if is_eu else other)[cls] += count
        if is_eu and cls.split("-")[0] in PANEL:
            by_country[country] += count
    out = [f"# EU usage of the Agentic AI panel, {span}", "",
           "| class | what it counts | from the EU | from elsewhere | EU share |", "|---|---|---|---|---|"]
    for cls in sorted(set(eu) | set(other), key=lambda c: (c.split("-")[0] == "P", c)):
        e, o = eu[cls], other[cls]
        if e + o and (show_all or (e >= FLOOR and o >= FLOOR)):
            share = f"{100 * e / (e + o):.1f}%"
        else:
            share = f"not shown (a count below {FLOOR})" if e + o else "-"
        name = NAMES.get(cls.split("-")[0], cls) + (" (answered 304)" if cls.endswith("-304") else "")
        out.append(f"| {cls} | {name} | {_n(e, show_all)} | {_n(o, show_all)} | {share} |")
    out += ["", "The panel's fetches from EU countries (classes A1 to A3):", ""]
    if by_country:
        out += [f"- {c}: {_n(k, show_all)}" for c, k in sorted(by_country.items(), key=lambda x: (-x[1], x[0]))]
    else:
        out.append("- none")
    out += ["", "Fetches not served from a browser's cache, a lower bound on uses; a fetch starts the panel and does not show "
            "that a generation finished. Countries are where the client's address is located, which VPNs and proxies move.",
            "", ATTRIBUTION]
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("directory", type=Path)
    ap.add_argument("--from", dest="start")
    ap.add_argument("--to", dest="end")
    ap.add_argument("--all", action="store_true", help="print every count, below 5 included (the owner's own reading)")
    args = ap.parse_args(argv)
    for d in (args.start, args.end):
        if d and not _DATE.fullmatch(d):
            ap.error(f"{d} is not a date (YYYY-MM-DD)")
    sys.stdout.write(report(read(args.directory, args.start, args.end), args.all))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
