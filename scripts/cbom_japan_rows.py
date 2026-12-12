#!/usr/bin/env python
"""Print the Japan rows for CycloneDX 1.7 CBOMs, offline: what each row's instrument states, and which components
each file itself declares in the row's terms (Round 86, S1 gate 3, the owner's choice of 2026-12-11).

    python scripts/cbom_japan_rows.py cbom/*.cdx.json

This is the opt-in second step of actions/cbom-check (`mode: japan-rows`); the default mode checks the format only and
does not run it. A row is read from actions/cbom-check/rules/japan.json (CC0 1.0) and says what one instrument states,
for whom, and where. A component is listed when the file declares the row's `match` fields: for JP-GOV-PQC-2035, an
algorithm whose declared primitive is signature, pke, key-agree or kem and whose declared nistQuantumSecurityLevel is
0. Nothing is inferred from a name, and a component that declares no level is counted, not guessed. The listing says
what the file declares, not anything about the product, and it never fails a file: a file the format check failed is
skipped here, and the run exits 0. It reads files and prints; it sends nothing anywhere.
"""

from __future__ import annotations

import json
import sys
from collections.abc import Iterator
from pathlib import Path

RULES = Path(__file__).resolve().parents[1] / "actions" / "cbom-check" / "rules" / "japan.json"


def components(doc: dict) -> Iterator[dict]:
    """Every component in the document, nested ones included."""
    stack = list(doc.get("components") or [])
    while stack:
        c = stack.pop(0)
        if isinstance(c, dict):
            yield c
            stack[0:0] = list(c.get("components") or [])


def declared_level(c: dict) -> int | None:
    level = ((c.get("cryptoProperties") or {}).get("algorithmProperties") or {}).get("nistQuantumSecurityLevel")
    return level if isinstance(level, int) and not isinstance(level, bool) else None


def matches(c: dict, match: dict) -> bool:
    crypto = c.get("cryptoProperties") or {}
    props = crypto.get("algorithmProperties") or {}
    return (crypto.get("assetType") == match["assetType"] and props.get("primitive") in match["primitive"]
            and declared_level(c) == match["nistQuantumSecurityLevel"])


def read(path: str) -> dict | None:
    try:
        doc = json.loads(Path(path).read_bytes().decode("utf-8"))
    except (OSError, UnicodeDecodeError, json.JSONDecodeError):
        return None
    return doc if isinstance(doc, dict) and doc.get("specVersion") == "1.7" else None


def main(paths: list[str]) -> int:
    if not paths:
        print("usage: cbom_japan_rows.py FILE...", file=sys.stderr)
        return 2
    rules = json.loads(RULES.read_text(encoding="utf-8"))
    print("JAPAN ROWS (opt-in; each row says what an instrument states, and the listing is what each file declares; "
          f"the rows' text is CC0 1.0, {rules['license_url']})")
    for row in rules["rows"]:
        m = row["match"]
        print(f"row {row['id']}, for {row['who']}: {row['statement']} {row['status']}")
        for s in row["sources"]:
            print(f"  source: {s['title']}, {s['url']} (checked {s['checked']})")
        terms = f"assetType {m['assetType']}, primitive {' / '.join(m['primitive'])}, " \
                f"nistQuantumSecurityLevel {m['nistQuantumSecurityLevel']}"
        for path in paths:
            doc = read(path)
            if doc is None:
                print(f"  {path}: skipped (not a CycloneDX 1.7 JSON object; the format check reports why)")
                continue
            algorithms = [c for c in components(doc) if (c.get("cryptoProperties") or {}).get("assetType") == "algorithm"]
            listed = [c for c in algorithms if matches(c, m)]
            undeclared = sum(declared_level(c) is None and ((c.get("cryptoProperties") or {}).get("algorithmProperties")
                                                            or {}).get("primitive") in m["primitive"] for c in algorithms)
            names = ", ".join(f"{c.get('name', '?')} ({c.get('bom-ref', 'no bom-ref')})" for c in listed)
            print(f"  {path}: {len(listed)} of {len(algorithms)} algorithm components declare {terms}"
                  + (f": {names}" if listed else ""))
            if undeclared:
                print(f"  {path}: {undeclared} algorithm components declare primitive {' / '.join(m['primitive'])} "
                      "but no nistQuantumSecurityLevel, so this row does not read them")
    return 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
