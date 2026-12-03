#!/usr/bin/env python3
"""The regulatory clock's row fingerprints, which date each row's feed entry honestly (Round 86, batch 24, N1).

Every row of web/src/lib/regulatoryClock.ts carries `changed`, the day it last changed here, and the feeds the build
writes date each entry by it. tests/fixtures/regulatory_clock_fingerprints.json records each row's id, that day and a
SHA-256 over what the row says (lane, label, date, instrument, whom it binds, what it requires, firmness and sources);
tests/test_r86_regulatory_feed.py fails when the rows and the record differ. After changing a row, set its `changed`
to the day of the change and run this with --write: it refuses to record a row whose text changed while its day did
not move, so an entry cannot change without its feed date changing too.

    python scripts/regulatory_clock_fingerprints.py           # compare the rows with the record
    python scripts/regulatory_clock_fingerprints.py --write   # record them, if every changed row's day moved
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
CLOCK_TS = WEB / "src" / "lib" / "regulatoryClock.ts"
RECORD = REPO / "tests" / "fixtures" / "regulatory_clock_fingerprints.json"
FIELDS = ("lane", "short", "when", "instrument", "binds", "what", "firmness")


def load_rows() -> list[dict]:
    """CLOCK as the page builds it: the TypeScript module bundled by esbuild and read by node."""
    with tempfile.TemporaryDirectory() as d:
        bundle = Path(d) / "clock.mjs"
        subprocess.run([str(ESBUILD), str(CLOCK_TS), "--bundle", "--format=esm", "--platform=node", f"--outfile={bundle}",
                        "--log-level=error"], check=True, cwd=WEB)
        code = f"const m = await import({json.dumps(bundle.as_uri())}); process.stdout.write(JSON.stringify(m.CLOCK));"
        out = subprocess.run(["node", "--input-type=module", "-e", code], check=True, capture_output=True, text=True, cwd=WEB)
    return json.loads(out.stdout)


def fingerprint(row: dict) -> str:
    body = {k: row[k] for k in FIELDS} | {"sources": [[s["label"], s["url"]] for s in row["sources"]]}
    return hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()).hexdigest()


def current(rows: list[dict]) -> list[dict]:
    return sorted(({"id": r["id"], "changed": r["changed"], "sha256": fingerprint(r)} for r in rows), key=lambda e: e["id"])


def recorded() -> list[dict]:
    return json.loads(RECORD.read_text(encoding="utf-8"))["rows"] if RECORD.exists() else []


def problems_for_write(now: list[dict], before: list[dict]) -> list[str]:
    """A row whose text changed while its `changed` day did not move."""
    old = {e["id"]: e for e in before}
    return [f"{e['id']}: its text changed but `changed` is still {e['changed']}; set it to the day of the change"
            for e in now if e["id"] in old and old[e["id"]]["sha256"] != e["sha256"] and e["changed"] <= old[e["id"]]["changed"]]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--write", action="store_true", help="record the rows' fingerprints")
    args = ap.parse_args()
    now = current(load_rows())
    if args.write:
        bad = problems_for_write(now, recorded())
        if bad:
            print("not written:\n  " + "\n  ".join(bad), file=sys.stderr)
            return 1
        RECORD.parent.mkdir(parents=True, exist_ok=True)
        RECORD.write_text(json.dumps({"about": "regulatoryClock.ts rows: id, the day each last changed, and a SHA-256 of what it says. "
                                      "Written by scripts/regulatory_clock_fingerprints.py --write.", "rows": now},
                                     indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
        print(f"recorded {len(now)} rows")
        return 0
    if now == recorded():
        print(f"the {len(now)} rows match the record")
        return 0
    print("the rows differ from the record: set `changed` on each row you changed, then run with --write", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main())
