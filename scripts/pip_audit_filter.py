#!/usr/bin/env python3
"""Reads `pip-audit --format json` on stdin and exits 0 only when every reported vulnerability is let through by
scripts/pip_audit_ignore.json and still within that entry's terms (Round 86, 2026-12-22). Every other vulnerability
fails.

An entry lets its vulnerability through when all of these hold:
- today is on or before its `until` date;
- the reported package and version are the entry's `package` and `version`;
- `fix_versions` is empty and PyPI's newest version of the package is inside the advisory's range (`last_affected`), so
  no release fixes it yet; once one is published, the entry stops applying and the upgrade is due;
- no fixes are reported for the whole run.
Any other vulnerability and any report that is not a pip-audit JSON report fail.

AUDIT_TODAY (YYYY-MM-DD), PIP_AUDIT_LATEST (JSON object of package to newest version) and PIP_AUDIT_IGNORE (the path of
another ignore file) stand in for the date, PyPI and this repository's file; tests use them to check every failure path.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import re
import sys
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent


def _parts(version: str | None) -> tuple[int, ...] | None:
    match = re.fullmatch(r"(\d+)\.(\d+)\.(\d+)", version or "")
    return tuple(int(part) for part in match.groups()) if match else None


def _newest(package: str, stub: dict | None) -> str | None:
    if stub is not None:
        return stub.get(package)
    request = urllib.request.Request(f"https://pypi.org/pypi/{package}/json", headers={"User-Agent": "qsh-pip-audit-filter"})
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)["info"]["version"]


def main() -> int:
    ignore_path = Path(os.environ.get("PIP_AUDIT_IGNORE", HERE / "pip_audit_ignore.json"))
    ignore = json.loads(ignore_path.read_text(encoding="utf-8"))
    where = sys.argv[1] if len(sys.argv) > 1 else "requirements.lock"
    today = dt.date.fromisoformat(os.environ.get("AUDIT_TODAY", dt.date.today().isoformat()))
    latest_stub = json.loads(os.environ["PIP_AUDIT_LATEST"]) if "PIP_AUDIT_LATEST" in os.environ else None

    try:
        report = json.load(sys.stdin)
    except json.JSONDecodeError:
        report = None
    problems: list[str] = []
    if not isinstance(report, dict) or not isinstance(report.get("dependencies"), list):
        problems.append("not a pip-audit JSON report")
        dependencies = []
    else:
        dependencies = report["dependencies"]
        if report.get("fixes"):
            problems.append("pip-audit reports fixes; no vulnerability with a released fix may be let through")

    used: dict[str, dict] = {}
    for dep in dependencies:
        if not isinstance(dep, dict) or not isinstance(dep.get("vulns", []), list):
            problems.append("a dependency entry is not a pip-audit dependency")
            continue
        name, version = dep.get("name"), dep.get("version")
        for vuln in dep.get("vulns", []):
            if not isinstance(vuln, dict):
                problems.append(f"{name}: a vulnerability entry is not an object")
                continue
            vid = vuln.get("id")
            entry = ignore.get(vid) if isinstance(vid, str) else None
            if entry is None:
                problems.append(f"{name}: {vid or 'an advisory'} is not let through")
                continue
            if name != entry.get("package") or version != entry.get("version"):
                problems.append(f"{vid} names {entry.get('package')} {entry.get('version')}, not {name} {version}")
                continue
            until = dt.date.fromisoformat(entry["until"])
            if today > until:
                problems.append(f"{vid} was let through until {entry['until']}, and today is {today.isoformat()}")
                continue
            if vuln.get("fix_versions"):
                problems.append(f"{vid}: fix versions {vuln['fix_versions']} are published; upgrade")
                continue
            try:
                newest = _newest(entry["package"], latest_stub)
            except Exception as exc:  # network failure, malformed JSON or a missing metadata field
                problems.append(f"{vid}: could not read {entry['package']}'s newest version: {exc}")
                continue
            newest_parts, limit_parts = _parts(newest), _parts(entry.get("last_affected"))
            if newest_parts is None or limit_parts is None:
                problems.append(f"{vid}: {entry['package']}'s newest version {newest!r} or last_affected cannot be read")
                continue
            if newest_parts > limit_parts:
                problems.append(f"{vid}: {entry['package']} {newest} is published above last_affected "
                                f"{entry['last_affected']}, so a fix exists; upgrade")
                continue
            used[vid] = entry

    if problems:
        print(f"pip audit in {where}: not let through", file=sys.stderr)
        for problem in problems:
            print(f"  - {problem}", file=sys.stderr)
        return 1
    if used:
        for vid, entry in used.items():
            print(f"pip audit in {where}: {vid} ({entry['package']} {entry['version']}) let through until {entry['until']}, "
                  "as scripts/pip_audit_ignore.json states; nothing else is reported")
    else:
        print(f"pip audit in {where}: nothing reported")
    return 0


if __name__ == "__main__":
    sys.exit(main())
