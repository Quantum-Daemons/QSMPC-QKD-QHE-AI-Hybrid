#!/usr/bin/env bash
# Known vulnerabilities in every lockfile this repository tracks, from OSV-Scanner's offline databases (Round 86, the
# owner's choice of 2026-11-23). CI downloads the databases each run (job `osv` in .github/workflows/ci.yml, with
# --download-offline-databases); scripts/ci_local.sh runs the same scan on a local copy. Exceptions, each with its
# reason and a date to look again, are in osv-scanner.toml. tests/test_r86_osv_scan_covers_every_lockfile.py fails when
# a tracked lockfile is missing from the list below.
#
# Pyodide's lock file (walkthroughs/pyodide-lock.json, the packages the walkthrough runs in the visitor's browser) is no
# format OSV-Scanner reads. Its packages are written out as a Pipfile.lock, which the scanner reads as locked: as a
# requirements list they would be resolved transitively, and marimo's own Pyodide lock pairs marimo-base (0.26.1 since
# 2026-12-04, 0.26.0 before) with msgspec 0.20.0, below the 0.22.0 PyPI's marimo asks for, so resolution fails and nothing is scanned (2026-12-03, research
# pass 8: the file had never been scanned, and the pymdown-extensions it locked was inside two advisories).
#
# Usage: bash scripts/scan_lockfiles.sh <osv-scanner binary> [extra osv-scanner flags]
set -euo pipefail
scanner="$1"
shift
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
from_pyodide_lock() {  # <pyodide-lock.json> -> the path of its packages written as a Pipfile.lock
  mkdir -p "$tmp/$1"
  python3 - "$1" > "$tmp/$1/Pipfile.lock" <<'PY'
import json, sys
lock = json.load(open(sys.argv[1], encoding="utf-8"))
default = {p["name"]: {"version": "==" + p["version"]} for p in lock["packages"].values()}
meta = {"hash": {"sha256": ""}, "pipfile-spec": 6, "requires": {}, "sources": []}
print(json.dumps({"_meta": meta, "default": default, "develop": {}}, indent=1, sort_keys=True))
PY
  printf '%s\n' "$tmp/$1/Pipfile.lock"
}
walkthrough_pyodide=$(from_pyodide_lock walkthroughs/pyodide-lock.json)
"$scanner" scan source --offline-vulnerabilities --config osv-scanner.toml "$@" \
  -L requirements.txt:requirements.lock \
  -L requirements.txt:requirements-gpu.lock \
  -L requirements.txt:walkthroughs/requirements.lock \
  -L requirements.txt:actions/cbom-check/requirements.lock \
  -L web/package-lock.json \
  -L docker/mcp-fs/package-lock.json \
  -L prototypes/net-bench/bench/package-lock.json \
  -L wasm/qsh-mpc/Cargo.lock \
  -L prototypes/polytune-argmax/Cargo.lock \
  -L wasm/qsh-fedthresh/go.mod \
  -L "Pipfile.lock:$walkthrough_pyodide"
