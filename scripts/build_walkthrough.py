#!/usr/bin/env python
"""Build the Python walkthrough as static files that load nothing from another origin.

A marimo WebAssembly export loads Pyodide and its packages from third parties by default. The demo says its code comes from
this site, so everything the walkthrough runs is fetched here at build time, against a sha256 recorded in
`walkthroughs/pyodide-sources.json`, and served from the walkthrough's own folder. marimo reads where to find it from two
attributes on its root element.

    python scripts/build_walkthrough.py OUT --ruff-wheels DIR   build into OUT (needs marimo, see walkthroughs/requirements.lock,
                                                                and ruff's wheel in DIR, downloaded against walkthroughs/ruff.lock)
    python scripts/build_walkthrough.py --check  the recorded files are consistent; no network, no marimo
    python scripts/build_walkthrough.py --refresh  rebuild the record from marimo's lock file, for a version bump

marimo's export also runs ruff, through `uv tool run --from ruff==<version>`, to find the notebook's local imports, with a
fixed 120-second timeout. Left alone, uv downloads that ruff from PyPI at that moment, against no recorded hash; on
2026-11-19 a deploy host whose IPv4 path to PyPI ran at about 70 kB/s failed the image build there. So the wheel is
downloaded beforehand against `walkthroughs/ruff.lock`, and uv runs offline with that folder as its only source.

See references/notebook-walkthroughs.md.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import shutil
import subprocess
import sys
import urllib.request
import zipfile
from email.parser import Parser
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
HERE = REPO / "walkthroughs"
NOTEBOOK = HERE / "nidd_copies.py"
LOCK = HERE / "pyodide-lock.json"
SOURCES = HERE / "pyodide-sources.json"
REQUIREMENTS = HERE / "requirements.lock"
RUFF_LOCK = HERE / "ruff.lock"
#: The ruff each pinned marimo asks uv for (`_RUFF_REQUIREMENT` in marimo/_export/local_modules.py, read at its tag). A marimo
#: bump fails --check until this is re-read, and the build compares it with the installed marimo as well.
MARIMO_RUFF = {"0.25.2": "0.15.18", "0.26.0": "0.15.18", "0.26.1": "0.15.18"}  # 0.26.1 read at its tag on 2026-12-04

#: The Pyodide core moves only with marimo's: marimo bundles Pyodide's loader (`"pyodide": "314.0.0"` in frontend/package.json,
#: still at 0.26.1, read at its tag on 2026-12-04) and calls loadPyodide without turning off `checkAPIVersion`, which is on by
#: default and throws "Pyodide version does not match" for any other core. Pyodide 314.0.8 (2026-11-13) waits for a marimo
#: that pins it. --refresh records the version marimo's frontend/package.json pins at its tag, and --check fails when
#: this pin differs from it (2026-12-04, after a bump to 314.0.8 was chosen and could not have run).
PYODIDE = "v314.0.0"
BASE = f"https://cdn.jsdelivr.net/pyodide/{PYODIDE}/full/"
CORE = ("pyodide.asm.mjs", "pyodide.asm.wasm", "python_stdlib.zip")
#: What marimo's worker asks for by name, and what its kernel imports as it starts.
ROOTS = ("micropip", "msgspec", "marimo-base", "markdown", "pymdown-extensions", "narwhals", "packaging", "pyodide-http", "jedi", "pygments", "docutils")
#: Wheels taken past marimo's own lock file, each for a published advisory. marimo 0.26.0's lock for Pyodide v314.0.0 ships
#: pymdown-extensions 10.21.3, inside GHSA-9xwg-3r6f-jcx2 (path traversal in the b64 extension, fixed in 11.0.0) and
#: GHSA-gm37-52c6-37mw (ReDoS in caret, tilde, betterem and magiclink, fixed in 11.0.1), and 0.26.1's still does
#: (2026-12-04); marimo-base 0.26.0 and 0.26.1 ask for pymdown-extensions>=10.21.2,<12, and 11.0.2 needs only
#: markdown>=3.6 and pyyaml, both in the lock. marimo 0.26.1's Pyodide lock also ships docutils 0.22.4, inside
#: GHSA-c3cf-rq9c-2hg9 (TeX injection in the LaTeX writer through image URIs) and GHSA-v94f-35v7-v735 (XSS in the HTML
#: writers through image alt text), both fixed in 0.23.1; marimo 0.26.1 asks for docutils>=0.16.0, and 0.23.2
#: (2026-12-17) needs Python >=3.9. --refresh applies each entry whose version is above marimo's, and --check fails when
#: the lock file carries an older wheel than the entry. Drop an entry once marimo's own lock reaches its version.
OVERRIDES = {
    "pymdown-extensions": {
        "version": "11.0.2",
        "url": "https://files.pythonhosted.org/packages/a6/43/9f45ec4d14e596efc32c925a78104934790438b0c0628b70d741016734ad/"
               "pymdown_extensions-11.0.2-py3-none-any.whl",
        "sha256": "259910762019732caa1dfd76f3faa62c59f191d46573e80bcb1d13c0f675bbe5",
    },
    "docutils": {
        "version": "0.23.2",
        "url": "https://files.pythonhosted.org/packages/47/c2/147f3302953496a8cd6e4ae53f51b8d1633e684f3bf2f298507a7e9cf5eb/"
               "docutils-0.23.2-py3-none-any.whl",
        "sha256": "6a1fd7a2f948c0f79c004e7667a1e33a7bd201c3eacdcdede797bf5d5ac23d57",
    },
}


def _version_key(version: str) -> tuple[int, ...]:
    return tuple(int(part) for part in re.findall(r"\d+", version)[:4])


def _fetch(url: str) -> bytes:
    request = urllib.request.Request(url, headers={"User-Agent": "qsh-walkthrough-build"})  # marimo's host refuses urllib's default
    with urllib.request.urlopen(request, timeout=300) as response:  # noqa: S310  (fixed https hosts)
        return response.read()


def _marimo_version() -> str:
    match = re.search(r"^marimo==([0-9.]+)", REQUIREMENTS.read_text(), re.M)
    assert match, f"{REQUIREMENTS} does not pin marimo"
    return match.group(1)


def _ruff_version() -> str | None:
    match = re.search(r"^ruff==([0-9.]+)", RUFF_LOCK.read_text(), re.M)
    return match.group(1) if match else None


def refresh() -> int:
    """Rewrite the two records from marimo's lock file. A development step; the build never does this."""
    version = _marimo_version()
    full = json.loads(_fetch(f"https://wasm.marimo.app/pyodide-lock.json?v={version}&pyodide={PYODIDE}"))
    packages = full["packages"]
    keep: dict[str, dict] = {}
    stack = list(ROOTS)
    while stack:
        name = stack.pop().lower()
        if name not in keep:
            keep[name] = dict(packages[name])
            stack += keep[name].get("depends", [])
    for name, override in OVERRIDES.items():
        if name in keep and _version_key(keep[name]["version"]) < _version_key(override["version"]):
            keep[name].update(version=override["version"], file_name=override["url"], sha256=override["sha256"])
    sources: dict[str, dict[str, str]] = {}
    for name in CORE:
        sources[name] = {"url": BASE + name, "sha256": hashlib.sha256(_fetch(BASE + name)).hexdigest()}
    for package in keep.values():
        origin = package["file_name"]
        local = origin.rsplit("/", 1)[-1]
        sources[local] = {"url": origin if origin.startswith("http") else BASE + origin, "sha256": package["sha256"]}
        package["file_name"] = local
    frontend = json.loads(_fetch(f"https://raw.githubusercontent.com/marimo-team/marimo/{version}/frontend/package.json"))
    bundled = re.sub(r"^[^0-9]*", "", frontend.get("dependencies", {}).get("pyodide", ""))
    LOCK.write_text(json.dumps({"info": full["info"], "packages": dict(sorted(keep.items()))}, indent=1, sort_keys=True) + "\n")
    SOURCES.write_text(json.dumps({"marimo": version, "pyodide": PYODIDE, "marimo_bundles_pyodide": bundled,
                                   "files": dict(sorted(sources.items()))}, indent=1) + "\n")
    if f"v{bundled}" != PYODIDE:
        print(f"marimo {version} bundles Pyodide's {bundled} loader and this script asks for {PYODIDE}: --check will fail")
    print(f"recorded {len(sources)} files for marimo {version} and Pyodide {PYODIDE}")
    return 0


def check() -> list[str]:
    """Everything that can be wrong without the network. An empty list means the record is consistent."""
    problems: list[str] = []
    lock = json.loads(LOCK.read_text())
    sources = json.loads(SOURCES.read_text())
    if sources["marimo"] != _marimo_version():
        problems.append(f"the record is for marimo {sources['marimo']} and requirements.lock pins {_marimo_version()}")
    if sources["pyodide"] != PYODIDE:
        problems.append(f"the record is for Pyodide {sources['pyodide']} and this script asks for {PYODIDE}")
    bundled = sources.get("marimo_bundles_pyodide")
    if not bundled:
        problems.append("the record does not say which Pyodide loader marimo bundles: run --refresh")
    elif f"v{bundled}" != PYODIDE:
        problems.append(f"marimo {sources['marimo']} bundles Pyodide's {bundled} loader, which refuses another core "
                        f"(checkAPIVersion), and this script asks for {PYODIDE}")
    written = re.search(r'__generated_with = "([0-9.]+)"', NOTEBOOK.read_text())
    if not written or written.group(1) != _marimo_version():
        problems.append("the notebook's __generated_with does not match the pinned marimo")
    files = sources["files"]
    for name in CORE:
        if name not in files:
            problems.append(f"{name} is not recorded")
    for name, entry in files.items():
        if not re.fullmatch(r"[0-9a-f]{64}", entry.get("sha256", "")):
            problems.append(f"{name} has no sha256")
        if not entry.get("url", "").startswith("https://"):
            problems.append(f"{name} is fetched from {entry.get('url')!r}")
    for key, package in lock["packages"].items():
        name = package["file_name"]
        if "/" in name or name.startswith("http"):
            problems.append(f"{key} would be fetched from {name}: the lock file must name local files only")
        elif name not in files:
            problems.append(f"{key}: {name} is not among the recorded files")
        elif files[name]["sha256"] != package["sha256"]:
            problems.append(f"{key}: the lock file and the record disagree on the sha256")
        for needed in package.get("depends", []):
            if needed.lower() not in lock["packages"]:
                problems.append(f"{key} depends on {needed}, which is not in the lock file")
    for root in ROOTS:
        if root not in lock["packages"]:
            problems.append(f"{root} is not in the lock file")
    for name, override in OVERRIDES.items():
        package = lock["packages"].get(name)
        wheel = override["url"].rsplit("/", 1)[-1]
        if package is None:
            problems.append(f"{name} has an override and is not in the lock file")
        elif _version_key(package["version"]) < _version_key(override["version"]):
            problems.append(f"{name} {package['version']} is older than its override {override['version']}: apply it (--refresh)")
        elif package["version"] == override["version"] and (package["file_name"] != wheel or package["sha256"] != override["sha256"]
                                                            or files.get(wheel, {}).get("url") != override["url"]):
            problems.append(f"{name} {override['version']}: the lock file or the record does not carry the override's wheel")
    wanted = MARIMO_RUFF.get(_marimo_version())
    pinned = _ruff_version()
    if wanted is None:
        problems.append(f"which ruff marimo {_marimo_version()} runs is not recorded: read its _RUFF_REQUIREMENT into MARIMO_RUFF")
    elif pinned != wanted:
        problems.append(f"ruff.lock pins ruff {pinned} and marimo {_marimo_version()} runs ruff {wanted}")
    hashes = re.findall(r"--hash=sha256:([0-9a-f]*)", RUFF_LOCK.read_text())
    if not hashes or any(len(h) != 64 for h in hashes):
        problems.append("ruff.lock must give a sha256 for every file of the release")
    return problems


def _third_party(pyodide_dir: Path) -> str:
    # The exact versions and where their source is (the licence review of 2026-12-06): MPL-2.0 asks that recipients of
    # an executable form be told how to obtain its source, and Apache-2.0 that they receive the licence.
    pyodide = json.loads(SOURCES.read_text())["pyodide"].lstrip("v")
    marimo = _marimo_version()
    lines = [
        "The Python walkthrough serves these third-party works from this folder.",
        "",
        f"Pyodide {pyodide} (pyodide.asm.*, python_stdlib.zip), https://pyodide.org, MPL-2.0 (https://www.mozilla.org/en-US/MPL/2.0/);",
        f"  its source: https://github.com/pyodide/pyodide/tree/{pyodide}. It includes CPython, under the PSF License.",
        f"The marimo front end (assets/), marimo {marimo}, https://marimo.io, Apache-2.0 (https://www.apache.org/licenses/LICENSE-2.0);",
        f"  its source: https://github.com/marimo-team/marimo/tree/{marimo}.",
        "",
        "Python packages, in pyodide/ as wheels, each with its licence text inside; a pure-Python wheel holds its own source,",
        "which is how an MPL-2.0 package among them (micropip) makes its source available:",
    ]
    for wheel in sorted(pyodide_dir.glob("*.whl")):
        with zipfile.ZipFile(wheel) as archive:
            metadata = next(n for n in archive.namelist() if n.endswith(".dist-info/METADATA"))
            fields = Parser().parsestr(archive.read(metadata).decode("utf8", "replace"), headersonly=True)
        licence = fields.get("License-Expression") or fields.get("License") or "; ".join(c for c in fields.get_all("Classifier", []) if c.startswith("License")) or "see the wheel"
        lines.append(f"  {fields['Name']} {fields['Version']}: {' '.join(licence.split())[:120]}")
    return "\n".join(lines) + "\n"


def build(out: Path, ruff_wheels: Path) -> int:
    problems = check()
    assert not problems, problems
    from marimo._export import local_modules  # the installed marimo, which is what will run

    pinned = _ruff_version()
    assert local_modules._RUFF_REQUIREMENT == f"ruff=={pinned}", (
        f"the installed marimo runs {local_modules._RUFF_REQUIREMENT} and ruff.lock pins ruff {pinned}")
    wheels = sorted(ruff_wheels.glob(f"ruff-{pinned}-*.whl"))
    assert wheels, f"no ruff {pinned} wheel in {ruff_wheels}: download it against walkthroughs/ruff.lock first"
    if out.exists():
        shutil.rmtree(out)
    # Offline, with the downloaded wheel as uv's only source: the export can then not fetch anything itself.
    env = {**os.environ, "UV_OFFLINE": "1", "UV_FIND_LINKS": str(ruff_wheels)}
    subprocess.run([sys.executable, "-m", "marimo", "export", "html-wasm", str(NOTEBOOK), "-o", str(out), "--mode", "run", "--show-code"],
                   check=True, env=env)
    (out / "CLAUDE.md").unlink(missing_ok=True)  # the export copies marimo's own development note
    pyodide = out / "pyodide"
    pyodide.mkdir()
    for name, entry in json.loads(SOURCES.read_text())["files"].items():
        content = _fetch(entry["url"])
        digest = hashlib.sha256(content).hexdigest()
        assert digest == entry["sha256"], f"{name}: sha256 {digest} is not the recorded {entry['sha256']}"
        (pyodide / name).write_bytes(content)
    shutil.copy(LOCK, pyodide / "pyodide-lock.json")
    index = out / "index.html"
    html = index.read_text()
    assert html.count("<marimo-wasm") == 1, "the export's root element has changed"
    index.write_text(html.replace("<marimo-wasm", '<marimo-wasm data-pyodide-index-url="pyodide/" data-pyodide-lockfile-url="pyodide/pyodide-lock.json"', 1))
    (out / "THIRD_PARTY.txt").write_text(_third_party(pyodide))
    total = sum(p.stat().st_size for p in out.rglob("*") if p.is_file())
    print(f"built {out}: {total / 1e6:.1f} MB")
    return 0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("out", nargs="?", type=Path)
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--refresh", action="store_true")
    ap.add_argument("--ruff-wheels", type=Path, help="the folder holding ruff's wheel, downloaded against walkthroughs/ruff.lock")
    args = ap.parse_args()
    if args.refresh:
        return refresh()
    if args.check:
        problems = check()
        for problem in problems:
            print(f"  FAIL {problem}")
        print("walkthrough record consistent" if not problems else "walkthrough record NOT consistent")
        return 1 if problems else 0
    if not args.out:
        ap.error("give an output folder, --check or --refresh")
    if not args.ruff_wheels:
        ap.error("give --ruff-wheels: the folder holding ruff's wheel, downloaded against walkthroughs/ruff.lock")
    return build(args.out, args.ruff_wheels)


if __name__ == "__main__":
    sys.exit(main())
