"""The dependency floors the 2026-11-01 sweep raised stay raised, and the MCP server stays pinned.

WHY THIS EXISTS (Round 85)

A research sweep against post-August-2026 advisories found the full deployment's floors admitting
releases with published fixes after them: websockets below 17.4 (GHSA-6m5v-9gmr-5665, memory
exhaustion through continuation frames, reachable on `/api/ws`), pydantic below 2.14.2, the MCP
Python SDK below 2.2.0, python-multipart below 0.0.31, cryptography below 50.0.0, onnx below 1.23.0
and onnxruntime below 1.28.3. And `qsh.mcp.fs_interop` started the official filesystem server with
`npx -y` and no version, so it ran whatever npm's `latest` was: since 2.0.0 that declares Node 24 or
newer, and the API image's Debian Node is 20. The owner chose to apply every finding in this round.

A floor is one line in a requirements file, and nothing else notices when a later edit lowers it.

Round 86 (the owner's choice of 2026-12-02) raised cryptography's floor to 51.0.0, whose wheels carry OpenSSL
4.1.1, that day's security release; 50.0.2's carry 4.0.3. No advisory requires it yet.

WHAT IS ASSERTED

- Each floor, in each place it is declared (`requirements-*.txt` and the matching `pyproject.toml`
  extra).
- The filesystem server is started at an exact version.
- OpenFHE stays below 1.6, and the comment that says never 1.6.0 when the cap lifts is still there.
- The four noble packages are on one version set (post-quantum 0.8.0 and the 2.5.0 it depends on, from batch
  43 of Round 86), and the lockfile resolves each to a single copy.
- TypeScript's range starts at 5.7, which 0.8.0's release notes require (its outputs are typed
  `Uint8Array<ArrayBuffer>`).
- papaparse moves to 5.7.2, past GHSA-2m3w-6mh6-8j3w (range below 5.7.1); the only use here is
  `Papa.unparse` in `web/src/lib/export.ts`, not the parser the advisory needed.

On the base commit (6bb8657) every test here fails.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]

#: (package, minimum version, the files that must declare at least it)
FLOORS = [
    ("websockets", "17.4", ["requirements-api.txt", "pyproject.toml"]),
    ("pydantic", "2.14.2", ["requirements-api.txt", "pyproject.toml"]),
    ("python-multipart", "0.0.31", ["requirements-api.txt", "pyproject.toml"]),
    ("mcp", "2.2.0", ["requirements-ai.txt"]),
    ("onnx", "1.23.0", ["requirements-ai.txt", "pyproject.toml"]),
    ("onnxruntime", "1.28.3", ["requirements-ai.txt", "pyproject.toml"]),
    ("cryptography", "51.0.0", ["requirements-core.txt", "pyproject.toml"]),
]


def _version(v: str) -> tuple[int, ...]:
    return tuple(int(x) for x in re.findall(r"\d+", v)[:4])


def _declared(text: str, package: str) -> list[str]:
    """Every `package>=X` in a requirements file or a pyproject list, as X."""
    return re.findall(rf'(?<![\w.-]){re.escape(package)}(?:\[[^\]]*\])?>=([0-9][0-9.]*)', text)


@pytest.mark.parametrize("package,minimum,files", FLOORS, ids=[f[0] for f in FLOORS])
def test_the_floor_is_at_least_the_fixed_release(package: str, minimum: str, files: list[str]) -> None:
    for name in files:
        found = _declared((REPO / name).read_text(encoding="utf-8"), package)
        assert found, f"{name} does not declare a floor for {package}"
        for v in found:
            assert _version(v) >= _version(minimum), f"{name}: {package}>={v}, below {minimum}"


def test_the_filesystem_server_is_pinned_to_an_exact_version() -> None:
    from qsh.mcp import fs_interop

    assert re.fullmatch(r"@modelcontextprotocol/server-filesystem@\d+\.\d+\.\d+", fs_interop.FILESYSTEM_SERVER)
    src = (REPO / "src" / "qsh" / "mcp" / "fs_interop.py").read_text(encoding="utf-8")
    assert '"@modelcontextprotocol/server-filesystem"' not in src.split("FILESYSTEM_SERVER =")[1]


def test_openfhe_is_1_6_1_or_newer_and_never_1_6_0() -> None:
    """The cap below 1.6 is lifted (Round 86): the lower bound excludes 1.6.0, whose issue #1364 is this repository's
    bootstrap path, and the bootstrap path calls the 1.6 bindings' `CryptoContext.GetBootstrapDepth`, not the 1.5
    `FHECKKSRNS` class that 1.6 no longer exports (the AttributeError CI met on 2026-10-28)."""
    text = (REPO / "requirements-fhe.txt").read_text(encoding="utf-8")
    assert "openfhe>=1.6.1,<1.7" in text
    assert "NEVER 1.6.0" in text and "#1364" in text
    src = (REPO / "src" / "qsh" / "fhe" / "backends.py").read_text(encoding="utf-8")
    assert "ofhe.CryptoContext.GetBootstrapDepth(" in src and "ofhe.FHECKKSRNS." not in src


def test_the_noble_packages_move_together() -> None:
    pkg = json.loads((REPO / "web" / "package.json").read_text())["dependencies"]
    # 2026-12-11 (Round 86, batch 43): 0.8.0 depends on curves and hashes 2.5.0 exactly, and ciphers moves with them.
    assert pkg["@noble/post-quantum"] == "^0.8.0"
    assert pkg["@noble/curves"] == "^2.5.0" and pkg["@noble/hashes"] == "^2.5.0"
    assert pkg["@noble/ciphers"] == "~2.5.0"
    lock = json.loads((REPO / "web" / "package-lock.json").read_text())["packages"]
    for name in ("@noble/post-quantum", "@noble/curves", "@noble/hashes", "@noble/ciphers"):
        copies = sorted({v["version"] for k, v in lock.items() if k.endswith(f"node_modules/{name}")})
        assert len(copies) == 1, f"{name} resolves to {copies}: more than one copy is bundled"
    assert lock["node_modules/@noble/post-quantum"]["version"] == "0.8.0"


def test_typescript_is_new_enough_for_the_noble_types() -> None:
    # 2026-12-11 (Round 86, batch 43): @noble/post-quantum 0.8.0's release notes say "TypeScript 5.7+ is required".
    # The lock already resolved 5.9.3; the declared range admitted 5.6, which 0.8.0's typings do not support.
    # 2026-12-17 (Round 86, batch 45): the range moved to ^7.0.2, TypeScript's native compiler. The floor below is
    # what this test is for and has not changed - 7.x clears 5.7 - and `tsc -b --force` type-checks the @noble
    # imports with it, so the typings are exercised rather than assumed. The declared range is asserted exactly so
    # that a move back under the floor, or a silent widening, fails here.
    # 2026-12-22 (Round 86, batch 50): the owner chose TypeScript 7.1.2 (published 2026-12-17). The range is ^7.1.2;
    # `tsc -b --force` reports no error, a deliberately added type error is caught, and the exports are the same
    # (version, versionMajorMinor, and a default object with those two keys), so the Oxc port is untouched.
    dev = json.loads((REPO / "web" / "package.json").read_text())["devDependencies"]
    assert dev["typescript"] == "^7.1.2"
    lock = json.loads((REPO / "web" / "package-lock.json").read_text())["packages"]
    assert lock[""]["devDependencies"]["typescript"] == "^7.1.2"
    major, minor = (int(x) for x in lock["node_modules/typescript"]["version"].split(".")[:2])
    assert (major, minor) >= (5, 7)


def test_papaparse_is_at_or_above_the_advisory_fix() -> None:
    # GHSA-2m3w-6mh6-8j3w (published 2026-11-12, CVSS 7.5, CWE-407): papaparse below 5.7.1 scanned the
    # whole buffer repeatedly while parsing a delimiter-free quoted CSV, quadratic time (denial of service
    # in the Node event loop or a browser tab). Nothing here calls Papa.parse: the only use is
    # Papa.unparse in web/src/lib/export.ts, so the advisory was not reachable, but 5.5.4 sat in its
    # range. 5.7.1 (2026-11-11) fixed that parse path; 5.7.2 (2026-12-14) also makes malformed-quote
    # and duplicate-header handling linear. Dependabot PR #29 proposed 5.7.1; batch 50 takes 5.7.2.
    pkg = json.loads((REPO / "web" / "package.json").read_text())["dependencies"]
    assert pkg["papaparse"] == "^5.7.2"
    lock = json.loads((REPO / "web" / "package-lock.json").read_text())["packages"]
    assert lock[""]["dependencies"]["papaparse"] == "^5.7.2"
    assert lock["node_modules/papaparse"]["version"] == "5.7.2"
    uses = sorted(p.relative_to(REPO).as_posix() for p in (REPO / "web" / "src").rglob("*.ts*")
                  if p.is_file() and "papaparse" in p.read_text(encoding="utf-8"))
    assert uses == ["web/src/lib/export.ts"], uses
    src = (REPO / "web" / "src" / "lib" / "export.ts").read_text(encoding="utf-8")
    assert "Papa.unparse(" in src and "Papa.parse(" not in src
