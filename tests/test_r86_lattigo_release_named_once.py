"""The Lattigo release the pages, the CBOM and the build name is the one wasm/qsh-fedthresh/go.mod pins (2026-12-12).

Lattigo v6.3.0 (2026-12-11) moved the pin from v6.2.0, and eighteen places in the pages, the CBOM and its source, the
image's build and two docs named the release by hand with nothing holding them to go.mod. Dated records keep the release
they were written under and are not read here: docs/measurements, the registers, the research sweep, and
DATA_LICENSES.md's entry, which the FHE.org poster's freeze lets only grow until the notice. The HE parameter-set check
names no release at all, so a later bump leaves its record alone.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
GO_MOD = REPO / "wasm" / "qsh-fedthresh" / "go.mod"
NAMED = re.compile(r"Lattigo v(\d+\.\d+\.\d+)")


def current_files() -> list[Path]:
    return [REPO / "docker" / "Dockerfile.web", REPO / "docs" / "architecture.md", REPO / "docs" / "development.md",
            REPO / "web" / "public" / "cbom" / "qsh.cdx.json", *sorted((REPO / "web" / "src").rglob("*.ts")),
            *sorted((REPO / "web" / "src").rglob("*.tsx")), *sorted((REPO / "src" / "qsh").rglob("*.py")),
            *sorted((REPO / "scripts").glob("*.py"))]


def pinned() -> str:
    m = re.search(r"github\.com/tuneinsight/lattigo/v6 v(\d+\.\d+\.\d+)", GO_MOD.read_text(encoding="utf-8"))
    assert m, "wasm/qsh-fedthresh/go.mod no longer requires github.com/tuneinsight/lattigo/v6"
    return m.group(1)


def mentions(paths: list[Path]) -> dict[str, list[str]]:
    seen: dict[str, list[str]] = {}
    for path in paths:
        for v in NAMED.findall(path.read_text(encoding="utf-8")):
            seen.setdefault(v, []).append(path.name)
    return seen


def test_every_current_mention_names_the_pinned_release() -> None:
    want = pinned()
    seen = mentions(current_files())
    assert set(seen) <= {want}, {v: p for v, p in seen.items() if v != want}
    # The places this guards are still there to guard (eighteen on 2026-12-12).
    assert len(seen.get(want, [])) >= 15, seen


def test_the_he_parameter_check_names_no_release() -> None:
    assert not NAMED.search((REPO / "scripts" / "check_he_parameter_sets.py").read_text(encoding="utf-8"))


def test_a_stale_mention_is_caught(tmp_path: Path) -> None:
    stale = tmp_path / "card.tsx"
    stale.write_text("loads a module of about 13 MB (Lattigo v6.2.0, Apache-2.0)", encoding="utf-8")
    seen = mentions([stale])
    assert set(seen) == {"6.2.0"} and set(seen) - {pinned()}
