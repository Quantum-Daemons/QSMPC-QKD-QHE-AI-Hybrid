"""node-seal 7.1.0 ships Microsoft SEAL 4.7.3, past upstream's 4.4.0 security update (Round 86, batch 36).

HISTORY. Until batch 36 this file was a drift gate on node-seal 7.0.0, which ships SEAL 4.1.2, behind the release
upstream opened with "Major security update" (4.4.0, 2026-07-25). It asked to be deleted, not left asserting a resolved
problem, once node-seal caught up. node-seal 7.1.0 (2026-12-05) did: its README reads "powered by Microsoft SEAL
4.7.3", upstream's newest (2026-11-28, read on 2026-11-29). So its test of the gap is gone with the gap.

WHAT IS STILL GATED. A bump has to be read before it is taken, because a caret range would install a different SEAL
with no change anywhere in this repository. So the declared range and the locked version are pinned here, and the
installed package's README has to name the SEAL the documents name. `scripts/audit_deps.sh seal`, run daily by the
audit workflow, fails once npm's newest node-seal is not the locked one; this file fails once the lock moves.
"""

from __future__ import annotations

import json
import os
import re
from pathlib import Path

import pytest

_WEB = Path(__file__).resolve().parents[1] / "web"
_PKG = _WEB / "package.json"

#: The state the documents describe. Changing any value must be a deliberate act that re-reads them.
_DECLARED_RANGE = "^7.1.0"
_LOCKED = "7.1.0"
_BUNDLED_SEAL = "4.7.3"


def test_the_declared_node_seal_range_has_not_moved_silently() -> None:
    """If this fails, node-seal was bumped: re-read which SEAL the new version carries."""
    declared = (json.loads(_PKG.read_text(encoding="utf-8")).get("dependencies") or {}).get("node-seal")
    assert declared == _DECLARED_RANGE, (
        f"web/package.json declares node-seal {declared!r}, the documents describe {_DECLARED_RANGE!r}: read the new "
        f"package's README for the SEAL it carries, rerun web/scripts/check_ckks_real_encoding.mjs, and update "
        f"docs/development.md and docs/threat-model.md before these constants")


def test_the_lock_holds_the_version_the_documents_name() -> None:
    lock = json.loads((_WEB / "package-lock.json").read_text(encoding="utf-8"))
    entry = (lock.get("packages") or {}).get("node_modules/node-seal")
    assert entry, "node-seal absent from the lockfile"
    assert entry["version"] == _LOCKED, entry["version"]
    for doc in ("docs/development.md", "docs/threat-model.md"):
        text = (_WEB.parent / doc).read_text(encoding="utf-8")
        assert f"node-seal` {_LOCKED}" in text or f"node-seal {_LOCKED}" in text, f"{doc} no longer names node-seal {_LOCKED}"


def test_the_installed_package_carries_the_seal_the_documents_name() -> None:
    readme = _WEB / "node_modules" / "node-seal" / "README.md"
    if not readme.exists():
        msg = "web/node_modules/node-seal is absent; run `npm ci` in web/. This is a SKIP, not a pass."
        if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    named = re.findall(r"Microsoft SEAL\s+\*\*(\d+\.\d+\.\d+)\*\*", readme.read_text(encoding="utf-8"))
    assert named == [_BUNDLED_SEAL], f"node-seal's README names SEAL {named}, the documents {_BUNDLED_SEAL}"
    assert f"SEAL {_BUNDLED_SEAL}" in (_WEB.parent / "docs" / "threat-model.md").read_text(encoding="utf-8")
