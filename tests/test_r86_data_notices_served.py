"""The page serves the notices of the third-party schemas and RFC code components it ships that are not npm packages.

WHY THIS EXISTS (Round 86, batch 35; the licence review of 2026-12-06)

The npm packages' notices are generated into /licenses/js-bundle.txt at build time, but two other third-party works reach
the visitor inside the page's JavaScript: the CycloneDX 1.7 schemas, which Ajv compiles into the Validations page's
schema check, and the known answers copied from RFC 9964 Appendix A.2 and RFC 9881 Appendix C, which the C2PA tool runs.
Their notices sat only in source comments, which minification drops, while Apache-2.0 asks that a copy of the licence go
with the work and the IETF Trust's Revised BSD License asks that a binary redistribution reproduce the notice in its
documentation. web/public/licenses/data-notices.txt serves them; this file holds it to its sources, so neither can
change without the other, and holds the npm notices' header to pointing at it.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
NOTICES = (REPO / "web" / "public" / "licenses" / "data-notices.txt").read_text(encoding="utf-8")


def _bsd(path: str, year: int) -> str:
    s = (REPO / path).read_text(encoding="utf-8")
    i = s.index(f" * Copyright (c) {year} IETF Trust")
    j = s.index("SUCH DAMAGE.", i) + len("SUCH DAMAGE.")
    return "\n".join(re.sub(r"^\s*\* ?", "", line) for line in s[i:j].split("\n")).strip()


def test_the_cyclonedx_schemas_licence_is_served_in_full() -> None:
    licence = (REPO / "schemas" / "cyclonedx" / "LICENSE").read_text(encoding="utf-8").rstrip("\n")
    assert licence.startswith("                                 Apache License") or "Apache License" in licence[:200]
    assert licence in NOTICES, "data-notices.txt must carry schemas/cyclonedx/LICENSE in full"
    assert "cdx17Validate.js" in NOTICES and "tag 1.7.2" in NOTICES


def test_each_rfc_code_components_notice_is_served_as_its_source_carries_it() -> None:
    for path, year in (("web/src/lib/c2pa/vectors/rfc9964AppendixA2.ts", 2026), ("web/src/lib/c2pa/vectors/rfc9881AppendixC.ts", 2025)):
        notice = _bsd(path, year)
        assert "Redistributions in binary form must reproduce the above copyright notice" in notice
        assert notice in NOTICES, f"data-notices.txt must carry {path}'s notice as the file does"


def test_the_npm_notices_point_to_it_and_both_are_ascii() -> None:
    vite = (REPO / "web" / "vite.config.ts").read_text(encoding="utf-8")
    assert "licenses/data-notices.txt" in vite
    assert all(ord(c) < 128 for c in NOTICES)
