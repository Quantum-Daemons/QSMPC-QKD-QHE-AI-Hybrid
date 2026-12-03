"""The layout scan's Models-panel tabs are titles the pages print (Round 86, 2026-12-03).

`web/scripts/check_text_overlap.mjs` opens each model's tab in the Models panel by its title and measures the panel. Its
titles are typed out, so when batch 23 renamed finance's linear student from "CKKS student" to "Linear student (replaced)"
the scan found no such tab and failed the full gate after an hour and a half. This holds every title in the scan's list to
a title the source prints: a short name in `web/src/lib/modelNames.ts`, or a tab title written in `ModelPanel.tsx` (the IBM
tab, which groups IBM's two models). A rename now fails here, in a second.
"""

from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
SCAN = (WEB / "scripts" / "check_text_overlap.mjs").read_text(encoding="utf-8")
NAMES = (WEB / "src" / "lib" / "modelNames.ts").read_text(encoding="utf-8")
PANEL = (WEB / "src" / "components" / "ModelPanel.tsx").read_text(encoding="utf-8")


def _scan_tabs_by_page() -> dict[str, list[str]]:
    block = SCAN[SCAN.index('...[["finance_aml"'):SCAN.index(".flatMap(([uc, tabs])")]
    return {uc: re.findall(r'"([^"]+)"', tabs) for uc, tabs in re.findall(r'\["([a-z_]+)", \[([^\]]*)\]\]', block)}


def _scan_tabs() -> list[str]:
    return [t for tabs in _scan_tabs_by_page().values() for t in tabs]


def test_every_tab_the_scan_opens_is_a_title_its_own_page_prints() -> None:
    """Per page: a tab the scan opens on finance must be one of finance's models' short names (or the IBM tab), so a title
    that is still valid on another page (medical's and telecom's "CKKS student") cannot stand in for a renamed one."""
    short = re.findall(r'"([a-z_]+)\.[a-z0-9_]+": "([^"]+)"', NAMES)
    panel = set(re.findall(r'title: "([^"]+)"', PANEL))
    pages = _scan_tabs_by_page()
    assert len(pages) >= 5 and sum(map(len, pages.values())) >= 15, pages
    for uc, tabs in pages.items():
        own = {title for usecase, title in short if usecase == uc} | panel
        missing = [t for t in tabs if t not in own]
        assert not missing, f"the layout scan opens tabs on {uc} that its models are not titled: {missing}"


def test_the_scan_names_finance_s_replaced_student_by_its_new_title() -> None:
    assert "Linear student (replaced)" in _scan_tabs_by_page()["finance_aml"]
