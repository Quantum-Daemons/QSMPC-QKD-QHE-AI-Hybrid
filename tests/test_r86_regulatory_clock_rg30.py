"""The regulatory clock's UK, Canada, Japan and G7 lanes, the EU's proposed NIS2 amendment and NSA's advisory say whom
they bind, and the ones that bind no one say so (Round 86, RG30, the owner's choice of 2026-12-03).

WHY THIS EXISTS

The clock carried the US, the EU and NIST. On 2026-12-03 the owner chose to add the other jurisdictions a buyer of
post-quantum work meets, and the three items of that week, as dated rows with their sources only: NSA's advisory
(CSA PP-26-4956, 2026-12-02), the UK NCSC's statement of the same day (highest-priority actions by 2031-01-01) and
the Commission's proposal COM(2026) 13. Each was read in a browser at its primary source on 2026-12-03. A clock row is
only as good as its scope, so this file holds each new row to its instrument, its date, whom it binds and how firm it
is, and holds a proposal, a statement that calls itself non-authoritative and an advisory to "binds no one".
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLOCK = (REPO / "web" / "src" / "lib" / "regulatoryClock.ts").read_text(encoding="utf-8")
VIEW = (REPO / "web" / "src" / "components" / "RegulatoryClock.tsx").read_text(encoding="utf-8")

ROW = re.compile(r'\{ id: "(?P<id>[a-z0-9-]+)", changed: "(?P<changed>[0-9-]+)", lane: "(?P<lane>[^"]+)", short: "(?P<short>[^"]+)", when: "(?P<when>[^"]+)", t: (?P<t>[0-9.]+), '
                 r'instrument: "(?P<instrument>[^"]+)",\s*binds: "(?P<binds>[^"]+)",\s*what: "(?P<what>(?:[^"\\]|\\.)+)", '
                 r'firmness: "(?P<firmness>[a-z ]+)", sources: \[(?P<sources>[^\]]+)\] \},', re.S)


def _rows() -> dict[tuple[str, str], dict]:
    return {(m["lane"], m["when"]): m.groupdict() for m in ROW.finditer(CLOCK)}


def test_the_new_lanes_are_drawn_between_the_eu_and_the_companies() -> None:
    lanes = re.search(r"const LANES: Lane\[\] = \[([^\]]+)\];", VIEW)[1]
    # RG31 (2026-12-06) added Australia and Singapore beside them (tests/test_r86_regulatory_clock_rg31.py).
    assert [x.strip().strip('"') for x in lanes.split(",")] == [
        "NIST", "US federal", "US NSS", "EU", "UK", "Canada", "Australia", "Japan", "Singapore", "G7", "Companies"]
    assert 'advice: "var(--quantum)"' in VIEW and 'r.firmness === "advice"' in VIEW and "advice that binds no one" in VIEW


def test_each_new_row_has_its_instrument_scope_firmness_and_source() -> None:
    rows = _rows()
    expect = {
        ("EU", "2026-01-20"): ("draft", "SOURCES.com202613", "no one"),
        ("Canada", "2026-04-01"): ("in force", "SOURCES.tbsSpin", "Policy on Government Security"),
        ("US NSS", "2026-12-02"): ("advice", "SOURCES.nsaAdvisory", "no one"),
        ("Canada", "2028-04-01"): ("requirement", "SOURCES.tbsSpin", "Protected B"),
        ("UK", "2028"): ("target", "SOURCES.ncscTimelines", "not law"),
        ("UK", "by 2031-01-01"): ("target", "SOURCES.ncscStatement", "not law"),
        ("G7", "2030-2032"): ("target", "SOURCES.g7ceg", "no one"),
        ("Canada", "2031-12-31"): ("requirement", "SOURCES.cccsRoadmap", "Protected B"),
        ("UK", "2035"): ("target", "SOURCES.ncscTimelines", "not law"),
        ("Japan", "2035"): ("target", "SOURCES.japanInterim", "interim summary"),
        ("G7", "2035"): ("target", "SOURCES.g7ceg", "non-authoritative"),
        ("Canada", "2035-12-31"): ("requirement", "SOURCES.tbsSpin", "Protected B"),
    }
    for key, (firmness, source, scope) in expect.items():
        assert key in rows, f"no clock row {key}"
        r = rows[key]
        assert r["firmness"] == firmness, (key, r["firmness"])
        assert source in r["sources"], (key, r["sources"])
        assert scope in r["binds"], (key, r["binds"])


def test_the_week_of_2026_12_02_is_dates_and_sources_only() -> None:
    rows = _rows()
    nsa = rows[("US NSS", "2026-12-02")]
    assert "PP-26-4956" in nsa["instrument"] and "EO 14412" in nsa["what"]
    uk = rows[("UK", "by 2031-01-01")]
    assert "statement of 2026-12-02" in uk["instrument"]
    eu = rows[("EU", "2026-01-20")]
    assert "COM(2026) 13" in eu["instrument"] and "proposal" in eu["binds"] and "would add Art. 7(2)(k)" in eu["what"]
    for r in rows.values():
        for word in ("broken", "breaks", "cracked", "compliant", "urgent"):
            assert word not in r["what"].lower(), (r["lane"], r["when"], word)


def test_the_new_sources_are_the_pages_read_on_2026_12_03() -> None:
    for key, url in (
        ("com202613", "https://eur-lex.europa.eu/legal-content/EN/TXT/?uri=CELEX:52026PC0013"),
        ("nsaAdvisory", "https://media.defense.gov/2026/Dec/01/2004039413/-1/-1/0/CSA_Immediate_Actions_Push_Toward_PQC.PDF"),
        ("ncscTimelines", "https://www.ncsc.gov.uk/guidance/pqc-migration-timelines"),
        ("ncscStatement", "https://www.ncsc.gov.uk/news/ncsc-advises-urgent-action-on-migration-to-post-quantum-cryptography"),
        ("tbsSpin", "https://www.canada.ca/en/government/system/digital-government/policies-standards/spin/migrating-government-canada-post-quantum-cryptography.html"),
        ("cccsRoadmap", "https://www.cyber.gc.ca/en/guidance/roadmap-migration-post-quantum-cryptography-government-canada-itsm40001"),
        ("japanInterim", "https://www.cas.go.jp/jp/seisaku/pqc/pdf/report_202511.pdf"),
        ("g7ceg", "https://home.treasury.gov/system/files/136/G7-CEG-Quantum-Roadmap.pdf"),
    ):
        assert f'{key}: {{ label: "' in CLOCK and f'url: "{url}"' in CLOCK, key
    assert "each read in a browser at its primary source on 2026-12-03" in CLOCK
