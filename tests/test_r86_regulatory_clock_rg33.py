"""The regulatory clock's root-program P-256 dates, Singapore CSA's guidance, ASD's planning milestones and EO 14412's two
270-day items say whom they bind and how firm they are (Round 86, RG33, the owner's choice of 2026-12-19).

WHY THIS EXISTS

The fact-check of 2026-12-18 found dated items the clock had no row for, and on 2026-12-19 the owner chose four groups to
add. Each was read at its primary source on 2026-12-18 or 2026-12-19:

- Apple Root Program Policy v2.1 (effective 2026-12-10), section 1.7.1: from 2027-01-15 a CA owner MUST NOT sign a
  subscriber certificate or precertificate with an ECDSA P-256 key, and on 2027-03-15 Apple blocks every CA certificate
  in its program that has one; Microsoft's Trusted Root Program (2026-12-04) removes trust in P-256 roots in Windows on
  2027-02-23 and in Edge on 2027-03-15; Chrome (2026-12-03, updated 2026-12-11) intends to stop trusting P-256 CA keys in
  chains to its root store from 2027-03-15, leaving locally trusted private PKIs alone. One row on 2027-03-15 carries all
  three, so that labels weeks apart do not crowd the Companies lane.
- Singapore's CSA (2026-10-14): CII systems "should be completed by 2031", and other organisations exposed to the quantum
  threat are encouraged to complete by 2035.
- ASD's "Planning for post-quantum cryptography" (last reviewed 2025-09-22): a refined plan by the end of 2026, the
  transition commenced by the end of 2028, completed by the end of 2030.
- EO 14412 sections 5(d) and 6(d), each "within 270 days", about 2027-03-19: CISA's public guidance on the minimum elements
  of a cryptographic bill of materials, and a proposed FAR rule for contractor vulnerability disclosure programs. One row.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CLOCK = (REPO / "web" / "src" / "lib" / "regulatoryClock.ts").read_text(encoding="utf-8")

ROW = re.compile(r'\{ id: "(?P<id>[a-z0-9-]+)", changed: "(?P<changed>[0-9-]+)", lane: "(?P<lane>[^"]+)", short: "(?P<short>[^"]+)", when: "(?P<when>[^"]+)", t: (?P<t>[0-9.]+), '
                 r'instrument: "(?P<instrument>[^"]+)",\s*binds: "(?P<binds>[^"]+)",\s*what: "(?P<what>(?:[^"\\]|\\.)+)", '
                 r'firmness: "(?P<firmness>[a-z ]+)", sources: \[(?P<sources>[^\]]+)\] \},', re.S)


def _rows() -> dict[str, dict]:
    return {m["id"]: m.groupdict() for m in ROW.finditer(CLOCK)}


def test_each_new_row_has_its_instrument_scope_firmness_and_source() -> None:
    rows = _rows()
    expect = {
        "australia-asd-plan": ("Australia", "end of 2026", "advice", "SOURCES.asdPlanning", "ASD's advice", "Planning for post-quantum cryptography"),
        "companies-p256-ca-2027": ("Companies", "2027-03-15", "announced", "SOURCES.appleRoot", "root programs", "Apple Root Program Policy v2.1"),
        "us-federal-eo14412-270-days": ("US federal", "~2027-03-19", "ordered", "SOURCES.eo14412", "FAR Council", "EO 14412, sec. 5(d) and sec. 6(d)"),
        "australia-asd-start": ("Australia", "end of 2028", "advice", "SOURCES.asdPlanning", "ASD's advice", "Planning for post-quantum cryptography"),
        "australia-asd-done": ("Australia", "end of 2030", "advice", "SOURCES.asdPlanning", "ASD's advice", "Planning for post-quantum cryptography"),
        "singapore-csa-cii": ("Singapore", "2031", "target", "SOURCES.csaSg", "Critical Information Infrastructure", "CSA's quantum-safe migration guidance"),
        "singapore-csa-all": ("Singapore", "2035", "target", "SOURCES.csaSg", "encouraged", "CSA's quantum-safe migration guidance"),
    }
    for rid, (lane, when, firmness, source, scope, instrument) in expect.items():
        assert rid in rows, f"no clock row {rid}"
        r = rows[rid]
        assert (r["lane"], r["when"], r["firmness"], r["changed"]) == (lane, when, firmness, "2026-12-19"), (rid, r)
        assert source in r["sources"] and scope in r["binds"] and instrument in r["instrument"], (rid, r)


def test_the_rows_say_what_their_sources_say_and_no_more() -> None:
    rows = _rows()
    p256 = rows["companies-p256-ca-2027"]
    for s in ("SOURCES.appleRoot", "SOURCES.microsoftRoot", "SOURCES.chromeP256"):
        assert s in p256["sources"], s
    for phrase in ("from 2027-01-15", "Windows on 2027-02-23", "in Edge on this date", "Chrome intends"):
        assert phrase in p256["what"], phrase
    assert "locally trusted private PKIs" in p256["binds"]
    eo = rows["us-federal-eo14412-270-days"]["what"]
    assert "minimum elements of a cryptographic bill of materials (5(d))" in eo and "vulnerability disclosure programs" in eo and "(6(d))" in eo
    assert "commenced, starting with critical systems and data" in rows["australia-asd-start"]["what"]
    assert "MAS's draft circular sets its own date" in rows["singapore-csa-cii"]["binds"]


def test_the_rows_keep_time_order_so_the_labels_alternate() -> None:
    ts = [float(m["t"]) for m in ROW.finditer(CLOCK)]
    assert ts == sorted(ts), "a row left time order"
