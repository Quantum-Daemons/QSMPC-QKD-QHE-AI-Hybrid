"""The regulatory clock's Australia and Singapore lanes, the ECCG's ACM v3 and the Commission's Quantum Act proposal say
whom they bind, and the ones that bind no one say so (Round 86, RG32, the owner's choice of 2026-12-06).

WHY THIS EXISTS

On 2026-12-06 the owner chose to add the rows that the week's primary-source check found for a buyer of post-quantum
work outside the jurisdictions the clock already had: ASD's Information Security Manual (December 2026), whose
controls ISM-0472, 0474, 0475, 0476, 1991 and 1995 say DH, ECDH, ECDSA, RSA, ML-KEM-768 and ML-DSA-65 will not be
approved beyond 2030 (each control reads "Updated: Dec-24", so they date from the December 2024 edition); the ECCG's
Agreed Cryptographic Mechanisms v3 (ENISA, 2026-12-03), recommendations for products submitted to EUCC certification
whose Note 62 says lattice-based KEMs "shall be combined with a classical cryptomechanism"; the Commission's Quantum Act
proposal COM(2026) 965 (2026-11-25), whose Art. 21 would restrict NIS2 public administrations' procurement to products
that support post-quantum cryptography and crypto-agility; and MAS's consultation P019-2026 (November 2026), a proposed
circular of supervisory expectations, not legally binding obligations. Each was read in a browser on 2026-12-06. This
file holds each new row to its instrument, its date, whom it binds and how firm it is.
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
        "eu-quantum-act-art-21": ("EU", "2026-11-25", "draft", "SOURCES.quantumAct", "no one", "COM(2026) 965"),
        "eu-acm-v3": ("EU", "2026-12-03", "advice", "SOURCES.eccgAcm", "no one directly", "Agreed Cryptographic Mechanisms v3"),
        "singapore-mas-plans": ("Singapore", "2027-12-31", "draft", "SOURCES.masP019", "not legally binding", "P019-2026"),
        "australia-ism-limits": ("Australia", "after 2030", "announced", "SOURCES.asdIsm", "not law", "Information Security Manual"),
        "singapore-mas-critical": ("Singapore", "2030-12-31", "draft", "SOURCES.masP019", "not legally binding", "P019-2026"),
        "singapore-mas-all": ("Singapore", "2034-12-31", "draft", "SOURCES.masP019", "not legally binding", "P019-2026"),
    }
    for rid, (lane, when, firmness, source, scope, instrument) in expect.items():
        assert rid in rows, f"no clock row {rid}"
        r = rows[rid]
        assert (r["lane"], r["when"], r["firmness"], r["changed"]) == (lane, when, firmness, "2026-12-06"), (rid, r)
        assert source in r["sources"] and scope in r["binds"] and instrument in r["instrument"], (rid, r)


def test_the_rows_say_what_their_sources_say_and_no_more() -> None:
    rows = _rows()
    ism = rows["australia-ism-limits"]["what"]
    # The ISM names its two reasons; the row keeps them apart and dates the controls.
    assert "DH, ECDH, ECDSA and RSA (for quantum computing)" in ism and "ML-KEM-768 and ML-DSA-65 (for interoperability and maintainability)" in ism
    assert "December 2024 edition" in ism and "will not be approved beyond 2030" in ism
    acm = rows["eu-acm-v3"]["what"]
    assert "lattice-based KEMs shall be combined" in acm and "ML-DSA should be" in acm and "hash-based signatures may stand alone" in acm
    qa = rows["eu-quantum-act-art-21"]["what"]
    assert qa.startswith("would require") and "six months after the act enters into force" in qa
    for rid in ("singapore-mas-plans", "singapore-mas-critical", "singapore-mas-all"):
        assert rows[rid]["firmness"] == "draft" and "consultation" in rows[rid]["binds"]
    assert "2027-06-30" in rows["singapore-mas-plans"]["what"] and "2029-12-31" in rows["singapore-mas-critical"]["what"]


def test_the_cbom_panel_notes_the_other_schedules_beside_its_ir_8547_reading() -> None:
    """The owner's choice of 2026-12-06: a note on this application's own ML-KEM-768 and ML-DSA-65 under Australia's ISM,
    beside the CBOM's IR 8547 table, which reads IR 8547 alone. Its links are the clock's own sources."""
    panel = (REPO / "web" / "src" / "components" / "CbomPanel.tsx").read_text(encoding="utf-8")
    note = panel[panel.index('data-testid="cbom-other-schedules"'):]
    note = note[:note.index("</p>")]
    assert "SOURCES.asdIsm.url" in note and "SOURCES.eccgAcm.url" in note
    flat = " ".join(note.split())
    for phrase in ("will not approve ML-KEM-768 or ML-DSA-65 beyond 2030", "ISM-1995 and ISM-1991", "this application&apos;s defaults",
                   "ML-KEM-1024 and ML-DSA-87 can be selected", "December 2024 edition", "shall be combined with a classical mechanism",
                   "the table reads IR 8547 alone", "neither is a finding about this code"):
        assert phrase in flat, phrase
