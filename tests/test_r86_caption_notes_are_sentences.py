"""The private-inference caption's two notes are sentences (Round 86, batch 29).

`VerificationChart` prints a producer's `workNote` and `arithmeticNote` between sentences of its own. The square
network's producers (finance and the other tabular pages) wrote both as fragments, so the deployed finance page read
"... under A2 (N = 8,192) None of these 8192 rows ..." and "... reported 98.67%). a plaintext-weight product, ...
decrypted in between Neither figure ranks the other." (the content review of 2026-12-04). Held here: every producer
begins each note with a capital letter, and the caption ends each with a full stop if its producer did not.
"""

from __future__ import annotations

import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SRC = REPO / "web" / "src"
NOTE = re.compile(r"\b(workNote|arithmeticNote):\s*([\"`'])(.{0,40})")


def _notes() -> list[tuple[str, str, str]]:
    found = []
    for f in sorted(SRC.rglob("*.ts*")):
        for m in NOTE.finditer(f.read_text()):
            found.append((f.relative_to(REPO).as_posix(), m.group(1), m.group(3)))
    return found


def test_every_producer_begins_each_note_with_a_capital() -> None:
    notes = _notes()
    assert len([n for n in notes if n[1] == "workNote"]) >= 4, notes
    bad = [n for n in notes if not n[2][:1].isupper()]
    assert not bad, f"a note that does not begin a sentence: {bad}"


def test_the_caption_ends_each_note_as_a_sentence() -> None:
    chart = (SRC / "components" / "VerificationChart.tsx").read_text()
    assert "<>{sentence(plot.workNote)}</>" in chart
    assert "<>{sentence(plot.arithmeticNote)}</>" in chart
