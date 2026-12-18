"""The layout scan bounds every DevTools call, and a view that stops answering is a finding that names it.

WHY THIS EXISTS (Round 86, batch 46, 2026-12-18)

The gate runs `web/scripts/check_text_overlap.mjs` twice at once, in this machine's font and in DejaVu Sans. On
2026-12-18 the system-font scan printed its font, never finished its first view and printed nothing more, until the
gate's `timeout 1500` ended it 25 minutes later; the DejaVu scan beside it measured all 34 views of the same build at
the same time. Every wait in a view is a DevTools call, and a call had no limit: a page whose main thread never yields,
or a renderer that dies, left the scan silent, with no word of which view or which call.

Each call now has `CDP_CALL_S` seconds (240 by default, far above any real call), a dropped connection fails the
waiting calls at once, and the first unanswered call ends the scan as a finding that names the view and the call,
after what it has already measured. Checked against Chrome on 2026-12-18: a local page that loops forever 300 ms after
loading, scanned with `CDP_CALL_S=10`, printed "FAIL /" and "no answer to Runtime.evaluate in 10 s; the scan stops
here" and exited 1, where before the change it printed its font line and nothing else; the overview page scanned the
same way passed as before.

A behavioural test would need a fake DevTools WebSocket server that also gets past the debugging-port guard, which
refuses any port that answers; so, as `tests/test_r86_react_bundling_checks_exit.py` does for its rule, this reads
the script.
"""

from __future__ import annotations

import re
from pathlib import Path

SCAN = (Path(__file__).resolve().parents[1] / "web" / "scripts" / "check_text_overlap.mjs").read_text(encoding="utf-8")


def _send() -> str:
    m = re.search(r"const send = \(method, params = \{\}\) => new Promise\(\(ok, bad\) => \{(.*?)\n      \}\);", SCAN, re.S)
    assert m, "the scan's DevTools `send` changed shape; read it again before trusting this test"
    return m.group(1)


def test_every_call_has_a_limit() -> None:
    assert re.search(r"const CALL_S = Number\(process\.env\.CDP_CALL_S \?\? (\d+)\);", SCAN), "no per-call limit"
    body = _send()
    assert "setTimeout(" in body and "no answer to ${method} in ${CALL_S} s" in body, (
        "a DevTools call can wait forever again: `send` sets no timer that rejects")
    assert "clearTimeout(timer)" in body, "an answered call must clear its timer"


def test_a_dropped_connection_fails_the_waiting_calls() -> None:
    assert re.search(r"ws\.onclose = \(\) => \{ for \(const w of pending\.values\(\)\) w\.bad\(", SCAN), (
        "a browser that dies leaves its waiting calls to run out their timers instead of failing at once")


def test_a_stuck_view_is_a_finding_that_names_it() -> None:
    loop = SCAN[SCAN.index("  for (const page of PAGES) {"):]
    loop = loop[:loop.index("\n  }\n")]
    assert "try { found = await check(s, page); }" in loop, "a call that fails inside a view escapes the page loop"
    assert "failures++" in loop and "the scan stops here" in loop and "break;" in loop, (
        "an unanswered call must count as a finding, say where the scan stopped, and stop it")
