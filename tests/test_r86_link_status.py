"""The post-deploy link check asks a link again with GET when HEAD answers 404 or 410.

WHY THIS EXISTS (Round 86, 2026-12-11)

The link check after the #23 deploy listed the DOI of NIST IR 8547 as dead. The DOI redirects to the report's PDF on
a NIST server, which answers HEAD with 404 and GET with 200, whatever the user agent (checked with curl both ways). The
check asked GET only after a 400, 403, 405, 406, 429 or 501, so a live primary source was listed dead. Here
`web/scripts/link_status.mjs`, the function the check now imports, asks a local server that answers the same way, and
one that answers 404 to both, which must still read as dead. A server that never ends a GET's body checks that the
status is read without reading the file: the client must hang up as soon as it has the status, while the process that
asked is still running, not when the process ends.
"""

from __future__ import annotations

import os
import shutil
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
MODULE = REPO / "web" / "scripts" / "link_status.mjs"
GETS: list[str] = []
HUNG_UP: list[float] = []


class _Handler(BaseHTTPRequestHandler):
    """HEAD and GET answers per path, as the servers the check meets give them."""

    def log_message(self, *args: object) -> None:  # keep the test's output quiet
        pass

    def _answer(self, code: int, body: bytes = b"") -> None:
        self.send_response(code)
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        if self.command == "GET" and body:
            self.wfile.write(body)

    def do_HEAD(self) -> None:  # noqa: N802 (the stdlib's name)
        codes = {"/head-404-get-200": 404, "/head-410-get-200": 410, "/both-404": 404, "/head-200": 200,
                 "/endless": 404}
        self._answer(codes.get(self.path, 500))

    def do_GET(self) -> None:  # noqa: N802
        GETS.append(self.path)
        if self.path == "/endless":
            self.send_response(200)
            self.end_headers()
            chunk = b"x" * 65536
            deadline = time.monotonic() + 60
            try:
                while time.monotonic() < deadline:
                    self.wfile.write(chunk)
                    time.sleep(0.01)
            except OSError:
                HUNG_UP.append(time.monotonic())  # the client went away
            return
        codes = {"/head-404-get-200": 200, "/head-410-get-200": 200, "/both-404": 404, "/head-200": 200}
        self._answer(codes.get(self.path, 500), b"ok")


@pytest.fixture(scope="module")
def base() -> str:
    if shutil.which("node") is None:
        msg = "node absent, so the link-status check cannot run. This is a SKIP, not a pass."
        if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    server = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    server.daemon_threads = True
    threading.Thread(target=server.serve_forever, daemon=True).start()
    yield f"http://127.0.0.1:{server.server_address[1]}"
    server.shutdown()


def _status(base: str, path: str, timeout: float = 30, linger_ms: int = 0) -> str:
    script = (f"import {{ linkStatus }} from {str(MODULE)!r};"
              f"console.log(String(await linkStatus({base + path!r}, {{ timeoutMs: 10000 }})));"
              f"await new Promise((r) => setTimeout(r, {linger_ms}));")
    r = subprocess.run(["node", "--input-type=module", "-e", script], capture_output=True, text=True,
                       timeout=timeout)
    assert r.returncode == 0, r.stderr
    return r.stdout.strip()


@pytest.mark.parametrize("path", ["/head-404-get-200", "/head-410-get-200"])
def test_a_404_or_410_to_head_is_asked_again_with_get(base: str, path: str) -> None:
    GETS.clear()
    assert _status(base, path) == "200"
    assert GETS == [path]


def test_a_404_to_both_still_reads_as_dead(base: str) -> None:
    GETS.clear()
    assert _status(base, "/both-404") == "404"
    assert GETS == ["/both-404"]


def test_a_head_that_answers_is_not_asked_again(base: str) -> None:
    GETS.clear()
    assert _status(base, "/head-200") == "200"
    assert GETS == []


def test_the_get_reads_the_status_not_the_file(base: str) -> None:
    """The asking process stays up three seconds after it has the status; the server must see the client hang up well
    before that process ends. Without the cancel the connection stays open, paused, until the process exits."""
    HUNG_UP.clear()
    assert _status(base, "/endless", timeout=30, linger_ms=3000) == "200"
    ended = time.monotonic()
    deadline = ended + 5
    while not HUNG_UP and time.monotonic() < deadline:
        time.sleep(0.05)
    assert HUNG_UP, "the server never saw the client go away"
    assert HUNG_UP[0] < ended - 1.5, "the GET's body was left open, not cancelled, until the process ended"


def test_the_check_asks_through_the_module() -> None:
    links = (REPO / "web" / "scripts" / "check_links.mjs").read_text(encoding="utf-8")
    assert 'import { linkStatus } from "./link_status.mjs";' in links
    assert "const status = (url) => linkStatus(url);" in links
    assert "fetch(" not in links.split("// Ask each link, four at a time.")[1], "the check asks links only via the module"
