"""The four web scripts that start a headless Chrome refuse a debugging port that already answers, and take
their browser down when a signal stops them.

WHY THIS EXISTS (Round 86, batch 46, 2026-12-18)

check_text_overlap.mjs, check_csp.mjs, live_walk.mjs and check_links.mjs each start Chrome on a fixed debugging
port and attach to whatever answers on 127.0.0.1 there. On 2026-12-18 that attached two runs to other runs'
browsers, and neither failed:

- a 320 x 800 layout scan's Chrome had outlived its scan by ten hours on port 9355, the port of the gate's first
  layout scan, because `timeout` ended node with SIGTERM and node's default for SIGTERM exits without running the
  script's `finally`, which is where the browser was stopped. A later run had opened localhost:4199/validations
  in it;
- a live walk on its default port, 9358, was started while the gate's DejaVu layout scan held that port. Its own
  Chrome came up on [::1], the walk attached to the scan's browser on 127.0.0.1, and it hung when the gate was
  stopped and the scan's browser went with it.

`web/scripts/debugging_port.mjs` is the fix the four share. Here a local server stands in for the stray browser:
it answers like one, and must see one probe and nothing that opens or drives a page. A `sleep` stands in for the
spawned Chrome, and must not outlive a script stopped with SIGTERM, the signal `timeout` sends.
"""

from __future__ import annotations

import json
import os
import shutil
import signal
import socket
import subprocess
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
SCRIPTS = ("check_text_overlap", "check_csp", "live_walk", "check_links")
# Each script's base-URL argument (and the layout scan's window size). Nothing is ever fetched from it: the port
# guard runs before Chrome starts, and the signal test stops the script while it waits for Chrome's endpoint.
ARGS = {"check_text_overlap": ["http://127.0.0.1:9/", "320", "800"]}
BASE = ["http://127.0.0.1:9/"]

pytestmark = pytest.mark.skipif(shutil.which("node") is None, reason="node is not installed")


def _free_port() -> int:
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        return s.getsockname()[1]


class _StrayBrowser:
    """An HTTP server on 127.0.0.1 that answers the DevTools endpoints the scripts read, and records every request."""

    def __init__(self) -> None:
        requests: list[tuple[str, str]] = []

        class Handler(BaseHTTPRequestHandler):
            def _answer(self) -> None:
                requests.append((self.command, self.path))
                port = self.server.server_address[1]
                body = json.dumps({"Browser": "HeadlessChrome/0 (a stray one)", "type": "page", "id": "x",
                                   "webSocketDebuggerUrl": f"ws://127.0.0.1:{port}/devtools/browser/x"}).encode()
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            do_GET = do_PUT = do_POST = _answer

            def log_message(self, *_: object) -> None:
                pass

        self.requests = requests
        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_address[1]
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def close(self) -> None:
        self.server.shutdown()
        self.server.server_close()


@pytest.mark.parametrize("script", SCRIPTS)
def test_a_busy_debugging_port_is_refused_before_anything_drives_it(script: str, tmp_path: Path) -> None:
    stray = _StrayBrowser()
    try:
        env = {**os.environ, "CDP_PORT": str(stray.port), "CHROME": "/bin/true", "TMPDIR": str(tmp_path)}
        r = subprocess.run(["node", f"scripts/{script}.mjs", *ARGS.get(script, BASE)], cwd=WEB, env=env,
                           capture_output=True, text=True, timeout=60, check=False)
    finally:
        stray.close()
    assert r.returncode == 2, f"{script} did not refuse port {stray.port} (exit {r.returncode}): {r.stderr[-600:]}"
    assert f"already answers on debugging port {stray.port}" in r.stderr, r.stderr[-600:]
    # The probe, once, and nothing after it: no page opened (PUT /json/new), no tab listed, no second look that a
    # connect loop would make.
    assert stray.requests == [("GET", "/json/version")], f"{script} reached the stray browser: {stray.requests}"
    assert not list(tmp_path.glob("qsh-*")), f"{script} made a browser profile before refusing"


@pytest.mark.parametrize("script", SCRIPTS)
def test_a_script_stopped_by_sigterm_takes_its_browser_with_it(script: str, tmp_path: Path) -> None:
    pid_file = tmp_path / "browser.pid"
    browser = tmp_path / "browser"
    # The stand-in records its pid and waits, as a Chrome with no page to load would; exec keeps the pid the same.
    browser.write_text(f"#!/bin/sh\necho $$ > '{pid_file}'\nexec sleep 600\n")
    browser.chmod(0o755)
    env = {**os.environ, "CDP_PORT": str(_free_port()), "CHROME": str(browser), "TMPDIR": str(tmp_path)}
    proc = subprocess.Popen(["node", f"scripts/{script}.mjs", *ARGS.get(script, BASE)], cwd=WEB, env=env,
                            stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
    pid = None
    try:
        for _ in range(200):                     # the script is now waiting for an endpoint that never comes up
            if pid_file.exists() and pid_file.read_text().strip():
                pid = int(pid_file.read_text())
                break
            time.sleep(0.05)
        assert pid, f"{script} never started its browser: {proc.stderr.read()[-600:] if proc.poll() is not None else ''}"
        proc.send_signal(signal.SIGTERM)
        code = proc.wait(timeout=20)
        assert code == 128 + signal.SIGTERM, f"{script} exited {code} on SIGTERM, not 143 (the browser handler did not run)"
        for _ in range(100):
            try:
                os.kill(pid, 0)
            except ProcessLookupError:
                break
            time.sleep(0.05)
        else:
            pytest.fail(f"{script}'s browser (pid {pid}) outlived the script")
        assert not list(tmp_path.glob("qsh-*")), f"{script} left its browser profile behind"
    finally:
        if proc.poll() is None:
            proc.kill()
        if pid:
            try:
                os.kill(pid, signal.SIGKILL)
            except ProcessLookupError:
                pass
