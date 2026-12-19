"""Every web script that starts a headless Chrome on a debugging port refuses that port when it already answers, and
takes its browser down when a signal stops them.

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

`web/scripts/debugging_port.mjs` is the fix they share. It first went into those four only, and the same day showed
that four were not all: check_webcrypto_second_implementation.mjs, a step of the gate since batch 46, had been stopped
on 2026-12-17 at 23:10 JST and its Chrome kept port 9418 for sixteen hours, through the gate of 2026-12-18, whose
step ran at 12:40 while it held the port and so will have attached to it (the same Chrome build, so its result stands). Seven scripts start Chrome this way besides the four, so the list here is now read from the
scripts themselves (`test_every_script_that_starts_chrome_on_a_debugging_port_is_held_here`). Here a local server stands in for the stray browser:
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
# Run here, refused a port and stopped by a signal.
SCRIPTS = ("check_text_overlap", "check_csp", "live_walk", "check_links", "check_webcrypto_second_implementation",
           "check_readme_mermaid", "capture_screenshots")
# One-off measurements in a browser: they read recorded results and model files before Chrome starts, so they are held
# to the guard by their source (`test_each_measurement_script_calls_the_guard_around_its_browser`), not run.
MEASUREMENTS = ("measure_square_tabular_browser", "measure_medical_encoder_head_browser",
                "measure_medical_encoder_second_browser", "measure_satellite_square_browser")
# Each script's arguments. Nothing is ever fetched from the base URL: the port guard runs before Chrome starts, and the
# signal test stops the script while it waits for Chrome's endpoint. capture_screenshots writes into its second
# argument, so it gets a directory under the test's own.
ARGS = {"check_text_overlap": lambda tmp: ["http://127.0.0.1:9/", "320", "800"],
        "check_webcrypto_second_implementation": lambda tmp: [],
        "check_readme_mermaid": lambda tmp: [],
        "capture_screenshots": lambda tmp: ["http://127.0.0.1:9/", str(tmp / "shots")]}
BASE = lambda tmp: ["http://127.0.0.1:9/"]  # noqa: E731
# The page ports two of them serve on, moved off the gate's.
PAGE_PORT_ENV = {"check_webcrypto_second_implementation": "WEBCRYPTO_PAGE_PORT", "check_readme_mermaid": "MERMAID_HTTP_PORT"}


def _args(script: str, tmp: Path) -> list[str]:
    return ARGS.get(script, BASE)(tmp)


def _env(script: str, tmp: Path, port: int, chrome: str) -> dict[str, str]:
    env = {**os.environ, "CDP_PORT": str(port), "CHROME": chrome, "TMPDIR": str(tmp)}
    env.pop("WEBCRYPTO_CDP_PORT", None)
    if script in PAGE_PORT_ENV:
        env[PAGE_PORT_ENV[script]] = str(_free_port())
    return env


def test_every_script_that_starts_chrome_on_a_debugging_port_is_held_here() -> None:
    # The flag as a spawn argument, `--remote-debugging-port=${...}`: debugging_port.mjs names the flag in its comment.
    starts = sorted(p.stem for p in (WEB / "scripts").glob("*.mjs") if "--remote-debugging-port=${" in p.read_text())
    assert starts == sorted(SCRIPTS + MEASUREMENTS), (
        "a script that starts Chrome on a debugging port must refuse a busy one and stop its browser with itself: "
        f"add it to SCRIPTS (run here) or MEASUREMENTS (held by its source). Found {starts}")


@pytest.mark.parametrize("script", MEASUREMENTS)
def test_each_measurement_script_calls_the_guard_around_its_browser(script: str) -> None:
    src = (WEB / "scripts" / f"{script}.mjs").read_text()
    assert 'from "./debugging_port.mjs"' in src
    refuse, profile, spawn = src.find("await refuseABusyDebuggingPort("), src.find("mkdtempSync("), src.find("chrome = spawn(")
    stop = src.find("stopTheBrowserWithTheScript(chrome")
    assert -1 < refuse < profile < spawn < stop, f"{script}: refuse before its temp dir, and stop right after the spawn"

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
        env = _env(script, tmp_path, stray.port, "/bin/true")
        r = subprocess.run(["node", f"scripts/{script}.mjs", *_args(script, tmp_path)], cwd=WEB, env=env,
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
    env = _env(script, tmp_path, _free_port(), str(browser))
    proc = subprocess.Popen(["node", f"scripts/{script}.mjs", *_args(script, tmp_path)], cwd=WEB, env=env,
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
