"""The demo counts page loads by route and keeps no visitor data (Round 86, the owner's choice of 2026-12-02).

WHY THIS EXISTS. The owner chose to measure demand for the demo's pages before any paid service, by counting page loads
per route in aggregate only. docker/env/Caddyfile.client-only writes an access log through a filter that deletes the
client's address and port, every request header, the TLS details, the user ID and the response headers, and cuts the
query string off the URI; scripts/count_route_visits.py counts that log by host and route and refuses a line the filter
did not touch; scripts/visits_weekly.sh runs it on the host and keeps the counts only. Checked with the image's own
Caddy (2.11.9) on 2026-12-02: a request carrying a User-Agent, a cookie, an X-Forwarded-For and a query string left a
line with the time, method, host, path, protocol, status, size and duration alone, and `docker logs` carried none.

WHAT IS ASSERTED. The filter deletes each field and strips the query; the log goes to a file, not stdout; the counter
counts GETs answered 200 or 304 for app routes inside the window, keyed by host, and exits 2 on an unfiltered line or a
query string; the weekly script only reads the container's log and writes counts under a private folder.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
CADDYFILE = REPO / "docker" / "env" / "Caddyfile.client-only"
COUNTER = REPO / "scripts" / "count_route_visits.py"
WEEKLY = REPO / "scripts" / "visits_weekly.sh"

FILTERED = ("request>remote_ip delete", "request>remote_port delete", "request>client_ip delete",
            "request>headers delete", "request>tls delete", "user_id delete", "resp_headers delete")


def _log_block() -> str:
    text = CADDYFILE.read_text(encoding="utf-8")
    m = re.search(r"^\tlog access \{\n(.*?)^\t\}\n", text, re.M | re.S)
    assert m, "the client-only Caddyfile has no `log access` block"
    return m.group(1)


def test_the_log_keeps_no_visitor_data_and_goes_to_a_file() -> None:
    block = _log_block()
    lines = {ln.strip() for ln in block.splitlines()}
    for f in FILTERED:
        assert f in lines, f"the access log's filter no longer has `{f}`"
    assert 'request>uri regexp "\\?.*$" ""' in lines, "the access log keeps query strings"
    assert "output file /data/access/qsh.log {" in lines
    assert not any(ln.startswith(("output stdout", "output stderr")) for ln in lines)


def _line(uri: str, *, ts: float = 1_000_000.0, status: int = 200, method: str = "GET", host: str = "demo.example",
          **extra) -> str:
    entry = {"ts": ts, "logger": "http.log.access.access", "msg": "handled request",
             "request": {"proto": "HTTP/1.1", "method": method, "host": host, "uri": uri}, "status": status, "size": 18}
    entry["request"].update(extra.pop("request_extra", {}))
    entry.update(extra)
    return json.dumps(entry)


def _run(lines: list[str], *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, "-I", str(COUNTER), "--now", "1000100", "--since-days", "1", *args],
                          input="\n".join(lines) + "\n", capture_output=True, text=True, timeout=60)


def test_the_counter_counts_app_routes_by_host() -> None:
    lines = [_line("/"), _line("/usecase/finance_aml"), _line("/usecase/finance_aml/", status=304),
             _line("/validations"), _line("/assets/index-abc.js"), _line("/data/finance/x.json"),
             _line("/api/run"), _line("/favicon.ico"), _line("/usecase/medical_fl", status=404),
             _line("/usecase/medical_fl", method="HEAD"), _line("/usecase/genomics", ts=1.0),
             _line("/", host="walkthrough.example")]
    r = _run(lines)
    assert r.returncode == 0, r.stderr
    rows = [ln.split("\t") for ln in r.stdout.strip().splitlines()]
    assert rows[0] == ["demo.example", "/usecase/finance_aml", "2"]
    assert sorted(map(tuple, rows[1:])) == [("demo.example", "/", "1"), ("demo.example", "/validations", "1"),
                                           ("walkthrough.example", "/", "1")]


def test_the_counter_refuses_an_unfiltered_line() -> None:
    for extra in ({"request_extra": {"remote_ip": "192.0.2.1"}}, {"request_extra": {"headers": {"User-Agent": ["x"]}}},
                  {"request_extra": {"tls": {"proto": "h2"}}}, {"user_id": "u"}, {"resp_headers": {}}):
        r = _run([_line("/"), _line("/validations", **extra)])
        assert r.returncode == 2 and not r.stdout, (extra, r.stdout, r.stderr)
    r = _run([_line("/usecase/finance_aml?seed=1")])
    assert r.returncode == 2 and "query string" in r.stderr


def test_the_weekly_script_reads_the_log_and_keeps_counts_only() -> None:
    text = WEEKLY.read_text(encoding="utf-8")
    assert "label=com.docker.compose.project=qsh-demo" in text
    assert "docker exec" in text and "cat \"$f\"" in text
    assert 'python3 -I "$repo/scripts/count_route_visits.py" --since-days 7' in text
    assert 'out="$HOME/qsh-visits"' in text and 'chmod 700 "$out"' in text
    assert not re.search(r"docker (cp|exec[^\n]*(>|tee|rm ))", text.replace('> "$out', "")), "it writes into the container"
