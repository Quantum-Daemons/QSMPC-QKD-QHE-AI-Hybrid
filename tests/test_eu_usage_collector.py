"""The EU usage collector counts the Agentic AI panel's fetches by country and keeps nothing else (Round 86, batch 27).

The country lookup is replaced by a stub here, so no database is read; the collector's own classification, its
exclusions and its output are what is tested, and the output is scanned for anything shaped like an address.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("collector", ROOT / "docker" / "eu-usage" / "collector.py")
collector = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(collector)

TS = 1_796_342_400.0  # 2026-12-04 00:00 UTC


def entry(uri: str, status: int = 200, method: str = "GET", ua: str = "Mozilla/5.0", ctype: str = "",
          ip: str = "203.0.113.7", ts: float = TS) -> dict:
    resp = {"Content-Type": [ctype]} if ctype else {}
    return {"ts": ts, "status": status, "resp_headers": resp,
            "request": {"method": method, "uri": uri, "remote_ip": ip, "client_ip": ip,
                        "headers": {"User-Agent": [ua], "Accept-Language": ["de-DE"]}}}


@pytest.mark.parametrize("uri,ctype,expected", [
    ("/assets/vendor-transformers-BxY1_2a.js", "text/javascript", "A1"),
    ("/assets/vendor-webllm-Q9z-x.js", "text/javascript", "A2"),
    ("/webllm/0.2.89/Qwen2.5-0.5B-Instruct-q4f16_1_cs1k-webgpu.wasm", "application/wasm", "A3"),
    ("/usecases?usecase=finance_aml", "text/html; charset=utf-8", "P"),
    ("/assets/index-CFZLXWrt.js", "text/javascript", None),
    ("/assets/ort-wasm-simd-threaded.jsep.wasm", "application/wasm", None),
    ("/data/finance/square_student_weights.json", "application/json", None),
])
def test_what_counts_and_as_what(uri, ctype, expected) -> None:
    assert collector.classify(entry(uri, ctype=ctype)) == expected


def test_only_get_answered_200_counts_and_304_only_on_request() -> None:
    a1 = "/assets/vendor-transformers-abc.js"
    assert collector.classify(entry(a1, method="HEAD")) is None
    assert collector.classify(entry(a1, method="POST")) is None
    assert collector.classify(entry(a1, status=404)) is None
    assert collector.classify(entry(a1, status=304)) is None
    assert collector.classify(entry(a1, status=304), count_304=True) == "A1-304"


@pytest.mark.parametrize("ua", ["pqcqkd-uptime-probe/1", "Googlebot/2.1", "Mozilla/5.0 (compatible; bingbot/2.0)",
                                "SomeCrawler", "spider-x"])
def test_the_probe_and_self_declared_bots_do_not_count(ua) -> None:
    assert collector.classify(entry("/assets/vendor-webllm-abc.js", ua=ua)) is None


def test_the_eu_is_the_27() -> None:
    assert len(collector.EU27) == 27 and {"DE", "FR", "GR", "HU", "IE"} <= collector.EU27
    assert not ({"GB", "CH", "NO", "IS", "JP", "US"} & collector.EU27)


def test_the_output_holds_counts_and_no_address(tmp_path) -> None:
    counts = collector.Counts(tmp_path)
    country = lambda ip: {"203.0.113.7": "DE", "2001:db8::5": "FR"}.get(ip, "ZZ")  # noqa: E731
    lines = [
        entry("/assets/vendor-transformers-abc.js", ip="203.0.113.7"),
        entry("/assets/vendor-transformers-abc.js", ip="2001:db8::5"),
        entry("/usecases", ctype="text/html", ip="198.51.100.9"),
        entry("/assets/vendor-webllm-abc.js", ua="pqcqkd-uptime-probe", ip="203.0.113.7"),
    ]
    collector.handle(b"\n".join(json.dumps(e).encode() for e in lines), counts, country, False)
    counts.flush()
    text = (tmp_path / "2026-12-04.tsv").read_text()
    assert text.splitlines() == [
        "date\tclass\tcountry\teu\tcount",
        "2026-12-04\tA1\tDE\tyes\t1",
        "2026-12-04\tA1\tFR\tyes\t1",
        "2026-12-04\tP\tZZ\tno\t1",
    ]
    # Nothing shaped like an IPv4 or IPv6 address, and none of the entries' other fields.
    for f in tmp_path.iterdir():
        body = f.read_text()
        assert not re.search(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", body)
        assert not re.search(r"\b[0-9a-fA-F]{1,4}(?::[0-9a-fA-F]{0,4}){2,7}\b", body)
        for word in ("Mozilla", "de-DE", "vendor-", "usecases", "uptime"):
            assert word not in body


def test_a_restart_continues_the_day(tmp_path) -> None:
    first = collector.Counts(tmp_path)
    first.add("2026-12-04", "A2", "IT")
    first.flush()
    second = collector.Counts(tmp_path)
    second.add("2026-12-04", "A2", "IT")
    second.flush()
    assert "2026-12-04\tA2\tIT\tyes\t2" in (tmp_path / "2026-12-04.tsv").read_text().splitlines()


def test_unreadable_datagrams_are_dropped(tmp_path) -> None:
    counts = collector.Counts(tmp_path)
    collector.handle(b"not json\n[1, 2]\n\xff\xfe", counts, lambda ip: "DE", False)
    counts.flush()
    assert list(tmp_path.glob("*.tsv")) == []


def test_without_a_database_every_country_is_zz() -> None:
    assert collector.Country(None)("203.0.113.7") == "ZZ"
    assert collector.Country("/nonexistent.mmdb")("203.0.113.7") == "ZZ"


# --- the country database's monthly refresh, with a stand-in reader (no download, no real database) ----------------

def _fake_maxminddb(monkeypatch, ok: bool) -> None:
    import sys
    import types

    mod = types.ModuleType("maxminddb")

    def open_database(path):
        if not ok:
            raise ValueError("not a MaxMind database")
        return types.SimpleNamespace(close=lambda: None, get=lambda ip: None)

    mod.open_database = open_database
    monkeypatch.setitem(sys.modules, "maxminddb", mod)


def test_the_monthly_file_is_named_by_month() -> None:
    from datetime import datetime, timezone
    assert collector.dbip_url(datetime(2026, 12, 4, tzinfo=timezone.utc)) == \
        "https://download.db-ip.com/free/dbip-country-lite-2026-12.mmdb.gz"


def test_a_fetched_file_that_reads_replaces_the_copy_and_is_recorded(tmp_path, monkeypatch) -> None:
    import gzip
    from datetime import datetime, timezone
    _fake_maxminddb(monkeypatch, ok=True)
    db, prov = tmp_path / "geo" / "db.mmdb", tmp_path / "country-db.json"
    db.parent.mkdir()
    assert collector.refresh_country_db(db, prov, datetime(2026, 12, 4, tzinfo=timezone.utc),
                                        fetch=lambda url: gzip.compress(b"new database"))
    assert db.read_bytes() == b"new database"
    rec = json.loads(prov.read_text())
    assert rec["url"].endswith("dbip-country-lite-2026-12.mmdb.gz") and rec["licence"] == "CC BY 4.0"
    assert "IP Geolocation by DB-IP" in rec["attribution"] and rec["fetched"] == "2026-12-04"
    # A copy younger than a month is not fetched again.
    assert not collector.refresh_country_db(db, prov, datetime(2026, 12, 5, tzinfo=timezone.utc),
                                            fetch=lambda url: pytest.fail("fetched a fresh copy again"))


def test_a_failed_or_unreadable_fetch_keeps_the_copy(tmp_path, monkeypatch) -> None:
    import gzip
    import os
    from datetime import datetime, timezone
    db, prov = tmp_path / "db.mmdb", tmp_path / "country-db.json"
    db.write_bytes(b"old database")
    os.utime(db, (0, 0))  # a month old and more
    def boom(url):
        raise OSError("network down")
    _fake_maxminddb(monkeypatch, ok=True)
    assert not collector.refresh_country_db(db, prov, datetime(2026, 12, 4, tzinfo=timezone.utc), fetch=boom)
    _fake_maxminddb(monkeypatch, ok=False)
    assert not collector.refresh_country_db(db, prov, datetime(2026, 12, 4, tzinfo=timezone.utc),
                                            fetch=lambda url: gzip.compress(b"garbage"))
    assert db.read_bytes() == b"old database" and not prov.exists()
    assert not (tmp_path / "db.mmdb.tmp").exists() or (tmp_path / "db.mmdb.tmp").read_bytes() == b"garbage"


# --- the deployment's files --------------------------------------------------------------------------------------------

def test_the_demo_caddy_trusts_only_the_proxy_and_imports_the_logger_only_where_mounted() -> None:
    text = (ROOT / "docker" / "env" / "Caddyfile.client-only").read_text()
    head = text.split("{$SITE_ADDRESS::80} {", 1)[0]
    assert "trusted_proxies static private_ranges" in head and "trusted_proxies_strict" in head
    assert "\timport /etc/caddy/eu-usage/*.caddy\n" in text
    snippet = (ROOT / "docker" / "eu-usage" / "eu-usage.caddy").read_text()
    assert "output net udp/eu-usage:5140" in snippet and "soft_start" in snippet and "format json" in snippet


def test_the_overlay_keeps_the_collector_private() -> None:
    text = (ROOT / "docker" / "docker-compose.eu-usage.yml").read_text()
    assert "./eu-usage/eu-usage.caddy:/etc/caddy/eu-usage/eu-usage.caddy:ro" in text
    for needed in ("EU_USAGE_OUT_DIR:?", "EU_USAGE_UID:?", "EU_USAGE_GID:?"):
        assert needed in text
    assert "read_only: true" in text and "cap_drop: [ALL]" in text and "ports" not in text


def test_the_collector_image_is_pinned() -> None:
    docker = (ROOT / "docker" / "eu-usage" / "Dockerfile").read_text()
    assert re.search(r"^FROM python:[\w.-]+@sha256:[0-9a-f]{64}$", docker, re.M)
    assert "--require-hashes" in docker
    req = (ROOT / "docker" / "eu-usage" / "requirements.txt").read_text()
    assert "maxminddb==3.3.0" in req and req.count("--hash=sha256:") == 2


def test_the_deploy_adds_the_overlay_only_where_the_directory_is_named() -> None:
    text = (ROOT / "scripts" / "deploy_demo.sh").read_text()
    block = re.search(r'EU_DIR="\$\{QSH_EU_USAGE_OUT_DIR:-\}"\nif \[ -n "\$EU_DIR" \]; then\n(.*?)\nfi\n', text, re.S)
    assert block, "the overlay is not behind QSH_EU_USAGE_OUT_DIR"
    assert "-f docker/docker-compose.eu-usage.yml" in block.group(1)
    assert r"EU_USAGE_UID=\$(id -u)" in block.group(1)   # read on the host, not here
    assert text.count("docker-compose.eu-usage.yml") == 1
