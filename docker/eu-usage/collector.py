"""Daily counts, by country, of the requests that start the Agentic AI panel (Round 86, batch 27).

The demo's own Caddy sends each access-log entry of the site as one JSON datagram (`output net` over UDP, from the
snippet docker/docker-compose.eu-usage.yml mounts into it; docs/deployment.md, "Counting the Agentic AI panel's fetches
by country"). For each entry this collector decides whether it counts, and for those that do it looks up
the client address's country in a local DB-IP Lite database, adds one to (date, class, country) in memory, and drops
the entry. No address, header, path or user agent is written anywhere: the only output is one tab-separated file a day,
`date, class, country, eu, count`, rewritten atomically every few minutes and on exit, and read back on start so a
restart does not lose the day.

WHAT COUNTS (web/vite.config.ts `manualChunks` and web/src/lib/clientAI.ts, read on 2026-12-04)
    A1  /assets/vendor-transformers-*.js   Transformers.js, imported only when the panel runs a model
    A2  /assets/vendor-webllm-*.js         WebLLM, the same
    A3  /webllm/<version>/*.wasm           a WebLLM model library
    P   any other GET answered 200 with an HTML body: a page load, the denominator
Only GET answered 200 counts (304 when COUNT_304 is set, as its own class with the suffix "-304"); HEAD, other methods
and other statuses do not. Requests carrying the uptime probe's user agent, or a user agent naming itself a bot,
crawler or spider, do not count. The weights a panel downloads come from Hugging Face, not this site, so they are not
seen here. `/assets/` is served with an immutable cache, so a browser's second load fetches nothing: the counts are
of fetches not served from a browser cache, a lower bound on uses, and a fetch is a start, not a finished generation.


THE COUNTRY DATABASE. DB-IP's "IP to Country Lite" (CC BY 4.0, "IP Geolocation by DB-IP"), one MaxMind-format file a
month, fetched by the collector itself on start and when its copy is a month old, gunzipped, opened once to prove it
reads, and swapped in atomically; a failed fetch keeps the copy it has. Where the file came from, when, and its SHA-256
are written beside the counts (`country-db.json`), and every report carries the attribution.
"""

from __future__ import annotations

import gzip
import hashlib
import json
import os
import re
import signal
import socket
import sys
import threading
import time
import urllib.request
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path

#: The European Union's 27 member states, ISO 3166-1 alpha-2 (Greece is GR, as DB-IP writes it).
EU27 = frozenset("AT BE BG HR CY CZ DK EE FI FR DE GR HU IE IT LV LT LU MT NL PL PT RO SK SI ES SE".split())

_A1 = re.compile(r"^/assets/vendor-transformers-[A-Za-z0-9_-]+\.js$")
_A2 = re.compile(r"^/assets/vendor-webllm-[A-Za-z0-9_-]+\.js$")
_A3 = re.compile(r"^/webllm/[A-Za-z0-9._-]+/[A-Za-z0-9._-]+\.wasm$")
_BOT = re.compile(r"bot|crawler|spider", re.IGNORECASE)
PROBE_UA = "pqcqkd-uptime-probe"


def classify(entry: dict, count_304: bool = False) -> str | None:
    """The class an access-log entry counts as, or None. Reads only method, path, status, user agent and body type."""
    req = entry.get("request") or {}
    if req.get("method") != "GET":
        return None
    status = entry.get("status")
    if status == 304 and count_304:
        suffix = "-304"
    elif status == 200:
        suffix = ""
    else:
        return None
    headers = req.get("headers") or {}
    ua = " ".join(headers.get("User-Agent") or [])
    if PROBE_UA in ua or _BOT.search(ua):
        return None
    path = (req.get("uri") or "").split("?", 1)[0]
    for name, pattern in (("A1", _A1), ("A2", _A2), ("A3", _A3)):
        if pattern.match(path):
            return name + suffix
    ctype = " ".join((entry.get("resp_headers") or {}).get("Content-Type") or [])
    if ctype.startswith("text/html"):
        return "P" + suffix
    return None


def client_address(entry: dict) -> str | None:
    req = entry.get("request") or {}
    return req.get("client_ip") or req.get("remote_ip")


DBIP_URL = "https://download.db-ip.com/free/dbip-country-lite-{month}.mmdb.gz"
#: A copy older than this is fetched again (DB-IP publishes one file a month).
DB_MAX_AGE_S = 32 * 24 * 3600


def dbip_url(now: datetime) -> str:
    return DBIP_URL.format(month=now.strftime("%Y-%m"))


def refresh_country_db(path: Path, provenance: Path, now: datetime, fetch=None) -> bool:
    """Fetch this month's DB-IP Lite file when the copy at `path` is missing or a month old. True when it was replaced;
    any failure leaves the copy as it was."""
    if path.exists() and time.time() - path.stat().st_mtime < DB_MAX_AGE_S:
        return False
    url = dbip_url(now)
    fetch = fetch or (lambda u: urllib.request.urlopen(urllib.request.Request(  # noqa: S310 (a fixed https URL)
        u, headers={"User-Agent": "qsh-eu-usage-collector"}), timeout=120).read())
    try:
        data = gzip.decompress(fetch(url))
        tmp = path.with_name(path.name + ".tmp")
        tmp.write_bytes(data)
        import maxminddb  # Apache-2.0; only the collector's image installs it

        maxminddb.open_database(str(tmp)).close()  # it reads, or it is not used
        os.replace(tmp, path)
    except Exception as exc:  # noqa: BLE001 (the old copy stays; the reason goes to stderr)
        print(f"country database not refreshed from {url}: {exc}", file=sys.stderr, flush=True)
        return False
    provenance.write_text(json.dumps({"url": url, "fetched": now.strftime("%Y-%m-%d"), "sha256": hashlib.sha256(data).hexdigest(),
                                      "licence": "CC BY 4.0", "attribution": "IP Geolocation by DB-IP (https://db-ip.com)"},
                                     indent=1) + "\n")
    return True


class Country:
    """A DB-IP Lite (or any MaxMind-format) country database, opened once; "ZZ" where it has no answer."""

    def __init__(self, path: str | None):
        self._reader = None
        if path and Path(path).exists():
            import maxminddb  # Apache-2.0; only the collector's image installs it

            self._reader = maxminddb.open_database(path)

    def __call__(self, address: str | None) -> str:
        if not address or self._reader is None:
            return "ZZ"
        try:
            rec = self._reader.get(address)
        except ValueError:
            return "ZZ"
        code = ((rec or {}).get("country") or {}).get("iso_code")
        return code if isinstance(code, str) and re.fullmatch(r"[A-Z]{2}", code) else "ZZ"


class Counts:
    """(date, class, country) -> count, one file a day, rewritten atomically."""

    def __init__(self, out_dir: Path):
        self.out_dir = out_dir
        self.out_dir.mkdir(parents=True, exist_ok=True)
        self.counts: Counter[tuple[str, str, str]] = Counter()
        self.lock = threading.Lock()
        self.loaded: set[str] = set()

    def _load(self, day: str) -> None:
        if day in self.loaded:
            return
        self.loaded.add(day)
        f = self.out_dir / f"{day}.tsv"
        if f.exists():
            for line in f.read_text().splitlines()[1:]:
                d, cls, cc, _eu, n = line.split("\t")
                self.counts[(d, cls, cc)] += int(n)

    def add(self, day: str, cls: str, cc: str) -> None:
        with self.lock:
            self._load(day)
            self.counts[(day, cls, cc)] += 1

    def flush(self) -> None:
        with self.lock:
            days = sorted({d for d, _, _ in self.counts})
            for day in days:
                rows = sorted((k, v) for k, v in self.counts.items() if k[0] == day)
                text = "date\tclass\tcountry\teu\tcount\n" + "".join(
                    f"{d}\t{cls}\t{cc}\t{'yes' if cc in EU27 else 'no'}\t{n}\n" for (d, cls, cc), n in rows)
                tmp = self.out_dir / f".{day}.tsv.tmp"
                tmp.write_text(text)
                os.replace(tmp, self.out_dir / f"{day}.tsv")


def day_of(entry: dict) -> str:
    ts = entry.get("ts")
    t = float(ts) if isinstance(ts, (int, float)) else time.time()
    return datetime.fromtimestamp(t, timezone.utc).strftime("%Y-%m-%d")


def handle(datagram: bytes, counts: Counts, country: Country, count_304: bool) -> None:
    """One datagram: one or more JSON lines. Everything read from it is dropped when this returns."""
    for line in datagram.splitlines():
        try:
            entry = json.loads(line)
        except (ValueError, UnicodeDecodeError):
            continue
        if not isinstance(entry, dict):
            continue
        cls = classify(entry, count_304)
        if cls is not None:
            counts.add(day_of(entry), cls, country(client_address(entry)))


def main() -> None:
    port = int(os.environ.get("EU_USAGE_PORT", "5140"))
    out = Path(os.environ.get("EU_USAGE_OUT", "/data"))
    mmdb = os.environ.get("EU_USAGE_MMDB", "/data/geo/dbip-country-lite.mmdb")
    count_304 = os.environ.get("EU_USAGE_COUNT_304", "0") == "1"
    every = float(os.environ.get("EU_USAGE_FLUSH_SECONDS", "300"))
    fetch = os.environ.get("EU_USAGE_FETCH", "1") == "1"   # 0 for tests and local runs: no download
    out.mkdir(parents=True, exist_ok=True)
    Path(mmdb).parent.mkdir(parents=True, exist_ok=True)
    if fetch:
        refresh_country_db(Path(mmdb), out / "country-db.json", datetime.now(timezone.utc))
    counts, country = Counts(out), Country(mmdb)
    if country._reader is None:
        print(f"no country database at {mmdb}: every count goes to ZZ", file=sys.stderr, flush=True)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", port))
    sock.settimeout(1.0)
    stop = threading.Event()
    for sig in (signal.SIGTERM, signal.SIGINT):
        signal.signal(sig, lambda *_: stop.set())
    last = time.monotonic()
    print(f"listening on udp/{port}, writing {out}", file=sys.stderr, flush=True)
    while not stop.is_set():
        try:
            data, _peer = sock.recvfrom(65535)
            handle(data, counts, country, count_304)
            del data, _peer
        except socket.timeout:
            pass
        if time.monotonic() - last >= every:
            counts.flush()
            last = time.monotonic()
            if fetch and refresh_country_db(Path(mmdb), out / "country-db.json", datetime.now(timezone.utc)):
                country = Country(mmdb)
    counts.flush()


if __name__ == "__main__":
    main()
