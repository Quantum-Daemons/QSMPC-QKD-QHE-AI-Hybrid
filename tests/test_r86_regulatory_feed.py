"""The regulatory clock as an Atom feed and a JSON Feed: one entry per row, dated by the day the row last changed.

WHY THIS EXISTS (Round 86, batch 24, N1; the owner's choices of 2026-12-03)

The owner chose a CC0 feed of the clock's rows, written by the build to /feeds/ (static files: nothing fetched or
counted), with each entry dated by the day its row last changed and a recorded fingerprint per row so that a row
cannot change while its date stands still. The days of the 31 rows were taken from the history of
web/src/lib/regulatoryClock.ts on 2026-12-03 (the commit since which each row has read as it does; 2026-11-02 for the
rows whose sources were added then). This file holds:

- every row to a unique, stable id and a changed day no later than today, and the rows to the recorded fingerprints
  (scripts/regulatory_clock_fingerprints.py, whose --write refuses a changed row whose day did not move);
- the Atom feed (RFC 4287) to its required elements: ids, titles, updated times, the author, the self, page and
  licence links, one entry per row in newest-change order with the row's sources as related links;
- the JSON Feed 1.1 to the same entries;
- both to naming no host but the sources', the licence's and JSON Feed's own (the build does not know the site's host,
  and the public demo's host is never written into this repository);
- the build, the page, the HTML head and both Caddyfiles to serving and linking the two files.
"""

from __future__ import annotations

import datetime as dt
import importlib.util
import json
import re
import shutil
import subprocess
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
ATOM = "{http://www.w3.org/2005/Atom}"
TAG = "tag:quantum.daemons.jp,2026-12-03:qsh/regulatory-clock"
CC0 = "https://creativecommons.org/publicdomain/zero/1.0/"
GENERATOR = {"name": "QSH", "version": "test"}


def _fingerprints():
    spec = importlib.util.spec_from_file_location("regulatory_clock_fingerprints", REPO / "scripts" / "regulatory_clock_fingerprints.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def built(tmp_path_factory) -> dict:
    if not ESBUILD.exists() or shutil.which("node") is None:
        pytest.skip("web/node_modules/.bin/esbuild or node absent, so the feeds cannot be built. Run `npm ci` in web/.")
    d = tmp_path_factory.mktemp("feeds")
    bundle = d / "feed.mjs"
    subprocess.run([str(ESBUILD), str(WEB / "src" / "lib" / "regulatoryFeed.ts"), "--bundle", "--format=esm", "--platform=node",
                    f"--outfile={bundle}", "--log-level=error"], check=True, cwd=WEB)
    code = (f"const m = await import({json.dumps(bundle.as_uri())}); const g = {json.dumps(GENERATOR)};"
            "process.stdout.write(JSON.stringify({atom: m.atomFeed(g), json: m.jsonFeed(g), files: m.FEED_FILES}));")
    out = subprocess.run(["node", "--input-type=module", "-e", code], check=True, capture_output=True, text=True, cwd=WEB)
    return json.loads(out.stdout)


@pytest.fixture(scope="module")
def rows() -> list[dict]:
    if not ESBUILD.exists() or shutil.which("node") is None:
        pytest.skip("web/node_modules/.bin/esbuild or node absent. Run `npm ci` in web/.")
    return _fingerprints().load_rows()


def test_every_row_has_a_stable_id_and_a_changed_day(rows: list[dict]) -> None:
    ids = [r["id"] for r in rows]
    # 31 rows on 2026-12-03; RG32 added six on 2026-12-06 (tests/test_r86_regulatory_clock_rg32.py); on 2026-12-18 the
    # companies' 2029 row was split, when Cloudflare moved its own target to 2027 (companies-cloudflare-2027); RG33 added
    # seven on 2026-12-19 (the root programs' P-256 dates, CSA's two, ASD's three and EO 14412's 270-day items).
    assert len(ids) == len(set(ids)) == 45, ids
    today = dt.datetime.now(dt.timezone(dt.timedelta(hours=9))).date().isoformat()
    for r in rows:
        assert re.fullmatch(r"[a-z0-9]+(-[a-z0-9]+)*", r["id"]), r["id"]
        assert re.fullmatch(r"\d{4}-\d{2}-\d{2}", r["changed"]) and "2026-10-24" <= r["changed"] <= today, (r["id"], r["changed"])


def test_the_rows_match_their_recorded_fingerprints(rows: list[dict]) -> None:
    fp = _fingerprints()
    now, before = fp.current(rows), fp.recorded()
    changed = sorted({e["id"] for e in now} ^ {e["id"] for e in before} | {a["id"] for a, b in zip(now, before, strict=False) if a != b})
    assert now == before, (f"rows {changed} differ from tests/fixtures/regulatory_clock_fingerprints.json: set `changed` on each row "
                           "you changed to the day of the change, then run scripts/regulatory_clock_fingerprints.py --write")


def test_the_writer_refuses_a_changed_row_whose_day_did_not_move() -> None:
    fp = _fingerprints()
    before = [{"id": "a", "changed": "2026-11-02", "sha256": "1" * 64}]
    assert fp.problems_for_write([{"id": "a", "changed": "2026-11-02", "sha256": "2" * 64}], before)
    assert not fp.problems_for_write([{"id": "a", "changed": "2026-12-03", "sha256": "2" * 64}], before)
    assert not fp.problems_for_write([{"id": "a", "changed": "2026-11-02", "sha256": "1" * 64}], before)


def _at(day: str) -> str:
    return f"{day}T00:00:00+09:00"


def test_the_atom_feed_has_one_entry_per_row_newest_change_first(built: dict, rows: list[dict]) -> None:
    root = ET.fromstring(built["atom"].encode("utf-8"))
    assert root.tag == f"{ATOM}feed"
    assert root.findtext(f"{ATOM}id") == TAG and root.findtext(f"{ATOM}title") == "QSH regulatory clock"
    assert root.findtext(f"{ATOM}updated") == _at(max(r["changed"] for r in rows))
    assert root.find(f"{ATOM}author/{ATOM}name").text == "Quantum Daemons"
    assert "CC0 1.0" in root.findtext(f"{ATOM}rights") and "not legal advice" in root.findtext(f"{ATOM}subtitle")
    links = {(lk.get("rel"), lk.get("href")) for lk in root.findall(f"{ATOM}link")}
    assert {("self", "/feeds/regulatory-clock.atom"), ("alternate", "/value#clock"), ("license", CC0)} <= links, links
    entries = root.findall(f"{ATOM}entry")
    assert len(entries) == len(rows)
    by_id = {r["id"]: r for r in rows}
    days = []
    for e in entries:
        rid = e.findtext(f"{ATOM}id").removeprefix(f"{TAG}:")
        r = by_id[rid]
        days.append(r["changed"])
        assert e.findtext(f"{ATOM}title") == f"{r['when']}, {r['lane']}: {r['short']}"
        assert e.findtext(f"{ATOM}updated") == _at(r["changed"])
        related = [(lk.get("href"), lk.get("title")) for lk in e.findall(f"{ATOM}link") if lk.get("rel") == "related"]
        assert related == [(s["url"], s["label"]) for s in r["sources"]], rid
        content = e.find(f"{ATOM}content")
        assert content.get("type") == "text"
        for field in ("instrument", "binds", "what", "firmness"):
            assert r[field] in content.text, (rid, field)
        assert {c.get("term") for c in e.findall(f"{ATOM}category")} == {r["lane"], r["firmness"]}
    assert days == sorted(days, reverse=True), "entries are not newest change first"


def test_the_json_feed_carries_the_same_entries(built: dict, rows: list[dict]) -> None:
    feed = json.loads(built["json"])
    atom_ids = [e.findtext(f"{ATOM}id") for e in ET.fromstring(built["atom"].encode()).findall(f"{ATOM}entry")]
    assert feed["version"] == "https://jsonfeed.org/version/1.1" and feed["title"] == "QSH regulatory clock"
    assert feed["authors"] == [{"name": "Quantum Daemons"}] and feed["_qsh"]["license_url"] == CC0
    assert [i["id"] for i in feed["items"]] == atom_ids
    by_id = {f"{TAG}:{r['id']}": r for r in rows}
    for item in feed["items"]:
        r = by_id[item["id"]]
        assert item["date_modified"] == _at(r["changed"]) and item["content_text"]
        assert item["external_url"] == r["sources"][0]["url"]
        assert item["_qsh"] == {k: r[k] for k in ("lane", "when", "instrument", "binds", "what", "firmness", "sources")}


def test_the_feeds_name_no_host_but_the_sources(built: dict, rows: list[dict]) -> None:
    allowed = {s["url"] for r in rows for s in r["sources"]} | {CC0, "https://jsonfeed.org/version/1.1", "http://www.w3.org/2005/Atom"}
    for name in ("atom", "json"):
        found = set(re.findall(r"https?://[^\s\"<>,\\]+", built[name]))
        assert found <= allowed, (name, sorted(found - allowed))


def test_the_build_page_head_and_servers_carry_the_feeds(built: dict) -> None:
    assert built["files"] == {"atom": "feeds/regulatory-clock.atom", "json": "feeds/regulatory-clock.json"}
    vite = (WEB / "vite.config.ts").read_text(encoding="utf-8")
    assert "regulatoryFeeds]" in vite and 'apply: "build" as const' in vite
    view = (WEB / "src" / "components" / "RegulatoryClock.tsx").read_text(encoding="utf-8")
    assert 'href="/feeds/regulatory-clock.atom"' in view and 'href="/feeds/regulatory-clock.json"' in view
    head = (WEB / "index.html").read_text(encoding="utf-8")
    assert 'type="application/atom+xml" title="QSH regulatory clock" href="/feeds/regulatory-clock.atom"' in head
    assert 'type="application/feed+json" title="QSH regulatory clock (JSON Feed)" href="/feeds/regulatory-clock.json"' in head
    for caddy in ("Caddyfile", "Caddyfile.client-only"):
        text = (REPO / "docker" / "env" / caddy).read_text(encoding="utf-8")
        assert '\theader @atom_feed Content-Type "application/atom+xml; charset=utf-8"\n' in text, caddy
        assert '\theader @json_feed Content-Type "application/feed+json; charset=utf-8"\n' in text, caddy
