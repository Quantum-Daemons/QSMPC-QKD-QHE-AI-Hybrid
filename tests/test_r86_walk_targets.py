"""The browser walks' one list keeps up with the site (Round 86, the owner's choice of 2026-12-02).

`web/scripts/walk_targets.mjs` names the use cases, pages and buttons that `web/scripts/check_csp.mjs` (every page under
the Content-Security-Policy) and `web/scripts/live_walk.mjs` (every run and result read, in the gate's step 8b and after a
deploy) visit and press. When a page gains a use case, a button or a trained circuit, or renames one, this fails until
the list says so, so neither walk silently stops checking it:

  * its use cases are the ones `web/src/lib/useCases.ts` routes, in that order;
  * its QCNN pages are `QCNN_USECASES` in `web/src/lib/usePipelineRun.ts`;
  * each label it presses is still printed by the source (a templated label by the source text it records);
  * both walks read the list, and neither keeps a copy of its own;
  * neither names a host (each takes the site to walk as its argument), so no public or private address is written in
    (the deploy's own names are held out of every tracked file by scripts/check_secrets.sh, which reads them from the
    git-ignored .env.demo, so this test names none of them either);
  * the gate runs the live walk, and the deployment guide says to run it after a deploy.
"""

from __future__ import annotations

import re
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
TARGETS = (WEB / "scripts" / "walk_targets.mjs").read_text(encoding="utf-8")
WALKS = {name: (WEB / "scripts" / name).read_text(encoding="utf-8") for name in ("check_csp.mjs", "live_walk.mjs")}


def _block(name: str, opener: str, closer: str) -> str:
    m = re.search(rf"export const {name} = {re.escape(opener)}(.*?){re.escape(closer)}", TARGETS, re.S)
    assert m, f"walk_targets.mjs exports no {name}"
    return m.group(1)


def _strings(text: str) -> list[str]:
    return re.findall(r'"((?:[^"\\]|\\.)*)"', text)


USE_CASES = _strings(_block("USE_CASES", "[", "];"))
VALIDATIONS = _strings(_block("VALIDATIONS", "[", "];"))
QCNN_CKKS = _strings(_block("QCNN_CKKS", "[", "];"))
SECURE_STORAGE = _strings(_block("SECURE_STORAGE", "[", "];"))
MUST_PRESS = {k: _strings(v) for k, v in re.findall(r"^\s*(\w+): \[(.*?)\],?$", _block("MUST_PRESS", "{", "\n};"), re.M)}
LABEL_SOURCES = dict(re.findall(r'^\s*"([^"]+)": "([^"]+)",?$', _block("LABEL_SOURCES", "{", "\n};"), re.M))
ENCODER = dict(re.findall(r'(heading|load|run): "([^"]+)"', _block("ENCODER_CARD", "{", "};")))
SOURCE = "\n".join(p.read_text(encoding="utf-8") for p in sorted((WEB / "src").rglob("*.ts*")))


def test_the_use_cases_are_the_ones_the_app_routes() -> None:
    routed = re.findall(r'^\s*id: "(\w+)"', (WEB / "src" / "lib" / "useCases.ts").read_text(encoding="utf-8"), re.M)
    assert USE_CASES == routed, f"walk_targets.mjs USE_CASES {USE_CASES} != useCases.ts {routed}"
    assert set(MUST_PRESS) == set(USE_CASES), "MUST_PRESS must name every use case (an empty list where none applies)"


def test_the_qcnn_pages_are_the_ones_that_offer_it() -> None:
    m = re.search(r"QCNN_USECASES = new Set\(\[(.*?)\]\)", (WEB / "src" / "lib" / "usePipelineRun.ts").read_text(encoding="utf-8"))
    assert m and sorted(_strings(m.group(1))) == sorted(QCNN_CKKS)


@pytest.mark.parametrize("label", sorted({lab for labs in MUST_PRESS.values() for lab in labs} | set(VALIDATIONS)
                                         | set(ENCODER.values()) | set(SECURE_STORAGE)))
def test_each_label_is_still_printed_by_the_source(label: str) -> None:
    wanted = LABEL_SOURCES.get(label, label)
    assert wanted in SOURCE, f"no source in web/src prints {label!r} (looked for {wanted!r}); update walk_targets.mjs"


def test_both_walks_read_the_list_and_keep_no_copy() -> None:
    assert re.search(r'import \{[^}]*\bCSP_PAGES\b[^}]*\}\s*from "\./walk_targets\.mjs";', WALKS["check_csp.mjs"])
    assert re.search(r'import \{[^}]*\bMUST_PRESS\b[^}]*\}\s*from "\./walk_targets\.mjs";', WALKS["live_walk.mjs"])
    for name, src in WALKS.items():
        for own in ("const USE_CASES", "const MUST_PRESS", "const VALIDATIONS"):
            assert own not in src, f"{name} keeps its own {own.split()[1]}"
        # The rule for which other buttons to press is shared too: both build it from ACTION_START and ACTION_SKIP.
        assert re.search(r'import \{[^}]*\bACTION_START\b[^}]*\}\s*from "\./walk_targets\.mjs";', src), name
        assert "new RegExp(${JSON.stringify(ACTION_START)}" in src, f"{name} does not build its button rule from ACTION_START"
        assert "Compare encrypted aggregation|Sum under threshold BGV" not in src, f"{name} keeps its own copy of the rule"


# A host written without a scheme, as a comment or a string might: third-party sites a comment may name are listed (the
# walks reach none of them but the Hub, by ALLOWED_HOSTS); any other is a failure, reported by line, not by name.
NAMED_THIRD_PARTIES = {"github.com", "huggingface.co", "hf.co"}
BARE_HOST = re.compile(r"\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:jp|com|net|org|io|dev|app|ai|co|uk|de|eu|cloud|xyz|gov|edu)\b")


@pytest.mark.parametrize("name", ["walk_targets.mjs", "check_csp.mjs", "live_walk.mjs", "check_links.mjs"])
def test_no_walk_names_a_host(name: str) -> None:
    src = (WEB / "scripts" / name).read_text(encoding="utf-8")
    urls = re.findall(r"https?://[^\s\"'`<>)]+", src)
    assert all(re.match(r"https?://(localhost|127\.0\.0\.1)([:/]|$)", u) for u in urls), f"{name} names a host: {urls}"
    bare = [n for n, line in enumerate(src.splitlines(), 1)
            if any(h not in NAMED_THIRD_PARTIES for h in BARE_HOST.findall(line))]
    assert not bare, f"{name} names a host on line(s) {bare}"
    ips = [ip for ip in re.findall(r"\b\d{1,3}(?:\.\d{1,3}){3}\b", src) if ip != "127.0.0.1"]
    assert not ips, f"{name} names an address: {ips}"


def test_the_gate_runs_the_live_walk_and_the_guide_says_to_after_a_deploy() -> None:
    gate = (REPO / "scripts" / "ci_local.sh").read_text(encoding="utf-8")
    assert "node scripts/live_walk.mjs http://localhost:4183" in gate
    guide = (REPO / "docs" / "deployment.md").read_text(encoding="utf-8")
    assert "scripts/live_walk.mjs" in guide and "scripts/check_links.mjs" in guide


def test_the_live_walk_can_write_each_pages_text_for_a_content_review() -> None:
    """2026-12-04, the owner's choice of a page-by-page content review: the live walk already opens every section and
    reads every tab's panel, so with WALK_TEXT_DIR set it writes what a reader sees there, one file per page, and keeps
    the text out of its JSON report. Without the variable it writes nothing and its report is unchanged."""
    walk = (REPO / "web" / "scripts" / "live_walk.mjs").read_text()
    assert "WALK_TEXT_DIR=<dir>" in walk, "the header documents the variable"
    assert 'const TEXT_DIR = process.env.WALK_TEXT_DIR || null;' in walk
    assert 'window.__walk.tabs(${TEXT_DIR ? "true" : "false"})' in walk
    assert "...(withText ? { text: panel.innerText } : {})" in walk
    assert "if (TEXT_DIR) {" in walk and "delete t.text;" in walk


def test_the_link_check_waits_long_enough_to_reach_a_distant_host() -> None:
    """2026-12-04: the post-deploy link check listed the dataset repository in Geneva unreachable twice from Japan while
    curl -4 read it at 200. Node's fetch gives each address 250 ms by default (happy eyeballs), shorter than the round
    trip, so every attempt timed out; the check now gives each attempt two seconds."""
    links = (REPO / "web" / "scripts" / "check_links.mjs").read_text()
    assert 'import net from "node:net";' in links
    assert "net.setDefaultAutoSelectFamilyAttemptTimeout(2000);" in links


def test_the_live_walk_fails_on_a_published_model_that_did_not_run() -> None:
    """2026-12-04: the deployed finance page logged "published model ... did NOT run here: the evaluation sample ...
    could not be fetched", a line with no FAIL in it, and the walk printed "every run, result ... read clean"."""
    walk = (WEB / "scripts" / "live_walk.mjs").read_text()
    assert "notRun: lines.filter((l) => /did NOT run here/.test(l))" in walk
    assert "for (const l of rec.log.notRun) rec.problems.push(`a published model did not run: ${l}`);" in walk
    compute = (WEB / "src" / "lib" / "clientCompute.ts").read_text()
    assert "did NOT run here: `" in compute, "the walk reads the page's own words for a model that did not run"


def test_the_live_walk_presses_the_qrng_stream_again_after_a_chance_trip_and_only_then() -> None:
    """2026-12-05: the gate on 640b8c92 failed because the QRNG stream's repetition count tripped at sample 980,954 on a
    working source, which its cutoffs allow about once in sixteen runs of the card's 2^20 samples (the card says so).
    The walk presses "Start again" once after such a trip, and only when every flagged line is the trip itself or the
    card's unfaulted summary; a second trip is a problem."""
    walk = (WEB / "scripts" / "live_walk.mjs").read_text()
    card = (WEB / "src" / "components" / "QrngHealthLive.tsx").read_text()
    assert '"Start the stream"' in card and '"Start again"' in card
    assert "Repetition count: the current run" in card and "A failed test takes the source offline" in card
    assert 'const STREAM_START = "Start the stream", STREAM_AGAIN = "Start again";' in walk
    assert "a.bad.every((l) => HEALTH_TRIP.test(l) || TRIPPED_UNFAULTED.test(l))" in walk
    assert walk.count("window.__walk.press(${JSON.stringify(STREAM_AGAIN)}, 900000)") == 1, "pressed again once, not in a loop"
    assert ", with the fault" in card, "an injected fault names itself in the line the walk must not excuse"



def test_the_secure_storage_page_is_walked() -> None:
    """Round 86, batch 46. A page added to the app and not to the walks is a page under no policy
    check and no live check, which is the failure this file exists to make loud."""
    paths = re.findall(r'path: "([^"]+)"', _block("OTHER_PAGES", "[", "];"))
    assert "/secure-storage" in paths, "the secure-storage page is not in OTHER_PAGES, so no walk visits it"
    nav = (WEB / "src" / "lib" / "nav.ts").read_text(encoding="utf-8")
    assert '"/secure-storage"' in nav, "the page is walked but the sidebar does not link it"
    app = (WEB / "src" / "App.tsx").read_text(encoding="utf-8")
    assert 'path="/secure-storage"' in app, "the page is walked and linked but the app does not route it"
    # Play starts an interval; a walk that pressed it would navigate away mid-play.
    assert "Play the steps" not in SECURE_STORAGE, "the walks must not press Play, which starts a timer"


def test_the_csp_walk_visits_every_page_once() -> None:
    """The CSP list is built by slicing OTHER_PAGES around the use cases, so a page inserted in the
    middle silently drops out of the walk. This counts what the slices produce against the parts."""
    import json
    import subprocess
    out = subprocess.run(
        ["node", "-e", "import('./scripts/walk_targets.mjs').then(m=>console.log(JSON.stringify("
         "{csp: m.CSP_PAGES.map(p=>p.path), count: m.CSP_PAGE_COUNT, other: m.OTHER_PAGES.map(p=>p.path),"
         " cases: m.USE_CASES})))"],
        cwd=WEB, capture_output=True, text=True, check=True, timeout=60)
    got = json.loads(out.stdout)
    assert len(got["csp"]) == got["count"], f"the slices produced {len(got['csp'])} pages, not {got['count']}"
    assert len(set(got["csp"])) == len(got["csp"]), f"a page is walked twice: {got['csp']}"
    expected = set(got["other"]) | {f"/usecase/{c}" for c in got["cases"]}
    assert set(got["csp"]) == expected, f"the walk misses {sorted(expected - set(got['csp']))}"
