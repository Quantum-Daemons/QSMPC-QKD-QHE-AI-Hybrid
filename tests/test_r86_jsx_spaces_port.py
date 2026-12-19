"""The JSX-space check reads the whole of web/src, and does it without the TypeScript compiler API.

WHY THIS EXISTS. Round 86, batch 45 moved the web app to TypeScript 7.0.2, the native compiler,
which exports only `version` and `versionMajorMinor`. Every `ts.isX` predicate, `ts.SyntaxKind`,
`ts.ScriptTarget` and `ts.createSourceFile` is gone, so `web/scripts/check_jsx_text_spaces.mjs` -
the gate that caught "predicted 0.644against observed 0.000" on the deployed finance page in Round
74 - stopped running at all, with `TypeError: Cannot read properties of undefined (reading
'Latest')`. The check was ported onto `rolldown/parseAst`, the Oxc parser Vite 8 already builds the
app with, so nothing new was added to the tree.

The port was verified against the original rather than assumed. A copy of the TypeScript version was
run from a sibling worktree's TypeScript 5.9.3 over the same web/src, both on the clean tree and on
a file carrying six deliberate cases - a glued value, a `{" "}` that should pass, punctuation that
should pass, a comment between two text nodes, a conditional branch with no trailing space, and an
inline `<b>` element. The two printed byte-identical output once one difference was fixed: TypeScript
reported `node.getStart()`, which skips leading trivia, so a JSX text node beginning at the line
break after a value had to have its whitespace skipped before the line was counted, or every
finding named the line above the glued words.

What this test holds is the part a silent regression would break: that the scan still sees the whole
of web/src. A parser that returns an empty AST, a `lang` option that stops meaning "tsx", or a walk
that misses JSXElement would all still exit 0 while checking nothing - the script's own floor is only
200 nodes. The count below is the number both implementations agreed on.
"""

from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
SCRIPT = WEB / "scripts" / "check_jsx_text_spaces.mjs"

# 2026-12-17: TypeScript 5.9.3 and rolldown/parseAst both counted 3943 across web/src. The figure
# moves whenever JSX text is added or removed, so a mismatch is a prompt to re-read it, not a bug by
# itself - but a LARGE drop means the scan stopped seeing files.
AGREED_COUNT = 3943
FLOOR = 3000


def _node_or_skip() -> None:
    if shutil.which("node") is None or not (WEB / "node_modules" / "rolldown").exists():
        msg = "node or web/node_modules/rolldown absent; run `npm ci` in web/. This is a SKIP, not a pass."
        if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
            pytest.fail(msg)
        pytest.skip(msg)


def test_the_check_runs_and_still_sees_the_whole_tree() -> None:
    _node_or_skip()
    r = subprocess.run(["node", str(SCRIPT)], cwd=WEB, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"check_jsx_text_spaces failed:\n{r.stdout[-3000:]}\n{r.stderr[-2000:]}"
    m = re.search(r"PASS\s+(\d+) JSX text nodes", r.stdout)
    assert m, f"no PASS line with a count: {r.stdout[-500:]!r}"
    count = int(m.group(1))
    assert count >= FLOOR, (
        f"only {count} JSX text nodes examined, against {AGREED_COUNT} when the port was verified on "
        "2026-12-17. A drop this large means the scan stopped seeing web/src - check the parser's "
        "`lang` option and the walk over JSXElement/JSXFragment before editing this number."
    )


def test_it_does_not_use_the_typescript_compiler_api() -> None:
    """TypeScript 7 has no programmatic API, so importing it would break the check again."""
    text = SCRIPT.read_text()
    assert 'from "typescript"' not in text and 'import("typescript")' not in text, (
        "check_jsx_text_spaces.mjs imports the typescript package again. TypeScript 7.0.2 exports only "
        "`version` and `versionMajorMinor`; use rolldown/parseAst, which is already a dependency of vite."
    )
    assert "rolldown/parseAst" in text, "the check no longer parses with rolldown/parseAst; update this test"


def test_the_reported_line_skips_leading_trivia() -> None:
    """The getStart() difference that made every finding name the wrong line.

    Without this, a JSX text node beginning at the line break after `{value}` reports the line the
    value sits on, not the line the glued words sit on.
    """
    text = SCRIPT.read_text()
    assert "reportStart" in text, "the leading-trivia skip is gone; findings will name the line above"
    assert re.search(r"lineAt\(reportStart\(", text), (
        "the reported position no longer goes through reportStart; compare against a TypeScript run "
        "before changing this"
    )
