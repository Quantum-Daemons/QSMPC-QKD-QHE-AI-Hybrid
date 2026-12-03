"""Each row's error in the encrypted decision against its plaintext margin (Round 86, batch 24; the first 2D figure).

Held here: the chart sits under every encrypted-agreement figure and draws only two-class, decision-logit figures
(`scoreKind: "logit"`), where |plain| is the margin and |enc - plain| the decision's error; it leaves ties out, marks a
flip where the signs differ, draws the boundary y = x, and puts its points on a canvas as the agreement figure does.
`errorMarginPoints` is run through esbuild and node on a small figure to hold those rules to numbers.
"""

from __future__ import annotations

import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
CHART = WEB / "src" / "components" / "ErrorMarginChart.tsx"


def test_it_sits_under_every_agreement_figure_and_draws_on_a_canvas() -> None:
    vc = (WEB / "src" / "components" / "VerificationChart.tsx").read_text()
    assert 'import ErrorMarginChart from "./ErrorMarginChart";' in vc and "<ErrorMarginChart plot={plot} />" in vc
    src = CHART.read_text()
    assert 'plot.scoreKind !== "logit"' in src and "<CanvasMarks" in src and 'scale="log"' in src
    assert "segment={[{ x: domain[0], y: domain[0] }, { x: domain[1], y: domain[1] }]}" in src, "the boundary is y = x"


def test_the_points_follow_the_rules() -> None:
    if shutil.which("node") is None or not (WEB / "node_modules" / ".bin" / "esbuild").exists():
        if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
            pytest.fail("node or esbuild absent and QSH_REQUIRE_BROWSER_GATES=1")
        pytest.skip("node or esbuild absent; a SKIP, not a pass")
    runner = (
        f"import {{ errorMarginPoints }} from {json.dumps(str(CHART))};\n"
        "const pts = [{ enc: 2.0001, plain: 2, agree: true }, { enc: -0.5, plain: 0.25, agree: false }, { enc: 0.1, plain: 0, agree: true },"
        " { enc: -3, plain: -3, agree: true }];\n"
        "console.log(JSON.stringify({ logit: errorMarginPoints({ kind: 'encrypted-agreement', points: pts, rows: 4, classes: 2, scoreKind: 'logit' }),"
        " other: errorMarginPoints({ kind: 'encrypted-agreement', points: pts, rows: 4, classes: 3, scoreKind: 'winning-score' }) }));\n"
    )
    out = subprocess.run([str(WEB / "node_modules" / ".bin" / "esbuild"), "--bundle", "--format=esm", "--platform=node", "--loader:.ts=ts",
                          "--loader:.tsx=tsx", "--log-level=error", "--external:react", "--external:recharts", "--external:react-dom"],
                         input=runner, cwd=WEB, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr
    r = subprocess.run(["node", "--input-type=module"], input=out.stdout, cwd=WEB, capture_output=True, text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    got = json.loads(r.stdout)
    assert got["other"] is None
    pts = got["logit"]
    assert len(pts) == 3, "the tie (plain 0) is left out"
    assert abs(pts[0]["margin"] - 2) < 1e-12 and abs(pts[0]["error"] - 1e-4) < 1e-9 and pts[0]["flipped"] is False
    assert pts[1] == {"margin": 0.25, "error": 0.75, "flipped": True}
    assert pts[2] == {"margin": 3, "error": 0, "flipped": False}
