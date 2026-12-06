"""What moving from recharts 2 to 3 changed, held on the source (Round 86, batch 38; the owner's choice of 2026-12-06,
after npm marked every recharts 2 release deprecated).

recharts 3's migration guide (its wiki, "3.0 migration guide", read on 2026-12-06) lists the changes these charts meet:
- `<Customized>` no longer receives the chart's state, so a layer that read the axis scales and plot area from it now
  reads them through hooks (`useXAxisScale`, `useYAxisScale`, `usePlotArea`) as a direct child of the chart;
- a `<CartesianGrid>` draws its lines from the axes its `xAxisId` and `yAxisId` name, where recharts 2 took the first
  axis it found, so a chart whose Y axes all carry their own ids draws no horizontal grid unless the grid names one;
- `accessibilityLayer` is on by default (tests/test_chart_accessibility.py holds which charts must turn it off);
- a Tooltip's formatter and label are typed loosely (`web/src/lib/tooltipFormat.ts` adapts them).
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
COMPONENTS = REPO / "web" / "src" / "components"
_CHART = re.compile(r"<(LineChart|ComposedChart|BarChart|AreaChart|ScatterChart)\b.*?</\1>", re.S)


def test_the_lock_holds_recharts_3() -> None:
    lock = json.loads((REPO / "web" / "package-lock.json").read_text())
    assert lock["packages"]["node_modules/recharts"]["version"].startswith("3."), "recharts is not on its 3 line"


def test_no_chart_relies_on_customized_props() -> None:
    users = [p.name for p in COMPONENTS.glob("*.tsx") if "<Customized" in p.read_text()]
    assert not users, f"{users} render <Customized>, which recharts 3 no longer hands the chart's state"


def test_the_canvas_layer_reads_the_chart_through_hooks() -> None:
    text = (COMPONENTS / "CanvasMarks.tsx").read_text()
    for hook in ("useXAxisScale()", "useYAxisScale()", "usePlotArea()"):
        assert hook in text, hook
    assert "xAxisMap" not in text.split("*/", 1)[1], "CanvasMarks still reads recharts 2's injected props"


def test_a_grid_on_named_axes_names_one() -> None:
    """A chart whose every Y axis has its own id must give its grid one of them, or recharts 3 draws no horizontal line."""
    missing = []
    for path in sorted(COMPONENTS.glob("*.tsx")):
        text = path.read_text()
        for m in _CHART.finditer(text):
            body = m.group(0)
            ys = re.findall(r"<YAxis\b([^>]*)>", body, re.S)
            if not ys or not all("yAxisId=" in a for a in ys):
                continue
            ids = {re.search(r'yAxisId="([^"]+)"', a).group(1) for a in ys if re.search(r'yAxisId="([^"]+)"', a)}
            grids = re.findall(r"<CartesianGrid\b([^>]*)>", body, re.S)
            named = [g for g in grids if any(f'yAxisId="{i}"' in g for i in ids)]
            if "{grid}" in body or not named:
                missing.append(f"{path.name}:{text[:m.start()].count(chr(10)) + 1}")
    assert not missing, f"{missing}: every Y axis has its own id and the grid names none of them"


def test_every_canvas_chart_gives_its_axes_data() -> None:
    """recharts 3 gives a numeric axis with no data and no `allowDataOverflow` no scale, however explicit its domain: the
    walk of batch 38 found the Bland-Altman chart drawing no marks, no x ticks and none of its three reference lines (its
    only scatter keyed the legend with no points; the y axis survived on the lines' `extendDomain`), and the satellite
    residual chart's x axis likewise. A chart whose marks are on the canvas therefore carries a domain-only scatter with
    data (`corners(...)` or the domain's own corners), unless every axis sets `allowDataOverflow`."""
    bare = []
    for path in sorted(COMPONENTS.glob("*.tsx")):
        text = path.read_text()
        for m in _CHART.finditer(text):
            body = m.group(0)
            if "<CanvasMarks" not in body:
                continue
            axes = re.findall(r"<(?:XAxis|YAxis)\b([^>]*)>", body, re.S)
            if axes and all("allowDataOverflow" in a for a in axes):
                continue
            fed = [a for a in re.findall(r"<Scatter\b([^>]*)>", body, re.S)
                   if "data={" in a and "data={NO_POINTS}" not in a]
            if not fed:
                bare.append(f"{path.name}:{text[:m.start()].count(chr(10)) + 1}")
    assert not bare, f"{bare}: a canvas chart whose axes get no data draws nothing under recharts 3"
