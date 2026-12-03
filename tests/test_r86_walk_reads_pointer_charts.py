"""The live walk reads the charts whose values show only under the pointer (Round 86, UX78, 2026-12-03).

WHY THIS EXISTS

The live walk (`web/scripts/live_walk.mjs`, the owner's choice of 2026-12-02) read a chart's values through its keyboard
readout only. The scatters whose points are drawn on a canvas layer (`CanvasMarks`: the verification charts and the
satellite forecast's residuals) have no keyboard layer: their values reach the line under the chart only when the
pointer moves over a point, so the walk counted them and read nothing. On the owner's choice of 2026-12-02 (UX78) the
walk now moves the pointer onto a drawn pixel of each canvas, which picks the nearest point within 8 px, and reads the
line; a chart whose keyboard layer says nothing gets the pointer over its first drawn mark. It fails on a value that
reads NaN, undefined or Infinity there as anywhere else, and the page's note counts the charts read under the pointer.

This file holds the walk and the canvas layer to each other: the walk dispatches pointer events at client coordinates
of a drawn pixel, and the layer picks by those coordinates, so a change to either that breaks the other fails here.
"""

from __future__ import annotations

from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
WALK = (WEB / "scripts" / "live_walk.mjs").read_text(encoding="utf-8")
MARKS = (WEB / "src" / "components" / "CanvasMarks.tsx").read_text(encoding="utf-8")


def test_the_walk_moves_the_pointer_onto_a_drawn_pixel_and_reads_the_line() -> None:
    for needed in ("const hover = async (box, line) =>", 'canvas.getContext("2d")', "ctx.getImageData(0, 0, canvas.width, canvas.height)",
                   "new PointerEvent(type, opts)", '["pointerover", "pointermove"]', "clientX: cx, clientY: cy",
                   'if (box.querySelector("canvas")) { count(await hover(box, line), "pointer"); continue; }',
                   'else count(await hover(box, line), "pointer");', "hovered: 0", "under the pointer)"):
        assert needed in WALK, f"the walk no longer does: {needed}"


def test_the_canvas_layer_still_picks_by_the_pointers_client_coordinates() -> None:
    assert "onPointerMove={pick}" in MARKS
    assert "const mx = e.clientX - r.left, my = e.clientY - r.top;" in MARKS, "the layer no longer reads clientX/clientY"
    assert "readout.last.current = line" in MARKS, "the layer no longer writes the chart's readout line"
