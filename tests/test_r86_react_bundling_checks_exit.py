"""A node check that bundles React has to exit on its own, or the gate waits for a timeout.

WHY THIS EXISTS. Round 86, batch 45 moved the web app from React 18.3.1 to 19.3.1, which brought
scheduler 0.28.0. That scheduler opens a `MessageChannel` when the bundle is imported, and the
resulting `MessagePort` is an active handle: node's event loop will not drain while it is open. Six
checks under `web/scripts/` bundle React components through esbuild's API and read the rendered
markup, and every one of them printed its own `: OK` line and then hung -
`check:model-cards`, `check:student-cost-rows`, `check:relay-pass-pairs`, `check:finance-cost-plot`,
`check:sat-residual-plot` and `check:validations-download`. Under `timeout 600` each burned the full
ten minutes; `tests/test_r84_node_checks_run.py` would have spent `timeout=300` on each and then
failed six times with `TimeoutExpired`, so the 12/19 gate would have lost half an hour and gone red
for a reason that has nothing to do with what the checks assert.

The handle was identified with `process.getActiveResourcesInfo()` on either side of the import:
`[]` before, `['MessagePort']` after. esbuild itself was cleared - a build with no React in it, run
against the same `node_modules/esbuild`, exits in 0.08 s, so esbuild 0.28.2's `--ping` service child
is unref'd and is not the cause.

The fix is the one `check_control_plane.mjs` already used before this round: end the success path
with an explicit `process.exit(0)`. A browser-targeted bundle owning a MessageChannel is not a
defect in our code, so there is nothing to repair in the app; the check simply has to say it is
finished. This test fails if a new React-bundling check forgets to, which is cheaper than finding out
from a gate that hangs.
"""

from __future__ import annotations

import re
from pathlib import Path

WEB = Path(__file__).resolve().parents[1] / "web"
SCRIPTS = WEB / "scripts"

# The six of batch 45, named so this test fails loudly if one is renamed away rather than silently
# checking nothing.
KNOWN = {
    "check_model_cards.mjs",
    "check_student_cost_rows.mjs",
    "check_relay_pass_pairs.mjs",
    "check_finance_cost_plot.mjs",
    "check_sat_residual_plot.mjs",
    "check_validations_download.mjs",
}


def _bundles_react(text: str) -> bool:
    """It loads esbuild's API and the thing it bundles pulls in React."""
    if "const esbuild = await import(" not in text:
        return False
    return bool(re.search(r'from "react(-dom)?[^"]*"|export \{ createElement \}', text))


def _react_bundling_scripts() -> dict[str, str]:
    return {p.name: p.read_text() for p in sorted(SCRIPTS.glob("*.mjs")) if _bundles_react(p.read_text())}


def test_every_react_bundling_check_exits_explicitly() -> None:
    found = _react_bundling_scripts()
    assert found, f"no React-bundling checks found under {SCRIPTS}; the detection above has rotted"

    missing = []
    for name, text in found.items():
        lines = [ln for ln in text.splitlines() if ln.strip()]
        tail = "\n".join(lines[-2:])
        if "process.exit(0)" not in tail:
            missing.append(name)
    assert not missing, (
        "these checks bundle React and do not end with process.exit(0), so node will not exit once "
        f"scheduler's MessagePort is open and the gate will wait for a timeout: {sorted(missing)}"
    )


def test_the_six_checks_of_batch_45_are_still_covered() -> None:
    """If one is renamed, this test says so instead of quietly dropping it from the sweep above."""
    found = set(_react_bundling_scripts())
    gone = sorted(KNOWN - found)
    assert not gone, (
        f"{gone} no longer register as React-bundling checks. If they were renamed, update KNOWN; if they "
        "stopped bundling React, drop them from KNOWN - do not leave this test watching nothing."
    )


def test_esbuild_is_not_blamed_in_the_comment() -> None:
    """The one-line reason on each of the six names the scheduler, because esbuild was ruled out.

    Round 86, batch 45: the first diagnosis blamed esbuild's service child, which a control build
    disproved. Keeping the reason accurate in the file stops the next reader from pinning esbuild to
    an old version to 'fix' this.

    Only the six added this round are checked. `check_control_plane.mjs` has carried a bare
    `process.exit(0)` since before React 19 for a different reason - it installs a 90-second timer
    around `runClientPipeline` - so it is not asked to cite the scheduler.
    """
    for name, text in ((n, t) for n, t in _react_bundling_scripts().items() if n in KNOWN):
        exit_lines = [ln for ln in text.splitlines() if "process.exit(0)" in ln]
        assert exit_lines, name
        reason = exit_lines[-1]
        assert "MessagePort" in reason or "scheduler" in reason, (
            f"{name}: the process.exit(0) line should say why it is there (the scheduler's MessagePort), "
            f"got: {reason.strip()!r}"
        )


# ---------------------------------------------------------------------------------------------------------------------
# Round 86, batch 46 (2026-12-18): the sweep above reads web/scripts only, and three harnesses written inside test files
# bundle React too. None of them exited. One ran node with `timeout=300`, so its fixture errored after five minutes;
# the two satellite ones ran node with no timeout at all, so a bare `pytest -m "not slow"` waited on the first of them
# for 8 h 40 min until the run was killed, with nothing printed (`-q`). faulthandler showed where:
# test_r84_sat_two_basis.py `_render` -> subprocess.run -> communicate. They are named, as KNOWN is, so that a rename
# fails here instead of leaving the sweep with nothing to read.
# ---------------------------------------------------------------------------------------------------------------------

TESTS = WEB.parent / "tests"
KNOWN_TEST_HARNESSES = {"test_r84_pages_claims.py", "test_r84_sat_two_basis.py", "test_r84_sat_sdn_fields.py"}


def _harness_tests() -> dict[str, str]:
    """Test files whose node harness renders React: they name react-dom's server renderer in the JS they write."""
    me = Path(__file__).name
    return {p.name: p.read_text() for p in sorted(TESTS.glob("test_*.py"))
            if p.name != me and "react-dom/server" in p.read_text()}


def test_every_react_rendering_harness_in_a_test_exits_and_has_a_timeout() -> None:
    found = _harness_tests()
    gone = sorted(KNOWN_TEST_HARNESSES - set(found))
    assert not gone, (f"{gone} no longer render React in node: update KNOWN_TEST_HARNESSES rather than leave this test "
                      "watching nothing")
    for name, text in found.items():
        assert "process.exit(0)" in text, (
            f"{name} renders React in node and never ends the harness: the scheduler's MessagePort holds node open")
        runs = list(re.finditer(r'subprocess\.run\(\[\s*"node"[^\n]*(?:\n[^\n]*){0,3}', text))
        assert runs, f"{name}: no `subprocess.run([\"node\", ...` found; the detection above has rotted"
        for run in runs:
            assert "timeout=" in run.group(0), (
                f"{name}: a node harness run without a timeout waits forever if it hangs: {run.group(0)[:140]!r}")
