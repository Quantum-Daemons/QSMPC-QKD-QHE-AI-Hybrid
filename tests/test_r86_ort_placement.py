"""Where ONNX Runtime Web placed a WebGPU session's nodes, read from its own log (checklist CS17, Round 86 batch 39).

WHY THIS EXISTS

The provenance badge said "MEASURED (local WebGPU)" for any session created with the WebGPU provider and a real
adapter, and its own title admitted that which operators fell back to the CPU "is not measured". A probe on
2026-12-07 measured it (ORT 1.31.1, NVIDIA Blackwell, isFallbackAdapter false): the int8 ResNet-18 runs all 20 of
its ConvInteger nodes on ORT's WASM CPU provider and the Telemanom forecaster half of its nodes, so the badge
claimed a GPU computation the GPU did not do. `web/src/lib/ortPlacement.ts` now reads ORT's placement lines at
session creation, and the badge has a third backend state.

The fixture `tests/fixtures/ort_placement_1_31_1.json` holds ORT's lines as recorded. These tests bundle the real
module with esbuild and check: ORT's own counts (176 and 40 for the int8 ResNet-18, 20 ConvInteger), the graph
counts without the 57 Memcpy nodes ORT inserts, the badge text, a whole-CPU fallback read as no WebGPU, and the
scoped console capture (ORT's quiet lines collected, everything else passed through, the console restored, two
captures not interleaved), and the page's own path with no console passed (the filter installed once and left in
place, a line written through the reference ORT took in the first capture landing in the second, and an ORT line
with no capture running dropped). The fixture names its ORT version and the test fails when the page's pin moves, so a
new ORT is re-probed rather than parsed on trust.
"""

from __future__ import annotations

import json
import os
import re
import shutil
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
MODULE = WEB / "src" / "lib" / "ortPlacement.ts"
FIXTURE = REPO / "tests" / "fixtures" / "ort_placement_1_31_1.json"

RUNNER = r"""
import { readFileSync } from "node:fs";
const m = await import(process.argv[2]);
const fx = JSON.parse(readFileSync(process.argv[3], "utf8"));
const out = { graphs: {}, empty: m.parseOrtPlacement([]), unrelated: m.parseOrtPlacement(["some other log line"]) };
for (const [name, lines] of Object.entries(fx.graphs)) {
  const p = m.parseOrtPlacement(lines);
  out.graphs[name] = p && { p, kind: m.placementKind(p), graph: m.graphNodes(p), text: m.describePlacement(p),
                            byKind: m.cpuOpsByKind(p) };
}

// The capture, on a fake console: what is swallowed, what passes, and that the console comes back.
const printed = [];
const fake = {};
for (const k of ["log", "info", "warn", "error", "debug"]) fake[k] = (...a) => printed.push([k, a.map(String).join(" ")]);
const originals = Object.fromEntries(Object.entries(fake));
const V = "2026-12-07 00:28:41.803210 [V:onnxruntime:, session_state.cc:1584 VerifyEachNodeIsAssignedToAnEp]  Node(s) placed on [CPUExecutionProvider]. Number of nodes: 1";
const W = "\x1b[0;93m2026-12-07 00:28:41.819535 [W:onnxruntime:, session_state.cc:1598 VerifyEachNodeIsAssignedToAnEp] Some nodes were not assigned";
const E = "2026-12-07 00:28:41.900000 [E:onnxruntime:, inference_session.cc:1 Initialize] a real error";
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const first = m.withOrtLogCapture(async () => { fake.error(V); await sleep(30); fake.error(W); fake.error(E);
                                                fake.error("[app] unrelated", 2); fake.log("plain log"); return "a"; }, fake);
const second = m.withOrtLogCapture(async () => { fake.error(V.replace("Number of nodes: 1", "Number of nodes: 2")); return "b"; }, fake);
const [a, b] = await Promise.all([first, second]);
out.capture = { a, b, printed, restored: Object.keys(originals).every((k) => fake[k] === originals[k]) };
let threw = null;
try { await m.withOrtLogCapture(async () => { throw new Error("create failed"); }, fake); } catch (e) { threw = String(e); }
out.capture.threw = threw;
out.capture.restoredAfterThrow = Object.keys(originals).every((k) => fake[k] === originals[k]);
// The page's own path, no console passed: the filter is installed once and left in place, and a reference ORT took
// during the first capture routes into whichever capture is running. The console is replaced by a fake first, so the
// result is written with process.stdout below.
const printedDefault = [];
for (const k of ["log", "info", "warn", "error", "debug"]) console[k] = (...a) => printedDefault.push([k, a.map(String).join(" ")]);
let held = null;
const d1 = await m.withOrtLogCapture(async () => { console.error(V); held = console.error; return "d1"; });
const wrapper = console.error;
held(V.replace("Number of nodes: 1", "Number of nodes: 7"));  // no capture running: dropped, never printed
held(E);                                                      // ORT's own error: printed
console.warn("[app] outside", 3);                             // anything else: printed
const d2 = await m.withOrtLogCapture(async () => { held(V.replace("Number of nodes: 1", "Number of nodes: 2")); return "d2"; });
out.defaultConsole = { d1, d2, printed: printedDefault, stays: console.error === wrapper && held === wrapper };
out.shapeOps = [...m.SHAPE_OPS].sort();
process.stdout.write(JSON.stringify(out) + "\n");
"""


def _require_toolchain_or_skip() -> None:
    missing = [n for n, ok in (("web/node_modules/.bin/esbuild", ESBUILD.exists()),
                               ("node", shutil.which("node") is not None)) if not ok]
    if not missing:
        return
    msg = f"{' and '.join(missing)} absent, so the ORT placement check cannot run. Run `npm ci` in web/. A SKIP, not a pass."
    if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
        pytest.fail(msg)
    pytest.skip(msg)


@pytest.fixture(scope="module")
def result() -> dict:
    _require_toolchain_or_skip()
    with tempfile.TemporaryDirectory(prefix="qsh-ortplacement-") as d:
        bundle = Path(d) / "ortPlacement.mjs"
        subprocess.run([str(ESBUILD), str(MODULE), "--bundle", "--format=esm", "--platform=node",
                        f"--outfile={bundle}", "--log-level=error"], cwd=WEB, check=True, capture_output=True)
        runner = Path(d) / "run.mjs"
        runner.write_text(RUNNER)
        r = subprocess.run(["node", str(runner), bundle.as_uri(), str(FIXTURE)], cwd=d, capture_output=True,
                           text=True, timeout=120)
        assert r.returncode == 0, r.stderr
        return json.loads(r.stdout)


def test_the_fixture_is_for_the_ort_the_page_pins() -> None:
    lock = json.loads((WEB / "package-lock.json").read_text())
    pinned = lock["packages"]["node_modules/onnxruntime-web"]["version"]
    assert json.loads(FIXTURE.read_text())["onnxruntime_web"] == pinned, (
        "onnxruntime-web moved: re-record ORT's placement lines (CS17 probe) before trusting the parser on it")


def test_int8_resnet18_counts_are_orts_own(result: dict) -> None:
    g = result["graphs"]["medical_breastmnist_resnet18_int8"]
    assert g["p"]["webgpuNodes"] == 176 and g["p"]["cpuNodes"] == 40
    assert g["p"]["memcpyNodes"] == {"webgpu": 57, "cpu": 0}
    assert g["p"]["cpuOpTypes"] == {"ConvInteger": 20, "DynamicQuantizeLinear": 18, "Concat": 1, "MatMulInteger": 1}
    assert g["graph"] == {"webgpu": 119, "cpu": 40, "total": 159}
    assert g["kind"] == "partly-webgpu"
    assert g["text"] == ("WebGPU, partly: 119 of 159 nodes; on the WASM CPU provider: compute 20 ConvInteger, "
                         "18 DynamicQuantizeLinear, 1 MatMulInteger; shape 1 Concat")


def test_telemanom_runs_half_its_nodes_on_the_cpu(result: dict) -> None:
    g = result["graphs"]["satellite_telemanom_fp32"]
    assert (g["p"]["webgpuNodes"], g["p"]["cpuNodes"]) == (17, 17)
    assert g["text"] == ("WebGPU, partly: 17 of 34 nodes; on the WASM CPU provider: compute 8 Slice, 2 Gather, 2 Mul; "
                         "shape 3 Concat, 2 Reshape")


def test_a_cpu_concat_alone_is_named_a_shape_op(result: dict) -> None:
    g = result["graphs"]["medical_breastmnist_resnet18_fp32"]
    assert g["graph"] == {"webgpu": 43, "cpu": 1, "total": 44}
    assert g["byKind"] == {"compute": [], "shape": [["Concat", 1]]}
    assert g["text"].endswith("on the WASM CPU provider: shape 1 Concat")


def test_all_on_webgpu_and_all_on_cpu(result: dict) -> None:
    assert result["graphs"]["finance_aml_mlp_large"]["kind"] == "all-webgpu"
    assert result["graphs"]["finance_aml_mlp_large"]["text"] == "WebGPU: all 8 nodes"
    cold = result["graphs"]["all_cpu_fallback"]
    assert cold["kind"] == "no-webgpu" and cold["graph"]["total"] == 148


def test_no_placement_lines_is_no_placement(result: dict) -> None:
    assert result["empty"] is None and result["unrelated"] is None


def test_the_capture_is_scoped_and_serialised(result: dict) -> None:
    c = result["capture"]
    # First capture: its V and its ANSI-coloured W are collected; the E line and unrelated output are printed.
    assert len(c["a"]["lines"]) == 2 and c["a"]["value"] == "a"
    assert c["a"]["lines"][0].endswith("Number of nodes: 1") and "[W:onnxruntime:" in c["a"]["lines"][1]
    # Second capture waited for the first: it holds only its own line.
    assert c["b"]["value"] == "b" and len(c["b"]["lines"]) == 1 and c["b"]["lines"][0].endswith("Number of nodes: 2")
    printed = [text for _, text in c["printed"]]
    assert any("[E:onnxruntime:" in t for t in printed)
    assert "[app] unrelated 2" in printed and "plain log" in printed
    assert not any("[V:onnxruntime:" in t or "[W:onnxruntime:" in t for t in printed)
    assert c["restored"] and c["restoredAfterThrow"] and "create failed" in c["threw"]


def test_the_default_console_filter_stays_and_follows_the_running_capture(result: dict) -> None:
    # ORT logs through the console function it first saw. A line written through that reference during the second
    # capture belongs to the second capture; the per-create patch this replaced put it in the first capture's array.
    d = result["defaultConsole"]
    assert d["d1"]["value"] == "d1" and len(d["d1"]["lines"]) == 1 and d["d1"]["lines"][0].endswith("Number of nodes: 1")
    assert d["d2"]["value"] == "d2" and len(d["d2"]["lines"]) == 1 and d["d2"]["lines"][0].endswith("Number of nodes: 2")
    printed = [text for _, text in d["printed"]]
    assert any("[E:onnxruntime:" in t for t in printed) and "[app] outside 3" in printed
    assert not any("[V:onnxruntime:" in t or "[W:onnxruntime:" in t for t in printed), (
        "an ORT line below error severity must be dropped when no capture is running, not printed")
    assert d["stays"], "the filter must be installed once and left on the console"


def test_shape_ops_stay_narrow(result: dict) -> None:
    # Slice, Gather, Transpose and Split move the model's values: counted as compute, the side that claims less.
    assert not {"Slice", "Gather", "Transpose", "Split", "ConvInteger", "MatMulInteger", "Mul"} & set(result["shapeOps"])


def test_the_session_and_badge_use_it() -> None:
    src = (WEB / "src" / "lib" / "onnxInference.ts").read_text()
    assert "Whether the Telemanom graph's ops all place on WebGPU is not settled" not in src
    assert "withOrtLogCapture(() => timed(0))" in src and "created = await timed(3);" in src
    assert 'placementKind(placement) === "no-webgpu"' in src
    badge = (WEB / "src" / "components" / "ProvenanceBadge.tsx").read_text()
    labels = re.search(r"const LABEL: Record<Provenance, string> = \{(.*?)\n\};", badge, re.S).group(1)
    states = re.findall(r'^\s+"?([a-z-]+)"?: "', labels, re.M)
    assert "measured-webgpu-partial" in states
    words = {4: "four", 5: "five", 6: "six"}
    assert f"The badge has exactly {words[len(states)]} states" in badge, "the header's count drifted from LABEL"
    page = (WEB / "src" / "pages" / "UseCasePage.tsx").read_text()
    assert 'metrics.published_model_placement_kind === "partly-webgpu"' in page
