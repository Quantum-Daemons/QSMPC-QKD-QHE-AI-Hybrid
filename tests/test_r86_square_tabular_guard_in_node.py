"""The tabular CKKS module refuses rows that would wrap, before it encrypts anything (Round 86, batch 27).

`web/src/lib/clientFHESquareTabular.ts` computes every row's plaintext logits and the set's headroom (what the chain leaves
after the third rescale over twice the final scale) before it encrypts. Telecom's held-out flow 87 has a logit of
-37,304, past A2's headroom of 8,191.58 and inside B's of 524,282.95 (docs/measurements/square-network-logit-bounds-
2026-12-04.json). Run under the real node-seal:

- with `refuseOverHeadroom`, as the page's path always runs it, A2 stops before encrypting and says why;
- without it, A2 runs and counts the row; a lone row in one slot spreads over the coefficients and decrypts correctly,
  which is why the check is called sufficient, not necessary;
- B runs the same row with the refusal on, counts nothing and decrypts within the page's rule;
- the headroom the module computes from SEAL's chain is the one the record computes from SEAL's algorithm.
"""

from __future__ import annotations

import json
import os
import subprocess
import tempfile
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
RECORD = REPO / "docs" / "measurements" / "square-network-logit-bounds-2026-12-04.json"

HARNESS = r"""
import { createRequire } from "node:module";
import { readFileSync } from "node:fs";
import { resolve } from "node:path";
const WEB = process.argv[2], OUT = process.argv[3];
const { build } = createRequire(WEB + "/package.json")("esbuild");
const wasm = resolve(WEB, "node_modules/node-seal/dist/seal_throws.wasm");
await build({
  stdin: { contents: `export * from ${JSON.stringify(resolve(WEB, "src/lib/clientFHESquareTabular"))};`,
           resolveDir: WEB, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: OUT, logLevel: "error",
  plugins: [{ name: "wasm-url", setup(b) {
    b.onResolve({ filter: /seal_throws\.wasm\?url$/ }, () => ({ path: "sealwasm", namespace: "wasmurl" }));
    b.onLoad({ filter: /.*/, namespace: "wasmurl" },
             () => ({ contents: `export default ${JSON.stringify(wasm)};`, loader: "js" }));
  } }],
});
const m = await import(`file://${OUT}`);
const w = JSON.parse(readFileSync(resolve(WEB, "public/data/telecom_nidd/square_network.json"), "utf8"));
const z = m.scaleRow(w, w.held_out.raw[87]);
const out = {
  share: m.HEADROOM_SHARE,
  headroom: { A2: m.squareHeadroom([281474976694273, 17179410433, 17179672577, 17179754497, 4503599627124737], 34),
              B: m.squareHeadroom([1152921504606683137, 1099507695617, 1099508121601, 1099510054913, 1152921504606748673], 40) },
  plain87: m.plainLogits(w, z),
};
try {
  await m.runSquareTabular(w, z, 1, "A2", undefined, { refuseOverHeadroom: true });
  out.refused = null;
} catch (e) { out.refused = String(e.message); }
const a2 = await m.runSquareTabular(w, z, 1, "A2");
out.a2 = { headroom: a2.headroom, rowsOverHeadroom: a2.rowsOverHeadroom, maxAbsError: a2.maxAbsError, decisionsDiffer: a2.decisionsDiffer };
const b = await m.runSquareTabular(w, z, 1, "B", undefined, { refuseOverHeadroom: true });
out.b = { headroom: b.headroom, rowsOverHeadroom: b.rowsOverHeadroom, maxAbsError: b.maxAbsError, decisionsDiffer: b.decisionsDiffer };
console.log(JSON.stringify(out));
"""


@pytest.fixture(scope="module")
def run() -> dict:
    missing = [p for p in ("node_modules/.bin/esbuild", "node_modules/node-seal") if not (WEB / p).exists()]
    if missing:
        msg = f"{', '.join(missing)} absent under web/, so the guard cannot run. This is a SKIP, not a pass."
        if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
            pytest.fail(msg + " QSH_REQUIRE_BROWSER_GATES=1 is set, so this is a failure.")
        pytest.skip(msg)
    with tempfile.TemporaryDirectory() as tmp:
        harness = Path(tmp) / "harness.mjs"
        harness.write_text(HARNESS)
        res = subprocess.run(["node", str(harness), str(WEB), str(Path(tmp) / "bundle.mjs")],
                             capture_output=True, text=True, timeout=600)
        assert res.returncode == 0, res.stderr[-2000:]
        return json.loads(res.stdout.strip().splitlines()[-1])


def test_the_module_computes_the_records_headroom(run) -> None:
    rec = json.loads(RECORD.read_text())["networks"]["telecom_nidd.square_network"]["sets"]
    assert run["headroom"]["A2"] == pytest.approx(rec["A2"]["headroom"], rel=1e-12)
    assert run["headroom"]["B"] == pytest.approx(rec["B"]["headroom"], rel=1e-12)
    assert run["a2"]["headroom"] == pytest.approx(rec["A2"]["headroom"], rel=1e-12)
    assert run["b"]["headroom"] == pytest.approx(rec["B"]["headroom"], rel=1e-12)
    assert run["share"] == 0.99


def test_flow_87_is_past_a2_and_inside_b(run) -> None:
    largest = max(abs(v) for v in run["plain87"])
    assert largest == pytest.approx(37303.6, abs=0.1)
    assert run["share"] * run["headroom"]["A2"] < largest < run["share"] * run["headroom"]["B"]


def test_the_page_path_refuses_before_encrypting(run) -> None:
    msg = run["refused"]
    assert msg is not None, "A2 ran a row past its headroom with the refusal on"
    assert "1 of 1 rows reach 99 percent of what parameter set A2 leaves" in msg
    assert "8191.58" in msg and "nothing was encrypted" in msg


def test_without_the_refusal_the_row_is_counted_and_a_lone_row_decrypts(run) -> None:
    assert run["a2"]["rowsOverHeadroom"] == 1
    # One row in one slot: its value spreads over the coefficients, so it does not wrap; the check is only sufficient.
    assert run["a2"]["maxAbsError"] < 1e-3 and run["a2"]["decisionsDiffer"] == 0


def test_b_runs_the_same_row_with_the_refusal_on(run) -> None:
    assert run["b"]["rowsOverHeadroom"] == 0
    assert run["b"]["maxAbsError"] < 1e-3 and run["b"]["decisionsDiffer"] == 0
