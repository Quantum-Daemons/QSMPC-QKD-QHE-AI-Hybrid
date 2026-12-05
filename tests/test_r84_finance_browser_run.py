"""Round 84: the browser's finance run encrypts and explains the four-column model, and the QCNN
gets its own columns: since its Round 84 retrain, the same four. Since F7b (Round 86) the encrypted
steps score an AMLworld transaction, and since Round 86's batch 6 the QCNN reads eight of that same
transaction's inputs.

WHY THIS EXISTS

`realData.realInput("finance_aml")` sliced every row, every space and the SHAP reference point to
eight columns, and `FEATURE_NAMES` named the eight. With the model refitted on four columns
(`tests/test_r84_finance_paysim_model.py`), a slice to the model's own width is what keeps the CKKS
row, the SHAP bars and the reference point in one space, while the finance QCNN artifact, fed by
position, must receive exactly the raw columns it was trained on. Those were the eight until the
artifact was retrained on the model's four (tests/test_r84_qcnnfin_four_columns.py); this file's two
QCNN checks were updated with it. Both are checked by RUNNING the browser code in node: `realInput`
on its own, and the pipeline through `private_inference` with the CKKS default and with the trained
QCNN selected.

WHAT EACH FAILS ON AT THE BASE COMMIT (de1111c)

- `realInput` returns eight values, eight names and an eight-wide baseline (the payload's), so
  `values`, `names` and `baseline` are not four wide.
- The explanation's bars include `device_risk` (the base model's top driver) and the run's XAI log
  line names it.
- The trained QCNN still running on finance is a no-regression guard: it held at the base commit,
  where the payload's only block was eight wide, and must hold now that `samples` is four wide. It
  runs at the artifact's four wires since the retrain.

The garbled-circuit argmax is a gitignored wasm build, so a plaintext argmax stands in for it here,
as in tests/test_r84_integrator_wiring.py; nothing below asserts anything about it.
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
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
#: The finance QCNN's inputs since Round 86's batch 6: eight of AMLworld's 114, chosen on the fit window before any circuit
#: was trained (references/finance-qcnn-amlworld-preregistration.md).
EIGHT = ["format_risk", "pair_log_same_direction", "pair_first_contact", "dst_in_uniq_4320", "dst_bank_diversity",
         "src_out_uniq_60", "src_out_mean_60", "src_out_mean_360"]

HARNESS = r"""
import { createRequire } from "node:module";
import { mkdtempSync, readFileSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join, resolve } from "node:path";
import { pathToFileURL } from "node:url";
const WEB = process.argv[2];
const { build } = createRequire(WEB + "/package.json")("esbuild");
const dir = mkdtempSync(join(tmpdir(), "qsh-r84-fin-"));
const out = join(dir, "bundle.mjs");
const sealWasm = resolve(WEB, "node_modules/node-seal/dist/seal_throws.wasm");
await build({
  stdin: { contents: `export { runClientPipeline } from ${JSON.stringify(resolve(WEB, "src/lib/clientCompute"))};
export { realInput } from ${JSON.stringify(resolve(WEB, "src/lib/realData"))};`,
           resolveDir: WEB, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: out, logLevel: "error",
  define: { "import.meta.env": '{"BASE_URL":"/"}', "process.env.NODE_ENV": '"production"' },
  plugins: [{ name: "node-stand-ins", setup(b) {
    b.onResolve({ filter: /seal_throws\.wasm\?url$/ }, () => ({ path: "sealwasm", namespace: "wasmurl" }));
    b.onLoad({ filter: /.*/, namespace: "wasmurl" },
             () => ({ contents: `export default ${JSON.stringify(sealWasm)};`, loader: "js" }));
    b.onResolve({ filter: /(^|\/)clientMPC$/ }, () => ({ path: "fakempc", namespace: "fakempc" }));
    b.onLoad({ filter: /.*/, namespace: "fakempc" }, () => ({ loader: "js", contents: `
      export async function warmMPC() {}
      export async function secureArgmax(l) {
        let b = 0; for (let i = 1; i < l.length; i++) if (l[i] > l[b]) b = i;
        return { out: [b], compares: Math.max(0, l.length - 1), commBytes: 0, mpcMs: 0, messages: 0, clearOut: [b] };
      }` }));
    b.onResolve({ filter: /\.wasm\?url$|qsh_mpc\.js$/ }, (a) => ({ path: a.path, namespace: "stub" }));
    b.onLoad({ filter: /.*/, namespace: "stub" }, () => ({ contents: "export default '';", loader: "js" }));
  } }],
});
globalThis.fetch = async (url) => {
  const p = String(url);
  const miss = { ok: false, status: 404, headers: { get: () => null },
                 json: async () => { throw new Error("404"); }, text: async () => "" };
  if (/^[a-z]+:/i.test(p)) return miss;
  let text;
  try { text = readFileSync(join(WEB, "public", p.replace(/^\/+/, "")), "utf8"); } catch { return miss; }
  return { ok: true, status: 200, headers: { get: () => "application/json" },
           json: async () => JSON.parse(text), text: async () => text };
};
const m = await import(pathToFileURL(out).href);
rmSync(dir, { recursive: true, force: true });
// A fixed draw: realInput takes the run's seeded uniform, so u = 0.37 picks row floor(0.37 * 8192) of AMLworld's rows
// and row floor(0.37 * 400) of PaySim's for the QCNN.
const one = await m.realInput("finance_aml", () => 0.37);
const result = { realInput: { values: one.values, names: one.names, baseline: one.baseline,
                              bySpace: one.bySpace, model: one.model, raw: one.raw, label: one.label,
                              qcnnRowNote: one.qcnnRowNote, definitions: one.definitions } };
for (const run of [{ name: "ckks", config: { seed: 0, qfl: true } },
                   { name: "qcnn", config: { seed: 0, qfl: true, inference: "qcnn" } }]) {
  const logs = [], metrics = {};
  const artifacts = await new Promise((done) => {
    const timer = setTimeout(() => done(null), 600_000);
    m.runClientPipeline("finance_aml", run.config, {
      onEvent: (e) => {
        if (e.type === "log") logs.push([e.stage, String(e.message ?? "")]);
        if (e.type === "metric") (metrics[e.stage] ??= {})[e.data.name] = e.data.value;
      },
      onEnd: (s) => { clearTimeout(timer); done(s.artifacts); },
    });
  });
  result[run.name] = { logs, metrics, explanation: artifacts?.explanation ?? null,
                       primary: artifacts?.primary_inference ?? null,
                       explainsClass: artifacts?.explanation_is_of_reported_class ?? null };
}
console.log(JSON.stringify(result));
process.exit(0);
"""


def _require_node_or_skip() -> None:
    missing = [name for name, ok in (("web/node_modules/.bin/esbuild", ESBUILD.exists()),
                                     ("node", shutil.which("node") is not None)) if not ok]
    if not missing:
        return
    msg = f"{' and '.join(missing)} absent, so the browser pipeline cannot run. This is a SKIP, not a pass."
    if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
        pytest.fail(msg)
    pytest.skip(msg)


@pytest.fixture(scope="module")
def run(tmp_path_factory) -> dict:
    _require_node_or_skip()
    script = tmp_path_factory.mktemp("r84fin") / "harness.mjs"
    script.write_text(HARNESS)
    proc = subprocess.run(["node", str(script), str(WEB)], cwd=WEB, capture_output=True, text=True,
                          timeout=900)
    assert proc.returncode == 0, f"the browser pipeline did not run:\n{proc.stderr[-3000:]}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_real_input_is_the_square_networks_row_and_the_qcnns_eight_inputs_of_it(run) -> None:
    """Since F7b (Round 86; the owner's choice of 2026-11-25): the transaction is an AMLworld test-window row, scaled and
    clipped as F7b's square network reads it. Since Round 86's batch 6 (the owner's choice of 2026-11-26) the QCNN reads
    the same transaction, at the eight of its inputs the circuit was trained on, in raw units and in the circuit's order
    (`bySpace.raw`), which the run says. From F7b until then it read a PaySim row of its own, drawn by the same number."""
    held = json.loads((WEB / "public" / "data" / "finance" / "student_heldout.json").read_text())
    net = json.loads((WEB / "public" / "data" / "finance" / "square_student_weights.json").read_text())
    w = json.loads((WEB / "public" / "data" / "finance" / "qcnn_weights.json").read_text())
    one = run["realInput"]
    idx = int(0.37 * len(held["samples"]))
    assert one["names"] == held["feature_names"] and len(one["values"]) == 114 == net["n_in"]
    raw = held["samples"][idx]
    want = [max(-net["clip"], min(net["clip"], (x - c) / (s or 1))) for x, c, s in zip(raw, net["centre"], net["scale"], strict=True)]
    assert max(abs(a - b) for a, b in zip(one["values"], want, strict=True)) < 1e-12
    assert one["raw"] == raw and one["label"] == held["labels"][idx]
    assert len(one["baseline"]) == 114 and "model" not in one
    assert w["input_space"] == "raw" and set(one["bySpace"]) == {"raw"}
    assert one["bySpace"]["raw"] == [raw[held["feature_names"].index(n)] for n in w["feature_names"]]
    assert len(one["bySpace"]["raw"]) == 8 == w["n_features"] == w["n_qubits"] and w["feature_names"] == EIGHT
    assert "the same transaction at its eight inputs" in one["qcnnRowNote"]
    assert set(one["definitions"]) == set(held["feature_names"])


def test_the_ckks_run_encrypts_and_explains_the_square_network(run) -> None:
    r = run["ckks"]
    pi = r["metrics"]["private_inference"]
    assert pi["explanation_model"] == "square network (served with the page) that replaced the linear student"
    assert str(pi["fhe_model"]).startswith("AMLworld square network (served with the page)")
    assert pi["primary_inference_backend"] == "ckks"
    assert pi["inference_model"] == "finance_aml.square_network" and pi["fhe_bench_scale"] == 1
    names = run["realInput"]["names"]
    exp = r["explanation"]
    assert exp and exp["method"] == "exact-quadratic-shap"
    assert all(f["feature"] in names for f in exp["top_features"])
    assert exp["efficiency_gap"] < 1e-8
    driver = next(m for s, m in r["logs"] if m.startswith("XAI: top driver = "))
    # The name, then its signed contribution and direction (Round 86).
    name, _, tail = driver.removeprefix("XAI: top driver = ").partition(" (contribution ")
    assert name in names, driver
    assert tail.endswith(("toward class 1)", "toward class 0)")), driver
    assert any(m.startswith("rows: the QCNN backend reads the same transaction at its eight inputs") for _, m in r["logs"])
    # The federated stage still federates over the bundled PaySim sample.
    fed = r["metrics"]["federated_training"]
    assert fed["federated_accuracy_source"] == "bundled finance_aml sample, 400 rows"


def test_the_trained_qcnn_runs_on_its_eight_raw_inputs(run) -> None:
    """Updated in Round 84 (qcnnfin) for the four-wire PaySim retrain, and in Round 86's batch 6 for the AMLworld circuit
    the page loads since the owner's choice of 2026-11-26: eight wires."""
    pi = run["qcnn"]["metrics"]["private_inference"]
    assert pi["primary_inference_backend"] == "qcnn-trained", pi
    assert pi["qcnn_qubits"] == 8
    assert run["qcnn"]["primary"]["backend"] == "qcnn-trained"


def test_the_explanation_flag_follows_the_backend_that_surfaced_the_class(run) -> None:
    """Round 84, deferred from Round 83: on the CKKS path the bars explain the reported class.

    The encrypted stage set `explanation_is_of_reported_class` false on every run, so the SHAP panel
    told a visitor that the class came from "a different computation" when CKKS had evaluated the
    very model the bars explain and reported its argmax. It is false only when the trained QCNN
    surfaced the class.
    """
    ckks, qcnn = run["ckks"], run["qcnn"]
    assert ckks["primary"]["backend"] == "ckks"
    assert ckks["metrics"]["private_inference"]["fhe_model"].startswith("AMLworld square network (served with the page)")
    assert ckks["explainsClass"] is True
    assert qcnn["primary"]["backend"] == "qcnn-trained"
    assert qcnn["explainsClass"] is False
