// What happens past the headroom (Round 86, batch 27): the page's own tabular CKKS module, in node with the real
// node-seal, on batches of one row copied into every slot, which puts the row's whole value in the constant coefficient,
// and on telecom's own 2,048 flows one a slot. The rows are the bound record's witnesses
// (docs/measurements/square-network-logit-bounds-2026-12-04.json) and telecom's held-out flow 87. Writes
// docs/measurements/square-network-overflow-check-2026-12-04.json.
//
//   node web/scripts/square_overflow_check.mjs
import { createRequire } from "node:module";
import { mkdtempSync, readFileSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const REPO = resolve(WEB, "..");
const OUT = join(REPO, "docs/measurements/square-network-overflow-check-2026-12-04.json");
const { build } = createRequire(join(WEB, "package.json"))("esbuild");
const wasm = resolve(WEB, "node_modules/node-seal/dist/seal_throws.wasm");
const bundle = join(mkdtempSync(join(tmpdir(), "qsh-overflow-")), "bundle.mjs");
await build({
  stdin: { contents: `export * from ${JSON.stringify(resolve(WEB, "src/lib/clientFHESquareTabular"))};`, resolveDir: WEB, loader: "ts" },
  bundle: true, format: "esm", platform: "node", outfile: bundle, logLevel: "error",
  plugins: [{ name: "wasm-url", setup(b) {
    b.onResolve({ filter: /seal_throws\.wasm\?url$/ }, () => ({ path: "sealwasm", namespace: "wasmurl" }));
    b.onLoad({ filter: /.*/, namespace: "wasmurl" }, () => ({ contents: `export default ${JSON.stringify(wasm)};`, loader: "js" }));
  } }],
});
const m = await import(`file://${bundle}`);
const read = (p) => JSON.parse(readFileSync(join(REPO, p), "utf8"));
const bounds = read("docs/measurements/square-network-logit-bounds-2026-12-04.json").networks;
const fin = read("web/public/data/finance/square_student_weights.json");
const tel = read("web/public/data/telecom_nidd/square_network.json");
const tile = (z, n) => { const out = new Float64Array(z.length * n); for (let r = 0; r < n; r++) out.set(z, r * z.length); return out; };
const scaledLast = (w, a) => ({ ...w, w2: w.w2.map((row) => row.map((x) => x * a)), b2: w.b2.map((x) => x * a) });
const scaled = (w, rows) => { const z = new Float64Array(rows.length * w.n_in); rows.forEach((x, r) => z.set(m.scaleRow(w, x), r * w.n_in)); return z; };

async function trial(name, w, z, rows, set) {
  const t0 = performance.now();
  const r = await m.runSquareTabular(w, z, rows, set);
  const nOut = w.b2.length;
  let largest = 0, err = 0;
  for (let i = 0; i < rows * nOut; i++) {
    largest = Math.max(largest, Math.abs(r.plain[i]));
    err = Math.max(err, Math.abs(r.logits[i] - r.plain[i]));
  }
  const row = { name, set, rows, headroom: r.headroom, rows_over_headroom: r.rowsOverHeadroom,
                largest_plain_logit: largest, largest_decryption_error: err,
                errors_in_twice_the_headroom: err / (2 * r.headroom), decisions_changed: r.decisionsDiffer,
                seconds: Number(((performance.now() - t0) / 1000).toFixed(1)) };
  console.error(JSON.stringify(row));
  return row;
}

const finRow = Float64Array.from(bounds["finance_aml.square_student"].witness_row.z);
const telRow = Float64Array.from(bounds["telecom_nidd.square_network"].witness_row.z);
const flow87 = m.scaleRow(tel, tel.held_out.raw[87]);
const trials = [
  await trial("finance: the clip box's largest logit, in every slot", fin, tile(finRow, 4096), 4096, "A2"),
  await trial("finance with its last layer times 1.5: the same row (a check of the headroom)", scaledLast(fin, 1.5), tile(finRow, 4096), 4096, "A2"),
  await trial("telecom: the page's own 2,048 held-out flows, one a slot", tel, scaled(tel, tel.held_out.raw), tel.held_out.raw.length, "A2"),
  await trial("telecom: held-out flow 87, in every slot", tel, tile(flow87, 4096), 4096, "A2"),
  await trial("telecom: held-out flow 87, in every slot", tel, tile(flow87, 8192), 8192, "B"),
  await trial("telecom: the clip box's largest logit, in every slot", tel, tile(telRow, 8192), 8192, "B"),
];
const sealVersion = JSON.parse(readFileSync(join(WEB, "node_modules/node-seal/package.json"), "utf8")).version;
writeFileSync(OUT, JSON.stringify({
  _generated_by: "web/scripts/square_overflow_check.mjs; do not edit by hand",
  measured: new Date().toISOString().slice(0, 10), node: process.version, node_seal: sealVersion,
  module: "web/src/lib/clientFHESquareTabular.ts runSquareTabular, without refuseOverHeadroom",
  rows_from: "docs/measurements/square-network-logit-bounds-2026-12-04.json witness_row, and telecom's held_out.raw[87]",
  trials,
}, null, 1) + "\n");
console.log(`wrote ${OUT.slice(REPO.length + 1)}`);
