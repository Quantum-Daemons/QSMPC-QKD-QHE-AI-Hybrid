#!/usr/bin/env node
/**
 * The medical encoder-head second pre-registration's browser stages (references/medical-encoder-head-second-
 * preregistration.md; scripts/check_medical_encoder_head_second.py): the test images, in a fresh Web Worker in headless
 * Chrome for every run, encoded by an exported ONNX encoder under onnxruntime-web's wasm build on one thread (the build
 * the page loads as `onnxruntime-web/wasm`), and the latents' head evaluated under CKKS by the page's own code:
 *
 * - a square head (`kind: "dense-bn-square-dense"`) by the square module (src/lib/clientFHESquareTabular.ts), under each
 *   of its parameter sets;
 * - an affine head (`kind: "linear"`, `W` and `b`) by the page's linear CKKS path (src/lib/clientFHE.ts
 *   `encryptedLinearBatch`, the page's own parameter set), at depth 1.
 *
 * Mode `timing` runs each set RUNS times (3 by the pre-registration) and reports the time from creating the ONNX session
 * to the last decryption and the sum of the worker's WebAssembly memories. Mode `fidelity` runs RUNS times (30), each
 * in a fresh worker and so with fresh keys, and reports each run's largest logit error against the plaintext logits
 * the same code computes, and the decisions that change where the plaintext margin exceeds twice that error. Either
 * mode reports how far the worker's latents are from the ones Python's onnxruntime computed.
 *
 * Usage: node web/scripts/measure_medical_encoder_second_browser.mjs ENCODER.onnx HEAD.json IMAGES.f32 LATENTS.f32 N SIZE OUT.json RUNS MODE
 */
import { spawn } from "node:child_process";
import { mkdtempSync, readFileSync, rmSync, writeFileSync } from "node:fs";
import { createServer } from "node:http";
import { createRequire } from "node:module";
import { loadavg, tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath } from "node:url";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const { build } = createRequire(join(WEB, "package.json"))("esbuild");
const CHROME = process.env.CHROME ?? "google-chrome";
const CDP_PORT = Number(process.env.CDP_PORT ?? 9476);   // none of the gate's ports, nor the other harnesses'
const [encoderPath, headPath, imagesPath, latentsPath, nArg, sizeArg, outPath, runsArg, mode] = process.argv.slice(2);
if (!encoderPath || !headPath || !imagesPath || !latentsPath || !nArg || !sizeArg || !outPath || !runsArg
    || !["timing", "fidelity"].includes(mode)) {
  console.error("usage: measure_medical_encoder_second_browser.mjs ENCODER.onnx HEAD.json IMAGES.f32 LATENTS.f32 N SIZE OUT.json RUNS timing|fidelity");
  process.exit(2);
}
const N = Number(nArg), SIZE = Number(sizeArg), RUNS = Number(runsArg);
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

const WORKER = `
import * as ort from "onnxruntime-web/wasm";
import { runSquareTabular, scaleRow } from ${JSON.stringify(join(WEB, "src/lib/clientFHESquareTabular"))};
import { encryptedLinearBatch } from ${JSON.stringify(join(WEB, "src/lib/clientFHE"))};
import { refuseABusyDebuggingPort, stopTheBrowserWithTheScript } from "./debugging_port.mjs";
const memories = new Set();
const keep = (r) => {
  const instance = r && r.instance ? r.instance : r;
  for (const v of Object.values(instance.exports)) if (v instanceof WebAssembly.Memory) memories.add(v);
  return r;
};
const streaming = WebAssembly.instantiateStreaming, plain = WebAssembly.instantiate;
if (streaming) WebAssembly.instantiateStreaming = (...a) => streaming.apply(WebAssembly, a).then(keep);
WebAssembly.instantiate = (...a) => plain.apply(WebAssembly, a).then(keep);
ort.env.wasm.numThreads = 1;
ort.env.wasm.proxy = false;
ort.env.wasm.wasmPaths = "/ort/";
self.onmessage = async (e) => {
  try {
    const { encoder, head, images, ref, n, size, set } = e.data;
    const t0 = performance.now();
    const session = await ort.InferenceSession.create(encoder, { executionProviders: ["wasm"] });
    const out = await session.run({ input: new ort.Tensor("float32", images, [n, 1, size, size]) });
    const lat = out.latent.data;
    const width = lat.length / n;
    let latentErr = 0;
    for (let i = 0; i < lat.length; i++) latentErr = Math.max(latentErr, Math.abs(lat[i] - ref[i]));
    // Both heads' outputs as flat row-major arrays of two logits a row: L decrypted, P the same code in the clear.
    const L = new Float64Array(2 * n), P = new Float64Array(2 * n);
    if (head.kind === "linear") {
      const rows = [];
      for (let i = 0; i < n; i++) rows.push(Array.from(lat.subarray(i * width, (i + 1) * width)));
      const perCt = Math.max(1, Math.floor(4096 / (1 << Math.ceil(Math.log2(Math.max(width, 2))))));
      const r = await encryptedLinearBatch(head.W, head.b, rows, { maxCiphertexts: Math.ceil(n / perCt) });
      if (r.rows !== n) throw new Error("the linear path scored " + r.rows + " of " + n + " rows");
      for (let i = 0; i < n; i++) for (let j = 0; j < 2; j++) { L[2 * i + j] = r.logits[i][j]; P[2 * i + j] = r.plainLogits[i][j]; }
    } else {
      const z = new Float64Array(n * head.n_in);
      for (let i = 0; i < n; i++) z.set(scaleRow(head, lat.subarray(i * head.n_in, (i + 1) * head.n_in)), i * head.n_in);
      const r = await runSquareTabular(head, z, n, set, () => {});
      if (r.rows !== n || r.logits.length !== 2 * n) throw new Error("the square module scored " + r.rows + " of " + n + " rows");
      L.set(r.logits); P.set(r.plain);
    }
    const totalMs = performance.now() - t0;
    let maxAbsError = 0;
    for (let k = 0; k < 2 * n; k++) maxAbsError = Math.max(maxAbsError, Math.abs(L[k] - P[k]));
    let changedBeyond = 0, differAny = 0;
    for (let i = 0; i < n; i++) {
      const pe = P[2 * i + 1] > P[2 * i] ? 1 : 0, ce = L[2 * i + 1] > L[2 * i] ? 1 : 0;
      if (pe !== ce) { differAny++; if (Math.abs(P[2 * i + 1] - P[2 * i]) > 2 * maxAbsError) changedBeyond++; }
    }
    let mem = 0;
    for (const m of memories) mem += m.buffer.byteLength;
    self.postMessage({ ok: true, set, rows: n, total_ms: totalMs, max_abs_error: maxAbsError,
      decisions_changed_beyond_twice_the_error: changedBeyond, decisions_differ_any_margin: differAny,
      latent_max_abs_vs_python: latentErr, memory_bytes: mem });
  } catch (err) {
    self.postMessage({ ok: false, error: String(err && err.stack || err) });
  }
};
`;

const PAGE = `<!doctype html><meta charset="utf-8"><title>medical encoder head, second pre-registration</title>
<script type="module">
const encoder = await (await fetch("/encoder.onnx")).arrayBuffer();
const head = await (await fetch("/head.json")).json();
const images = new Float32Array(await (await fetch("/images.f32")).arrayBuffer());
const ref = new Float32Array(await (await fetch("/latents.f32")).arrayBuffer());
window.__run = (set, n, size) => new Promise((ok, bad) => {
  const worker = new Worker("/worker.js", { type: "module" });
  worker.onmessage = (e) => { worker.terminate(); e.data.ok ? ok(e.data) : bad(e.data.error); };
  worker.onerror = (e) => { worker.terminate(); bad(String(e.message || e)); };
  worker.postMessage({ encoder: encoder.slice(0), head, images, ref, n, size, set });
});
window.__ready = { images: images.length, latents: ref.length, sets: head.kind === "linear" ? ["linear"] : Object.keys(head.ckks) };
</script>`;

await refuseABusyDebuggingPort(CDP_PORT, "measure_medical_encoder_second_browser.mjs");
const tmp = mkdtempSync(join(tmpdir(), "qsh-med-encoder-second-"));
let server = null, chrome = null;
try {
  const sealWasm = join(WEB, "node_modules/node-seal/dist/seal_throws.wasm");
  const ortDist = join(WEB, "node_modules/onnxruntime-web/dist");
  const bundled = await build({
    stdin: { contents: WORKER, resolveDir: WEB, loader: "ts" },
    bundle: true, format: "esm", platform: "browser", write: false, logLevel: "error",
    external: ["module", "fs", "path", "url", "crypto", "worker_threads", "node:*"],
    define: { "import.meta.env": '{"BASE_URL":"/"}' },
    loader: { ".json": "json" },
    plugins: [{ name: "wasm-url", setup(b) {
      b.onResolve({ filter: /seal_throws\.wasm\?url$/ }, () => ({ path: "sealwasm", namespace: "wasmurl" }));
      b.onLoad({ filter: /.*/, namespace: "wasmurl" }, () => ({ contents: 'export default "/seal.wasm";', loader: "js" }));
    } }],
  });
  const files = {
    "/": ["text/html", Buffer.from(PAGE)],
    "/worker.js": ["text/javascript", Buffer.from(bundled.outputFiles[0].contents)],
    "/seal.wasm": ["application/wasm", readFileSync(sealWasm)],
    "/ort/ort-wasm-simd-threaded.wasm": ["application/wasm", readFileSync(join(ortDist, "ort-wasm-simd-threaded.wasm"))],
    "/ort/ort-wasm-simd-threaded.mjs": ["text/javascript", readFileSync(join(ortDist, "ort-wasm-simd-threaded.mjs"))],
    "/encoder.onnx": ["application/octet-stream", readFileSync(encoderPath)],
    "/head.json": ["application/json", readFileSync(headPath)],
    "/images.f32": ["application/octet-stream", readFileSync(imagesPath)],
    "/latents.f32": ["application/octet-stream", readFileSync(latentsPath)],
  };
  server = createServer((req, res) => {
    const f = files[(req.url ?? "/").split("?")[0]];
    if (!f) { res.writeHead(404); res.end(); return; }
    res.writeHead(200, { "Content-Type": f[0], "Cross-Origin-Opener-Policy": "same-origin",
      "Cross-Origin-Embedder-Policy": "require-corp", "Cross-Origin-Resource-Policy": "same-origin",
      "Cache-Control": "no-store" });
    res.end(f[1]);
  });
  await new Promise((ok) => server.listen(0, "127.0.0.1", ok));
  const base = `http://127.0.0.1:${server.address().port}`;
  chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${CDP_PORT}`, `--user-data-dir=${join(tmp, "profile")}`,
    "--no-first-run", "--no-default-browser-check", "about:blank"], { stdio: "ignore" });
  stopTheBrowserWithTheScript(chrome, () => rmSync(tmp, { recursive: true, force: true }));
  let target = null;
  for (let k = 0; k < 100 && !target; k++) {
    try { target = (await (await fetch(`http://127.0.0.1:${CDP_PORT}/json`)).json()).find((t) => t.type === "page"); }
    catch { await sleep(100); }
  }
  if (!target) throw new Error("headless Chrome did not answer on its DevTools port");
  const ws = new WebSocket(target.webSocketDebuggerUrl);
  await new Promise((ok, bad) => { ws.onopen = ok; ws.onerror = bad; });
  let id = 0;
  const pending = new Map();
  ws.onmessage = (m) => { const msg = JSON.parse(m.data); if (msg.id && pending.has(msg.id)) { pending.get(msg.id)(msg); pending.delete(msg.id); } };
  const send = (method, params = {}) => new Promise((ok) => { const n = ++id; pending.set(n, ok); ws.send(JSON.stringify({ id: n, method, params })); });
  const evaluate = async (expression) => {
    const r = await send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true });
    if (r.result?.exceptionDetails) throw new Error(JSON.stringify(r.result.exceptionDetails).slice(0, 2000));
    return r.result?.result?.value;
  };
  const version = (await send("Browser.getVersion")).result;
  await send("Page.navigate", { url: `${base}/` });
  let ready = null;
  for (let k = 0; k < 300 && !ready; k++) { ready = await evaluate("window.__ready ?? null"); if (!ready) await sleep(100); }
  if (!ready) throw new Error("the harness page did not load its files");
  if (ready.images !== N * SIZE * SIZE || ready.latents % N !== 0) throw new Error(`the files hold ${ready.images} pixels, not ${N} images of ${SIZE} x ${SIZE}`);
  const out = { browser: version.product, user_agent: version.userAgent, rows: N, size: SIZE, mode, runs_per_set: RUNS,
    threads: 1, sets: {} };
  for (const set of ready.sets) {
    out.sets[set] = { runs: [] };
    for (let k = 0; k < RUNS; k++) {
      const before = loadavg().map((x) => Math.round(x * 100) / 100);
      const r = await evaluate(`window.__run(${JSON.stringify(set)}, ${N}, ${SIZE})`);
      console.log(`${set} ${mode} run ${k + 1}: ${r.rows} images, ${(r.total_ms / 1000).toFixed(2)} s, max |err| `
        + `${r.max_abs_error.toExponential(2)}, changed beyond 2x ${r.decisions_changed_beyond_twice_the_error}, `
        + `latents vs Python ${r.latent_max_abs_vs_python.toExponential(2)}, memory ${(r.memory_bytes / 1e9).toFixed(3)} GB; load ${before.join(" ")}`);
      out.sets[set].runs.push({ ...r, load_average_before: before });
    }
  }
  writeFileSync(outPath, JSON.stringify(out) + "\n");
  ws.close();
} finally {
  if (chrome) chrome.kill();
  if (server) server.close();
  await sleep(300);
  rmSync(tmp, { recursive: true, force: true });
}
