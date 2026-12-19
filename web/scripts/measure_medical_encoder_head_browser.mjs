#!/usr/bin/env node
/**
 * The medical encoder-head pre-registration's criterion 5 (references/medical-encoder-head-preregistration.md;
 * scripts/check_medical_encoder_head.py browser): the 156 BreastMNIST test images, in a fresh Web Worker in headless
 * Chrome for every run, encoded by the exported ONNX encoder under onnxruntime-web's wasm build (the build the page loads
 * as `onnxruntime-web/wasm`, on one thread), and the latents' square head evaluated under CKKS by the page's square
 * module (src/lib/clientFHESquareTabular.ts) under each of its parameter sets. Each run is timed from creating the ONNX
 * session to the last decryption. Memory is the sum of the worker's WebAssembly memories (onnxruntime's and SEAL's), read
 * after the run (a wasm memory only grows, so that is its peak). The worker also reports how far its latents are from
 * the ones Python's onnxruntime computed for the same images.
 *
 * Usage: node web/scripts/measure_medical_encoder_head_browser.mjs ENCODER.onnx WEIGHTS.json IMAGES.f32 LATENTS.f32 N OUT.json [RUNS]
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
const CDP_PORT = Number(process.env.CDP_PORT ?? 9475);   // none of the gate's ports, nor the other harnesses'
const [encoderPath, weightsPath, imagesPath, latentsPath, nArg, outPath, runsArg] = process.argv.slice(2);
if (!encoderPath || !weightsPath || !imagesPath || !latentsPath || !nArg || !outPath) {
  console.error("usage: measure_medical_encoder_head_browser.mjs ENCODER.onnx WEIGHTS.json IMAGES.f32 LATENTS.f32 N OUT.json [RUNS]");
  process.exit(2);
}
const N = Number(nArg), RUNS = Number(runsArg ?? 3);
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

const WORKER = `
import * as ort from "onnxruntime-web/wasm";
import { runSquareTabular, scaleRow } from ${JSON.stringify(join(WEB, "src/lib/clientFHESquareTabular"))};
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
    const { encoder, w, images, ref, n, set } = e.data;
    const t0 = performance.now();
    const session = await ort.InferenceSession.create(encoder, { executionProviders: ["wasm"] });
    const out = await session.run({ input: new ort.Tensor("float32", images, [n, 1, 28, 28]) });
    const lat = out.latent.data;
    let maxAbs = 0;
    for (let i = 0; i < lat.length; i++) maxAbs = Math.max(maxAbs, Math.abs(lat[i] - ref[i]));
    const z = new Float64Array(n * w.n_in);
    for (let i = 0; i < n; i++) z.set(scaleRow(w, lat.subarray(i * w.n_in, (i + 1) * w.n_in)), i * w.n_in);
    const r = await runSquareTabular(w, z, n, set, () => {});
    const totalMs = performance.now() - t0;
    let mem = 0;
    for (const m of memories) mem += m.buffer.byteLength;
    self.postMessage({ ok: true, set, rows: r.rows, total_ms: totalMs, max_abs_error: r.maxAbsError,
      decisions_differ: r.decisionsDiffer, latent_max_abs_vs_python: maxAbs, memory_bytes: mem });
  } catch (err) {
    self.postMessage({ ok: false, error: String(err && err.stack || err) });
  }
};
`;

const PAGE = `<!doctype html><meta charset="utf-8"><title>medical encoder head, criterion 5</title>
<script type="module">
const encoder = await (await fetch("/encoder.onnx")).arrayBuffer();
const w = await (await fetch("/weights.json")).json();
const images = new Float32Array(await (await fetch("/images.f32")).arrayBuffer());
const ref = new Float32Array(await (await fetch("/latents.f32")).arrayBuffer());
window.__run = (set, n) => new Promise((ok, bad) => {
  const worker = new Worker("/worker.js", { type: "module" });
  worker.onmessage = (e) => { worker.terminate(); e.data.ok ? ok(e.data) : bad(e.data.error); };
  worker.onerror = (e) => { worker.terminate(); bad(String(e.message || e)); };
  worker.postMessage({ encoder: encoder.slice(0), w, images, ref, n, set });
});
window.__ready = { images: images.length, latents: ref.length, sets: Object.keys(w.ckks) };
</script>`;

await refuseABusyDebuggingPort(CDP_PORT, "measure_medical_encoder_head_browser.mjs");
const tmp = mkdtempSync(join(tmpdir(), "qsh-med-encoder-browser-"));
let server = null, chrome = null;
try {
  const sealWasm = join(WEB, "node_modules/node-seal/dist/seal_throws.wasm");
  const ortDist = join(WEB, "node_modules/onnxruntime-web/dist");
  const bundled = await build({
    stdin: { contents: WORKER, resolveDir: WEB, loader: "ts" },
    bundle: true, format: "esm", platform: "browser", write: false, logLevel: "error",
    // node-seal's Node-only branch imports these; in a browser that branch never runs, as in the site's own build.
    external: ["module", "fs", "path", "url", "crypto", "worker_threads", "node:*"],
    define: { "import.meta.env": '{"BASE_URL":"/"}' },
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
    "/weights.json": ["application/json", readFileSync(weightsPath)],
    "/images.f32": ["application/octet-stream", readFileSync(imagesPath)],
    "/latents.f32": ["application/octet-stream", readFileSync(latentsPath)],
  };
  server = createServer((req, res) => {
    const f = files[(req.url ?? "/").split("?")[0]];
    if (!f) { res.writeHead(404); res.end(); return; }
    // As the deployed site: cross-origin isolated, same-origin resources only.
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
  if (ready.images !== N * 784 || ready.latents % N !== 0) throw new Error(`the files hold ${ready.images} pixels, not ${N} images`);
  const out = { browser: version.product, user_agent: version.userAgent, rows: N, sets: {} };
  for (const set of ready.sets) {
    out.sets[set] = [];
    for (let k = 0; k < RUNS; k++) {
      const before = loadavg().map((x) => Math.round(x * 100) / 100);
      const r = await evaluate(`window.__run(${JSON.stringify(set)}, ${N})`);
      console.log(`${set} run ${k + 1}: ${r.rows} images, ${(r.total_ms / 1000).toFixed(2)} s session to last decryption, `
        + `max |err| ${r.max_abs_error.toExponential(2)}, latents vs Python ${r.latent_max_abs_vs_python.toExponential(2)}, `
        + `memory ${(r.memory_bytes / 1e9).toFixed(3)} GB; load ${before.join(" ")}`);
      out.sets[set].push({ ...r, load_average_before: before });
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
