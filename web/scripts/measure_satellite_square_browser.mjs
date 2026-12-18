#!/usr/bin/env node
/**
 * The satellite square network's criterion 4 (references/satellite-forecaster-square-student-preregistration.md;
 * scripts/check_satellite_forecaster_square_student.py browser): on the page's whole stretch (8,640 rows of 48
 * standardised inputs), in a fresh Web Worker in headless Chrome for every run, the square network by the page's square
 * module (src/lib/clientFHESquareTabular.ts) under each of its parameter sets, against the ridge student by the page's
 * ridge path (`encryptedLinearBatch` in src/lib/clientFHE.ts, as src/lib/forecastStudent.ts calls it for every row).
 * Each run is timed from the call that generates the keys to the return after the last decryption, and the square
 * worker's WebAssembly memory is read after the run (a wasm memory only grows, so that is its peak). The ridge runs
 * first, then each set, so that every figure is from the same browser session.
 *
 * node-seal does not export its heap, so the worker wraps WebAssembly.instantiate and instantiateStreaming before the
 * module is loaded and keeps the Memory the instance exports.
 *
 * Usage: node web/scripts/measure_satellite_square_browser.mjs WEIGHTS.json RIDGE.json ROWS.json OUT.json [RUNS]
 *   WEIGHTS: the exported seed's square weights (the module's layout), RIDGE: {W, b} of the published ridge student,
 *   ROWS: {x: the stretch's feature rows}; OUT: each run's figures, the browser's version and the load average.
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
const CDP_PORT = Number(process.env.CDP_PORT ?? 9473);   // none of the gate's ports, nor the finance harness's
const [weightsPath, ridgePath, rowsPath, outPath, runsArg] = process.argv.slice(2);
if (!weightsPath || !ridgePath || !rowsPath || !outPath) {
  console.error("usage: measure_satellite_square_browser.mjs WEIGHTS.json RIDGE.json ROWS.json OUT.json [RUNS]");
  process.exit(2);
}
const RUNS = Number(runsArg ?? 3);
const sleep = (ms) => new Promise((ok) => setTimeout(ok, ms));

const WORKER = `
import { runSquareTabular, scaleRow } from ${JSON.stringify(join(WEB, "src/lib/clientFHESquareTabular"))};
import { encryptedLinearBatch } from ${JSON.stringify(join(WEB, "src/lib/clientFHE"))};
import { refuseABusyDebuggingPort, stopTheBrowserWithTheScript } from "./debugging_port.mjs";
let memory = null;
const keep = (r) => {
  const instance = r && r.instance ? r.instance : r;
  for (const v of Object.values(instance.exports)) if (v instanceof WebAssembly.Memory) memory = v;
  return r;
};
const streaming = WebAssembly.instantiateStreaming, plain = WebAssembly.instantiate;
if (streaming) WebAssembly.instantiateStreaming = (...a) => streaming.apply(WebAssembly, a).then(keep);
WebAssembly.instantiate = (...a) => plain.apply(WebAssembly, a).then(keep);
self.onmessage = async (e) => {
  try {
    const { kind, w, ridge, x, set } = e.data;
    if (kind === "ridge") {
      const t0 = performance.now();
      const enc = await encryptedLinearBatch(ridge.W, ridge.b, x, { maxCiphertexts: Math.ceil(x.length / 64) + 1 });
      const totalMs = performance.now() - t0;
      self.postMessage({ ok: true, kind, rows: enc.rows, ciphertexts: enc.ciphertexts, total_ms: totalMs,
        fhe_ms: enc.fheMs, max_abs_error: enc.maxAbsError, wasm_memory_bytes: memory ? memory.buffer.byteLength : null });
      return;
    }
    const z = new Float64Array(x.length * w.n_in);
    for (let i = 0; i < x.length; i++) z.set(scaleRow(w, x[i]), i * w.n_in);
    const t0 = performance.now();
    const r = await runSquareTabular(w, z, x.length, set, () => {});
    const totalMs = performance.now() - t0;
    self.postMessage({ ok: true, kind, set, rows: r.rows, blocks: r.blocks, total_ms: totalMs, key_ms: r.keyMs,
      key_bytes: r.keyBytes, max_abs_error: r.maxAbsError, wasm_memory_bytes: memory ? memory.buffer.byteLength : null });
  } catch (err) {
    self.postMessage({ ok: false, error: String(err && err.stack || err) });
  }
};
`;

const PAGE = `<!doctype html><meta charset="utf-8"><title>satellite square network, criterion 4</title>
<script type="module">
const w = await (await fetch("/weights.json")).json();
const ridge = await (await fetch("/ridge.json")).json();
const rows = await (await fetch("/rows.json")).json();
window.__run = (kind, set) => new Promise((ok, bad) => {
  const worker = new Worker("/worker.js", { type: "module" });
  worker.onmessage = (e) => { worker.terminate(); e.data.ok ? ok(e.data) : bad(e.data.error); };
  worker.onerror = (e) => { worker.terminate(); bad(String(e.message || e)); };
  worker.postMessage({ kind, w, ridge, x: rows.x, set });
});
window.__ready = { n: rows.x.length, sets: Object.keys(w.ckks) };
</script>`;

await refuseABusyDebuggingPort(CDP_PORT, "measure_satellite_square_browser.mjs");
const tmp = mkdtempSync(join(tmpdir(), "qsh-sat-square-browser-"));
let server = null, chrome = null;
try {
  const wasmPath = join(WEB, "node_modules/node-seal/dist/seal_throws.wasm");
  const bundled = await build({
    stdin: { contents: WORKER, resolveDir: WEB, loader: "ts" },
    bundle: true, format: "esm", platform: "browser", write: false, logLevel: "error",
    // node-seal's Node-only branch imports these; in a browser that branch never runs, as in the site's own build.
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
    "/seal.wasm": ["application/wasm", readFileSync(wasmPath)],
    "/weights.json": ["application/json", readFileSync(weightsPath)],
    "/ridge.json": ["application/json", readFileSync(ridgePath)],
    "/rows.json": ["application/json", readFileSync(rowsPath)],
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
  const out = { browser: version.product, user_agent: version.userAgent, rows: ready.n, ridge: [], square: {} };
  const one = async (kind, set) => {
    const before = loadavg().map((x) => Math.round(x * 100) / 100);
    const r = await evaluate(`window.__run(${JSON.stringify(kind)}, ${JSON.stringify(set)})`);
    console.log(`${kind}${set ? " " + set : ""}: ${r.rows} rows, ${(r.total_ms / 1000).toFixed(2)} s keys to last `
      + `decryption, max |err| ${r.max_abs_error.toExponential(2)}, wasm memory `
      + `${r.wasm_memory_bytes ? (r.wasm_memory_bytes / 1e9).toFixed(3) : "?"} GB; load ${before.join(" ")}`);
    if (r.rows !== ready.n) throw new Error(`${kind} ${set ?? ""} scored ${r.rows} of the ${ready.n} rows`);
    return { ...r, load_average_before: before };
  };
  for (let k = 0; k < RUNS; k++) out.ridge.push(await one("ridge", null));
  for (const set of ready.sets) {
    out.square[set] = [];
    for (let k = 0; k < RUNS; k++) out.square[set].push(await one("square", set));
  }
  writeFileSync(outPath, JSON.stringify(out) + "\n");
  ws.close();
} finally {
  if (chrome) chrome.kill();
  if (server) server.close();
  await sleep(300);
  rmSync(tmp, { recursive: true, force: true });
}
