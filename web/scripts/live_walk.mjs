// The site walked as a visitor would, every page in headless Chrome, and each result read (Round 86, the owner's choice
// of 2026-12-02). It complements scripts/check_csp.mjs, which presses everything under the Content-Security-Policy and
// fails on a violation but reads no result:
//
//   node scripts/live_walk.mjs http://localhost:4183     the gate's client-only build under the image's Caddy (step 8b)
//   node scripts/live_walk.mjs https://<public name>      the deployed site, after a deploy
//
// What it does, page by page (the pages, use cases and buttons come from scripts/walk_targets.mjs):
//   * each use case: the run to its last stage, the event log (lines, PASS, any FAIL, and any published model that did
//     not run, which has no FAIL to read: on 2026-12-04 the finance sample's download broke off and the walk passed),
//     the metrics table (no empty or not-a-number value), every published model's re-score, then each button that
//     appears after a run, pressed and
//     waited for until its label comes back, with the lines it added read for FAIL, NaN and alerts; then every other
//     button that runs or loads something (the rule in walk_targets.mjs that the CSP walk uses), on every tab, the same way;
//   * the trained QCNN under CKKS where the page offers it: the class from the decrypted readout must match the circuit
//     in the clear; the medical client-encoder card: all six choices within the pre-registered bound, no decision changed;
//   * the validations page: each button, and its result must not read false;
//   * on every page, after the run: each tab clicked and its panel read, every collapsible section opened and read (and
//     closed again), the page scrolled from top to bottom with the text read at each step, every chart counted (a
//     recharts surface with no marks is noted), each chart that offers a keyboard readout focused and moved with the
//     arrow keys and its readout read, every table cell read;
//   * all along: console errors and uncaught exceptions of the page and its workers, CSP violations, and every request:
//     a request other than GET or HEAD fails, as does a host other than the site, the Hub and its CDN during a run.
// A value that reads NaN, undefined, Infinity or [object Object] anywhere fails. WALK_ONLY=finance_aml,/validations walks
// only those; WALK_OUT=<file> writes the full report as JSON. WALK_TEXT_DIR=<dir> writes, for each page, the text a
// reader sees once the walk has opened every section, then each tab's panel, to <dir>/<page>.txt: the copy a content
// review reads (2026-12-04). It names no host: the site is its first argument.
import { spawn } from "node:child_process";
import { mkdirSync, mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { refuseABusyDebuggingPort, stopTheBrowserWithTheScript } from "./debugging_port.mjs";
import { ACTION_SKIP, ACTION_START, ALLOWED_HOSTS, ENCODER_CARD, MUST_PRESS, OTHER_PAGES, QCNN_CKKS, USE_CASES, VALIDATIONS }
  from "./walk_targets.mjs";

const BASE = (process.argv[2] ?? "http://localhost:4183").replace(/\/$/, "");
// The QRNG stream's buttons, a health test's trip as its table prints it, and the card's line under the table once a
// test has failed with no fault injected (components/QrngHealthLive.tsx: an injected fault adds ', with the fault').
const STREAM_START = "Start the stream", STREAM_AGAIN = "Start again";
const HEALTH_TRIP = /^(Repetition count|Adaptive proportion)\b.*\bFAILED at sample [\d,]+$/;
const TRIPPED_UNFAULTED = /^[\d,]+ samples, [\d.]+% ones\. A failed test takes the source offline/;
const SITE_HOST = new URL(BASE).host;
const CHROME = process.env.CHROME ?? "google-chrome";
const PORT = Number(process.env.CDP_PORT ?? 9358);
const ONLY = process.env.WALK_ONLY ? process.env.WALK_ONLY.split(",") : null;
const TEXT_DIR = process.env.WALK_TEXT_DIR || null;
const wanted = (key) => !ONLY || ONLY.includes(key) || ONLY.includes(`/usecase/${key}`);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

// The helpers each page gets after it loads: written once, installed on every navigation.
const HELPERS = `window.__walk = (() => {
  const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
  const BAD = /\\b(NaN|undefined|Infinity)\\b|\\[object Object\\]/;
  const main = () => document.querySelector("main") || document.body;
  const badLines = (root) => (root.innerText || "").split("\\n").map((l) => l.trim()).filter((l) => l && BAD.test(l)).map((l) => l.slice(0, 160));
  const MARKS = ".recharts-scatter-symbol, .recharts-curve, .recharts-bar-rectangle, .recharts-rectangle, .recharts-area-area, .recharts-dot, .recharts-sector, .recharts-reference-dot";
  const charts = (root) => {
    const rc = [...root.querySelectorAll("svg.recharts-surface")];
    // A chart in a closed section or a hidden tab draws at width 0, so only a chart on screen counts as having no marks;
    // a scatter whose points are drawn on a canvas layer beside its surface (CanvasMarks) counts as drawn.
    const shown = (s) => { const r = s.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
    const drawn = (s) => s.querySelectorAll(MARKS).length > 0 || !!s.closest(".chart-with-readout, .recharts-wrapper")?.parentElement?.querySelector("canvas");
    return { recharts: rc.length, emptyRecharts: rc.filter((s) => shown(s) && !drawn(s)).length,
             svg: [...root.querySelectorAll("svg")].filter((s) => !s.closest("button") && s.getBoundingClientRect().width > 60).length,
             canvas: root.querySelectorAll("canvas").length,
             badTicks: rc.flatMap((s) => [...s.querySelectorAll("text")].map((t) => t.textContent).filter((t) => BAD.test(t))).slice(0, 5) };
  };
  const tables = (root) => {
    const cells = [...root.querySelectorAll("table td, table th")];
    return { tables: root.querySelectorAll("table").length, cells: cells.length,
             badCells: cells.map((c) => c.textContent.trim()).filter((t) => BAD.test(t)).slice(0, 5) };
  };
  const scan = (root = main()) => ({ bad: badLines(root).slice(0, 6), charts: charts(root), tables: tables(root) });
  const log = () => {
    const lines = [...document.querySelectorAll(".log .log-line")].map((l) => l.textContent);
    return { lines: lines.length, pass: lines.filter((l) => /\\bPASS\\b/.test(l)).length,
             fail: lines.filter((l) => /\\bFAIL\\b/.test(l)).map((l) => l.slice(0, 160)).slice(0, 4),
             notRun: lines.filter((l) => /did NOT run here/.test(l)).map((l) => l.slice(0, 200)).slice(0, 4) };
  };
  const metrics = () => {
    const card = [...document.querySelectorAll(".card")].find((c) => c.querySelector("h3")?.textContent.trim() === "Metrics");
    if (!card) return null;
    const rows = [...card.querySelectorAll("tr")].map((tr) => [tr.querySelector("th")?.textContent.trim(), tr.querySelector("td")?.textContent.trim()]);
    return { rows: rows.length, bad: rows.filter(([, v]) => !v || BAD.test(v)).map(([k, v]) => k + "=" + v).slice(0, 6) };
  };
  // A chart that shows its values only under the pointer (UX78, 2026-12-03): a scatter drawn on a canvas layer (CanvasMarks)
  // has no keyboard layer, so the pointer is moved onto a drawn pixel of the canvas, which picks the nearest point within
  // 8 px; any other chart whose keyboard layer said nothing gets the pointer over its first drawn mark. Returns the line.
  const hover = async (box, line) => {
    const canvas = [...box.querySelectorAll("canvas")].find((c) => c.width > 0 && c.height > 0 && c.getBoundingClientRect().width > 0);
    let el = null, cx = 0, cy = 0;
    if (canvas) {
      const ctx = canvas.getContext("2d");
      if (!ctx) return null;
      const r = canvas.getBoundingClientRect();
      const { data, width, height } = ctx.getImageData(0, 0, canvas.width, canvas.height);
      let at = null;
      for (let y = 0; y < height && !at; y += 2) for (let x = 0; x < width; x += 2) if (data[(y * width + x) * 4 + 3] > 0) { at = [x, y + 2]; break; }
      if (!at) return "";
      el = canvas; cx = r.left + at[0] * (r.width / width); cy = r.top + at[1] * (r.height / height);
    } else {
      const mark = [...box.querySelectorAll(MARKS)].find((m) => { const b = m.getBoundingClientRect(); return b.width > 0 || b.height > 0; });
      el = box.querySelector(".recharts-wrapper");
      if (!mark || !el) return null;
      const b = mark.getBoundingClientRect();
      cx = b.left + b.width / 2; cy = b.top + b.height / 2;
    }
    const opts = { clientX: cx, clientY: cy, bubbles: true, pointerType: "mouse" };
    for (const type of ["pointerover", "pointermove"]) el.dispatchEvent(new PointerEvent(type, opts));
    for (const type of ["mouseenter", "mousemove"]) el.dispatchEvent(new MouseEvent(type, opts));
    await sleep(150);
    return line.innerText.trim();
  };
  // Each chart that offers a keyboard readout: focus its surface, press the right arrow twice, and read the line under it;
  // a chart whose values show only under the pointer is read by hover() instead.
  const readouts = async (root = main()) => {
    const boxes = [...root.querySelectorAll(".chart-with-readout")];
    const out = { charts: boxes.length, read: 0, hovered: 0, silent: 0, bad: [] };
    const count = (text, by) => {
      if (!text || !/\\d/.test(text)) { out.silent++; return; }
      if (BAD.test(text)) { out.bad.push(text.slice(0, 120)); return; }
      out.read++; if (by === "pointer") out.hovered++;
    };
    for (const box of boxes) {
      const line = box.querySelector(".chart-readout");
      if (!line) { out.silent++; continue; }
      if (box.querySelector("canvas")) { count(await hover(box, line), "pointer"); continue; }
      const target = box.querySelector("svg.recharts-surface[tabindex], .recharts-wrapper[tabindex], [tabindex='0']");
      let text = "";
      if (target) {
        target.focus();
        for (let k = 0; k < 2; k++) { target.dispatchEvent(new KeyboardEvent("keydown", { key: "ArrowRight", code: "ArrowRight", bubbles: true })); await sleep(120); }
        text = line.innerText.trim();
        target.blur();
      }
      if (text && /\\d/.test(text)) count(text, "keyboard");
      else count(await hover(box, line), "pointer");
    }
    return out;
  };
  // Every collapsible section in <main>: <details> opened, disclosure buttons expanded; read; then put back.
  const openAll = async () => {
    const root = main();
    const det = [...root.querySelectorAll("details:not([open])")];
    det.forEach((d) => { d.open = true; });
    const toggles = [...root.querySelectorAll('button[aria-expanded="false"]')].filter((b) => !b.closest("nav, aside"));
    for (const b of toggles) { b.click(); await sleep(150); }
    await sleep(600);
    const seen = scan(root);
    det.forEach((d) => { d.open = false; });
    for (const b of toggles) if (b.getAttribute("aria-expanded") === "true") { b.click(); await sleep(80); }
    return { details: det.length, toggles: toggles.length, ...seen };
  };
  // The page from top to bottom, a screen at a time, reading the text at each step (charts that draw when seen draw here).
  const scrollThrough = async () => {
    const bad = new Set(); let y = 0, steps = 0;
    while (y < document.documentElement.scrollHeight && steps < 300) {
      window.scrollTo(0, y); await sleep(200);
      for (const l of badLines(main())) bad.add(l);
      y += Math.max(200, Math.floor(window.innerHeight * 0.8)); steps++;
    }
    window.scrollTo(0, 0);
    return { steps, bad: [...bad].slice(0, 6), charts: charts(main()) };
  };
  // Each tab in turn: its own panel (aria-controls) read, its charts' readouts read.
  const tabs = async (withText = false) => {
    const out = [];
    const n = document.querySelectorAll("[role=tab]").length;
    for (let i = 0; i < n; i++) {
      const t = document.querySelectorAll("[role=tab]")[i];
      t.click(); await sleep(1300);
      const panel = document.getElementById(t.getAttribute("aria-controls") || "") || main();
      out.push({ tab: t.textContent.trim().slice(0, 48), ...scan(panel), readouts: await readouts(panel),
        ...(withText ? { text: panel.innerText } : {}) });
    }
    return out;
  };
  const startButton = () => [...document.querySelectorAll("button")].find((x) => x.textContent.trim() === "▶ Start");
  const stageText = () => [...document.querySelectorAll("*")].find((e) => e.children.length === 0 && /\\b\\d+ of \\d+ stages done\\b/.test(e.textContent))?.textContent.trim() || "";
  const run = async (maxMs) => {
    for (let i = 0; i < 40 && !startButton(); i++) await sleep(500);
    const b = startButton();
    if (!b || b.disabled) return { error: "no Start button to press" };
    const t0 = performance.now(); b.click(); await sleep(2000);
    let s = "";
    while (performance.now() - t0 < maxMs) {
      s = stageText();
      if (/(\\d+) of \\1 stages done/.test(s)) break;
      const again = startButton();
      if (!s && again && !again.disabled && performance.now() - t0 > 5000) break;
      await sleep(500);
    }
    await sleep(1500);
    const done = /(\\d+) of \\1 stages done/.test(s) || (!s && !!startButton() && !startButton().disabled);
    return { stages: s || "(no stage counter)", done, secs: +((performance.now() - t0) / 1000).toFixed(1) };
  };
  // A button by the start of its label: press it, wait until the label comes back and the card has changed, and return
  // only the lines it added, with any alert the card shows.
  const press = async (label, maxMs, needChange = true) => {
    let btn = null;
    for (let i = 0; i < 60 && !btn; i++) { btn = [...document.querySelectorAll("button")].find((x) => x.textContent.trim().startsWith(label) && !x.disabled); if (!btn) await sleep(500); }
    if (!btn) return { label, error: "not found, or never enabled, in 30 s" };
    const card = btn.closest(".card") || btn.parentElement;
    const idle = btn.textContent.trim();
    const before = new Set(card.innerText.split("\\n").map((l) => l.trim()));
    // Busy means a button that was enabled before the press is disabled now: a card may hold a button that is disabled
    // for its own reasons, which must not hold the walk.
    const wasEnabled = [...card.querySelectorAll("button")].filter((x) => !x.disabled);
    btn.scrollIntoView({ block: "center" }); btn.click();
    const t0 = performance.now(); await sleep(1500);
    // Done when the card has added lines, none of its buttons is busy, and its text has held still: for two seconds if
    // the label is back (a button that keeps its label, like the BB84 run, gives no other sign), three if it is not (the
    // QRNG stream's button becomes "Start again").
    let finished = false, last = card.innerText, still = 0;
    while (performance.now() - t0 < maxMs) {
      await sleep(1000);
      const now = card.innerText;
      still = now === last ? still + 1 : 0; last = now;
      const busy = wasEnabled.some((x) => x.isConnected && x.disabled);
      const back = [...card.querySelectorAll("button")].some((x) => x.textContent.trim() === idle && !x.disabled);
      const changed = now.split("\\n").some((l) => l.trim() && !before.has(l.trim()));
      if ((changed || !needChange) && !busy && still >= (back ? 2 : 3)) { finished = true; break; }
    }
    await sleep(800);
    const fresh = card.innerText.split("\\n").map((l) => l.trim()).filter((l) => l && !before.has(l));
    return { label, finished, secs: +((performance.now() - t0) / 1000).toFixed(1), added: fresh.length,
             alerts: [...card.querySelectorAll("[role=alert]")].map((a) => a.innerText.trim().slice(0, 200)),
             bad: fresh.filter((l) => BAD.test(l) || /\\bFAIL\\b|\\bfailed\\b|result false/i.test(l)).map((l) => l.slice(0, 200)).slice(0, 4),
             sample: fresh.slice(0, 3).map((l) => l.slice(0, 160)) };
  };
  // The trained QCNN under CKKS: chosen in the inference select, run, its class read, and the select put back.
  const qcnn = async (maxMs) => {
    const params = [...document.querySelectorAll("button")].find((b) => /Parameters/.test(b.textContent));
    if (params && !document.getElementById("pp-inf")) { params.click(); await sleep(600); }
    const sel = document.getElementById("pp-inf");
    if (!sel) return { error: "no inference select" };
    const before = sel.value;
    const set = Object.getOwnPropertyDescriptor(HTMLSelectElement.prototype, "value").set;
    set.call(sel, "qcnn-ckks"); sel.dispatchEvent(new Event("change", { bubbles: true })); await sleep(500);
    if (sel.value !== "qcnn-ckks") return { error: "the select offers no qcnn-ckks" };
    const r = await run(maxMs);
    // The class line can land after the stages report done. On 2026-12-03 the live walk read the medical page while the
    // machine also drove another browser, found no line, and a walk of that page alone read it: wait for the line itself.
    let lines = document.body.innerText.split("\\n");
    for (let i = 0; i < 240 && !lines.some((l) => /Class from the decrypted readout/.test(l)); i++) {
      await sleep(500); lines = document.body.innerText.split("\\n");
    }
    const line = lines.find((l) => /Class from the decrypted readout/.test(l)) || "";
    const diff = lines.find((l) => /^Largest difference from the same circuit in the clear/.test(l)) || "";
    set.call(sel, before); sel.dispatchEvent(new Event("change", { bubbles: true }));
    return { ...r, line: line.slice(0, 160), matches: /matches the circuit in the clear/.test(line), diff: diff.slice(0, 160) };
  };
  // The medical client-encoder card: each parameter set on each image scope, under the pre-registered bound.
  const encoder = async (card) => {
    for (let i = 0; i < 40 && ![...document.querySelectorAll("h3")].some((h) => h.textContent.includes(card.heading)); i++) await sleep(500);
    const h = [...document.querySelectorAll("h3")].find((x) => x.textContent.includes(card.heading));
    if (!h) return { error: "the encoder card is not on the page" };
    let root = h.parentElement; while (root && !root.querySelector("button")) root = root.parentElement;
    root.scrollIntoView({ block: "center" });
    const btn = (start) => [...root.querySelectorAll("button")].find((b) => b.textContent.trim().startsWith(start));
    const load = btn(card.load);
    if (load) { load.click(); for (let i = 0; i < 120 && !root.querySelector('input[name="encoder-head-set"]'); i++) await sleep(500); }
    if (!root.querySelector('input[name="encoder-head-set"]')) return { error: "the encoder card did not load" };
    const rows = () => Object.fromEntries([...root.querySelectorAll("table tr")].map((tr) => [tr.querySelector("th")?.textContent.trim(), tr.querySelector("td")?.textContent.trim()]));
    const out = [];
    const sets = root.querySelectorAll('input[name="encoder-head-set"]').length;
    for (let si = 0; si < sets; si++) for (const [scope, idx] of [["judging", 0], ["eight", 1], ["all", 2]]) {
      root.querySelectorAll('input[name="encoder-head-set"]')[si].click(); await sleep(200);
      root.querySelectorAll('input[name="encoder-head-scope"]')[idx].click(); await sleep(200);
      const go = btn(card.run);
      if (!go) { out.push({ set: si, scope, error: "no run button" }); continue; }
      go.click(); await sleep(500);
      for (let i = 0; i < 240; i++) { const b = btn(card.run); const r = rows(); if (b && !b.disabled && r["Images"] && r["Parameter set"]) break; await sleep(500); }
      const r = rows();
      const error = r["Largest |decrypted - plaintext| logit"] || "";
      const unchanged = r["Decisions unchanged by encryption"] || "";
      const m = unchanged.match(/(\\d+) of (\\d+)/);
      out.push({ set: (r["Parameter set"] || "").slice(0, 32), scope, error: error.slice(0, 60), unchanged,
                 ok: /within/.test(error) && !!m && m[1] === m[2], auc: (r["AUC on these images"] || "").slice(0, 50) });
    }
    return out;
  };
  // Every other button that runs or loads something (the rule both walks share), on every tab in turn, pressed once after
  // the run; a button that adds nothing is allowed (a load that only enables the next button), one still busy is not.
  const ACTION = new RegExp(${JSON.stringify(ACTION_START)}, "i"), SKIP = new RegExp(${JSON.stringify(ACTION_SKIP)}, "i");
  const pressAll = async (already, maxMs) => {
    const out = [], seen = [...already];
    const n = document.querySelectorAll("[role=tab]").length;
    for (let tab = 0; tab < Math.max(1, n); tab++) {
      if (n) { document.querySelectorAll("[role=tab]")[tab]?.click(); await sleep(1500); }
      for (let k = 0; k < 30; k++) {
        const b = [...document.querySelectorAll("main button")].find((x) => !x.disabled && ACTION.test(x.textContent.trim())
          && !SKIP.test(x.textContent) && !seen.some((s) => x.textContent.trim().startsWith(s)));
        if (!b) break;
        const label = b.textContent.trim().slice(0, 80);
        seen.push(label);
        out.push(await press(label, maxMs, false));
      }
    }
    return out;
  };
  return { scan, log, metrics, readouts, openAll, scrollThrough, tabs, run, press, pressAll, qcnn, encoder };
})(); "ready"`;

async function connect() {
  for (let i = 0; i < 300; i++) {
    try {
      const ver = await (await fetch(`http://127.0.0.1:${PORT}/json/version`)).json();
      const ws = new WebSocket(ver.webSocketDebuggerUrl);
      await new Promise((ok, bad) => { ws.onopen = ok; ws.onerror = bad; });
      let id = 0; const pending = new Map(); const listeners = [];
      ws.onmessage = (m) => {
        const msg = JSON.parse(m.data);
        if (msg.id && pending.has(msg.id)) { const { ok, bad } = pending.get(msg.id); pending.delete(msg.id); msg.error ? bad(new Error(msg.error.message)) : ok(msg.result); }
        else if (msg.method) for (const l of listeners) l(msg);
      };
      const send = (method, params = {}, sessionId) => new Promise((ok, bad) => {
        const n = ++id; pending.set(n, { ok, bad }); ws.send(JSON.stringify({ id: n, method, params, sessionId }));
      });
      return { send, on: (f) => listeners.push(f), close: () => ws.close() };
    } catch { await sleep(200); }
  }
  throw new Error("Chrome's DevTools endpoint never came up");
}

await refuseABusyDebuggingPort(PORT, "live_walk.mjs");
const profile = mkdtempSync(join(tmpdir(), "qsh-walk-"));
const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  "--window-size=1280,900", "--no-first-run", ...(process.env.CI ? ["--no-sandbox"] : []), "about:blank"], { stdio: "ignore" });
stopTheBrowserWithTheScript(chrome, () => rmSync(profile, { recursive: true, force: true }));
const report = { site: BASE, pages: {} };
let failures = 0;
// Where the walk is (Round 86, batch 27). Two walks on 2026-12-04 stopped with "no answer in 1800 s" and nothing else:
// no page, no step, and none of the pages already read, because the error left the loop before the report printed.
// Every wait now names the page and the step, a renderer crash ends the wait at once, and the report prints whatever
// was read, with the stop recorded against the page it happened on.
let where = { path: "(start)", step: "starting Chrome" };
const at = (path, step) => { where = { path, step }; };
try {
  const b = await connect();
  const { targetId } = await b.send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await b.send("Target.attachToTarget", { targetId, flatten: true });
  const S = (m, p) => b.send(m, p, sessionId);
  let crashedAt = null, onCrash;
  const crashed = new Promise((r) => (onCrash = r));
  let errors = [], requests = [];
  const workers = new Set();
  b.on(async (msg) => {
    const p = msg.params ?? {};
    if (msg.method === "Target.attachedToTarget") {
      if (p.targetInfo?.type === "worker") {
        workers.add(p.sessionId);
        for (const m of ["Runtime.enable", "Network.enable"]) await b.send(m, {}, p.sessionId).catch(() => {});
      }
      await b.send("Runtime.runIfWaitingForDebugger", {}, p.sessionId).catch(() => {});
      return;
    }
    if (msg.method === "Inspector.targetCrashed" && msg.sessionId === sessionId) {
      crashedAt = `${where.path} (${where.step})`;
      onCrash();
      return;
    }
    if (msg.sessionId !== sessionId && !workers.has(msg.sessionId)) return;
    if (msg.method === "Runtime.exceptionThrown") errors.push(`exception: ${(p.exceptionDetails.exception?.description ?? p.exceptionDetails.text ?? "").slice(0, 200)}`);
    if (msg.method === "Runtime.consoleAPICalled" && p.type === "error") errors.push(`console.error: ${p.args.map((a) => a.value ?? a.description ?? "").join(" ").slice(0, 200)}`);
    if (msg.method === "Network.requestWillBeSent") {
      let host = "";
      try { const u = new URL(p.request.url); host = /^(data|blob):$/.test(u.protocol) ? u.protocol : u.host; } catch { host = "?"; }
      requests.push({ method: p.request.method, host });
    }
  });
  await S("Page.enable"); await S("Runtime.enable"); await S("Network.enable"); await S("Inspector.enable");
  await S("Target.setAutoAttach", { autoAttach: true, waitForDebuggerOnStart: true, flatten: true });
  await S("Page.addScriptToEvaluateOnNewDocument", { source: `window.__csp = [];
    document.addEventListener("securitypolicyviolation", (e) => window.__csp.push(e.violatedDirective + " blocked " + (e.blockedURI || "inline")));` });
  // WALK_EVAL_TIMEOUT_MS shortens the wait, to test the stop path; the walk's own default is half an hour.
  const ev = async (expression, timeoutMs = Number(process.env.WALK_EVAL_TIMEOUT_MS || 1_800_000)) => {
    const r = await Promise.race([S("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true }),
      sleep(timeoutMs).then(() => ({ exceptionDetails: { text: `no answer in ${timeoutMs / 1000} s on ${where.path} (${where.step})` } })),
      crashed.then(() => ({ exceptionDetails: { text: `the page's renderer crashed on ${crashedAt}` } }))]);
    if (r.exceptionDetails) throw new Error(r.exceptionDetails.exception?.description ?? r.exceptionDetails.text);
    return r.result.value;
  };
  const go = async (path, settle = 5000) => {
    errors = []; requests = [];
    await S("Page.navigate", { url: BASE + path }); await sleep(settle);
    await ev(HELPERS);
  };
  const page = (path) => (report.pages[path] = { problems: [], notes: [] });
  // What every page is read for, after its own work: tabs, sections, the scroll, the charts and tables, the log.
  const readPage = async (rec, { tabs = true } = {}) => {
    const path = where.path;
    if (tabs) {
      at(path, "reading its tabs");
      rec.tabs = await ev(`window.__walk.tabs(${TEXT_DIR ? "true" : "false"})`);
      for (const t of rec.tabs) {
        for (const l of t.bad) rec.problems.push(`tab "${t.tab}": ${l}`);
        for (const l of [...t.charts.badTicks, ...t.tables.badCells, ...t.readouts.bad]) rec.problems.push(`tab "${t.tab}": a value reads ${l}`);
      }
    }
    at(path, "opening its sections");
    rec.sections = await ev("window.__walk.openAll()");
    for (const l of [...rec.sections.bad, ...rec.sections.tables.badCells]) rec.problems.push(`opened section: ${l}`);
    at(path, "scrolling through it");
    rec.scroll = await ev("window.__walk.scrollThrough()");
    for (const l of rec.scroll.bad) rec.problems.push(`while scrolling: ${l}`);
    at(path, "reading its charts' readouts");
    rec.readouts = await ev("window.__walk.readouts()");
    for (const l of rec.readouts.bad) rec.problems.push(`a chart's readout reads ${l}`);
    at(path, "scanning its text");
    rec.scan = await ev("window.__walk.scan()");
    for (const l of [...rec.scan.bad, ...rec.scan.charts.badTicks, ...rec.scan.tables.badCells]) rec.problems.push(`on the page: ${l}`);
    if (TEXT_DIR) {
      // The page with every section open, then each tab's panel: what a content review reads (2026-12-04).
      const body = await ev("document.body.innerText");
      const parts = [`# ${path}\n\n${body}`];
      for (const t of rec.tabs ?? []) { parts.push(`\n\n## tab: ${t.tab}\n\n${t.text ?? ""}`); delete t.text; }
      mkdirSync(TEXT_DIR, { recursive: true });
      writeFileSync(join(TEXT_DIR, `${path.replace(/[^A-Za-z0-9]+/g, "_").replace(/^_+|_+$/g, "") || "root"}.txt`), parts.join(""));
    }
    const c = rec.scroll.charts;
    rec.notes.push(`${rec.tabs?.length ?? 0} tabs, ${rec.sections.details + rec.sections.toggles} sections opened, ${rec.scroll.steps} scroll steps, `
      + `${c.recharts} recharts (${c.emptyRecharts} on screen with nothing drawn), ${c.svg} svg, ${c.canvas} canvas, ${rec.scan.tables.tables} tables, `
      + `${rec.readouts.read} of ${rec.readouts.charts} readouts read (${rec.readouts.hovered} under the pointer)`);
  };
  // What every page is held to at its end: no error, no violation, no write, no host but the site, the Hub and its CDN.
  const closePage = async (rec, { hosts = true } = {}) => {
    const csp = await ev("window.__csp || []").catch(() => []);
    for (const v of csp) rec.problems.push(`CSP: ${v}`);
    for (const e of [...new Set(errors)]) rec.problems.push(e);
    const writes = requests.filter((q) => !["GET", "HEAD"].includes(q.method));
    for (const q of writes.slice(0, 3)) rec.problems.push(`a ${q.method} request to ${q.host}`);
    if (hosts) {
      const other = [...new Set(requests.map((q) => q.host))].filter((h) => h !== SITE_HOST && h !== "data:" && h !== "blob:"
        && !ALLOWED_HOSTS.some((re) => re.test(h)));
      for (const h of other) rec.problems.push(`a request to ${h}, which is not the site, the Hub or its CDN`);
    }
    rec.requests = { total: requests.length, writes: writes.length, hosts: [...new Set(requests.map((q) => q.host))] };
  };

  for (const uc of USE_CASES.filter(wanted)) {
    const path = `/usecase/${uc}`;
    const rec = page(path);
    const started = performance.now();
    at(path, "loading");
    await go(path);
    at(path, "the run");
    rec.run = await ev("window.__walk.run(900000)");
    if (rec.run.error || !rec.run.done) rec.problems.push(`the run did not finish: ${rec.run.error ?? rec.run.stages}`);
    rec.log = await ev("window.__walk.log()");
    for (const l of rec.log.fail) rec.problems.push(`log: ${l}`);
    for (const l of rec.log.notRun) rec.problems.push(`a published model did not run: ${l}`);
    if (!rec.log.lines) rec.problems.push("the event log is empty after the run");
    rec.metrics = await ev("window.__walk.metrics()");
    if (!rec.metrics?.rows) rec.problems.push("no metrics after the run");
    for (const m of rec.metrics?.bad ?? []) rec.problems.push(`metric ${m}`);
    rec.actions = [];
    for (const label of MUST_PRESS[uc]) {
      at(path, `pressing "${label}"`);
      let a = await ev(`window.__walk.press(${JSON.stringify(label)}, 900000)`);
      // THE QRNG STREAM'S HEALTH TESTS ARE SET TO TRIP A WORKING SOURCE NOW AND THEN (2026-12-05). Their cutoffs give a
      // false-alarm probability of 2^-20 a sample, so a fair coin run to the card's 2^20 samples trips the repetition
      // count in roughly one run in sixteen, as the card itself says; the gate on 640b8c92 failed on one at sample
      // 980,954. A trip on a fresh start, with no fault injected, is pressed once more ("Start again", a new working
      // source) and is a problem only if it trips again, by chance about one walk in 250; the first trip is a note.
      if (label === STREAM_START && !a.error && a.bad.some((l) => HEALTH_TRIP.test(l))
          && a.bad.every((l) => HEALTH_TRIP.test(l) || TRIPPED_UNFAULTED.test(l))) {
        rec.notes.push(`"${label}": a health test tripped on a working source (${a.bad[0].replace(/\s+/g, " ").slice(0, 120)}); `
          + "pressed once more");
        a = await ev(`window.__walk.press(${JSON.stringify(STREAM_AGAIN)}, 900000)`);
      }
      rec.actions.push(a);
      if (a.error) rec.problems.push(`"${label}": ${a.error}`);
      else if (!a.finished) rec.problems.push(`"${label}" did not finish`);
      for (const l of [...a.alerts, ...a.bad]) rec.problems.push(`"${label}": ${l}`);
    }
    at(path, "pressing the other actions");
    rec.more = await ev(`window.__walk.pressAll(${JSON.stringify(MUST_PRESS[uc])}, 300000)`);
    for (const a of rec.more) {
      if (a.error) rec.problems.push(`"${a.label}": ${a.error}`);
      else if (!a.finished) rec.problems.push(`"${a.label}" was still busy after 300 s`);
      for (const l of [...a.alerts, ...a.bad]) rec.problems.push(`"${a.label}": ${l}`);
    }
    await readPage(rec);
    await closePage(rec);
    rec.notes.unshift(`${rec.run.stages} in ${rec.run.secs} s, log ${rec.log.lines} lines with ${rec.log.pass} PASS, ${rec.metrics?.rows ?? 0} metrics, `
      + `${rec.actions.length} after-run actions, ${rec.more.length} other actions`
      + (rec.more.length ? ` (${rec.more.map((a) => a.label.slice(0, 28)).join("; ")})` : ""));
    if (QCNN_CKKS.includes(uc)) {
      at(path, "reloading for the QCNN under CKKS");
      await go(path);
      at(path, "the QCNN under CKKS");
      rec.qcnn = await ev("window.__walk.qcnn(900000)");
      if (rec.qcnn.error) rec.problems.push(`QCNN under CKKS: ${rec.qcnn.error}`);
      else if (!rec.qcnn.matches) rec.problems.push(`QCNN under CKKS: the decrypted class does not match the circuit in the clear (${rec.qcnn.line || "no class line"})`);
      else rec.notes.push(`QCNN under CKKS: ${rec.qcnn.line}; ${rec.qcnn.diff}`);
      await closePage(rec);
    }
    if (uc === "medical_fl") {
      at(path, "reloading for the encoder card");
      await go(path);
      at(path, "the encoder card");
      rec.encoder = await ev(`window.__walk.encoder(${JSON.stringify(ENCODER_CARD)})`);
      if (!Array.isArray(rec.encoder)) rec.problems.push(`encoder card: ${rec.encoder.error}`);
      else {
        for (const e of rec.encoder.filter((x) => !x.ok)) rec.problems.push(`encoder card ${e.set} on ${e.scope}: ${e.error || e.unchanged}`);
        rec.notes.push(`encoder card: ${rec.encoder.filter((x) => x.ok).length} of ${rec.encoder.length} choices within ${ENCODER_CARD.bound}, every decision unchanged`);
      }
      await closePage(rec);
    }
    console.error(`progress: ${path} read in ${((performance.now() - started) / 1000).toFixed(0)} s`);
  }

  for (const spec of OTHER_PAGES.filter((p) => wanted(p.path))) {
    const rec = page(spec.path);
    at(spec.path, "loading");
    await go(spec.path, spec.settle ?? 5000);
    const href = await ev("location.href");
    if (/^chrome-error:/.test(href)) { rec.problems.push(`the page did not load (${href})`); continue; }
    if (spec.notFound) {
      const h = await ev(`document.querySelector("h1, h2")?.textContent?.trim() || ""`);
      if (!/not found/i.test(h)) rec.problems.push(`an unknown path shows "${h}", not a not-found page`);
    }
    if (spec.click) {
      rec.actions = [];
      for (const label of spec.click) {
        const a = await ev(`window.__walk.press(${JSON.stringify(label)}, 120000)`);
        rec.actions.push(a);
        if (a.error) rec.problems.push(`"${label}": ${a.error}`);
        for (const l of [...(a.alerts ?? []), ...(a.bad ?? [])]) rec.problems.push(`"${label}": ${l}`);
      }
    }
    if (spec.run) {
      at(spec.path, "the run");
      rec.run = await ev("window.__walk.run(900000)");
      if (rec.run.error || !rec.run.done) rec.problems.push(`the run did not finish: ${rec.run.error ?? rec.run.stages}`);
    }
    // The walkthrough runs on an origin of its own: its requests are its own business, its text is read like the rest.
    const own = spec.path === "/walkthrough/";
    await readPage(rec, { tabs: !!spec.tabs });
    await closePage(rec, { hosts: !own });
    console.error(`progress: ${spec.path} read`);
  }

  await Promise.race([b.send("Browser.close").catch(() => {}), sleep(2000)]);
  b.close();
} catch (e) {
  (report.pages[where.path] ??= { problems: [], notes: [] }).problems.push(`the walk stopped: ${e?.message ?? e}`);
} finally {
  const exited = new Promise((r) => (chrome.exitCode !== null || chrome.signalCode !== null ? r() : chrome.once("exit", r)));
  const within = (ms) => Promise.race([exited.then(() => true), sleep(ms).then(() => false)]);
  if (!(await within(3000))) { chrome.kill("SIGTERM"); if (!(await within(15000))) { chrome.kill("SIGKILL"); await within(5000); } }
  try { rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); }
  catch (e) { console.log(`note: the Chrome profile ${profile} was left behind (${e.code})`); }
}

console.log(`walked ${Object.keys(report.pages).length} pages of ${BASE}`);
for (const [path, rec] of Object.entries(report.pages)) {
  const unique = [...new Set(rec.problems)];
  failures += unique.length;
  console.log(`  ${unique.length ? "FAIL" : "ok  "} ${path}`);
  for (const n of rec.notes) console.log(`     ${n}`);
  // Seven spaces before a finding, as check_csp.mjs prints them, so the gate's grep takes them.
  for (const p of unique.slice(0, 12)) console.log(`       ${p}`);
}
if (process.env.WALK_OUT) writeFileSync(process.env.WALK_OUT, JSON.stringify(report, null, 1));
console.log(failures ? `${failures} problem(s) on the walk` : "every run, result, tab, section, chart and request read clean");
process.exit(failures ? 1 : 0);
