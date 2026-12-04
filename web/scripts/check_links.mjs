// Every external link the site's pages carry, and whether it answers (Round 86, the owner's choice of 2026-12-02; the
// first such check found github.com/zama-ai/fhevm gone private). Run after a deploy, not in the gate: other people's
// sites go down and some refuse a script, so the result is read, not enforced.
//
//   node scripts/check_links.mjs http://localhost:4183     a local build
//   node scripts/check_links.mjs https://<public name>      the deployed site
//
// Each page (scripts/walk_targets.mjs) is loaded in headless Chrome with every tab clicked and every collapsible section
// opened, and its links to other sites are gathered; each is then requested with HEAD, and with GET where HEAD is
// refused, at most four at a time. A 404 or 410 is listed as dead, a 401, 403, 429 or 999 as refused (a browser usually
// loads those: open each by hand), anything else that does not answer 2xx or 3xx as unreachable. LINKS_STRICT=1 makes a
// dead link exit 1. It names no host: the site is its first argument.
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { OTHER_PAGES, USE_CASES } from "./walk_targets.mjs";
import net from "node:net";

// Node tries each address of a host for 250 ms by default before the next (happy eyeballs), and a host that far away
// fails them all: on 2026-12-04 the dataset repository in Geneva was listed unreachable from Japan twice while curl -4
// read it at 200; with two seconds an attempt the same request connected. A slow first byte still has the 25 s below.
net.setDefaultAutoSelectFamilyAttemptTimeout(2000);

const BASE = (process.argv[2] ?? "http://localhost:4183").replace(/\/$/, "");
const SITE_HOST = new URL(BASE).host;
const PORT = Number(process.env.CDP_PORT ?? 9360);
const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
const PAGES = [...OTHER_PAGES.filter((p) => !p.notFound).map((p) => p.path), ...USE_CASES.map((u) => `/usecase/${u}`)];

async function connect() {
  for (let i = 0; i < 300; i++) {
    try {
      const ver = await (await fetch(`http://127.0.0.1:${PORT}/json/version`)).json();
      const ws = new WebSocket(ver.webSocketDebuggerUrl);
      await new Promise((ok, bad) => { ws.onopen = ok; ws.onerror = bad; });
      let id = 0; const pending = new Map();
      ws.onmessage = (m) => {
        const msg = JSON.parse(m.data);
        if (msg.id && pending.has(msg.id)) { const { ok, bad } = pending.get(msg.id); pending.delete(msg.id); msg.error ? bad(new Error(msg.error.message)) : ok(msg.result); }
      };
      const send = (method, params = {}, sessionId) => new Promise((ok, bad) => {
        const n = ++id; pending.set(n, { ok, bad }); ws.send(JSON.stringify({ id: n, method, params, sessionId }));
      });
      return { send, close: () => ws.close() };
    } catch { await sleep(200); }
  }
  throw new Error("Chrome's DevTools endpoint never came up");
}

// Gather the links, page by page.
const profile = mkdtempSync(join(tmpdir(), "qsh-links-"));
const chrome = spawn(process.env.CHROME ?? "google-chrome", ["--headless=new", `--remote-debugging-port=${PORT}`,
  `--user-data-dir=${profile}`, "--window-size=1280,900", "--no-first-run", ...(process.env.CI ? ["--no-sandbox"] : []),
  "about:blank"], { stdio: "ignore" });
const where = new Map();   // link -> the pages that carry it
try {
  const b = await connect();
  const { targetId } = await b.send("Target.createTarget", { url: "about:blank" });
  const { sessionId } = await b.send("Target.attachToTarget", { targetId, flatten: true });
  const S = (m, p) => b.send(m, p, sessionId);
  await S("Page.enable"); await S("Runtime.enable");
  const ev = async (expression) => (await S("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result?.value;
  for (const path of PAGES) {
    await S("Page.navigate", { url: BASE + path }); await sleep(path === "/walkthrough/" ? 30000 : 5000);
    const links = await ev(`(async () => {
      const sleep = (ms) => new Promise((r) => setTimeout(r, ms));
      const seen = new Set();
      const take = () => document.querySelectorAll("a[href]").forEach((a) => seen.add(a.href.split("#")[0]));
      take();
      document.querySelectorAll("details:not([open])").forEach((d) => { d.open = true; });
      take();
      const n = document.querySelectorAll("[role=tab]").length;
      for (let i = 0; i < n; i++) { document.querySelectorAll("[role=tab]")[i].click(); await sleep(900); take(); }
      return [...seen];
    })()`);
    for (const link of links ?? []) {
      let host = "";
      try { const u = new URL(link); if (!/^https?:$/.test(u.protocol)) continue; host = u.host; } catch { continue; }
      if (host === SITE_HOST || /^(localhost|127\.0\.0\.1)(:|$)/.test(host)) continue;
      if (!where.has(link)) where.set(link, new Set());
      where.get(link).add(path);
    }
  }
  await Promise.race([b.send("Browser.close").catch(() => {}), sleep(2000)]);
  b.close();
} finally {
  chrome.kill("SIGTERM"); await sleep(1500);
  try { rmSync(profile, { recursive: true, force: true, maxRetries: 5, retryDelay: 200 }); } catch { /* a throwaway profile */ }
}

// Ask each link, four at a time.
const status = async (url) => {
  for (const method of ["HEAD", "GET"]) {
    try {
      const r = await fetch(url, { method, redirect: "follow", signal: AbortSignal.timeout(25000),
        headers: { "user-agent": "Mozilla/5.0 (X11; Linux x86_64) link-check", accept: "*/*" } });
      if (method === "HEAD" && [400, 403, 405, 406, 429, 501].includes(r.status)) continue;
      return r.status;
    } catch (e) {
      if (method === "HEAD") continue;
      return `no answer (${e.name})`;
    }
  }
  return "no answer";
};
const links = [...where.keys()].sort();
const results = [];
for (let i = 0; i < links.length; i += 4) results.push(...await Promise.all(links.slice(i, i + 4).map(async (l) => [l, await status(l)])));
const answers = (s) => typeof s === "number" && s >= 200 && s < 400;
const dead = results.filter(([, s]) => s === 404 || s === 410);
const refused = results.filter(([, s]) => [401, 403, 429, 999].includes(s));
const other = results.filter(([, s]) => !answers(s) && ![404, 410, 401, 403, 429, 999].includes(s));
console.log(`checked ${results.length} external links on ${PAGES.length} pages of ${BASE}: `
  + `${results.length - dead.length - refused.length - other.length} answer, ${dead.length} dead, ${refused.length} refused a script, ${other.length} unreachable`);
for (const [title, group] of [["DEAD (find where it went, or a live primary source)", dead], ["REFUSED A SCRIPT (open by hand)", refused],
  ["UNREACHABLE (try again later)", other]]) {
  if (!group.length) continue;
  console.log(title);
  for (const [l, s] of group) console.log(`  ${s}  ${l}  (on ${[...where.get(l)].join(", ")})`);
}
process.exit(process.env.LINKS_STRICT && dead.length ? 1 : 0);
