// Text drawn over text, or out of its box, on every page after a run (Round 80, the user's review).
//
// The user found labels running out of their boxes and over each other in the E2E diagrams during a
// run; the README's screenshots then showed an axis title drawn over its tick labels. Each was
// visible to anyone who looked and to no test. This drives a headless Chrome over the DevTools
// protocol (no dependency, the same way capture_screenshots.mjs does), runs each page's pipeline,
// scrolls through so lazily drawn charts render, and then measures, in the page:
//   - inside every SVG, any two text elements whose boxes overlap;
//   - any text that runs past its own SVG, so the SVG clips it;
//   - any text with a line or curve drawn through it (only what a clip-path leaves drawn counts);
//   - any text that runs out of the box it labels (a <rect> and a <text> in one <g>), or into a dot
//     drawn in that box;
//   - any pipeline-graph node whose content overflows it;
//   - any HTML text or table wider than a box that does not scroll, and a page that scrolls sideways.
// And since Round 86, from the audit of the deployed pages, which found all three live:
//   - text below WCAG 2.2 SC 1.4.3's contrast (4.5:1, or 3:1 from 24 px or 18.66 px bold), HTML and
//     SVG text alike, against the background its ancestors paint; an inactive control is exempt, as
//     the criterion says, and text over a background image is skipped rather than guessed;
//   - a table with no header cell (SC 1.3.1);
//   - a layout shift of 0.1 or more while the page loads, before any input: Lighthouse's threshold,
//     read from a PerformanceObserver installed before the page's own scripts run.
//
//   cd web && VITE_CLIENT_ONLY=1 npx vite build --outDir /tmp/qsh-check && npx vite preview --outDir /tmp/qsh-check --port 4181 &
//   node scripts/check_text_overlap.mjs http://localhost:4181 [width height]
//
// Exit 1 lists every finding. Run against the deployed site as well: the fonts there are the
// visitor's, and a label that fits one font can overflow another. The page font is `system-ui`,
// so the scan measures whatever this machine resolves that to; GitHub's Ubuntu runners resolve it
// to DejaVu Sans, which is about a tenth wider than the font the pages were drawn in, and CI runs
// the scan there for that reason. To try DejaVu locally, point FONTCONFIG_FILE at a fontconfig
// file that prepends "DejaVu Sans" to `system-ui`.
import { spawn } from "node:child_process";
import { mkdtempSync, rmSync } from "node:fs";
import { tmpdir } from "node:os";
import { join } from "node:path";
import { refuseABusyDebuggingPort, stopTheBrowserWithTheScript } from "./debugging_port.mjs";

/** How long a page's run may take before the scan measures it as unfinished (seconds). */
const RUN_WAIT_S = 300;
// How long one DevTools call may go unanswered (Round 86, batch 46). Every wait in a view is a call, and a call had no
// limit: on 2026-12-18 the gate's system-font scan printed its font, never finished its first view, and said nothing more
// until `timeout 1500` ended it, while the DejaVu scan beside it measured all 34 views of the same build. A page whose
// main thread never yields, or a renderer that dies, now ends the scan as a finding that names the view and the call.
const CALL_S = Number(process.env.CDP_CALL_S ?? 240);
const BASE = (process.argv[2] ?? "http://localhost:4181").replace(/\/$/, "");
const WIDTH = Number(process.argv[3] ?? 1280), HEIGHT = Number(process.argv[4] ?? 720);
const CHROME = process.env.CHROME ?? "google-chrome";
const PORT = Number(process.env.CDP_PORT ?? 9355);   // set it to run two scans at once
const PAGES = [
  { path: "/" }, { path: "/value" },
  // Every result table on the page, each button by the label it carries, a label not found a finding (2026-11-28: "Run
  // handshake" matched nothing, the button reads "Run the handshake", and the network-key cards' tables went unmeasured).
  { path: "/validations", click: ["Run ML-KEM", "Run ML-DSA", "Run BB84", "Run the ACVP cases", "Run the ML-DSA ACVP cases",
                                  "Run the handshake", "Run the key schedule",
                                  // Round 86, batch 46 (PQ24): the second-implementation card draws two tables of
                                  // prose rows, and like the network-key tables above they are measured only once
                                  // the button has been pressed.
                                  "Compare implementations"] },
  // The E2E page's two views (Round 81): the architecture canvas by default, the stage order on its
  // tab, and the canvas of the generic demo, which no use-case page draws.
  { path: "/orchestration", run: true }, { path: "/orchestration", run: true, tab: "Stage order" },
  { path: "/orchestration?usecase=demo", run: true }, { path: "/usecases" },
  // The secure-storage page (Round 86, batch 46): its architecture figure carries labelled boxes and
  // a step table of six prose columns, which is exactly the shape this gate exists to measure. Walked
  // after a full cycle, when the table is populated and the figure has a step lit.
  { path: "/secure-storage", click: ["Full cycle"] },
  { path: "/usecase/finance_aml", run: true }, { path: "/usecase/medical_fl", run: true },
  { path: "/usecase/genomics", run: true }, { path: "/usecase/telecom_ids", run: true },
  { path: "/usecase/satellite_comms", run: true },
  // D1 v2's card (Round 86, batch 46; published 2026-12-19): its tables, its figures and the MDS illustration, measured
  // once the tab is open and the card shown.
  { path: "/usecase/genomics", tab: "3D divergence (D1 v2)", click: ["Show D1 v2"] },
  { path: "/usecase/satellite_comms", tab: "Network" },
  // The lending page (Round 86): on the site since 2026-11-09 and missing from this list until 2026-11-21, so its canvas, charts
  // and tables went unmeasured. After a run, and in the canvas's modelled FHEVM view, which draws nothing until it is chosen.
  { path: "/usecase/defi_lending", run: true }, { path: "/usecase/defi_lending", click: ["FHEVM, modelled"] },
  // Each model's tab in the Models section (Round 86): an inactive panel is hidden, so it is measured only when opened.
  // The IBM tab once more after a run (Round 86): its sample views and the teacher-student plot draw only once the run has
  // re-scored the published models.
  { path: "/usecase/finance_aml", tab: "IBM Multi-PNA+EU", run: true },
  // Each title is the model's short name from web/src/lib/modelNames.ts (finance's linear student is "Linear student
  // (replaced)" since 2026-12-03); tests/test_r86_layout_scan_tabs.py holds every title here to the source.
  ...[["finance_aml", ["IBM Multi-PNA+EU", "Gradient boosting", "Linear student (replaced)", "MLP (CKKS and MPC)", "Compact GNN (CKKS and MPC)"]],
      ["medical_fl", ["ResNet-18", "ResNet-50", "CKKS student"]], ["genomics", ["Polygenic risk score"]],
      ["telecom_ids", ["Transformer IDS", "Random forest (QKD attacks)", "5G-NIDD classifier", "CKKS student"]],
      ["satellite_comms", ["Telemanom LSTM", "Forecaster student", "OPS-SAT detector", "OPS-SAT student"]]]
    .flatMap(([uc, tabs]) => tabs.map((tab) => ({ path: `/usecase/${uc}`, tab }))),
// SCAN_PAGES=/a,/b scans those paths only, for a local check of one page (as check_csp.mjs's CSP_PAGES).
].filter((p) => !process.env.SCAN_PAGES || process.env.SCAN_PAGES.split(",").includes(p.path));

const sleep = (ms) => new Promise((r) => setTimeout(r, ms));

async function cdp() {
  // Up to a minute. Ten seconds failed one CI run in Round 86, on a runner slow to start Chrome, while the same
  // commit's other run passed: the scan had said nothing about the page.
  for (let i = 0; i < 300; i++) {
    try {
      const t = await (await fetch(`http://127.0.0.1:${PORT}/json/new?about:blank`, { method: "PUT" })).json();
      const ws = new WebSocket(t.webSocketDebuggerUrl);
      await new Promise((ok, bad) => { ws.onopen = ok; ws.onerror = bad; });
      let id = 0; const pending = new Map();
      ws.onmessage = (m) => { const msg = JSON.parse(m.data); if (msg.id && pending.has(msg.id)) { pending.get(msg.id).ok(msg); pending.delete(msg.id); } };
      ws.onclose = () => { for (const w of pending.values()) w.bad(new Error(`the browser closed the connection during ${w.method}`)); pending.clear(); };
      const send = (method, params = {}) => new Promise((ok, bad) => {
        const n = ++id;
        const timer = setTimeout(() => { pending.delete(n); bad(new Error(`no answer to ${method} in ${CALL_S} s`)); }, CALL_S * 1000);
        pending.set(n, { method, ok: (msg) => { clearTimeout(timer); ok(msg); }, bad: (e) => { clearTimeout(timer); bad(e); } });
        ws.send(JSON.stringify({ id: n, method, params }));
      });
      return { send, close: () => ws.close() };
    } catch { await sleep(200); }
  }
  throw new Error("Chrome's DevTools endpoint never came up");
}
const ev = async (s, expression) =>
  (await s.send("Runtime.evaluate", { expression, awaitPromise: true, returnByValue: true })).result?.result?.value;

/** Runs in the page. Boxes are shrunk a little before comparing, so glyph bounding boxes that merely
 *  touch (adjacent tick labels, a label beside its leader line) are not reported. */
const MEASURE = `(() => {
  const out = [];
  const visible = (el) => { const cs = getComputedStyle(el); return cs.visibility !== "hidden" && cs.display !== "none" && +cs.opacity > 0; };
  const shrink = (r, fx, fy) => ({ l: r.left + r.width * fx, r: r.right - r.width * fx, t: r.top + r.height * fy, b: r.bottom - r.height * fy });
  const hit = (a, b) => a.l < b.r && b.l < a.r && a.t < b.b && b.t < a.b;
  const name = (t) => JSON.stringify(t.textContent.trim().slice(0, 48));
  // A rotated label's screen box is far larger than its glyphs, so two parallel tick labels at an
  // angle always "overlap" by box. Rotated text is compared by its true outline instead: the four
  // corners of its own bounding box carried through its transform, tested by separating axes.
  const corners = (t, f = 0.06) => {
    const b = t.getBBox(), m = t.getScreenCTM();
    const dx = b.width * f, dy = b.height * 0.2;
    return [[b.x + dx, b.y + dy], [b.x + b.width - dx, b.y + dy], [b.x + b.width - dx, b.y + b.height - dy], [b.x + dx, b.y + b.height - dy]]
      .map(([x, y]) => [m.a * x + m.c * y + m.e, m.b * x + m.d * y + m.f]);
  };
  const rotated = (t) => { const m = t.getScreenCTM(); return Math.abs(m.b) > 1e-3 || Math.abs(m.c) > 1e-3; };
  const separated = (P, Q) => {
    for (const poly of [P, Q]) for (let i = 0; i < 4; i++) {
      const [x1, y1] = poly[i], [x2, y2] = poly[(i + 1) % 4], nx = y2 - y1, ny = x1 - x2;
      const pr = (R) => R.map(([x, y]) => x * nx + y * ny);
      const a = pr(P), b = pr(Q);
      if (Math.max(...a) < Math.min(...b) || Math.max(...b) < Math.min(...a)) return true;
    }
    return false;
  };
  for (const svg of document.querySelectorAll("svg")) {
    const sr = svg.getBoundingClientRect();
    if (sr.width < 60 || sr.height < 40 || !visible(svg)) continue;          // icons, sparklines
    const where = svg.getAttribute("aria-label") || svg.closest("[aria-label]")?.getAttribute("aria-label")
      || svg.closest("figure")?.querySelector("figcaption")?.textContent?.trim().slice(0, 50) || "an SVG";
    const texts = [...svg.querySelectorAll("text")].filter((t) => t.textContent.trim() && visible(t))
      .map((t) => ({ t, r: t.getBoundingClientRect() })).filter((b) => b.r.width > 0 && b.r.height > 0);
    for (let i = 0; i < texts.length; i++) {
      const a = texts[i];
      // Any edge: a long rotated tick label runs out of the BOTTOM of a chart, which cut the first
      // letter off "photon_number_splitting" and was missed while only the sides were checked.
      if (a.r.left < sr.left - 2 || a.r.right > sr.right + 2 || a.r.top < sr.top - 2 || a.r.bottom > sr.bottom + 2)
        out.push(\`[\${where}] text \${name(a.t)} runs past its SVG (clipped)\`);
      for (let j = i + 1; j < texts.length; j++) {
        const b = texts[j];
        const overlap = rotated(a.t) || rotated(b.t)
          ? !separated(corners(a.t), corners(b.t))
          : hit(shrink(a.r, 0.04, 0.2), shrink(b.r, 0.04, 0.2));
        if (overlap) out.push(\`[\${where}] text \${name(a.t)} overlaps text \${name(b.t)}\`);
      }
    }
    // Text across the edge of a drawn box it does not belong to: partly inside, partly out. A label
    // wholly inside a box or wholly outside it is fine; one on the border is drawn through. On the
    // Overview, "count only - not mixed in" ran into the QKD box's border, and the text-to-text and
    // own-box tests could not see it because the label sits in no box. Only stroked boxes count:
    // a chart's bars and backgrounds carry labels by design.
    const boxes = [...svg.querySelectorAll("rect")].filter((r) => {
      const cs = getComputedStyle(r), b = r.getBoundingClientRect();
      return cs.stroke !== "none" && parseFloat(cs.strokeWidth) > 0 && b.width > 30 && b.height > 20 && visible(r)
        && !(b.width >= sr.width - 4 && b.height >= sr.height - 4);
    }).map((r) => r.getBoundingClientRect());
    // A clearance, not an overlap: that label touched the border by 1 px in one font and crossed it by
    // ten in DejaVu Sans, and a label touching a border already reads as drawn through it.
    for (const { t, r } of texts) {
      const a = { l: r.left, r: r.right, t: r.top + r.height * 0.2, b: r.bottom - r.height * 0.2 };
      for (const b of boxes) {
        const near = hit(a, { l: b.left - 2, r: b.right + 2, t: b.top - 2, b: b.bottom + 2 });
        const within = a.l >= b.left && a.r <= b.right && a.t >= b.top && a.b <= b.bottom;
        if (near && !within) { out.push(\`[\${where}] text \${name(t)} touches or crosses the edge of a box\`); break; }
      }
    }
    // Text with a line drawn through it (Round 80): the report's Figure 1 had labels on its curve,
    // and the Value page's dashed "today" line ran through six dated labels, which no rule here
    // compared with a line. Every drawn line and path counts except a chart's own grid, axes and
    // legend. Only what is drawn counts: a curve clipped to its plot area by a clip-path is sampled
    // inside that clip only. A label with a wide enough halo (a stroke painted under its fill, in the
    // background's colour) masks the line where it crosses, so it is not reported.
    const SKIP = ".recharts-cartesian-grid, .recharts-cartesian-axis, .recharts-polar-grid, .recharts-polar-angle-axis, "
      + ".recharts-polar-radius-axis, .recharts-legend-wrapper, .recharts-tooltip-wrapper, defs, marker, clipPath";
    const svgCtm = svg.getScreenCTM();
    const clipOf = (e) => {
      const ref = e.closest("[clip-path]")?.getAttribute("clip-path")?.match(/url\\(#([^)"']+)\\)/)?.[1];
      const rect = ref ? document.getElementById(ref)?.querySelector("rect") : null;
      if (!rect || !svgCtm) return null;
      const n = (a) => parseFloat(rect.getAttribute(a) ?? "0");
      const [x0, y0, x1, y1] = [n("x"), n("y"), n("x") + n("width"), n("y") + n("height")];
      const tr = (x, y) => [svgCtm.a * x + svgCtm.c * y + svgCtm.e, svgCtm.b * x + svgCtm.d * y + svgCtm.f];
      const [[ax, ay], [bx, by]] = [tr(x0, y0), tr(x1, y1)];
      return { l: Math.min(ax, bx), r: Math.max(ax, bx), t: Math.min(ay, by), b: Math.max(ay, by) };
    };
    const strokes = [...svg.querySelectorAll("line, path, polyline")].filter((e) => !e.closest(SKIP) && visible(e)
      && getComputedStyle(e).stroke !== "none" && parseFloat(getComputedStyle(e).strokeWidth) > 0 && e.getTotalLength)
      .map((e) => {
        const m = e.getScreenCTM(), clip = clipOf(e), P = [];
        for (let s = 0, L = e.getTotalLength(); s <= L; s += 1.5) {
          const q = e.getPointAtLength(s);
          const x = m.a * q.x + m.c * q.y + m.e, y = m.b * q.x + m.d * q.y + m.f;
          if (!clip || (x >= clip.l && x <= clip.r && y >= clip.t && y <= clip.b)) P.push([x, y]);
        }
        return { e, P };
      });
    for (const { t, r } of texts) {
      const cs = getComputedStyle(t);
      // At least half the font size wide: a narrower halo masks the line under the letters and still
      // shows it in the space between two words, which a four-unit halo at ten units did.
      if ((cs.paintOrder || "").trim().startsWith("stroke") && cs.stroke !== "none"
          && parseFloat(cs.strokeWidth) >= 0.5 * parseFloat(cs.fontSize)) continue;
      const b = { l: r.left + r.width * 0.02, r: r.right - r.width * 0.02, t: r.top + r.height * 0.22, b: r.bottom - r.height * 0.22 };
      const crossing = strokes.find(({ P }) => P.some(([x, y]) => x > b.l && x < b.r && y > b.t && y < b.b));
      if (crossing) out.push(\`[\${where}] text \${name(t)} has a \${crossing.e.tagName} drawn through it\`);
    }
    for (const g of svg.querySelectorAll("g")) {
      const rects = [...g.children].filter((c) => c.tagName === "rect");
      const labels = [...g.children].filter((c) => c.tagName === "text" && c.textContent.trim());
      if (rects.length !== 1 || labels.length === 0) continue;
      const box = rects[0].getBoundingClientRect();
      // A dot drawn in the box (a status badge) is not text, so the text-on-text test cannot see a
      // title running into it; in DejaVu Sans two titles on the Overview did.
      const dots = [...g.children].filter((c) => c.tagName === "circle").map((c) => c.getBoundingClientRect());
      for (const t of labels) {
        const r = t.getBoundingClientRect();
        if (r.width > 0 && (r.left < box.left - 1 || r.right > box.right + 1))
          out.push(\`[\${where}] text \${name(t)} runs out of its box\`);
        const s = shrink(r, 0.01, 0.2);
        if (dots.some((d) => hit(s, { l: d.left, r: d.right, t: d.top, b: d.bottom })))
          out.push(\`[\${where}] text \${name(t)} runs into the dot in its box\`);
      }
    }
  }
  // A node's TEXT against its box. Not scrollWidth/scrollHeight: the connection handles sit half
  // outside the node by design and count toward both, so every node read as overflowing.
  for (const n of document.querySelectorAll(".react-flow__node")) {
    const box = n.getBoundingClientRect();
    const walk = document.createTreeWalker(n, NodeFilter.SHOW_TEXT);
    const range = document.createRange();
    for (let tn = walk.nextNode(); tn; tn = walk.nextNode()) {
      if (!tn.textContent.trim()) continue;
      range.selectNodeContents(tn);
      for (const r of range.getClientRects()) {
        if (r.left < box.left - 1 || r.right > box.right + 1 || r.top < box.top - 1 || r.bottom > box.bottom + 1)
          out.push(\`[pipeline graph] text \${JSON.stringify(tn.textContent.trim().slice(0, 40))} runs out of its node\`);
      }
    }
  }
  // An edge's label (the use-case canvas's lane labels, Round 80) is HTML outside every node, so the
  // node rule above cannot see it: it must not lie partly over a node, nor over another label. A node
  // that wholly contains a label (a background region) is not an overlap.
  for (const flow of document.querySelectorAll(".react-flow")) {
    const labels = [...flow.querySelectorAll(".react-flow__edgelabel-renderer > *")]
      .filter((l) => l.textContent.trim() && visible(l)).map((l) => ({ l, r: l.getBoundingClientRect() }));
    const nodeBoxes = [...flow.querySelectorAll(".react-flow__node")].map((n) => ({ n, r: n.getBoundingClientRect() }));
    for (let i = 0; i < labels.length; i++) {
      const a = labels[i], s = shrink(a.r, 0.02, 0.15);
      for (const { n, r } of nodeBoxes) {
        const within = a.r.left >= r.left && a.r.right <= r.right && a.r.top >= r.top && a.r.bottom <= r.bottom;
        if (!within && hit(s, { l: r.left, r: r.right, t: r.top, b: r.bottom }))
          out.push(\`[graph] edge label \${name(a.l)} lies over the node \${name(n)}\`);
      }
      for (let j = i + 1; j < labels.length; j++)
        if (hit(s, shrink(labels[j].r, 0.02, 0.15))) out.push(\`[graph] edge label \${name(a.l)} overlaps \${name(labels[j].l)}\`);
    }
  }
  // HTML wider than its box. A scroller may scroll - a wide table or diagram on a phone scrolls in its
  // card by design - but by a few pixels it is a margin or a rounding, not content, and the reader
  // gets a scrollbar for nothing: one unbroken metric name made the Metrics card scroll by 5.
  // Content wider than a box that does not scroll runs over its neighbour, or is cut off where an
  // ancestor clips it; content a scrolling ancestor carries is that scroller's to judge. Screen-
  // reader-only text is clipped by design, and an ellipsis is a deliberate cut.
  const W = document.documentElement.clientWidth;
  if (document.documentElement.scrollWidth > W + 1)
    out.push(\`[page] scrolls sideways: \${document.documentElement.scrollWidth} px of content in \${W}\`);
  const scroller = (cs) => cs.overflowX === "auto" || cs.overflowX === "scroll";
  const tag = (el) => \`[\${el.tagName.toLowerCase()}] \${name(el)}\`;
  for (const el of (document.querySelector("main") ?? document.body).querySelectorAll("*")) {
    if (el.closest("svg, .react-flow, .sr-only")) continue;
    const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.display === "inline" || cs.visibility === "hidden" || el.clientWidth === 0) continue;
    const spill = el.scrollWidth - el.clientWidth;
    if (spill <= 1) continue;
    if (scroller(cs)) {
      // Not on a phone, where every table scrolls in its own box by design, and not for a wide data
      // table, which scrolls on a desktop too once the window is narrower than it: there the amount
      // is the window's, not a fault. A key-value card that scrolls by a few pixels on a desktop has
      // a word that will not break or a margin too many (the Metrics card, 5 px).
      const wideTable = [...el.querySelectorAll("tr")].some((tr) => tr.children.length >= 7);
      if (spill <= 16 && W > 900 && !wideTable) out.push(\`\${tag(el)} scrolls sideways by \${spill} px\`);
      continue;
    }
    if (cs.textOverflow === "ellipsis") continue;
    if (cs.overflowX !== "visible") { out.push(\`\${tag(el)} is \${spill} px wider than its box, and cut off\`); continue; }
    let up = el.parentElement, fate = "runs over its neighbour";
    for (; up && up !== document.body; up = up.parentElement) {
      const ucs = getComputedStyle(up);
      if (scroller(ucs)) { fate = null; break; }
      if (ucs.overflowX !== "visible") { fate = "is cut off"; break; }
    }
    if (fate) out.push(\`\${tag(el)} is \${spill} px wider than its box and \${fate}\`);
  }
  return [...new Set(out)];
})()`;

/** Runs in the page (Round 86): text contrast under SC 1.4.3 and tables without a header cell. */
const A11Y = `(() => {
  const out = [];
  const parse = (c) => { const m = String(c).match(/rgba?\\(([^)]+)\\)/); if (!m) return null;
    const p = m[1].split(/[ ,/]+/).filter(Boolean).map(Number); return { r: p[0], g: p[1], b: p[2], a: p.length > 3 ? p[3] : 1 }; };
  const over = (t, b) => ({ r: t.r * t.a + b.r * (1 - t.a), g: t.g * t.a + b.g * (1 - t.a), b: t.b * t.a + b.b * (1 - t.a), a: 1 });
  const lum = (c) => { const f = (v) => { v /= 255; return v <= 0.03928 ? v / 12.92 : Math.pow((v + 0.055) / 1.055, 2.4); };
    return 0.2126 * f(c.r) + 0.7152 * f(c.g) + 0.0722 * f(c.b); };
  const ratio = (a, b) => { const [x, y] = [lum(a), lum(b)].sort((p, q) => q - p); return (x + 0.05) / (y + 0.05); };
  const background = (el) => { const layers = [];
    for (let e = el; e; e = e.parentElement) { const cs = getComputedStyle(e);
      if (cs.backgroundImage && cs.backgroundImage !== "none") return null;
      const c = parse(cs.backgroundColor); if (c && c.a > 0) { layers.push(c); if (c.a >= 1) break; } }
    let base = { r: 255, g: 255, b: 255, a: 1 }; for (let i = layers.length - 1; i >= 0; i--) base = over(layers[i], base); return base; };
  const visible = (el) => { if (el.closest('[aria-hidden="true"]')) return false; const cs = getComputedStyle(el);
    if (cs.display === "none" || cs.visibility === "hidden") return false; const r = el.getBoundingClientRect(); return r.width > 0 && r.height > 0; };
  const opacity = (el) => { let o = 1; for (let e = el; e; e = e.parentElement) o *= parseFloat(getComputedStyle(e).opacity); return o; };
  const seen = new Set();
  const w = document.createTreeWalker(document.body, NodeFilter.SHOW_TEXT);
  while (w.nextNode()) {
    const text = w.currentNode.textContent.trim(); const el = w.currentNode.parentElement;
    if (!text || !el || seen.has(el) || ["SCRIPT", "STYLE", "NOSCRIPT", "TITLE"].includes(el.tagName)) continue;
    seen.add(el);
    if (!visible(el) || el.closest('button:disabled, [aria-disabled="true"], select:disabled, input:disabled')) continue;
    const cs = getComputedStyle(el); const svg = el instanceof SVGElement;
    const fg0 = parse(svg ? cs.fill : cs.color); if (!fg0) continue;
    const bg = background(svg ? (el.closest("svg")?.parentElement || el) : el); if (!bg) continue;
    const fg = over({ ...fg0, a: fg0.a * opacity(el) }, bg);
    const size = parseFloat(cs.fontSize), bold = parseInt(cs.fontWeight, 10) >= 700;
    const need = size >= 24 || (bold && size >= 18.66) ? 3 : 4.5, got = ratio(fg, bg);
    if (got < need - 0.005) out.push(\`[contrast] "\${text.slice(0, 30)}" \${got.toFixed(2)}:1 at \${size}px, needs \${need}:1\`);
  }
  for (const t of document.querySelectorAll("table"))
    if (visible(t) && !t.querySelector("th")) out.push(\`[table] no header cell: "\${(t.rows[0]?.textContent || "").trim().slice(0, 40)}"\`);
  return [...new Set(out)];
})()`;

/** Runs in the page: the family whose width matches `system-ui` on three strings, or the width. */
const FONT_PROBE = `(() => {
  const c = document.createElement("canvas").getContext("2d");
  const probe = ["The quick brown fox 2200 ms", "encrypted_tier_within_operational_window", "WMWMWM iiiill 0123456789"];
  const widths = (f) => probe.map((t) => { c.font = "13px " + f; return c.measureText(t).width; });
  const want = widths("system-ui");
  const families = ["DejaVu Sans", "Noto Sans", "Noto Sans CJK JP", "Liberation Sans", "Ubuntu", "Cantarell",
    "Segoe UI", "Roboto", "Helvetica", "Arial", "Verdana", "FreeSans", "Nimbus Sans"];
  const eq = (a, b) => a.every((w, i) => Math.abs(w - b[i]) < 0.01);
  // A family that is not installed falls back, and would match whatever the fallback matches; it is
  // installed when it measures the same with a monospace fallback as with a serif one.
  const installed = (f) => eq(widths(\`"\${f}", monospace\`), widths(\`"\${f}", serif\`));
  const same = families.filter((f) => installed(f) && eq(widths(\`"\${f}"\`), want));
  return same.length ? same.join(" / ") : "an unlisted family (" + want.map((w) => w.toFixed(1)).join(", ") + " px)";
})()`;

async function check(s, page) {
  await s.send("Page.navigate", { url: `${BASE}${page.path}` });
  await sleep(3500);
  // The load's layout shift, before any input (Round 86): 0.18 to 0.32 on the deployed pages at
  // desktop width, from selects that filled after the first paint and a placeholder's collapsed margin.
  const cls = await ev(s, "window.__cls ?? 0");
  const shifted = cls >= 0.1 ? [`[page] layout shift ${cls.toFixed(3)} while loading, 0.1 or more`] : [];
  if (page.tab) {
    // A tab that is not there is a failure (Round 86, 2026-11-18): the click used to be optional, so the finance IBM tab,
    // renamed from "Multi-PNA+EU GNN", went unmeasured while the scan measured the Overview in its place and passed.
    const opened = await ev(s, `(() => { const t = [...document.querySelectorAll('[role=tab]')].find(b => b.textContent.trim() === ${JSON.stringify(page.tab)}); t?.click(); return !!t; })()`);
    if (!opened) return [...shifted, `[page] no tab named "${page.tab}"`];
    await sleep(2500);
  }
  const missing = [];
  for (const label of page.click ?? []) {
    const pressed = await ev(s, `(() => { const b = [...document.querySelectorAll('button')].find(b => b.textContent.trim() === ${JSON.stringify(label)}); b?.click(); return !!b; })()`);
    if (!pressed) missing.push(`[page] no button reads "${label}", so what it draws was not measured`);
    await sleep(2500);
  }
  let ended = null;
  if (page.run) {
    await ev(s, `[...document.querySelectorAll('button')].find(b => /^\\u25b6 Start$/.test(b.textContent.trim()))?.click()`);
    // Five minutes, not ninety seconds (Round 86, batch 27). The finance page's run takes about 62 s alone; two gates
    // on 2026-12-04 found a run still going at 90 s (/orchestration, then the finance page) while the test suite ran
    // beside the scan and another session's tests shared the machine, and both passed the DejaVu pass and the live walk.
    // The finding stays a finding: a run that has not finished in five minutes is measured as unfinished.
    for (let i = 0; i < RUN_WAIT_S; i++) {
      await sleep(1000);
      // The run controls' state badge (PipelineControls, Orchestration), which keeps the finished run's state; the
      // sidebar's shows a run only while it is in flight. A result card's badges carry sentences, not one word.
      ended = await ev(s, `(() => { const b = [...document.querySelectorAll('.badge-state')].find(x => !x.closest('.run-status') && /^[a-z]+$/.test(x.textContent.trim())); return b ? b.textContent.trim() : null; })()`);
      if (/^(done|error|stopped)$/.test(ended ?? "") && i > 3) break;
    }
  }
  // A run that errored, stopped or did not finish leaves its cards undrawn, and measuring the page without them passed
  // (2026-11-28, the review's gap): it is a finding now.
  const unfinished = page.run && ended !== "done" ? [`[page] the run ended ${ended ? `"${ended}"` : "without a state"}, not "done", so its cards were not measured`] : [];
  // Every disclosure open (Round 86): what sits inside a closed <details> is not laid out, so it was never measured, and the
  // finance page's transaction graphs and the QCNN circuit card went out with labels drawn over each other.
  await ev(s, "document.querySelectorAll('details').forEach((d) => { d.open = true; })");
  await sleep(800);
  // Through the page a screen at a time, so lazily drawn charts render before they are measured.
  const height = await ev(s, "document.documentElement.scrollHeight");
  for (let y = 0; y < height; y += HEIGHT * 0.8) { await ev(s, `window.scrollTo(0, ${y})`); await sleep(350); }
  await sleep(1200);
  return [...shifted, ...missing, ...unfinished, ...((await ev(s, MEASURE)) ?? []), ...((await ev(s, A11Y)) ?? [])];
}

await refuseABusyDebuggingPort(PORT, "check_text_overlap.mjs");
const profile = mkdtempSync(join(tmpdir(), "qsh-overlap-"));
// On a CI runner Chrome's sandbox can be refused by the kernel's user-namespace policy; the scan loads
// only this checkout's own build from localhost, so it runs unsandboxed there.
// SCAN_OFFLINE=1 lets the page reach localhost and nothing else. CI is offline by design (ci.yml's
// header), and the one host a run fetches from is the Hugging Face Hub, for the published models:
// offline, that stage fails and the rest of the run goes on, so the scan measures every page with
// the model's results absent. The local and deploy scans measure them with the results.
const chrome = spawn(CHROME, ["--headless=new", `--remote-debugging-port=${PORT}`, `--user-data-dir=${profile}`,
  `--window-size=${WIDTH},${HEIGHT}`, "--hide-scrollbars", "--no-first-run", ...(process.env.CI ? ["--no-sandbox"] : []),
  ...(process.env.SCAN_OFFLINE ? ["--host-resolver-rules=MAP * ~NOTFOUND, EXCLUDE localhost"] : []),
  "about:blank"], { stdio: "ignore" });
stopTheBrowserWithTheScript(chrome, () => rmSync(profile, { recursive: true, force: true }));
let failures = 0;
try {
  const s = await cdp();
  await s.send("Page.enable"); await s.send("Runtime.enable");
  await s.send("Emulation.setDeviceMetricsOverride", { width: WIDTH, height: HEIGHT, deviceScaleFactor: 1, mobile: false });
  await s.send("Page.addScriptToEvaluateOnNewDocument", { source: `window.__cls = 0;
    new PerformanceObserver((l) => { for (const e of l.getEntries()) if (!e.hadRecentInput) window.__cls += e.value; })
      .observe({ type: "layout-shift", buffered: true });` });
  console.log(`checking text layout on ${PAGES.length} views of ${BASE} at ${WIDTH} x ${HEIGHT}`
    + (process.env.SCAN_OFFLINE ? ", offline (localhost only)" : ""));
  // Which font the pages are measured in. The page asks for `system-ui`, and what that resolves to is
  // the machine's choice, so the scan says which installed family it measured as wide as: a claim
  // about "the runner's font" is then read from the run, not assumed.
  console.log(`page font: system-ui measures as ${await ev(s, FONT_PROBE)}`);
  for (const page of PAGES) {
    const label = `${page.path}${page.tab ? ` [${page.tab}]` : ""}`;
    let found;
    try { found = await check(s, page); }
    catch (e) {
      failures++;
      console.log(`  FAIL ${label}`);
      console.log(`       [page] ${e.message}; the scan stops here, so this view and the ${PAGES.length - PAGES.indexOf(page) - 1} after it were not measured`);
      break;
    }
    if (found.length) { failures += found.length; console.log(`  FAIL ${label}`); for (const f of found) console.log(`       ${f}`); }
    else console.log(`  ok   ${label}`);
  }
  s.close();
} finally {
  chrome.kill("SIGTERM");
  await sleep(400);
  rmSync(profile, { recursive: true, force: true });
}
if (failures) { console.log(`\n${failures} text-layout finding(s)`); process.exit(1); }
console.log("PASS  no text over text, out of its box, or clipped, no table wider than its box, no text under "
  + "WCAG contrast, no table without a header cell, and no layout shift of 0.1 while loading, on any page");
