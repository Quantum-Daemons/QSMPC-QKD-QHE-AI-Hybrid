/**
 * A failed request for a model's evaluation sample is never reported as the model having none.
 *
 * WHY THIS EXISTS
 *
 * The published models' evaluation samples are fetched from the Hugging Face Hub. Until Round 80 the
 * fetch returned `null` for a 404 and for every failure alike: offline, a timeout, an outage, a rate
 * limit. The page then stated that the published model "ships no eval_sample.json at that
 * revision", which is a claim about the artefact made on no evidence about it, and cached the null,
 * so it kept saying so for the rest of the session. Found by scanning the pages with the network
 * cut (web/scripts/check_text_overlap.mjs, SCAN_OFFLINE=1).
 *
 * What this asserts, with `fetch` replaced, through the real module bundled by esbuild:
 *   1. a network error, a download that breaks off, a timeout, an HTTP 503 and a body that fails its
 *      digest are each reported as a fetch that failed, with the reason, by both readers (the one-row
 *      run and the verification), and never as a sample the model lacks;
 *   2. a failed fetch is asked again on the next run;
 *   3. a 404 is still the Hub's answer: "ships no eval_sample.json", no verification error, and it
 *      is not asked again;
 *   4. a failure at the network (the request, or its download part-way) is asked once more after a
 *      pause, and only that kind: a timeout, a status and a digest are answers (Round 86, batch 29,
 *      after the walk of 2026-12-04 found the finance sample's download cut off). When the second
 *      ask gets an answer, the answer is what the page reports.
 *
 * Run: npm run check:sample-fetch   (CHECK_MODULE=<path> checks another copy of the module)
 */
import { mkdtempSync, rmSync, writeFileSync } from "node:fs";
import { createRequire } from "node:module";
import { tmpdir } from "node:os";
import { dirname, join, resolve } from "node:path";
import { fileURLToPath, pathToFileURL } from "node:url";

const WEB = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const MODULE = process.env.CHECK_MODULE ?? join(WEB, "src/lib/onnxInference");
const USECASE = "finance_aml";            // a published browser model with a sample at its revision
const failures = [];
const check = (name, ok, detail) => { if (!ok) failures.push(`${name}: ${detail}`); };

const dir = mkdtempSync(join(tmpdir(), "qsh-sample-fetch-"));
const entry = join(dir, "entry.ts");
writeFileSync(entry, `export { runPublishedModel, evaluatePublishedModel } from ${JSON.stringify(MODULE)};\n`);
const out = join(dir, "bundle.mjs");
// Through esbuild's API rather than its CLI, for one plugin. Since Round 86 the module reaches clientFHE.ts
// (the satellite student's CKKS, through forecastStudent.ts), whose SEAL wasm import is the one Vite-only
// specifier, `?url`. The CLI cannot resolve it; the plugin turns it into the wasm's path on disk, as the node
// CKKS tests (tests/test_r84_c3_encrypted_heldout_in_node.py) do. Nothing here runs the CKKS.
const { build } = createRequire(join(WEB, "package.json"))("esbuild");
// Every `?url` import, not one: since 2026-11-20 the module also reaches lib/ortSameOrigin.ts, whose four ONNX Runtime
// files are `?url` imports too. A relative specifier is resolved from its importer, a root-relative one (clientFHE.ts's
// "/node_modules/node-seal/...") from web/, as Vite does, and a bare one from node_modules.
await build({
  entryPoints: [entry], bundle: true, format: "esm", platform: "node", outfile: out, logLevel: "error",
  absWorkingDir: WEB,
  plugins: [{ name: "url-imports", setup(b) {
    b.onResolve({ filter: /\?url$/ }, (args) => {
      const spec = args.path.replace(/\?url$/, "");
      const file = spec.startsWith(".") ? resolve(args.resolveDir, spec)
        : spec.startsWith("/") ? join(WEB, spec) : join(WEB, "node_modules", spec);
      return { path: file, namespace: "urlimport" };
    });
    b.onLoad({ filter: /.*/, namespace: "urlimport" },
             (args) => ({ contents: `export default ${JSON.stringify(args.path)};`, loader: "js" }));
  } }],
});

/** A fresh copy of the module per case, so one case's cache cannot answer for another's. */
let instance = 0;
const fresh = () => import(`${pathToFileURL(out).href}?case=${++instance}`);

const timeout = () => { const e = new Error("signal timed out"); e.name = "TimeoutError"; return e; };
// A 200 whose body stream errors part-way: what Chrome's arrayBuffer() rejects with when a download is cut off.
const brokenBody = () => new Response(new ReadableStream({ start(c) { c.error(new TypeError("Failed to fetch")); } }),
                                      { status: 200 });
// `asks`: requests per reader. A failure at the network is asked once more; every other kind is an answer.
const FAILURES = {
  "a network error": { fetch: async () => { throw new TypeError("fetch failed"); }, says: "failed", asks: 2 },
  "a download that breaks off": { fetch: async () => brokenBody(), says: "broke off", asks: 2 },
  "a timeout": { fetch: async () => { throw timeout(); }, says: "did not answer within", asks: 1 },
  "an HTTP 503": { fetch: async () => new Response("busy", { status: 503 }), says: "HTTP 503", asks: 1 },
  // Since Round 86 a body is checked against its recorded SHA-256 before it is parsed.
  "a body altered in transit": { fetch: async () => new Response("<html>", { status: 200 }), says: "hashes to", asks: 1 },
};
const ABSENT = "ships no eval_sample.json";

try {
  for (const [what, { fetch: impl, says, asks }] of Object.entries(FAILURES)) {
    const m = await fresh();
    let calls = 0;
    globalThis.fetch = async (...a) => { calls++; return impl(...a); };
    const run = await m.runPublishedModel(USECASE);
    check(what, run.kind === "failed" && run.error.includes("could not be fetched") && run.error.includes(says),
      `the one-row run said ${JSON.stringify(run.error ?? run.kind)}`);
    check(what, !String(run.error).includes(ABSENT),
      "the one-row run reported a failed request as the model shipping no sample");
    const v = await m.evaluatePublishedModel(USECASE);
    check(what, v !== null && String(v.error).includes("could not be fetched"),
      `the verification read it as ${v === null ? "no sample published" : JSON.stringify(v.error)}`);
    check(what, calls === 2 * asks, `${calls} requests for two readers, where ${2 * asks} were due: `
      + (calls < 2 * asks ? "a failed fetch was cached, or a network failure not asked again" : "an answer was asked again"));
  }

  {
    // The second ask gets the Hub's answer, and that answer is what both readers report.
    const m = await fresh();
    let calls = 0;
    globalThis.fetch = async () => {
      if (++calls === 1) return brokenBody();
      return new Response("Entry not found", { status: 404 });
    };
    const run = await m.runPublishedModel(USECASE);
    check("a break, then an answer", run.kind === "failed" && String(run.error).includes(ABSENT),
      `the second ask's answer was reported as ${JSON.stringify(run.error ?? run.kind)}`);
    const v = await m.evaluatePublishedModel(USECASE);
    check("a break, then an answer", v === null, `the verification reported ${JSON.stringify(v?.error)}`);
    check("a break, then an answer", calls === 2, `${calls} requests, where 2 were due`);
  }

  {
    const m = await fresh();
    let calls = 0;
    globalThis.fetch = async () => { calls++; return new Response("Entry not found", { status: 404 }); };
    const run = await m.runPublishedModel(USECASE);
    check("a 404", run.kind === "failed" && String(run.error).includes(ABSENT),
      `the Hub's own answer was reported as ${JSON.stringify(run.error ?? run.kind)}`);
    const v = await m.evaluatePublishedModel(USECASE);
    check("a 404", v === null, `the verification reported ${JSON.stringify(v?.error)} for an absent sample`);
    check("a 404", calls === 1, `${calls} requests: the Hub's answer was asked for again`);
  }
} finally {
  rmSync(dir, { recursive: true, force: true });
}

if (failures.length) {
  console.error("check:sample-fetch FAILED");
  for (const f of failures) console.error(`  - ${f}`);
  process.exit(1);
}
console.log(`check:sample-fetch OK  ${Object.keys(FAILURES).length} kinds of failed request reported as `
  + "failed requests by both readers and asked again; a failure at the network asked once more, and the second "
  + "ask's answer reported; a 404 still reads as no sample, and is kept");
