import { createHash } from "node:crypto";
import { existsSync, readdirSync, readFileSync } from "node:fs";
import { join } from "node:path";
import { fileURLToPath } from "node:url";
import { defineConfig } from "vite";
import react from "@vitejs/plugin-react";

// COOP/COEP make the page cross-origin isolated -> enables SharedArrayBuffer,
// multithreaded WASM and WebGPU (needed for in-browser FHE / quantum sim / ONNX).
const crossOriginIsolation = {
  name: "cross-origin-isolation",
  configureServer(server: any) {
    server.middlewares.use((_req: any, res: any, next: any) => {
      res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
      res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
      next();
    });
  },
  configurePreviewServer(server: any) {
    server.middlewares.use((_req: any, res: any, next: any) => {
      res.setHeader("Cross-Origin-Opener-Policy", "same-origin");
      res.setHeader("Cross-Origin-Embedder-Policy", "require-corp");
      next();
    });
  },
};

// A copied asset keeps its `//# sourceMappingURL=` comment, and the map is not copied with it:
// `gif.js/dist/gif.worker.js?url` arrives verbatim and names `gif.worker.js.map`, a file the build
// does not ship. Any open DevTools asks for it, and until Round 74 the server answered every missing
// path with index.html, so it was handed HTML where a map belongs. Visitors are not affected. The
// comment is dropped from emitted assets, so nothing names a file that is not served. (A console
// 404 in the Round 74 walk was first blamed on this; it was not - see the register.)
const dropDanglingSourceMapComments = {
  name: "drop-dangling-source-map-comments",
  generateBundle(_options: unknown, bundle: Record<string, any>) {
    for (const file of Object.values(bundle)) {
      if (file.type === "asset" && /\.(m?js)$/.test(file.fileName)) {
        const text = typeof file.source === "string" ? file.source : new TextDecoder().decode(file.source);
        if (/\/\/# sourceMappingURL=/.test(text)) {
          file.source = text.replace(/\n?\/\/# sourceMappingURL=\S+\s*$/, "\n");
        }
      }
    }
  },
};

// THIRD-PARTY NOTICES FOR THE NPM PACKAGES IN THE BUNDLE (Round 86). MIT, ISC, BSD and Apache-2.0 each ask that their
// notice travel with copies of the code, and minification keeps only the comments a package marks for it: a built page
// carried React's, Three.js's and ONNX Runtime's and no other. Every module Rollup puts in a chunk, the workers' chunks
// included, is traced to its package under node_modules, and each package's name, version, declared licence and licence
// file are written to `licenses/js-bundle.txt`, which the sidebar links. `web/scripts/check_js_notices.mjs` reads the
// built file. The wasm crates and the WebLLM libraries have their own notice files beside it.
const bundledPackages = new Map<string, string>();   // package directory -> package name
function tracePackages(bundle: Record<string, any>): void {
  for (const file of Object.values(bundle)) {
    if (file.type !== "chunk") continue;
    for (const id of Object.keys(file.modules ?? {})) {
      const clean = id.replace(/^\0/, "").split("?")[0];
      const at = clean.lastIndexOf("/node_modules/");
      if (at < 0) continue;
      const parts = clean.slice(at + 14).split("/");
      const name = parts[0].startsWith("@") ? `${parts[0]}/${parts[1]}` : parts[0];
      bundledPackages.set(clean.slice(0, at + 14) + name, name);
    }
  }
}
// Packages in the bundle that ship no licence file in their npm package take their notice from the project's own
// repository (gif.js, onnxruntime, victory, and React Compiler's runtime from 2026-12-22, brought by @xyflow/react
// 13.1.0: MIT), each with the date it was read. The text states where it came from, and that a repository's file may be
// newer than the version bundled.
const MIT_TERMS = [
  "Permission is hereby granted, free of charge, to any person obtaining a copy of this software and associated",
  "documentation files (the \"Software\"), to deal in the Software without restriction, including without limitation the",
  "rights to use, copy, modify, merge, publish, distribute, sublicense, and/or sell copies of the Software, and to permit",
  "persons to whom the Software is furnished to do so, subject to the following conditions:", "",
  "The above copyright notice and this permission notice shall be included in all copies or substantial portions of the",
  "Software.", "",
  "THE SOFTWARE IS PROVIDED \"AS IS\", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED, INCLUDING BUT NOT LIMITED TO THE",
  "WARRANTIES OF MERCHANTABILITY, FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE AUTHORS OR",
  "COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR",
  "OTHERWISE, ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE SOFTWARE.",
].join("\n");
// onnxruntime-web 1.31.1 ships no LICENSE file and declares "MIT" in package.json, so the notice quotes the
// repository's LICENSE. github.com/microsoft/onnxruntime answered 404 on 2026-11-22, so the source is the Internet
// Archive's copy of 2026-10-18, read that day: MIT, "Copyright (c) Microsoft Corporation", the text below.
const ONNXRUNTIME = {
  source: "https://web.archive.org/web/20261018102640/https://raw.githubusercontent.com/microsoft/onnxruntime/main/LICENSE",
  copyright: "Copyright (c) Microsoft Corporation",
  read: "2026-11-22",
};
export const NOTICE_FROM_REPOSITORY: Record<string, { source: string; copyright: string; read: string }> = {
  "gif.js": { source: "https://github.com/jnordberg/gif.js/blob/master/LICENSE", copyright: "Copyright (c) 2013-2018 Johan Nordberg",
              read: "2026-11-14" },
  "onnxruntime-common": ONNXRUNTIME,
  "onnxruntime-web": ONNXRUNTIME,
  // react-compiler-runtime 1.0.0 ships no licence file; its repository field points to facebook/react, whose LICENSE
  // was read on 2026-12-22: MIT, "Copyright (c) Meta Platforms, Inc. and affiliates".
  "react-compiler-runtime": { source: "https://github.com/facebook/react/blob/main/LICENSE",
                               copyright: "Copyright (c) Meta Platforms, Inc. and affiliates.", read: "2026-12-22" },
  "victory-vendor": { source: "https://github.com/FormidableLabs/victory/blob/main/LICENSE.txt",
                      copyright: "Copyright (c) 2015-2026 Nearform., and the further notices in that file", read: "2026-11-14" },
};

function noticesText(): string {
  const entries = Array.from(bundledPackages.entries()).map(([dir, name]) => {
    let version = "", licence = "";
    try {
      const pkg = JSON.parse(readFileSync(join(dir, "package.json"), "utf8"));
      version = String(pkg.version ?? "");
      licence = typeof pkg.license === "string" ? pkg.license : String(pkg.license?.type ?? "");
    } catch { /* a package with no readable manifest is listed by name, and the check below fails on it */ }
    const file = existsSync(dir) ? readdirSync(dir).find((f) => /^(licen[cs]e|copying)(\.(md|txt))?$/i.test(f)) : undefined;
    const repo = NOTICE_FROM_REPOSITORY[name];
    const text = file ? readFileSync(join(dir, file), "utf8").trim()
      : repo && /\bMIT\b/.test(licence) ? `MIT License\n\n${repo.copyright}\n\n${MIT_TERMS}` : "";
    const origin = file ? `From its ${file}:`
      : repo ? `The npm package ships no licence file; the notice below is from ${repo.source} (read ${repo.read}), which may be newer than this version:`
      : "The package ships no licence file.";
    return { name, version, licence, text, origin };
  }).sort((x, y) => x.name.localeCompare(y.name) || x.version.localeCompare(y.version));
  const seen = new Set<string>();
  const unique = entries.filter((e) => { const k = `${e.name}@${e.version}`; if (seen.has(k)) return false; seen.add(k); return true; });
  return [
    "Third-party notices for the npm packages bundled into this page's JavaScript.",
    "Generated at build time by web/vite.config.ts from the modules the bundle contains; one entry per package and version.",
    // The schemas and RFC code components compiled or copied into the bundle are not npm packages (2026-12-06).
    "The CycloneDX schemas compiled into the Validations page's schema check and the RFC 9964 and RFC 9881 code components its C2PA tool runs are not npm packages: their notices are in licenses/data-notices.txt.",
    `${unique.length} packages.`, "",
    ...unique.flatMap((e) => [
      "=".repeat(78), `${e.name} ${e.version}`, `Declared licence: ${e.licence || "none declared"}`,
      e.origin, "", e.text, "",
    ]),
  ].join("\n");
}
const thirdPartyNotices = (write: boolean) => ({
  name: "third-party-notices",
  generateBundle(this: any, _options: unknown, bundle: Record<string, any>) {
    tracePackages(bundle);
    // The workers are bundled while the page's modules are transformed, so by the page's generateBundle every worker
    // chunk has been traced.
    if (write) this.emitFile({ type: "asset", fileName: "licenses/js-bundle.txt", source: noticesText() });
  },
});

// The regulatory clock as an Atom feed and a JSON Feed (Round 86, batch 24, N1; the owner's choice of 2026-12-03),
// written from the clock's rows by every build, so the files cannot drift from the page. Static: nothing is fetched or
// counted when they are read. The module is bundled by esbuild (the one Vite uses) and imported at build time rather
// than imported by this file, so src/ stays in the app's TypeScript project alone: a file in this config's project too
// fails `tsc --noEmit` with TS6305 on a clean checkout (CI, 2026-12-03), which a local node_modules/.tmp had hidden.
const PACKAGE_VERSION: string = JSON.parse(readFileSync(fileURLToPath(new URL("./package.json", import.meta.url)), "utf8")).version;
const regulatoryFeeds = {
  name: "regulatory-clock-feeds",
  apply: "build" as const,
  async generateBundle(this: any) {
    const { build } = await import("esbuild");
    const out = await build({
      entryPoints: [fileURLToPath(new URL("./src/lib/regulatoryFeed.ts", import.meta.url))],
      bundle: true, format: "esm", platform: "node", write: false, logLevel: "error",
    });
    const feed = await import(`data:text/javascript;base64,${Buffer.from(out.outputFiles[0].text).toString("base64")}`);
    const generator = { name: "QSH", version: PACKAGE_VERSION };
    this.emitFile({ type: "asset", fileName: feed.FEED_FILES.atom, source: feed.atomFeed(generator) });
    this.emitFile({ type: "asset", fileName: feed.FEED_FILES.json, source: feed.jsonFeed(generator) });
  },
};

// Dev server port + API proxy target are env-driven (VITE_DEV_PORT / VITE_API_TARGET) with the
// historical defaults, so they are no longer hard-coded literals.
const DEV_PORT = Number(process.env.VITE_DEV_PORT ?? 5173);
const API_TARGET = process.env.VITE_API_TARGET ?? "http://127.0.0.1:8000";

// The CBOM's SHA-256 when the build was made (Round 86). The Validations page hashes the file it fetches and says
// whether it is this one, so a cached or substituted file shows as such.
const CBOM_SHA256 = createHash("sha256").update(readFileSync(fileURLToPath(new URL("./public/cbom/qsh.cdx.json", import.meta.url)))).digest("hex");

export default defineConfig({
  plugins: [react(), crossOriginIsolation, dropDanglingSourceMapComments, thirdPartyNotices(true), regulatoryFeeds],
  define: { __CBOM_SHA256__: JSON.stringify(CBOM_SHA256) },
  server: {
    port: DEV_PORT,
    proxy: {
      "/api": { target: API_TARGET, changeOrigin: true, ws: true },
    },
  },
  // ES workers: the satellite student's worker reaches clientFHE.ts, which loads node-seal by a dynamic import, and
  // the default IIFE worker format cannot split code (Round 86).
  worker: { format: "es", plugins: () => [thirdPartyNotices(false)] },
  build: {
    target: "es2022",
    outDir: "dist",
    // The in-browser AI engines are large but are ONLY pulled via dynamic import() (clientAI.ts), so
    // they never enter the entry bundle. Pin them to named vendor chunks for legible build output, and
    // raise the size-warning ceiling (WebLLM's wasm glue is big) without hiding real entry-chunk growth.
    chunkSizeWarningLimit: 4000,
    rollupOptions: {
      output: {
        manualChunks(id: string) {
          if (id.includes("@huggingface/transformers")) return "vendor-transformers";
          if (id.includes("@mlc-ai/web-llm")) return "vendor-webllm";
          return undefined;
        },
      },
    },
  },
});
