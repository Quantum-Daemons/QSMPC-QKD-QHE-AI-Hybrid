// In-browser ONNX inference for the client-side demo, via onnxruntime-web.
//
// Backend: WASM by default (`web.onnx_default_backend`), WebGPU only when the visitor selects it AND a
// hardware adapter exists; WebNN is probed and not requested (see the note at the provider list).
// Until Round 60 the order was WebGPU -> WebNN -> WASM whenever an adapter existed. On the machine
// measured, one ResNet-18 session.run took 18216 ms on onnx-webgpu with a hardware adapter, against
// tens of milliseconds on WASM (register, Round 59), so the faster path became the default. That run
// was the INT8 graph (`browserModels` prefers int8), and ONNX Runtime Web's WebGPU provider has no
// kernel for its ConvInteger and DynamicQuantizeLinear nodes (see the note at `status.backend`), so
// those ran on the CPU: it measured a mixed GPU/CPU graph, not WebGPU itself. No fp32 graph has been
// timed on WebGPU. Vite
// bundles the ORT wasm as a same-origin hashed asset (so it satisfies the COOP/COEP
// cross-origin-isolation headers); we let ORT resolve it via import.meta.url rather than overriding
// wasmPaths.
//
// Two things this module is strict about, because the demo's credibility rests on them:
//
//   1. The reported backend is GENUINE. A real GPU adapter must be obtainable before "webgpu" is
//      claimed, so the page never reports WebGPU for a run that actually executed on WASM.
//   2. A failure is REPORTED, not absorbed. Until Round 17 this file loaded a model path that could
//      never exist (`*.onnx` is git-ignored and `web/public/models/` shipped empty), logged one
//      console warning, and silently served a hard-coded JS linear model instead. The page looked
//      identical whether real inference happened or not. Now every load records why it failed and
//      the UI surfaces it through ProvenanceBadge.
//
// Model weights come from the Hugging Face CDN at a pinned commit sha, addressed from the model
// registry in config.defaults.json — no model id, revision or URL is written in TypeScript.
// Types only. The RUNTIME build is chosen at load time by loadOrt() below, because the two builds
// are not interchangeable at runtime even though their APIs are identical.
import { minorityPr, type MinorityPr } from "./minorityPr";
import { evaluateForecastStudentOffThread, fetchForecasterWeights, type ForecastEventsFile, type StudentEvaluation } from "./forecastStudent";
import { asJson, checkPinned } from "./pinnedFetch";
import { useSameOriginOrtBuild } from "./ortSameOrigin";
import { type OrtPlacement, parseOrtPlacement, placementKind, withOrtLogCapture } from "./ortPlacement";
import type * as OrtTypes from "onnxruntime-web";

/**
 * Load the ORT build that matches this browser's actual capability.
 *
 * `import * as ort from "onnxruntime-web"` resolves to the **JSEP** bundle -- the WebGPU-enabled
 * one, which pulls `ort-wasm-simd-threaded.jsep.wasm`. On a browser with no WebGPU adapter that
 * build's `InferenceSession.create` never returns: not for a tree ensemble, not for an LSTM, not
 * for a 45 MB ResNet, and not for a 0.3 MB graph. The same models create a session in 0.01-0.23 s
 * against the plain wasm build. That single import is what made the entire browser tier look
 * broken, and it survived two wrong diagnoses (unsupported operators; then the WebNN provider)
 * because every symptom it produces looks like a model problem.
 *
 * So: `onnxruntime-web/webgpu` only when an adapter genuinely exists, `onnxruntime-web/wasm`
 * otherwise. Both export the same surface, so nothing downstream changes.
 */
// One cached promise per build, not one for the page: a page can legitimately need both -- a
// convolutional model on webgpu and a tree ensemble on wasm, whose operators the webgpu build
// does not register.
const ortBuilds: Record<"webgpu" | "wasm", Promise<typeof OrtTypes> | null> = {
  webgpu: null, wasm: null,
};

function loadOrt(useWebGPU: boolean): Promise<typeof OrtTypes> {
  const kind = useWebGPU ? "webgpu" : "wasm";
  if (!ortBuilds[kind]) {
    // The WebGPU build shares a chunk with Transformers.js, whose module points ONNX Runtime at jsDelivr when it runs,
    // so its wasm is pointed back at this site's copy before any session is created (lib/ortSameOrigin.ts).
    ortBuilds[kind] = (useWebGPU
      ? import("onnxruntime-web/webgpu").then((ort) => { useSameOriginOrtBuild(ort.env.wasm, "asyncify"); return ort; })
      : import("onnxruntime-web/wasm")) as Promise<typeof OrtTypes>;
  }
  return ortBuilds[kind]!;
}

import { modelsFor, type ModelSpec, webCfg } from "./config";
import { calibrationWithheld, outputKind, reliabilityBins, toProbabilities } from "./calibration";
import { type DecisionCurve, publishedDecisionCurve } from "./decisionCurve";

/** WASM unless a caller passes "webgpu": the visitor's selection, never the adapter's existence. */
export const DEFAULT_ONNX_BACKEND = webCfg().onnx_default_backend as OnnxBackend;

// 30 s, not unbounded. These three cross-origin fetches had no timeout and no abort signal, so on a
// slow, proxied or blocked network the run sat in `private_inference` forever with the badge on
// `running` - a corporate visitor's most likely experience of the site being "broken". Only session
// CREATION was bounded. A timeout turns a hang into a reported failure, and the failure path here is
// already honest: it degrades and says so rather than substituting a number.
const HF_FETCH_TIMEOUT_MS = 30_000;

/** The backend a caller asks for. What it gets is `OnnxStatus.backend`, which can differ. */
export type OnnxBackend = "wasm" | "webgpu";

export type OnnxStatus = {
  loaded: boolean;
  backend: string;          // "onnx-webgpu" | "onnx-wasm" | "none"
  /** What the session was created FOR. WebGPU requested on a machine without a usable adapter
   *  gives backend "onnx-wasm" with requested "webgpu", and the page can say which happened. */
  requested: OnnxBackend | null;
  modelKey: string | null;
  url: string | null;
  bytes: number | null;     // transferred size, or null when served from cache
  fromCache: boolean;
  /** The digest the fetched file matched, as recorded in `models/hub_file_hashes.json`. */
  sha256: string | null;
  threads: number;
  /** Probed, not used: the WebNN provider is deliberately not requested. */
  crossOriginIsolated: boolean;
  loadMs: number | null;
  error: string | null;     // non-null => nothing was inferred; the caller must say so
  /** Where ORT placed the session's nodes, read from its own log at creation (CS17, batch 39). Only for a
   *  WebGPU session, and null when ORT printed no placement: the badge then claims no more than before. */
  placement: OrtPlacement | null;
};

const status: OnnxStatus = {
  loaded: false, backend: "none", requested: null, modelKey: null, url: null, bytes: null,
  fromCache: false, sha256: null, threads: 1, crossOriginIsolated: false, loadMs: null, error: null,
  placement: null,
};

/** Per-model, not per-page: see loadModel for the swap this prevents. */
const inflight = new Map<string, Promise<boolean>>();

/**
 * Every session this tab has opened, by model and backend, with the status it was opened under
 * (Round 85). Kept and reused rather than replaced.
 *
 * A module-level `session` was one slot, and opening a different model overwrote it without
 * `release()`. ONNX Runtime Web frees a session's weights and arena only on `release()`, so each
 * overwritten session stayed in the WASM heap for the life of the tab. A run re-scores every
 * published model of its use case, so each run opened them all again: the medical page grew by about
 * 130 MB a run in headless Chrome (1,363 MB at its fifth run, 2,395 MB at its thirteenth) once the
 * CKKS leak was gone. Kept, the cost is bounded by the models and backends a visitor selects, and a
 * run after the first opens nothing. Nothing here is released, because a caller can still be inside
 * `run` on any session; the bound is the registry's browser models times two backends. Each entry
 * keeps the ORT build that opened it: the WASM and WebGPU builds are separate modules, and a tensor
 * for a session is made from that session's build.
 */
interface OpenSession { session: OrtTypes.InferenceSession; status: OnnxStatus; ort: typeof OrtTypes }
const sessions = new Map<string, OpenSession>();

const slotOf = (usecase: string, want: string | undefined, backend: OnnxBackend) =>
  `${want ?? `__usecase__:${usecase}`}@${backend}`;

/**
 * The session `loadModel` opened for this model and backend, and the status it was opened under.
 * Read by slot. The module-level `session` it replaces held whichever session was opened last, and
 * another caller's load could repoint it between this caller's awaits, so `session.run` followed by
 * `session.outputNames` could read one model's outputs by another's names.
 */
function openSession(usecase: string, modelKey: string | undefined,
                     backend: OnnxBackend): OpenSession | null {
  return sessions.get(slotOf(usecase, modelKey ?? browserModel(usecase)?.spec.key, backend)) ?? null;
}

export function onnxBackend(): string {
  return status.backend;
}

export function onnxStatus(): OnnxStatus {
  return { ...status };
}

/**
 * GENUINE WebGPU availability: a GPU adapter must actually be obtainable (the same check
 * chrome://gpu / webgpureport.org perform) — not merely `navigator.gpu` being defined. This is what
 * stops the demo from reporting "webgpu" in a browser that has the API but no working adapter
 * (headless, flags off, blocklisted driver), where ORT silently drops to WASM.
 */
/** Software rasterisers that expose a WebGPU adapter without any GPU behind it. */
const SOFTWARE_ADAPTERS = ["swiftshader", "lavapipe", "llvmpipe", "software", "warp"];

/** Whether this adapter is a CPU rasteriser pretending to be a GPU. */
export function isSoftwareAdapter(info: Record<string, unknown> | null | undefined): boolean {
  if (!info) return false;
  // The spec's own answer (WebGPU Candidate Recommendation Draft, 15 Sep 2026), then the names, for a browser
  // that does not report it yet.
  if (info.isFallbackAdapter === true) return true;
  const hay = `${info.architecture ?? ""} ${info.vendor ?? ""} ${info.description ?? ""}`
    .toLowerCase();
  return SOFTWARE_ADAPTERS.some((s) => hay.includes(s));
}

export async function hasWebGPU(): Promise<boolean> {
  try {
    if (typeof window !== "undefined" && !window.isSecureContext) return false; // WebGPU is secure-context only
    const gpu = (navigator as any)?.gpu;
    if (!gpu?.requestAdapter) return false;
    const adapter = await gpu.requestAdapter();   // resolves to null, does not throw, when unavailable
    if (!adapter) return false;
    // A SOFTWARE adapter is worse than no adapter, which is the opposite of what "is WebGPU
    // available" suggests. Measured on the same model, same single row, in two browsers:
    //
    //   SwiftShader adapter -> onnx-webgpu -> ResNet-50 in 12842 ms
    //   no adapter          -> onnx-wasm   -> ResNet-50 in    42 ms
    //
    // 300x. The adapter is real and the API works; there is simply no GPU under it, so every shader
    // dispatch is emulated on the CPU while ORT's wasm build runs SIMD kernels natively. Declining
    // it is not a downgrade - it is choosing the faster of two CPU paths, and it stops the page
    // reporting "MEASURED (local WebGPU)" for arithmetic no GPU performed.
    if (isSoftwareAdapter(adapter.info)) {
      console.info("[onnx] WebGPU adapter is a software rasteriser "
        + `(${adapter.info?.architecture ?? "unknown"}); using the wasm build, which measured ~300x `
        + "faster on this class of adapter");
      return false;
    }
    return true;
  } catch {
    return false;
  }
}

/** GPUAdapterInfo's fields are accessors on its prototype, so `{ ...adapter.info }` copies none of them: in Chrome on
 *  2026-11-27 it gave `{}` for an adapter whose `vendor` read "nvidia", and so the provenance badge named no adapter and
 *  the agentic panel took a software rasteriser's empty copy for a usable GPU. Each field is read by name. */
const ADAPTER_INFO_FIELDS = ["vendor", "architecture", "device", "description", "isFallbackAdapter",
                             "subgroupMinSize", "subgroupMaxSize"] as const;
export function adapterInfoOf(info: unknown): Record<string, unknown> | undefined {
  if (!info) return undefined;
  const out: Record<string, unknown> = {};
  for (const k of ADAPTER_INFO_FIELDS) {
    const v = (info as Record<string, unknown>)[k];
    if (v !== undefined) out[k] = v;
  }
  return out;
}

/** Adapter identity + features, for the provenance badge. Empty object when there is no adapter. */
export async function webgpuInfo(): Promise<Record<string, unknown>> {
  try {
    const adapter = await (navigator as any)?.gpu?.requestAdapter?.();
    if (!adapter) return {};
    return {
      info: adapterInfoOf(adapter.info),
      features: Array.from(adapter.features ?? []),
      shaderF16: adapter.features?.has?.("shader-f16") ?? false,
    };
  } catch {
    return {};
  }
}

/** WebNN is a W3C browser API (navigator.ml); experimental / flag-gated in 2026 — offered, not assumed. */
/**
 * WebNN, established by **building and executing a graph** — not by checking for an API surface.
 *
 * Three attempts to answer "is WebNN available" got this wrong in Round 18, each one weaker than
 * it looked:
 *   1. `!!navigator.ml` — Chrome 149 exposes it with no backend at all.
 *   2. `await navigator.ml.createContext({deviceType:"gpu"})` — this RESOLVED with a context on a
 *      machine with no GPU adapter, so it proved nothing either. `deviceType` has since left the spec
 *      (Candidate Recommendation Draft, 21 Oct 2026, "Remove MLDeviceType"), so the option does nothing.
 *   3. Checking for `ctx.compute` — that method was removed from the spec in favour of
 *      `dispatch()` + MLTensor, so its absence says nothing about whether WebNN works.
 *
 * Measured with `--enable-features=WebMachineLearningNeuralNetwork`, a 2x2 matmul against the
 * identity builds, dispatches and reads back correctly. Without the flag the context still creates
 * and the graph still builds — execution is where it actually stops. So the probe runs one, and a
 * capability is claimed only when a known input produces the known output.
 *
 * The cost is a few milliseconds once per page. The alternative cost was every model on every page
 * appearing unsupported, which is what a cheaper check bought last time.
 */
/** Not called on the load path (no bundle here can consume WebNN); kept for re-measuring the register's reopening condition. */
export async function hasWebNN(): Promise<boolean> {
  const ml = (navigator as any)?.ml;
  if (!ml?.createContext || typeof (globalThis as any).MLGraphBuilder !== "function") return false;
  try {
    const ctx: any = await ml.createContext({ powerPreference: "high-performance" });
    if (!ctx?.dispatch || !ctx?.createTensor || !ctx?.readTensor) return false;
    const builder = new (globalThis as any).MLGraphBuilder(ctx);
    const a = builder.input("a", { dataType: "float32", shape: [2, 2] });
    const identity = builder.constant(
      { dataType: "float32", shape: [2, 2] }, new Float32Array([1, 0, 0, 1]));
    const graph = await builder.build({ c: builder.matmul(a, identity) });
    const tA = await ctx.createTensor({ dataType: "float32", shape: [2, 2], writable: true });
    const tC = await ctx.createTensor({ dataType: "float32", shape: [2, 2], readable: true });
    ctx.writeTensor(tA, new Float32Array([1, 2, 3, 4]));
    ctx.dispatch(graph, { a: tA }, { c: tC });
    const out = new Float32Array(await ctx.readTensor(tC));
    // x * I === x, or the backend is not doing what it says.
    return out.length === 4 && [1, 2, 3, 4].every((v, i) => Math.abs(out[i] - v) < 1e-4);
  } catch {
    return false;
  }
}

/**
 * Threads only work under cross-origin isolation, because SharedArrayBuffer does. Asking for more
 * than one without it makes ORT fall back to a single thread anyway, so the number the page
 * displays would be a wish rather than a measurement.
 */
function resolveThreads(): number {
  if (typeof self !== "undefined" && !self.crossOriginIsolated) return 1;
  const cores = (typeof navigator !== "undefined" && navigator.hardwareConcurrency) || 4;
  return Math.max(1, Math.min(4, Math.floor(cores / 2)));
}

//: A cold session on a few MB is seconds, not minutes. Bounded so a genuine hang ends rather than
//: leaving a button spinning forever -- which it did, before the JSEP-build bug was found.
const SESSION_CREATE_TIMEOUT_MS = 150_000;

function withTimeout<T>(p: Promise<T>, ms: number, message: string): Promise<T> {
  return Promise.race([
    p,
    new Promise<T>((_, reject) => setTimeout(() => reject(new Error(message)), ms)),
  ]);
}

/** Every published, pinned, fetchable model for a use case, in registry order.
 *
 *  There can be more than one now: satellite carries both the ESA-ADB Telemanom forecaster and the
 *  OPS-SAT segment classifier, which are different tasks against different published baselines.
 *  `browserModel` keeps returning the first so existing callers are unchanged; the verification
 *  panel offers the whole list so a visitor can check either one rather than whichever happens to
 *  be declared first. */
export function browserModels(usecase: string): { spec: ModelSpec; url: string; path: string }[] {
  const out: { spec: ModelSpec; url: string; path: string }[] = [];
  for (const spec of modelsFor(usecase)) {
    if (!spec.hf_repo_id || !spec.hf_revision) continue;   // unpublished or unpinned => not fetchable
    // NOTE: an earlier revision skipped models here on a `browser_runnable` flag derived from their
    // operator sets. That flag was built on a misdiagnosis -- the hang was the WebNN execution
    // provider, not the graphs -- and every model in this registry loads in ORT Web's wasm backend
    // in under a quarter of a second, tree ensembles included. The flag is still recorded as
    // provenance because knowing a graph's domains is useful, but it no longer blocks a fetch.
    const onnxArtifacts = spec.artifacts.filter(
      (a) => a.fmt === "onnx" && (a.serves === "browser" || a.serves === "both"));
    const art = onnxArtifacts.find((a) => a.precision === "int8")
      ?? onnxArtifacts.find((a) => a.precision === "fp32")
      ?? onnxArtifacts[0];
    if (!art) continue;
    // Pinned to a 40-char commit sha, never "main": a visitor must not silently get a different
    // model from the one whose metrics this page is printing.
    out.push({ spec, url: `https://huggingface.co/${spec.hf_repo_id}/resolve/${spec.hf_revision}/${art.path}`, path: art.path });
  }
  return out;
}

export function browserModel(usecase: string): { spec: ModelSpec; url: string; path: string } | null {
  return browserModels(usecase)[0] ?? null;
}

export async function loadModel(
  usecase: string, modelKey?: string, backend: OnnxBackend = DEFAULT_ONNX_BACKEND,
): Promise<boolean> {
  // Keyed on the MODEL, not the use case. The cache used to match on a use-case prefix, so once a
  // satellite model was loaded every later satellite request got that same session back - which
  // meant selecting the OPS-SAT classifier ran the Telemanom forecaster's graph and failed on
  // input rank, since one takes [n,19] and the other [n,250,6].
  const want = modelKey ?? browserModel(usecase)?.spec.key;
  // And on the requested BACKEND: a session created for WASM must not answer a WebGPU request.
  // A session already opened for both is reused, with the status it was opened under (`sessions`).
  const slot = slotOf(usecase, want, backend);
  const open = sessions.get(slot);
  if (open) { Object.assign(status, open.status); return true; }
  // Keyed by model, because `inflight` was a single global promise: a caller asking for model B
  // while model A was still loading got A's promise back, and then read the module-level `session`
  // believing it held B. The graph-name assertion in runPublishedModel/evaluatePublishedModel runs
  // BEFORE loadModel, so it cannot catch that swap. Two callers now genuinely exist at once - the
  // pipeline's inference stage and the Models panel's Run buttons - so this stopped being
  // theoretical.
  const pending = inflight.get(slot);
  if (pending) return pending;
  const load = (async () => {
    const target = modelKey
      ? browserModels(usecase).find((m) => m.spec.key === modelKey) ?? null
      : browserModel(usecase);
    if (!target) {
      // Say WHICH of the several reasons applies. "No model registered" is true but unhelpful when
      // the real answer is "there is one, and its operators cannot run in any browser".
      const blocked = modelsFor(usecase).find(
        (m) => m.hf_repo_id && m.hf_revision
          && (m as { browser_runnable?: boolean }).browser_runnable === false);
      const domains = (blocked as { onnx_domains?: string[] } | undefined)?.onnx_domains ?? [];
      // ONNX Runtime Web's WebGPU and JSPI wasm builds leave out ai.onnx.ml; its plain wasm build runs it.
      status.error = blocked
        ? `${blocked.key} is published with no browser-tier ONNX file: its graph uses `
          + `${domains.join(", ") || "unsupported"} operators, and ONNX Runtime Web's WebGPU build leaves `
          + `ai.onnx.ml out (its wasm build runs it).`
        : `no published, pinned, browser-tier ONNX model registered for "${usecase}"`;
      status.backend = "none";
      // The placement belongs to whichever session last loaded, so a failed load must not leave the previous one's
      // (2026-12-07: a genomics miss kept the Telemanom session's placement in the status and the Models panel).
      status.placement = null;
      return false;
    }
    const started = performance.now();
    try {
      // Probe FIRST: the answer decides which ORT build to import, not just which provider to ask for.
      //
      // Second input to that decision, learned by running it: the webgpu build does NOT register
      // the ai.onnx.ml operators. A TreeEnsembleClassifier fails there with
      // "No Op registered for TreeEnsembleClassifier" while running fine in the wasm build, so a
      // model in that domain takes wasm even on a machine with a working adapter. This is the grain
      // of truth in the diagnosis I retracted earlier: ai.onnx.ml really is unavailable -- in one
      // build, which happened to be the one being loaded unconditionally.
      const needsMlDomain = (target.spec as { onnx_domains?: string[] }).onnx_domains
        ?.includes("ai.onnx.ml") ?? false;
      // WebGPU only on REQUEST. An adapter existing used to be enough, and on the machine measured
      // that path was the slow one (see the header). The adapter check still applies when asked.
      const gpuAvailable = backend === "webgpu" && !needsMlDomain && await hasWebGPU();
      const ort = await loadOrt(gpuAvailable);
      ort.env.wasm.numThreads = resolveThreads();
      ort.env.wasm.proxy = false;
      status.threads = ort.env.wasm.numThreads;

      // Fetch explicitly rather than handing ORT a URL, so the transferred byte count and the
      // cache-hit state are observable. "Downloaded 11 MB" versus "served from cache" is the
      // difference between a measurement and an assertion.
      const res = await fetch(target.url, { mode: "cors", signal: AbortSignal.timeout(HF_FETCH_TIMEOUT_MS) });
      if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText} for ${target.url}`);
      status.fromCache = ["memory", "disk", "prefetch"].includes(
        (res as any).headers?.get?.("x-cache") ?? "");
      const buf = new Uint8Array(await res.arrayBuffer());
      status.bytes = buf.byteLength;
      status.sha256 = await checkPinned(buf, target.spec.file_sha256?.[target.path], `${target.spec.key} ${target.path}`);

      const gpu = gpuAvailable;
      const eps: any[] = [];
      if (gpu) eps.push("webgpu");
      // WebNN is probed but NOT offered to ORT, and this time the reason is measured rather than
      // assumed. With --enable-features=WebMachineLearningNeuralNetwork the WebNN API genuinely
      // works: hasWebNN() below builds a 2x2 matmul, dispatches it and reads back the right answer.
      // ORT's WebNN *execution provider* is a different question, and the answer is no: with the
      // provider in the list the medical ResNet takes 162.7 s and hits the session-creation timeout,
      // against 5.1 s on wasm in the same browser. A working WebNN backend is not sufficient for
      // ORT's WebNN EP to run this graph, and it hangs rather than declining.
      //
      // So the capability is reported honestly and the provider is left out until ORT can complete
      // a session with it. Re-test by adding it here; the numbers above are the bar to beat.
      eps.push("wasm");                                   // always the floor

      // Bounded. An unsupported operator can leave session creation pending rather than
      // rejecting, and an unbounded await turns that into a permanently spinning button.
      // Errors only (Round 85). ORT logs node placement at warning level through console.error, so
      // every WebGPU session printed two red "Some nodes were not assigned to the preferred
      // execution providers" lines that read as failures in a visitor's console. The placement is
      // what the backend selector's title already says (int8 nodes run on the CPU); real errors
      // still log.
      //
      // Except for a WebGPU session (batch 39, CS17): it is created at logSeverityLevel 0 so ORT prints where it
      // placed each node, and `withOrtLogCapture` collects ORT's verbose and warning lines for the duration of
      // that one create instead of printing them (so the Round 85 quiet console holds), restores the console
      // afterwards, and queues a second WebGPU create behind the first so their lines cannot mix. A WASM
      // session has one provider and nothing to place, and stays at 3.
      const timed = (severity: 0 | 3) => withTimeout(
        ort.InferenceSession.create(buf, { executionProviders: eps, logSeverityLevel: severity }),
        SESSION_CREATE_TIMEOUT_MS,
        `ONNX session creation exceeded ${SESSION_CREATE_TIMEOUT_MS / 1000}s — either the graph `
        + `uses operators this browser cannot execute, or it is too large for this device`,
      );
      let placement: OrtPlacement | null = null;
      let created: OrtTypes.InferenceSession;
      if (gpu) {
        const captured = await withOrtLogCapture(() => timed(0));
        created = captured.value;
        placement = parseOrtPlacement(captured.lines);
      } else {
        created = await timed(3);
      }
      // THE PROVIDER REQUESTED AND ACCEPTED - not, as this said for several rounds, "the provider
      // that RAN".
      //
      // The comment here already recorded fixing this exact class once: it said "onnx-webnn" while
      // the WebNN provider was not even in the list, "a label describing something the code does not
      // do, which is the exact defect this project keeps finding". **That fix reached the WebNN half
      // of one ternary and not the WebGPU half.**
      //
      // What `gpu` establishes is real and worth reporting: `requestAdapter()` returned an adapter,
      // it is not a software rasteriser (declined by name above), and the WebGPU build loaded. What
      // it does NOT establish is node placement. ORT assigns nodes to execution providers in
      // preference order and falls back PER NODE to the WASM floor for operators the WebGPU EP does
      // not register - which is the same mechanism the `ai.onnx.ml` note above depends on. A graph
      // can therefore run partly on each while this field shows one state.
      //
      // Verified on the shipped artefacts: the int8 build is PREFERRED (see the artifact selection
      // above), and `medical_breastmnist_resnet18`'s int8 graph is 20x ConvInteger + 18x
      // DynamicQuantizeLinear, `satellite_telemanom`'s is Slice/Concat/Transpose/Shape arithmetic.
      // The first two have NO WebGPU kernel (Round 84): the WebGPU provider's kernel registry,
      // onnxruntime/core/providers/webgpu/webgpu_execution_provider.cc, registers Conv and
      // DequantizeLinear but no ConvInteger, DynamicQuantizeLinear or MatMulInteger at v1.27.0,
      // v1.31.0 or v1.31.1 (read 2026-10-31), and its contrib kernels add none. So on that
      // model every quantised node falls back to the WASM floor, which is how Round 59's 18216 ms
      // ResNet-18 came about.
      //
      // Settled on 2026-12-07 (CS17) by ORT's own placement log, for every shipped graph on ORT 1.31.1 with an
      // NVIDIA Blackwell adapter: the Telemanom forecaster's ops do NOT all place on WebGPU (17 of its 34
      // optimised nodes run on the CPU provider: 8 Slice, 3 Concat, 2 Mul, 2 Reshape, 2 Gather); the int8
      // ResNet-18 runs 20 ConvInteger, 18 DynamicQuantizeLinear and 1 MatMulInteger there; the GNNs 34 of 340,
      // mostly shape operators; the fp32 image graphs one Concat. The session now carries that placement (`status.placement`) and the badge has the
      // third state this note asked for. When ORT placed NO node on WebGPU (it fell back to its WASM CPU
      // provider whole, as a cold GPU process did once in the probe), the session is reported as WASM with
      // WebGPU requested, the same pair as a machine with no usable adapter.
      const onGpu = gpu && !(placement && placementKind(placement) === "no-webgpu");
      status.placement = gpu ? placement : null;
      status.backend = onGpu ? "onnx-webgpu" : "onnx-wasm";
      status.requested = backend;
      status.loaded = true;
      status.modelKey = target.spec.key;
      status.url = target.url;
      status.loadMs = performance.now() - started;
      status.error = null;
      sessions.set(slot, { session: created, status: { ...status }, ort });
      return true;
    } catch (e) {
      // Recorded, not swallowed. Callers must render this rather than quietly substituting a
      // different computation and presenting the result as if the model had run.
      status.loaded = false;
      status.backend = "none";
      status.placement = null;
      status.requested = backend;
      status.modelKey = target.spec.key;
      status.url = target.url;
      status.loadMs = performance.now() - started;
      status.error = e instanceof Error ? e.message : String(e);
      console.warn("[onnx] model load failed:", status.error);
      return false;
    } finally {
      inflight.delete(slot);
    }
  })();
  inflight.set(slot, load);
  return load;
}

/** Logits from the registered browser model, or null if it is unavailable (status.error says why). */
export async function inferLogits(usecase: string, features: number[]): Promise<number[] | null> {
  const opened = (await loadModel(usecase)) ? openSession(usecase, undefined, DEFAULT_ONNX_BACKEND) : null;
  if (!opened) return null;
  const s = opened.session;
  try {
    const name = s.inputNames[0];
    const t = new opened.ort.Tensor("float32", Float32Array.from(features), [1, features.length]);
    const out = await s.run({ [name]: t });
    // Classifier graphs emit a hard label first and scores second; the scores are what a caller wants.
    const outputs = s.outputNames.map((n) => out[n]);
    const scores = outputs.find((o) => o && o.type === "float32" && (o.dims?.[1] ?? 0) > 1) ?? outputs[0];
    return Array.from(scores.data as Float32Array);
  } catch (e) {
    status.error = e instanceof Error ? e.message : String(e);
    console.warn("[onnx] inference failed:", status.error);
    return null;
  }
}

// --------------------------------------------------------------------------------------------- //
//  Model-native evaluation: run the PUBLISHED model on a sample from the corpus it was trained on
// --------------------------------------------------------------------------------------------- //

export interface ModelInputFile {
  /** "classification" (default) or "forecast" — decides what the self-check compares. */
  task?: "classification" | "forecast";
  provenance: string;
  input: { shape: number[]; dtype: string; preprocessing: string[]; layout: string };
  samples: number[][];
  labels?: number[];
  /** Human-readable class names, when the sample ships them. Telecom's eight attack types are the
   *  reason a per-class chart is worth drawing at all - "class 5" says nothing. */
  class_names?: string[];
  /** Next-step ground truth, for forecast models. */
  targets?: number[][];
  expected: {
    graph: string; note: string;
    accuracy?: number; majority_baseline?: number;
    mae?: number; persistence_mae?: number;
    /** F1 of the rare class alone, the AMLworld / Elliptic++ convention. Present when THAT is the
     *  metric the model was scored on, which for three of the four distilled students it is.
     *
     *  Scoring them on accuracy instead would have been the flattering-aggregate pattern this
     *  project rules out everywhere else: the finance student reads about 99 percent accurate on a
     *  0.1-percent-positive corpus while its minority-class F1 is 0.0178. A browser that "verified"
     *  the 99 would be confirming the wrong number. */
    minority_class_f1?: number;
    macro_f1?: number;
    /** F1 of predicting EVERYTHING positive: precision = prevalence, recall = 1. The floor a rare-
     *  class F1 has to clear, and the reason 0.0178 needs a companion rather than a bare comparison
     *  against zero. */
    all_positive_f1?: number;
    /** A binary model's operating point, P(positive) at or above which it flags, when the trainer
     *  chose one other than 0.5. The finance teacher's was chosen on its validation window and
     *  published in feature_spec.json, and until Round 71 the browser scored it at argmax anyway,
     *  a threshold the model is never operated at. Its student needs none: its cut is in its
     *  intercept. */
    decision_threshold?: number;
    /** Each row's decision and its margin to the decision boundary (classification), or each window's forecast
     *  (forecast), computed by `qsh.models.sample_per_row` with this rule in Python (Round 86). With it the page
     *  compares every row instead of one aggregate figure within 0.05. */
    per_row?: PerRowRecord;
  };
  classes?: Record<string, string>;
  feature_names?: string[];
  channels?: string[];
}

/** `expected.per_row`: what `scripts/add_per_row_records.py` writes. */
export interface PerRowRecord {
  rows: number; read_from: string; tolerance: number; graph: string; note?: string;
  predicted?: number[]; margin?: number[]; margin_is?: string;
  values?: number[][];
}

/** How this run compares with the per-row record, row by row. */
export interface PerRowComparison {
  rows: number;
  /** Rows whose class differs from the record while the recorded margin is beyond the tolerance: a failure. */
  mismatches: number;
  /** Rows whose class differs while the recorded margin is within the tolerance: a near tie two runtimes may break
   *  differently, reported rather than failed. */
  nearTies: number;
  /** The largest |margin| (or |forecast value|) difference from the record. */
  maxDiff: number;
  tolerance: number;
  /** Whatever stopped the comparison: a record of another graph, another row count or another output. */
  refused?: string;
}

/** Compare this run with the per-row record (Round 86). `margin(i)` and `pred(i)` follow the record's own rule. */
export function comparePerRow(rec: PerRowRecord, n: number, readFrom: string, fetchedGraph: string,
                              pred: ((i: number) => number) | null, margin: ((i: number) => number) | null,
                              values: ((i: number) => ArrayLike<number>) | null): PerRowComparison {
  const out: PerRowComparison = { rows: n, mismatches: 0, nearTies: 0, maxDiff: 0, tolerance: rec.tolerance };
  if (rec.rows !== n) return { ...out, refused: `the record has ${rec.rows} rows and the sample ${n}` };
  if (rec.graph && fetchedGraph && rec.graph !== fetchedGraph) {
    return { ...out, refused: `the record was computed on ${rec.graph} and this browser ran ${fetchedGraph}` };
  }
  if (rec.read_from !== readFrom) {
    return { ...out, refused: `the record reads output "${rec.read_from}" and this graph's score output is "${readFrom}"` };
  }
  if (rec.values && values) {
    for (let i = 0; i < n; i++) {
      const got = values(i), want = rec.values[i] ?? [];
      if (want.length !== got.length) return { ...out, refused: `window ${i} has ${got.length} values, the record ${want.length}` };
      for (let c = 0; c < want.length; c++) out.maxDiff = Math.max(out.maxDiff, Math.abs(got[c] - want[c]));
    }
    return out;
  }
  if (!rec.predicted || !rec.margin || !pred || !margin) return { ...out, refused: "the record holds no decisions" };
  for (let i = 0; i < n; i++) {
    out.maxDiff = Math.max(out.maxDiff, Math.abs(margin(i) - rec.margin[i]));
    if (pred(i) !== rec.predicted[i]) {
      if (Math.abs(rec.margin[i]) <= rec.tolerance) out.nearTies++;
      else out.mismatches++;
    }
  }
  return out;
}

/** True when a per-row comparison found every decision and every margin as recorded. */
export const perRowPasses = (c: PerRowComparison) => !c.refused && c.mismatches === 0 && c.maxDiff <= c.tolerance;

export interface ModelEvalResult {
  ran: boolean;
  /** What the figure is over when it is not the record's population: the forecaster student's sample is one stretch, whose
   *  single event read as beating the published 0.968 under the same metric name (the satellite content review of
   *  2026-12-05). */
  scope?: string | null;
  /** Set, with `ran` false, when the model publishes no sample by design (`eval_sample_reason`). */
  noSampleReason?: string;
  /** Which split the sample was drawn from, as the registry declares it per model (`eval_split`).
   *  The run log says "held-out" through this and no other way. */
  split?: string | null;
  /** The operating point the rows were classified at, when the sample publishes one. */
  decisionThreshold?: number | null;
  task: "classification" | "forecast";
  n: number;
  /** Accuracy, rare-class F1, mean absolute error, or an event score, depending on `metricName`. */
  score: number | null;
  /** Which metric `score` and `expected` are. The model is scored on the metric it was PUBLISHED
   *  with, not on whichever one the browser found easiest to compute. */
  metricName: "accuracy" | "minority_class_f1" | "macro_f1" | "mae" | "corrected_event_wise_f0_5";
  expected: number | null;
  /** Majority-class accuracy, or persistence MAE — what a trivial predictor would achieve. */
  baseline: number | null;
  /** True when the model is no better than the trivial baseline. Surfaced, not buried. */
  beatsBaseline: boolean;
  /** A forecaster's errors beyond their mean (Round 86): a mean over 128 windows can be carried by two large misses,
   *  so the median absolute error of the model and of persistence, and the windows on which the model's own mean
   *  error is the lower, travel with it. Absent for classifiers. */
  forecastDetail?: { medianAe: number; persistenceMedianAe: number; windowsBetter: number; windows: number };
  /** The satellite forecaster student scored end to end on its stretch (Round 86): the flags against the recorded
   *  digest, the event scores, and every row's forecast under CKKS with the events the decrypted forecast gives. */
  studentDetail?: StudentEvaluation;
  /** Every row against the sample's per-row record, when it carries one (Round 86). With a record, `matchesExpected`
   *  is this comparison passing and the metric equalling the record; without one, the aggregate within `tolerance`. */
  perRow?: PerRowComparison;
  /** A graph sample's seeds as this run scored them (Round 86, IBM's Multi-GNN): each one's row in the test window, its
   *  label and the two logits the published graph gave it here, for the IBM tab's teacher-student view. */
  graphRows?: { rows: number[]; labels: number[]; logits: number[][] };
  /** |measured - expected| within tolerance. False means the browser must NOT present the number. */
  matchesExpected: boolean;
  backend: string;
  /** Transferred size, or null when the browser served it from cache. */
  bytes: number | null;
  provenance: string;
  /** `expected.note` from the sample: why this figure is what it is.
   *
   *  Rendered, not just carried. The finance student measures several times here what the registry
   *  table above it prints for the same metric, a gap that is an artefact of the sample being
   *  enriched with positives. Two numbers for one metric with no visible explanation is worse than
   *  either alone. */
  note: string | null;
  error: string | null;
  /** Compact plot data, reduced HERE rather than by shipping thousands of raw scores into React
   *  state. Everything needed to draw it already exists at this point in the function; recomputing
   *  it in a component would be a second chance to compute it differently. */
  plot?: {
    kind: "pr-curve" | "per-class-f1" | "forecast";
    /** Precision-recall pairs for a binary task, thinned to a drawable number of points. */
    pr?: Array<{ recall: number; precision: number }>;
    /** Score histogram split by true class - what separability actually looks like. */
    hist?: Array<{ bin: number; positive: number; negative: number }>;
    /** Per-class F1 for a multi-class task. The aggregate hides exactly this. */
    perClass?: Array<{ label: string; f1: number }>;
    /** Predicted against actual for a forecast window. */
    series?: Array<{ i: number; actual: number; predicted: number }>;
    /** The channel the series draws, by the sample's name for it, and how many channels the statistics are over. */
    seriesChannel?: string | null;
    channelCount?: number;
    /** Reliability: mean PREDICTED probability against OBSERVED frequency, per probability bin.
     *
     *  The one comparison of prediction against test data that is honest on the same axis. A
     *  prediction-versus-label scatter for a classifier is a confusion matrix drawn badly - the
     *  y-axis is categorical - and this project's other charts already cover ranking (`pr`),
     *  separability (`hist`) and per-class weakness (`perClass`). None of them shows whether a
     *  probability MEANS anything, which is a different property and the one the finance calibration
     *  work turned on: Round 50 found `fit_platt` returning one constant for nine deciles, a defect
     *  that is invisible to every metric here and unmissable on this plot.
     *
     *  Both axes are probabilities, so `y = x` is perfect calibration and the deviation is readable
     *  without a legend. Binary models bin P(positive); multi-class models bin the winning-class
     *  confidence against whether that prediction was right, which is the same question asked of a
     *  different quantity and is labelled as such where it renders. */
    reliability?: Array<{ p: number; observed: number; n: number }>;
    /** What `reliability` bins: "p(positive)" for binary, "winning-class confidence" otherwise. */
    reliabilityOf?: string;
    /** "logits" when the graph emits logits and the binned probabilities are their softmax (or
     *  sigmoid), so the caption can say so; "probabilities" when the graph emits them itself. */
    reliabilityFrom?: "probabilities" | "logits";
    /** Why no reliability chart is drawn, when the graph's output does not say what it is. */
    reliabilityWithheld?: string;
    /** Net benefit across the declared thresholds at the window's own prevalence (`decisionCurve.ts`), on the
     *  pages whose config declares a decision curve; and, where it declares one and the page cannot draw it, why. */
    decisionCurve?: DecisionCurve;
    decisionCurveWithheld?: string;
    /** A binary sample's class names, [class 0, class 1], when it ships them; class 1 is what the curves score. */
    classLabels?: [string | null, string | null];
    /** When class 0 is the minority: its own precision-recall curve, its prevalence, and how many of its rows the
     *  page's decision rule detects (its sensitivity is detected / total). Round 86. */
    minorityPr?: MinorityPr;
  };
}

/** What fetching one model's evaluation sample found.
 *
 *  "absent" is the Hub's own answer, a 404: no sample at that revision. "error" is ours: offline, a
 *  timeout, an outage, a rate limit, a body that would not parse. It says nothing about the model.
 *  Until Round 80 both were `null`. An unreachable Hub therefore made the page state that the
 *  published model "ships no eval_sample.json at that revision", and the cached null kept saying it
 *  for the rest of the session. Found by scanning the pages with the network cut. */
export type SampleFetch =
  | { kind: "ok"; file: ModelInputFile }
  | { kind: "absent" }
  | { kind: "error"; reason: string };

/** The evaluation sample for one model, memoised per URL.
 *
 *  Two callers want it, the orchestration's inference stage and its verification. Before this cache
 *  existed the sample, several megabytes, was fetched again on every use. The Hub's answers are
 *  kept, a 404 included: re-asking would cost a round trip to be told the same thing. A failed
 *  request is not kept, so the next run asks again. */
const _sampleCache = new Map<string, Promise<SampleFetch>>();

/** The sample lives beside the weights at the SAME pinned commit, so the two cannot drift apart. */
function sampleUrlFor(modelUrl: string): string {
  // Every artefact path in the registry is `onnx/model*.onnx`. The previous form of this stripped the
  // last two path segments generically, which is only correct BECAUSE of that convention: a
  // root-level `model.onnx` would have eaten the revision segment and fetched
  // `.../resolve/eval_sample.json` -- a 404 that reads exactly like "publishes no sample". Anchor on
  // the convention instead, and say so when it does not hold.
  if (!/\/onnx\/[^/]+$/.test(modelUrl)) {
    throw new Error(`cannot derive an eval_sample.json URL from "${modelUrl}": expected the artefact `
      + `path to be onnx/<file>. Deriving it by stripping segments would silently fetch the wrong `
      + `URL and report the model as unevaluated.`);
  }
  return modelUrl.replace(/\/onnx\/[^/]+$/, "/eval_sample.json");
}

/** One answer from the Hub, or a request or download that failed at the network: the kind that is asked once more. */
type SampleAnswer = SampleFetch | { kind: "network"; reason: string };

/** The pause before asking again after a network failure (Round 86, batch 29). */
const SAMPLE_RETRY_PAUSE_MS = 1_000;

async function sampleOnce(url: string, expectedSha256: string | undefined): Promise<SampleAnswer> {
  const why = (e: unknown) => (e as Error)?.message ?? String(e);
  const timedOut = (e: unknown) => (e as Error)?.name === "TimeoutError";
  let res: Response;
  try {
    res = await fetch(url, { mode: "cors", signal: AbortSignal.timeout(HF_FETCH_TIMEOUT_MS) });
  } catch (e) {
    return timedOut(e)
      ? { kind: "error", reason: `the Hugging Face Hub did not answer within ${HF_FETCH_TIMEOUT_MS / 1000} s` }
      : { kind: "network", reason: `the request to the Hugging Face Hub failed: ${why(e)}` };
  }
  if (res.status === 404) return { kind: "absent" };   // the Hub's answer: none at this revision
  if (!res.ok) return { kind: "error", reason: `the Hugging Face Hub answered HTTP ${res.status}` };
  let bytes: ArrayBuffer;
  try {
    bytes = await res.arrayBuffer();
  } catch (e) {
    // The body, not the request: the Hub answered and the download stopped part-way (the walk of 2026-12-04 found the
    // finance page's 11 MB sample cut off this way; the same file arrived whole 2.6 s later).
    return timedOut(e)
      ? { kind: "error", reason: `the download from the Hugging Face Hub did not finish within ${HF_FETCH_TIMEOUT_MS / 1000} s` }
      : { kind: "network", reason: `the download from the Hugging Face Hub broke off: ${why(e)}` };
  }
  try {
    await checkPinned(bytes, expectedSha256, "eval_sample.json");
  } catch (e) {
    return { kind: "error", reason: why(e) };
  }
  try {
    return { kind: "ok", file: asJson<ModelInputFile>(bytes) };
  } catch (e) {
    return { kind: "error", reason: `the sample did not parse: ${why(e)}` };
  }
}

/** The sample, asked once more after a pause when the request or its download failed at the network (Round 86, batch
 *  29). Not after a timeout, which would double a 30 s wait, nor after an HTTP status or a body that fails its digest:
 *  those are answers, and asking again would only repeat them. */
function evalSample(modelUrl: string, expectedSha256: string | undefined): Promise<SampleFetch> {
  const url = sampleUrlFor(modelUrl);
  let hit = _sampleCache.get(url);
  if (!hit) {
    hit = (async (): Promise<SampleFetch> => {
      const first = await sampleOnce(url, expectedSha256);
      if (first.kind !== "network") return first;
      await new Promise((r) => setTimeout(r, SAMPLE_RETRY_PAUSE_MS));
      const second = await sampleOnce(url, expectedSha256);
      return second.kind === "network"
        ? { kind: "error", reason: `${second.reason} (asked twice, ${SAMPLE_RETRY_PAUSE_MS / 1000} s apart)` }
        : second;
    })();
    _sampleCache.set(url, hit);
    void hit.then((r) => { if (r.kind === "error") _sampleCache.delete(url); });
  }
  return hit;
}

/** A published model's own evaluation sample, from the same per-tab cache the page's re-scoring uses and checked against
 *  its pin (Round 86: the medical page's split inference shows the chest X-ray model's 16 films). */
export function publishedSampleOf(spec: ModelSpec): Promise<SampleFetch> {
  if (!spec.hf_repo_id || !spec.hf_revision) {
    return Promise.resolve({ kind: "error", reason: `${spec.key} is not published and pinned` });
  }
  return evalSample(`https://huggingface.co/${spec.hf_repo_id}/resolve/${spec.hf_revision}/onnx/model.onnx`,
                    spec.file_sha256?.["eval_sample.json"]);
}

/** A published model's pinned weights file, checked against the SHA-256 recorded for its revision before it is returned
 *  (Round 86, the IBM tab's teacher-student view): the bytes are the checked ones, never the response read twice. */
export async function publishedWeightsOf(spec: ModelSpec): Promise<ArrayBuffer> {
  if (!spec.hf_repo_id || !spec.hf_revision) throw new Error(`${spec.key} is not published and pinned`);
  const res = await fetch(`https://huggingface.co/${spec.hf_repo_id}/resolve/${spec.hf_revision}/weights.json`,
                          { mode: "cors", signal: AbortSignal.timeout(30_000) });
  if (!res.ok) throw new Error(`the Hub answered HTTP ${res.status} for ${spec.key}`);
  const bytes = await res.arrayBuffer();
  await checkPinned(bytes, spec.file_sha256?.["weights.json"], `${spec.key} weights.json`);
  return bytes;
}

/**
 * Any pinned graph of a published model as its own session (Round 86, split inference). `loadModel` opens the one graph a
 * model is scored by; the chest X-ray model also publishes the same network up to its pooled features, which the medical
 * page runs on a film before encrypting the features. Fetched with the same timeout, checked against its pin, created on
 * the WASM build with the same threads and logging as `loadModel`, and cached per URL for the tab.
 */
const graphSessions = new Map<string, Promise<{ session: OrtTypes.InferenceSession; bytes: number; loadMs: number }>>();
export function openPinnedGraph(spec: ModelSpec, path: string):
    Promise<{ session: OrtTypes.InferenceSession; bytes: number; loadMs: number }> {
  if (!spec.hf_repo_id || !spec.hf_revision) return Promise.reject(new Error(`${spec.key} is not published and pinned`));
  const url = `https://huggingface.co/${spec.hf_repo_id}/resolve/${spec.hf_revision}/${path}`;
  let hit = graphSessions.get(url);
  if (!hit) {
    hit = (async () => {
      const started = performance.now();
      const ort = await loadOrt(false);
      ort.env.wasm.numThreads = resolveThreads();
      ort.env.wasm.proxy = false;
      const res = await fetch(url, { mode: "cors", signal: AbortSignal.timeout(HF_FETCH_TIMEOUT_MS) });
      if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText} for ${url}`);
      const buf = new Uint8Array(await res.arrayBuffer());
      await checkPinned(buf, spec.file_sha256?.[path], `${spec.key} ${path}`);
      const session = await withTimeout(
        ort.InferenceSession.create(buf, { executionProviders: ["wasm"], logSeverityLevel: 3 }),
        SESSION_CREATE_TIMEOUT_MS, `ONNX session creation for ${path} exceeded ${SESSION_CREATE_TIMEOUT_MS / 1000}s`);
      return { session, bytes: buf.byteLength, loadMs: performance.now() - started };
    })();
    graphSessions.set(url, hit);
    void hit.catch(() => graphSessions.delete(url));
  }
  return hit;
}

/** A graph model's evaluation sample (Round 86, IBM's Multi-GNN): one subgraph holding the 16 held-out transactions
 *  the finance MLP and compact GNN are checked on, with the neighbourhood the protocol sampled, and where in it the 16
 *  sit. Written by `scripts/train/ibm_multignn/export_for_browser.py`. */
export interface GraphSampleFile {
  kind: "graph"; protocol: string; protocol_note: string;
  inputs: { x: number[]; x_shape: [number, number]; edge_index: number[]; edge_attr: number[]; edge_attr_dim: number;
            rev_edge_index: number[]; rev_edge_attr: number[]; n_edges: number; n_rev_edges?: number };
  seeds: { positions_in_batch: number[]; row_index_in_test_window: number[]; labels: number[] };
  expected: { decision_threshold: number; accuracy: number; graph?: string; note?: string; per_row?: PerRowRecord };
  classes?: Record<string, string>;
  provenance?: string;
}

/** One run of a graph sample through its published graph: the whole subgraph at once, then each seed transfer's two
 *  logits in the sample's order (Round 86). Shared by the whole-sample check and the pipeline's published-model stage. */
async function graphSeedLogits(opened: Pick<OpenSession, "ort" | "session">, file: GraphSampleFile):
  Promise<{ name: string; logits: Float32Array; latencyMs: number }> {
  const i = file.inputs, d = i.edge_attr_dim, nr = i.n_rev_edges ?? i.n_edges;
  const T = opened.ort.Tensor;
  const feeds = {
    x: new T("float32", Float32Array.from(i.x), i.x_shape),
    edge_index: new T("int64", BigInt64Array.from(i.edge_index, (v) => BigInt(v)), [2, i.n_edges]),
    edge_attr: new T("float32", Float32Array.from(i.edge_attr), [i.n_edges, d]),
    rev_edge_index: new T("int64", BigInt64Array.from(i.rev_edge_index, (v) => BigInt(v)), [2, nr]),
    rev_edge_attr: new T("float32", Float32Array.from(i.rev_edge_attr), [nr, d]),
  };
  const ran = performance.now();
  const out = await opened.session.run(feeds);
  const latencyMs = performance.now() - ran;
  const name = opened.session.outputNames[0];
  const data = out[name].data as Float32Array;
  const seeds = file.seeds.positions_in_batch;
  const logits = new Float32Array(seeds.length * 2);
  seeds.forEach((p, k) => { logits[2 * k] = data[2 * p]; logits[2 * k + 1] = data[2 * p + 1]; });
  return { name, logits, latencyMs };
}

/** Re-scores a graph sample: the whole subgraph through the published graph, then the 16 seeds' logits, each decision
 *  at the published threshold and each margin against the record, as `evaluatePublishedModel` does for rows. */
async function evaluateGraphSample(usecase: string, target: { url: string; spec: ModelSpec }, file: GraphSampleFile,
                                   base: ModelEvalResult, backend: OnnxBackend): Promise<ModelEvalResult> {
  const fetchedGraph = target.url.split("/").pop() ?? "";
  if (file.expected.graph && fetchedGraph && file.expected.graph !== fetchedGraph) {
    return { ...base, error: `graph mismatch: the record was measured on ${file.expected.graph} and this browser fetched ${fetchedGraph}` };
  }
  const opened = (await loadModel(usecase, target.spec.key, backend)) ? openSession(usecase, target.spec.key, backend) : null;
  if (!opened) return { ...base, error: status.error ?? "the graph model could not be opened in this browser" };
  try {
    const { name, logits } = await graphSeedLogits(opened, file);
    const seeds = file.seeds.positions_in_batch, n = seeds.length;
    const thr = file.expected.decision_threshold;
    const kind = outputKind(name);
    if (!kind) throw new Error(`the graph's output is named "${name}", neither probabilities nor logits`);
    const prob = toProbabilities(logits, n, 2, kind);
    const preds = Array.from({ length: n }, (_, k) => (prob[2 * k + 1] >= thr ? 1 : 0));
    const labels = file.seeds.labels;
    const score = preds.filter((v, k) => v === labels[k]).length / n;
    const rec = file.expected.per_row;
    const perRow = rec ? comparePerRow(rec, n, name, fetchedGraph, (k) => preds[k], (k) => prob[2 * k + 1] - thr, null) : undefined;
    return {
      ...base, ran: true, n, score, expected: file.expected.accuracy, decisionThreshold: thr, perRow,
      graphRows: { rows: [...file.seeds.row_index_in_test_window], labels: [...labels],
                   logits: seeds.map((_, k) => [logits[2 * k], logits[2 * k + 1]]) },
      matchesExpected: !!perRow && perRowPasses(perRow) && (perRow.nearTies > 0 || Math.abs(score - file.expected.accuracy) <= 1e-9),
      backend: opened.status.backend, bytes: opened.status.bytes, provenance: file.provenance ?? file.protocol_note,
      note: file.expected.note ?? file.protocol_note,
    };
  } catch (e) {
    return { ...base, error: `the graph sample could not be scored: ${(e as Error)?.message ?? String(e)}` };
  }
}

/** Said wherever a sample could not be fetched, so a failed request never reads as a fact about
 *  the model. */
const notEvidence = "This says nothing about whether the model publishes one.";

/** Apply the preprocessing recorded WITH the data, never a locally-guessed equivalent. */
function applyPreprocessing(v: number, steps: string[]): number {
  let x = v;
  for (const step of steps) {
    if (step === "divide by 255") x = x / 255;
    else if (step === "subtract 0.5") x = x - 0.5;
    else if (step === "divide by 0.5") x = x / 0.5;
    else throw new Error(`unknown preprocessing step "${step}" — refusing to guess`);
  }
  return x;
}

/**
 * Evaluate the published model on its own held-out sample and CHECK the result.
 *
 * The point is the check. `expected.accuracy` was measured offline by
 * `scripts/prep_model_inputs.py` on exactly these rows with onnxruntime, so if the browser gets a
 * materially different number then something differs — preprocessing, quantisation, execution
 * provider — and the honest response is to say so rather than render it. Writing that generator,
 * a missing normalisation step silently turned 0.8782 into 0.4615 with no error anywhere; this is
 * the guard against shipping that class of mistake to a visitor.
 */
export async function evaluatePublishedModel(
  usecase: string, tolerance = 0.05, modelKey?: string, backend: OnnxBackend = DEFAULT_ONNX_BACKEND,
): Promise<ModelEvalResult | null> {
  const base: ModelEvalResult = {
    ran: false, task: "classification", metricName: "accuracy", n: 0, score: null, expected: null,
    baseline: null,
    beatsBaseline: false, matchesExpected: false, backend: "none", bytes: null,
    provenance: "", note: null, error: null,
  };
  // The evaluation sample lives in the MODEL's own HF repo at the same pinned commit, not in this
  // bundle. Two reasons, both practical: the sample and the weights it evaluates cannot drift apart
  // when they share a revision, and HF's CDN serves the bytes instead of the demo's host -- which is
  // what makes 8192 AMLworld rows affordable (95% interval ~+/-0.6pp against ~+/-2.6pp at 512)
  // without putting a megabyte into the demo image.
  // A named model when the caller offers a choice, else the use case's first.
  const target = modelKey
    ? browserModels(usecase).find((m) => m.spec.key === modelKey) ?? null
    : browserModel(usecase);
  if (!target) return null;
  base.split = target.spec.eval_split ?? null;
  // A model that publishes no sample BY DESIGN is not asked for one: the request could only 404.
  if (target.spec.eval_sample_reason) return { ...base, noSampleReason: target.spec.eval_sample_reason };
  const got = await evalSample(target.url, target.spec.file_sha256?.["eval_sample.json"]);
  if (got.kind === "absent") return null;           // the Hub has no evaluation sample for this model
  if (got.kind === "error") {
    return { ...base, error: `its evaluation sample could not be fetched: ${got.reason}. ${notEvidence}` };
  }
  const file = got.file;
  const split = base.split;
  // IBM's Multi-GNN (Round 86): 16 held-out transactions with the neighbourhood the protocol sampled for them, one graph.
  if ((file as unknown as { kind?: string }).kind === "graph") {
    return evaluateGraphSample(usecase, target, file as unknown as GraphSampleFile, base, backend);
  }
  // The forecaster student's sample is a stretch of a timeline scored by events, not rows for a graph (Round 86).
  if ((file as unknown as { task?: string }).task === "forecast_events") {
    try {
      const f = file as unknown as ForecastEventsFile;
      const w = await fetchForecasterWeights(target.url, target.spec.file_sha256?.["weights.json"]);
      // Every row under CKKS: the events of the decrypted forecast are the claim, so a 64-row spot check would not do.
      // Off the page's thread, so the 21 s of CKKS leaves the page responsive.
      const ev = await evaluateForecastStudentOffThread(f, w, { ckks: "all" });
      return {
        ...base, ran: true, task: "forecast", metricName: "corrected_event_wise_f0_5", n: f.stretch.rows,
        score: ev.plain.anomalies.f05, expected: f.expected.anomalies.f_0_5, baseline: null, beatsBaseline: true,
        matchesExpected: ev.flagsDigestMatches && ev.scoreMatches, backend: "cpu (float64) + CKKS (node-seal)",
        provenance: f.provenance, note: f.expected.note, error: null, studentDetail: ev,
        scope: `over this sample's stretch alone, ${f.expected.anomalies.n_events} event${f.expected.anomalies.n_events === 1 ? "" : "s"}, `
          + "not the test half's figure",
      };
    } catch (e) {
      return { ...base, provenance: (file as ModelInputFile).provenance,
               error: `the forecaster student could not be evaluated: ${(e as Error)?.message ?? String(e)}` };
    }
  }
  const thr = file.expected.decision_threshold ?? null;
  base.decisionThreshold = thr;

  // Check we are about to score the graph the expectation was measured on. expected.graph has been
  // published since Round 18 and never once compared against the artefact actually fetched -- and
  // they did diverge: the satellite generator measured model.onnx while browserModel() prefers
  // int8. A reproduction claim that does not check graph identity is not a reproduction claim.
  const fetchedGraph = target.url.split("/").pop() ?? "";
  const expectedGraph = file.expected?.graph ?? "";
  if (expectedGraph && fetchedGraph && expectedGraph !== fetchedGraph) {
    return {
      ...base, provenance: file.provenance,
      error: `graph mismatch: the expected figure was measured on ${expectedGraph} but this browser `
        + `fetched ${fetchedGraph}. Reporting the comparison would credit one graph with another's `
        + `result.`,
    };
  }

  const opened = (await loadModel(usecase, target.spec.key, backend))
    ? openSession(usecase, target.spec.key, backend) : null;
  if (!opened) {
    return {
      ...base, provenance: file.provenance,
      error: status.error
        ?? "no browser-runnable published model for this use case — the graph uses operators "
           + "ONNX Runtime Web does not implement (ai.onnx.ml tree ensembles), so it runs on the "
           + "server tier only",
    };
  }

  try {
    const [, ...dims] = file.input.shape;           // batch dim comes from the sample count
    const per = dims.reduce((a, b) => a * b, 1);
    const n = file.samples.length;
    const flat = new Float32Array(n * per);
    for (let i = 0; i < n; i++) {
      const row = file.samples[i];
      if (row.length !== per) {
        throw new Error(`sample ${i} has ${row.length} values, model expects ${per} `
          + `(${file.input.shape.join("x")}) — refusing to pad or truncate`);
      }
      for (let j = 0; j < per; j++) {
        flat[i * per + j] = applyPreprocessing(row[j], file.input.preprocessing);
      }
    }
    const t = new opened.ort.Tensor("float32", flat, [n, ...dims]);
    const out = await opened.session.run({ [opened.session.inputNames[0]]: t });
    const outputs = opened.session.outputNames.map((k) => out[k]);
    const found = outputs.findIndex((o) => o && o.type === "float32" && (o.dims?.length ?? 0) >= 2);
    const scores = outputs[found >= 0 ? found : 0];
    const scoresName = opened.session.outputNames[found >= 0 ? found : 0];
    const data = scores.data as Float32Array;
    const width = Math.max(1, Math.floor(data.length / n));

    const task = file.task ?? "classification";
    if (task === "forecast") {
      // A forecaster is scored by error against the true next step, and against what predicting
      // "no change" would score. If the model loses to persistence, the page says so.
      const targets = file.targets ?? [];
      let err = 0, persist = 0, count = 0, windowsBetter = 0;
      const absModel: number[] = [], absPersist: number[] = [];
      for (let i = 0; i < n; i++) {
        const truth = targets[i] ?? [];
        const lastStep = file.samples[i].slice(-truth.length);
        let we = 0, wp = 0;
        for (let c = 0; c < truth.length; c++) {
          const a = Math.abs(data[i * width + c] - truth[c]), b = Math.abs(lastStep[c] - truth[c]);
          err += a; persist += b; we += a; wp += b; count++;
          absModel.push(a); absPersist.push(b);
        }
        if (truth.length && we < wp) windowsBetter++;
      }
      const mae = count ? err / count : NaN;
      const persistenceMae = count ? persist / count : NaN;
      const median = (xs: number[]) => {
        const v = [...xs].sort((p, q) => p - q), m = v.length >> 1;
        return v.length === 0 ? NaN : v.length % 2 ? v[m] : (v[m - 1] + v[m]) / 2;
      };
      const exp = file.expected.mae ?? null;
      // Channel 0 predicted against actual across the scored windows. A forecaster's MAE says how
      // far off it is on average; this says WHERE - whether the error is uniform drift or a few
      // large misses, which is the difference between a miscalibrated model and a missed event.
      const series = Array.from({ length: Math.min(n, 240) }, (_, i) => ({
        i, actual: (file.targets?.[i] ?? [])[0] ?? 0, predicted: data[i * width] ?? 0,
      }));
      // Every window's forecast against the record, when there is one (Round 86).
      const rec = file.expected.per_row;
      const perRow = rec ? comparePerRow(rec, n, scoresName, fetchedGraph, null, null,
                                          (i) => data.subarray(i * width, (i + 1) * width)) : undefined;
      return {
        ran: true, task, metricName: "mae", n, score: mae, expected: exp,
        baseline: file.expected.persistence_mae ?? persistenceMae,
        beatsBaseline: mae < (file.expected.persistence_mae ?? persistenceMae),
        forecastDetail: { medianAe: median(absModel), persistenceMedianAe: median(absPersist), windowsBetter,
                          windows: n },
        perRow,
        matchesExpected: exp == null ? false
          : perRow ? perRowPasses(perRow) && Math.abs(mae - exp) <= perRow.tolerance
          : Math.abs(mae - exp) <= Math.max(tolerance, exp * 0.1),
        backend: opened.status.backend, bytes: opened.status.bytes, provenance: file.provenance, split,
        decisionThreshold: thr,
        note: file.expected.note ?? null, error: null,
        // Which channel the chart draws, and over how many the MAE is: the caption said "Channel 0", a name nothing else
        // on the page uses, beside statistics over all six (the satellite content review of 2026-12-05).
        plot: { kind: "forecast", series, seriesChannel: file.channels?.[0] ?? null, channelCount: width },
      };
    }

    const labels = file.labels ?? [];
    // What the scores ARE, from the graph's own output name (calibration.ts). Probabilities are
    // needed by the decision threshold and the reliability chart; the argmax, the ranking and the
    // histogram are the same on logits and need neither.
    const kind = outputKind(scoresName);
    const prob = kind ? toProbabilities(data, n, width, kind) : null;
    if (thr != null && !prob) {
      throw new Error(`the graph's score output is named "${scoresName}", which says neither `
        + `probabilities nor logits, so the decision threshold ${thr} cannot be applied to it`);
    }
    // Retained rather than consumed in place: macro F1 needs a second pass over the predictions,
    // and recomputing the argmax there would be a second chance to compute it differently.
    const preds = new Int32Array(n);
    let correct = 0, tp = 0, fp = 0, fn = 0, positives = 0;
    for (let i = 0; i < n; i++) {
      let best = 0;
      for (let c = 1; c < width; c++) if (data[i * width + c] > data[i * width + best]) best = c;
      // At the published operating point when there is one, so the figure is the model as operated.
      const pred = thr != null && width === 2 ? (prob![i * 2 + 1] >= thr ? 1 : 0)
        : width > 1 ? best : ((prob ? prob[i] : data[i]) > (thr ?? 0.5) ? 1 : 0);
      preds[i] = pred;
      if (pred === labels[i]) correct++;
      if (labels[i] === 1) positives++;
      if (pred === 1 && labels[i] === 1) tp++;
      else if (pred === 1) fp++;
      else if (labels[i] === 1) fn++;
    }
    // Every row against the record, when the sample carries one (Round 86): each decision, and its margin to the
    // boundary by the rule `qsh.models.sample_per_row` writes - the threshold's, the argmax's, or 0.5's.
    const rec = file.expected.per_row;
    const marginOf = (i: number): number => {
      if (thr != null && width === 2) return prob![i * 2 + 1] - thr;
      if (width > 1) {
        let top = -Infinity, second = -Infinity;
        for (let c = 0; c < width; c++) {
          const v = data[i * width + c];
          if (v > top) { second = top; top = v; } else if (v > second) second = v;
        }
        return top - second;
      }
      return (prob ? prob[i] : data[i]) - (thr ?? 0.5);
    };
    const perRow = rec ? comparePerRow(rec, n, scoresName, fetchedGraph, (i) => preds[i], marginOf, null) : undefined;
    // With a record: every decision as recorded, every margin within its tolerance, and the figure itself (a near tie
    // may move it, and is reported). Without one: the aggregate within `tolerance`, as before.
    const agrees = (score: number, exp: number) => perRow
      ? perRowPasses(perRow) && (perRow.nearTies > 0 || Math.abs(score - exp) <= 1e-9)
      : Math.abs(score - exp) <= tolerance;

    // ---- plot data, computed once, from the arrays already here --------------------------------
    const positiveScore = (i: number) =>
      width > 1 ? data[i * width + 1] - data[i * width + 0] : data[i];
    const nClasses = width > 1 ? width : 2;
    let plot: ModelEvalResult["plot"];
    if (nClasses === 2) {
      // Rank by score, sweep the threshold down, and read precision/recall off the running counts.
      const order = Array.from({ length: n }, (_, i) => i)
        .sort((a, b) => positiveScore(b) - positiveScore(a));
      const totalPos = labels.reduce((acc: number, l: number) => acc + (l === 1 ? 1 : 0), 0);
      const pr: Array<{ recall: number; precision: number }> = [];
      let seenTp = 0;
      const stride = Math.max(1, Math.floor(n / 200));   // <=200 points is plenty for a curve
      for (let k = 0; k < n; k++) {
        if (labels[order[k]] === 1) seenTp++;
        if (k % stride === 0 || k === n - 1) {
          pr.push({ recall: totalPos ? seenTp / totalPos : 0, precision: seenTp / (k + 1) });
        }
      }
      // Score histogram, split by TRUE class. A PR curve says how good; this says why.
      const lo = Math.min(...Array.from({ length: n }, (_, i) => positiveScore(i)));
      const hi = Math.max(...Array.from({ length: n }, (_, i) => positiveScore(i)));
      const bins = 24;
      const hist = Array.from({ length: bins }, (_, b) => ({ bin: b, positive: 0, negative: 0 }));
      for (let i = 0; i < n; i++) {
        const t = hi > lo ? (positiveScore(i) - lo) / (hi - lo) : 0;
        const b = Math.min(bins - 1, Math.max(0, Math.floor(t * bins)));
        if (labels[i] === 1) hist[b].positive++; else hist[b].negative++;
      }
      // Reliability. `positiveScore` is a DIFFERENCE when the graph emits per-class scores, and a
      // difference is not a probability - binning it against an observed frequency would compare two
      // different things on one axis. So take the probability: column 1 of `prob`, which is the
      // graph's own output when it emits probabilities and their softmax when it emits logits. Until
      // Round 74 this read column 1 of the raw output, and the medical pages binned logits.
      // PP8: no curve below 200 events or 200 non-events (calibration.ts). Every binary sample
      // published today is below it, so this draws nothing and says why.
      const withheld = !prob
        ? `the graph's score output is named "${scoresName}", which says neither probabilities nor logits`
        : calibrationWithheld(positives, n - positives, "rows of class 1", "of class 0");
      plot = withheld || !prob
        ? { kind: "pr-curve", pr, hist, reliabilityWithheld: withheld ?? undefined }
        : { kind: "pr-curve", pr, hist,
            reliability: reliabilityBins(n, (i) => (width > 1 ? prob[i * width + 1] : prob[i]),
                                         (i) => labels[i] === 1),
            reliabilityOf: "p(positive)", reliabilityFrom: kind! };
      // The decision curve (Round 86), where the config declares one for this model: finance's. It reads the same
      // column-1 probability the reliability bins read, through the record's calibration map, and is not subject to
      // PP8: it estimates two rates with an interval instead of drawing a calibration curve.
      const dc = publishedDecisionCurve(usecase, target.spec,
        prob ? (i: number) => (width > 1 ? prob[i * width + 1] : prob[i]) : null, labels, n, thr);
      if (dc && "curve" in dc) plot.decisionCurve = dc.curve;
      else if (dc) plot.decisionCurveWithheld = dc.withheld;
      // WHICH CLASS IS "POSITIVE" (Round 86). The curve and the histogram score class 1, and on BreastMNIST class 1
      // is "normal, benign" while the Wisconsin charts on the same page call 1 malignant; the caption named neither.
      const labelOf = (c: number) => file.classes?.[String(c)] ?? file.class_names?.[c] ?? null;
      plot.classLabels = [labelOf(0), labelOf(1)];
      // The minority class's own curve (Round 86, fact-check C7): on BreastMNIST the curve above scores "normal,
      // benign", the majority, and the class a PR curve is for is the malignant one (minorityPr.ts).
      const minority = minorityPr(n, labels, preds, positiveScore, stride);
      if (minority) plot.minorityPr = minority;
    } else {
      const perClass: Array<{ label: string; f1: number }> = [];
      for (let c = 0; c < nClasses; c++) {
        let ctp = 0, cfp = 0, cfn = 0;
        for (let i = 0; i < n; i++) {
          if (preds[i] === c && labels[i] === c) ctp++;
          else if (preds[i] === c) cfp++;
          else if (labels[i] === c) cfn++;
        }
        perClass.push({ label: file.class_names?.[c] ?? String(c),
                        f1: ctp === 0 ? 0 : (2 * ctp) / (2 * ctp + cfp + cfn) });
      }
      // Confidence calibration for the multi-class case: bin the WINNING class's probability against
      // whether that prediction was right. Same question - does the number mean what it says - asked
      // of a different quantity, so it is labelled differently where it renders rather than being
      // silently pooled with the binary case.
      const conf = (i: number) => {
        let m = prob![i * width];
        for (let c = 1; c < width; c++) if (prob![i * width + c] > m) m = prob![i * width + c];
        return m;
      };
      // PP8 for the winning-class question: its events are the wrong predictions.
      const withheld = !prob
        ? `the graph's score output is named "${scoresName}", which says neither probabilities nor logits`
        : calibrationWithheld(n - correct, correct, "wrong predictions", "right ones");
      plot = withheld || !prob
        ? { kind: "per-class-f1", perClass, reliabilityWithheld: withheld ?? undefined }
        : { kind: "per-class-f1", perClass,
            reliability: reliabilityBins(n, conf, (i) => preds[i] === labels[i]),
            reliabilityOf: "winning-class confidence", reliabilityFrom: kind! };
    }

    // Score on the metric the model was PUBLISHED with. Three of the four distilled students record
    // minority-class F1, and reporting accuracy for them would confirm a number nobody claimed:
    // the finance student is about 99 percent accurate on a corpus that is 0.1 percent positive.
    if (file.expected.minority_class_f1 != null) {
      // sklearn f1_score(pos_label=1, zero_division=0): 0 when the model predicts no positives.
      const f1 = tp === 0 ? 0 : (2 * tp) / (2 * tp + fp + fn);
      const exp = file.expected.minority_class_f1;
      // Predicting everything positive: precision = prevalence, recall = 1.
      const prevalence = n ? positives / n : 0;
      const allPositive = file.expected.all_positive_f1
        ?? (prevalence ? (2 * prevalence) / (1 + prevalence) : 0);
      return {
        ran: true, task, metricName: "minority_class_f1", n, score: f1, expected: exp,
        baseline: allPositive,
        beatsBaseline: f1 > allPositive,
        perRow, matchesExpected: agrees(f1, exp),
        backend: opened.status.backend, bytes: opened.status.bytes, provenance: file.provenance, split,
        decisionThreshold: thr,
        note: file.expected.note ?? null, error: null, plot,
      };
    }

    // Macro F1 for the multi-class detector. Aggregate accuracy is precisely the metric Engelen
    // et al. (WTMC 2021) showed stays at 0.99 while a per-class F1 moves 0.60 -> 0.99, so verifying
    // an eight-class intrusion detector on accuracy checks almost nothing about the classes that
    // matter. Until Round 24i that sample published only accuracy and this branch did not exist.
    if (file.expected.macro_f1 != null) {
      const classes = new Set<number>();
      for (let i = 0; i < n; i++) { classes.add(preds[i]); classes.add(labels[i]); }
      let sum = 0;
      for (const c of classes) {
        let ctp = 0, cfp = 0, cfn = 0;
        for (let i = 0; i < n; i++) {
          if (preds[i] === c && labels[i] === c) ctp++;
          else if (preds[i] === c) cfp++;
          else if (labels[i] === c) cfn++;
        }
        sum += ctp === 0 ? 0 : (2 * ctp) / (2 * ctp + cfp + cfn);
      }
      const macro = classes.size ? sum / classes.size : 0;
      const exp = file.expected.macro_f1;
      // A balanced n-class problem: guessing one class always gives macro F1 of about 2/(n+1)/n.
      const chance = classes.size ? (2 / (classes.size + 1)) / classes.size : 0;
      return {
        ran: true, task, metricName: "macro_f1", n, score: macro, expected: exp,
        baseline: chance,
        beatsBaseline: macro > chance,
        perRow, matchesExpected: agrees(macro, exp),
        backend: opened.status.backend, bytes: opened.status.bytes, provenance: file.provenance, split,
        decisionThreshold: thr,
        note: file.expected.note ?? null, error: null, plot,
      };
    }

    const accuracy = correct / n;
    const exp = file.expected.accuracy ?? null;
    const majority = file.expected.majority_baseline ?? null;
    return {
      ran: true, task, metricName: "accuracy", n, score: accuracy, expected: exp, baseline: majority,
      beatsBaseline: majority == null ? true : accuracy > majority,
      perRow, matchesExpected: exp == null ? false : agrees(accuracy, exp),
      backend: opened.status.backend, bytes: opened.status.bytes, provenance: file.provenance, split,
      decisionThreshold: thr,
      note: file.expected.note ?? null, error: null, plot,
    };
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    status.error = msg;
    console.warn("[onnx] published-model evaluation failed:", msg);
    return { ...base, provenance: file.provenance, error: msg };
  }
}

// --------------------------------------------------------------------------------------------- //
//  One published-model inference, for the orchestration pipeline
// --------------------------------------------------------------------------------------------- //

/**
 * A single row through the published model, with everything needed to say what just happened.
 *
 * `evaluatePublishedModel` above scores the whole held-out sample and answers "does this browser
 * reproduce the published figure". This answers a different question -- "what does the published
 * model output for one input, and how long did that take here" -- which is what an orchestration
 * stage needs. They share the fetch, the graph check, the preprocessing and the session.
 */
export interface PublishedModelRun {
  modelKey: string;
  repoId: string;
  /** The 40-char commit the weights were fetched from. Printed, so the claim is checkable. */
  revision: string;
  graph: string;
  /** "onnx-webgpu" or "onnx-wasm": the execution provider REQUESTED and whose adapter was accepted.
   *  Not a per-node placement claim - ORT falls back per node to the WASM floor for unregistered
   *  operators, so a graph may run partly on each. See the note at the assignment. Not the one requested. */
  backend: string;
  /** The per-node answer `backend` cannot give: ORT's placement for a WebGPU session (CS17), else null. */
  placement: OrtPlacement | null;
  inputShape: number[];
  rowIndex: number;
  task: "classification" | "forecast";
  /** Raw model output: class scores for a classifier, the forecast vector for a forecaster. */
  logits: number[];
  /** Classifiers only. A forecaster has no class, and argmax over its output means nothing. */
  predictedClass: number | null;
  className: string | null;
  /** The row's true label where the sample ships one, so the single inference is checkable too. */
  trueClass: number | null;
  trueClassName: string | null;
  /** Forecasters only: mean absolute error of this one row against its shipped next-step target. */
  rowMae: number | null;
  /** Wall-clock for session.run alone, excluding fetch and session creation. */
  latencyMs: number;
  /** Total including the fetch and session creation on a cold cache. */
  totalMs: number;
  provenance: string;
  /** The registry's `eval_split`: which split the row's sample was drawn from. */
  split: string | null;
}

export type PublishedRunOutcome =
  /** The published model ran. */
  | { kind: "ran"; run: PublishedModelRun }
  /** No published, pinned, browser-tier model exists for this use case. A legitimate state. `withheld`
   *  names the registered models held back because their pin is stale (a retrain invalidated it and no
   *  republish has re-pinned it yet), so "none registered" is never said of a use case that has one. */
  | { kind: "unavailable"; reason: string; withheld: string[] }
  /** One exists and did not run. Never silently substituted -- the caller must surface this. */
  | { kind: "failed"; modelKey: string; error: string };

/**
 * Run the published model for `usecase` on one row of its OWN held-out sample.
 *
 * The row comes from the model's corpus, not from the caller, and that is deliberate. The pipeline's
 * own features are a different dataset -- medical runs Wisconsin's 8 tabular features while the
 * published model is a BreastMNIST CNN over 28x28 images -- so feeding one to the other would be the
 * same category error this project already refuses elsewhere. The two run side by side and each says
 * what it is.
 *
 * `rowIndex` is taken from the caller (the pipeline derives it from the run seed) so the same seed
 * selects the same row and the stage is reproducible.
 */
export async function runPublishedModel(
  usecase: string, opts: { modelKey?: string; rowIndex?: number; backend?: OnnxBackend } = {},
): Promise<PublishedRunOutcome> {
  const started = performance.now();
  const target = opts.modelKey
    ? browserModels(usecase).find((m) => m.spec.key === opts.modelKey) ?? null
    : browserModel(usecase);
  if (!target) {
    const withheld = modelsFor(usecase)
      .filter((m) => m.hf_repo_id && !m.hf_revision && m.hf_revision_stale)
      .map((m) => m.key);
    return { kind: "unavailable", withheld, reason: status.error
      ?? `no published, pinned, browser-tier ONNX model is registered for "${usecase}"` };
  }

  const key = target.spec.key;
  if (target.spec.eval_sample_reason) {
    return { kind: "failed", modelKey: key,
      error: `${key} publishes no evaluation sample by design (${target.spec.eval_sample_reason}), so `
        + `there is no input from its own corpus to run it on` };
  }
  let got: SampleFetch;
  try {
    got = await evalSample(target.url, target.spec.file_sha256?.["eval_sample.json"]);
  } catch (e) {
    return { kind: "failed", modelKey: key, error: e instanceof Error ? e.message : String(e) };
  }
  if (got.kind === "error") {
    return { kind: "failed", modelKey: key,
      error: `the evaluation sample for ${key} could not be fetched (${got.reason}), so there is no `
        + `input from its own corpus to run it on. ${notEvidence}` };
  }
  if (got.kind === "absent") {
    return { kind: "failed", modelKey: key,
      error: `${key} is published and pinned but ships no eval_sample.json at that revision, so there `
        + `is no input from its own corpus to run it on` };
  }
  const file = got.file;

  // Same identity check the evaluation path makes: score the graph the sample was measured on.
  const fetchedGraph = target.url.split("/").pop() ?? "";
  const expectedGraph = file.expected?.graph ?? "";
  if (expectedGraph && fetchedGraph && expectedGraph !== fetchedGraph) {
    return { kind: "failed", modelKey: key,
      error: `graph mismatch: the sample was built against ${expectedGraph}, this browser fetched `
        + `${fetchedGraph}` };
  }

  const opened = (await loadModel(usecase, key, opts.backend ?? DEFAULT_ONNX_BACKEND))
    ? openSession(usecase, key, opts.backend ?? DEFAULT_ONNX_BACKEND) : null;
  if (!opened) {
    return { kind: "failed", modelKey: key, error: status.error ?? "session creation failed" };
  }

  // A graph model (IBM's Multi-PNA+EU, Round 86) has no row of its own to read: its 16 transfers are scored together,
  // each in the neighbourhood its protocol sampled for it, so the stage runs that graph and reports one transfer. It
  // used to read the sample as rows and fail on `input.shape`, which a graph sample does not have.
  if ((file as unknown as { kind?: string }).kind === "graph") {
    const g = file as unknown as GraphSampleFile;
    try {
      const n = g.seeds.positions_in_batch.length;
      if (!n) throw new Error("the graph sample has no seed transfers");
      const rowIndex = ((opts.rowIndex ?? 0) % n + n) % n;
      const { name, logits, latencyMs } = await graphSeedLogits(opened, g);
      const kind = outputKind(name);
      if (!kind) throw new Error(`the graph's output is named "${name}", neither probabilities nor logits`);
      const prob = toProbabilities(logits, n, 2, kind);
      const predictedClass = prob[2 * rowIndex + 1] >= g.expected.decision_threshold ? 1 : 0;
      const trueClass = g.seeds.labels[rowIndex] ?? null;
      return {
        kind: "ran",
        run: {
          modelKey: key, repoId: target.spec.hf_repo_id ?? "", revision: target.spec.hf_revision ?? "",
          graph: fetchedGraph, backend: opened.status.backend, placement: opened.status.placement,
          inputShape: [...g.inputs.x_shape], rowIndex,
          task: "classification", logits: [logits[2 * rowIndex], logits[2 * rowIndex + 1]], predictedClass, rowMae: null,
          className: g.classes?.[String(predictedClass)] ?? null, trueClass,
          trueClassName: trueClass == null ? null : g.classes?.[String(trueClass)] ?? null,
          latencyMs: Number(latencyMs.toFixed(2)), totalMs: Number((performance.now() - started).toFixed(2)),
          provenance: g.provenance ?? g.protocol_note, split: target.spec.eval_split ?? null,
        },
      };
    } catch (e) {
      const msg = e instanceof Error ? e.message : String(e);
      console.warn("[onnx] published graph-model run failed:", msg);
      return { kind: "failed", modelKey: key, error: msg };
    }
  }

  try {
    const [, ...dims] = file.input.shape;
    const per = dims.reduce((a, b) => a * b, 1);
    const n = file.samples.length;
    if (!n) throw new Error("eval_sample.json ships zero rows");
    const rowIndex = ((opts.rowIndex ?? 0) % n + n) % n;
    const row = file.samples[rowIndex];
    if (row.length !== per) {
      throw new Error(`row ${rowIndex} has ${row.length} values, model expects ${per} `
        + `(${file.input.shape.join("x")}) - refusing to pad or truncate`);
    }
    const flat = new Float32Array(per);
    for (let j = 0; j < per; j++) flat[j] = applyPreprocessing(row[j], file.input.preprocessing);

    const t = new opened.ort.Tensor("float32", flat, [1, ...dims]);
    const ran = performance.now();
    const out = await opened.session.run({ [opened.session.inputNames[0]]: t });
    const latencyMs = performance.now() - ran;

    const outputs = opened.session.outputNames.map((k) => out[k]);
    const found = outputs.findIndex((o) => o && o.type === "float32" && (o.dims?.length ?? 0) >= 2);
    const scores = outputs[found >= 0 ? found : 0];
    const scoresKind = outputKind(opened.session.outputNames[found >= 0 ? found : 0]);
    const logits = Array.from(scores.data as Float32Array);
    const task = file.task ?? "classification";

    // A forecaster's output is the next-step prediction, not class scores. Taking an argmax over it
    // yields a channel index and prints it as a class, which is meaningless -- Telemanom's output is
    // 6 continuous channel values. Score it the way its own sample is scored instead: absolute error
    // against the target row shipped beside it.
    let predictedClass: number | null = null;
    let rowMae: number | null = null;
    if (task === "forecast") {
      const target = file.targets?.[rowIndex];
      if (target && target.length) {
        const k = Math.min(target.length, logits.length);
        let sum = 0;
        for (let i = 0; i < k; i++) sum += Math.abs(logits[i] - target[i]);
        rowMae = Number((sum / k).toFixed(6));
      }
    } else {
      predictedClass = 0;
      for (let c = 1; c < logits.length; c++) {
        if (logits[c] > logits[predictedClass]) predictedClass = c;
      }
      // The operating point the whole-sample verification uses, applied to the same probabilities
      // (calibration.ts), so the one row agrees with it whether the graph emits logits or not.
      const thr = file.expected.decision_threshold;
      const p = scoresKind ? toProbabilities(logits, 1, logits.length, scoresKind) : null;
      if (thr != null && !p) {
        throw new Error("the graph's score output says neither probabilities nor logits, so the "
          + `decision threshold ${thr} cannot be applied to it`);
      }
      if (thr != null && logits.length === 2) predictedClass = p![1] >= thr ? 1 : 0;
      if (logits.length === 1) predictedClass = (p ? p[0] : logits[0]) > (thr ?? 0.5) ? 1 : 0;
    }

    return {
      kind: "ran",
      run: {
        modelKey: key,
        repoId: target.spec.hf_repo_id ?? "",
        revision: target.spec.hf_revision ?? "",
        graph: fetchedGraph,
        backend: opened.status.backend,
        placement: opened.status.placement,
        inputShape: [1, ...dims],
        rowIndex,
        task,
        logits,
        predictedClass,
        rowMae,
        // A sample may name its classes as a list (`class_names`, telecom's) rather than a map: the run printed
        // "Predicted 7 (true 7)" beside a sample that calls class 7 "combined" (the telecom content review of 2026-12-05).
        className: predictedClass == null
          ? null
          : file.classes?.[String(predictedClass)] ?? file.class_names?.[predictedClass] ?? null,
        trueClass: task === "forecast" ? null : file.labels?.[rowIndex] ?? null,
        trueClassName: task === "forecast" || file.labels?.[rowIndex] == null
          ? null
          : file.classes?.[String(file.labels[rowIndex])] ?? file.class_names?.[file.labels[rowIndex]] ?? null,
        latencyMs: Number(latencyMs.toFixed(2)),
        totalMs: Number((performance.now() - started).toFixed(2)),
        provenance: file.provenance,
        split: target.spec.eval_split ?? null,
      },
    };
  } catch (e) {
    const msg = e instanceof Error ? e.message : String(e);
    console.warn("[onnx] published-model run failed:", msg);
    return { kind: "failed", modelKey: key, error: msg };
  }
}

// ---- WebGPU beside WASM, on each page's published fp32 graphs (Round 86, batch 8; the owner's choice of 2026-11-27) ----
// Checklist CS23. Every page with a published ONNX graph already lets a visitor pick WebGPU, and until this only the
// medical page had it measured. A comparison opens the model's fp32 graph twice in this tab, once on WASM and once on
// WebGPU, runs every row of its published evaluation sample through both, and compares every value and every decision
// (backendCompare.ts holds the rule, the tolerance and the timing protocol).

import {
  BATCH_REPEATS, ROW_REPEATS, type BackendTimes, compareOutputs, decider, fp32GraphFor, median, type OutputComparison,
  pageGraphOf, webgpuInapplicable,
} from "./backendCompare";

/** A session a comparison runs on, with the ORT build that opened it: a tensor is made from its session's build. */
export interface ComparedSession { ort: typeof OrtTypes; session: OrtTypes.InferenceSession }

/** One backend's run of a sample: the score output over every row, read the page's way, and its times. */
export interface ScoredSample { data: Float32Array; name: string; width: number; rows: number; times: BackendTimes }

/** Every row of `file` through `s`: a first run, `BATCH_REPEATS` timed runs over every row (the comparison reads the
 *  last), and `ROW_REPEATS` timed runs on the first row alone. Exported for the node test, which gives it two WASM
 *  sessions; the page gives it one WASM and one WebGPU session. */
export async function scoreAndTime(s: ComparedSession, file: ModelInputFile | GraphSampleFile,
                                   createMs: number): Promise<ScoredSample> {
  if ((file as GraphSampleFile).kind === "graph") {
    const g = file as GraphSampleFile;
    let t = performance.now();
    let last = await graphSeedLogits(s, g);
    const firstMs = performance.now() - t;
    const batch: number[] = [];
    for (let r = 0; r < BATCH_REPEATS; r++) {
      t = performance.now();
      last = await graphSeedLogits(s, g);
      batch.push(performance.now() - t);
    }
    return { data: Float32Array.from(last.logits), name: last.name, width: 2, rows: g.seeds.positions_in_batch.length,
             times: { createMs, firstMs, batchMs: median(batch), rowMs: null } };
  }
  const f = file as ModelInputFile;
  const [, ...dims] = f.input.shape;
  const per = dims.reduce((a, b) => a * b, 1);
  const n = f.samples.length;
  const flat = new Float32Array(n * per);
  for (let i = 0; i < n; i++) {
    const row = f.samples[i];
    if (row.length !== per) {
      throw new Error(`sample ${i} has ${row.length} values, the graph expects ${per} (${f.input.shape.join("x")})`);
    }
    for (let j = 0; j < per; j++) flat[i * per + j] = applyPreprocessing(row[j], f.input.preprocessing);
  }
  const input = s.session.inputNames[0];
  const all = { [input]: new s.ort.Tensor("float32", flat, [n, ...dims]) };
  const one = { [input]: new s.ort.Tensor("float32", flat.slice(0, per), [1, ...dims]) };
  // The page's score output: the first float32 output with two or more dimensions, else the first.
  const read = (out: OrtTypes.InferenceSession.ReturnType) => {
    const outputs = s.session.outputNames.map((k) => out[k]);
    const found = outputs.findIndex((o) => o && o.type === "float32" && (o.dims?.length ?? 0) >= 2);
    const at = found >= 0 ? found : 0;
    const data = Float32Array.from(outputs[at].data as Float32Array);
    return { data, name: s.session.outputNames[at], width: Math.max(1, Math.floor(data.length / n)) };
  };
  let t = performance.now();
  let got = read(await s.session.run(all));
  const firstMs = performance.now() - t;
  const batch: number[] = [], single: number[] = [];
  for (let r = 0; r < BATCH_REPEATS; r++) {
    t = performance.now();
    got = read(await s.session.run(all));
    batch.push(performance.now() - t);
  }
  for (let r = 0; r < ROW_REPEATS; r++) {
    t = performance.now();
    await s.session.run(one);
    single.push(performance.now() - t);
  }
  return { ...got, rows: n, times: { createMs, firstMs, batchMs: median(batch), rowMs: median(single) } };
}

/** Two runs of one sample compared: every value, and, unless it is a forecast, each row's decision by the sample's own
 *  rule on each run's own scores. */
export function compareScored(wasm: ScoredSample, other: ScoredSample,
                              file: ModelInputFile | GraphSampleFile): OutputComparison {
  if (wasm.name !== other.name || wasm.width !== other.width || wasm.rows !== other.rows) {
    throw new Error(`the two runs read different outputs (${wasm.name} ${wasm.rows}x${wasm.width}, `
      + `${other.name} ${other.rows}x${other.width})`);
  }
  if ((file as ModelInputFile).task === "forecast") return compareOutputs(wasm.data, other.data, wasm.rows, null);
  const thr = file.expected.decision_threshold ?? null;
  const kind = outputKind(wasm.name);
  const probOf = (s: ScoredSample) => (kind ? toProbabilities(s.data, s.rows, s.width, kind) : null);
  return compareOutputs(wasm.data, other.data, wasm.rows, {
    wasm: decider(wasm.data, wasm.width, thr, probOf(wasm)), other: decider(other.data, other.width, thr, probOf(other)),
  });
}

/** One model's comparison, or why there is none. */
export interface BackendComparison {
  modelKey: string;
  label: string;
  /** The fp32 graph compared; null when the model has none. */
  graph: string | null;
  /** The graph the page loads by default when it is not the one compared: an int8 graph, which stays on WASM. */
  pageGraph: string | null;
  inapplicable: string | null;
  error: string | null;
  rows: number;
  bytes: number | null;
  /** The adapter WebGPU ran on, as the browser names it. */
  adapter: string | null;
  out: OutputComparison | null;
  wasm: BackendTimes | null;
  webgpu: BackendTimes | null;
}

/** One published model's fp32 graph on WASM and on WebGPU in this tab, every row of its evaluation sample through both.
 *  The graph is fetched once and checked against its pinned SHA-256; the two sessions are this comparison's own and
 *  are released after it, so the page's sessions and figures are untouched. */
export async function compareBackends(usecase: string, modelKey: string): Promise<BackendComparison> {
  const target = browserModels(usecase).find((m) => m.spec.key === modelKey);
  const base: BackendComparison = {
    modelKey, label: target?.spec.label ?? modelKey, graph: null, pageGraph: null, inapplicable: null, error: null,
    rows: 0, bytes: null, adapter: null, out: null, wasm: null, webgpu: null,
  };
  if (!target) return { ...base, inapplicable: "it is not published and pinned" };
  const spec = target.spec;
  const graph = fp32GraphFor(spec.artifacts);
  const page = pageGraphOf(spec.artifacts)?.path ?? null;
  const head = { ...base, graph, pageGraph: page && page !== graph ? page : null };
  const why = webgpuInapplicable((spec as { onnx_domains?: string[] }).onnx_domains, graph)
    ?? (spec.eval_sample_reason ? `it publishes no evaluation sample, by design: ${spec.eval_sample_reason}` : null);
  if (why) return { ...head, inapplicable: why };
  if (!(await hasWebGPU())) {
    return { ...head, inapplicable: "this browser has no usable WebGPU adapter (none, or a software rasteriser)" };
  }
  const opened: ComparedSession[] = [];
  try {
    const url = `https://huggingface.co/${spec.hf_repo_id}/resolve/${spec.hf_revision}/${graph}`;
    const got = await evalSample(url, spec.file_sha256?.["eval_sample.json"]);
    if (got.kind === "absent") return { ...head, inapplicable: "its evaluation sample is not on the Hub" };
    if (got.kind === "error") return { ...head, error: `its evaluation sample could not be fetched: ${got.reason}` };
    const file = got.file as unknown as ModelInputFile | GraphSampleFile;
    if ((file as { task?: string }).task === "forecast_events") {
      return { ...head, inapplicable: "its sample is scored by events, in float64 and under CKKS, not by one graph run" };
    }
    const res = await fetch(url, { mode: "cors", signal: AbortSignal.timeout(HF_FETCH_TIMEOUT_MS) });
    if (!res.ok) throw new Error(`HTTP ${res.status} ${res.statusText} for ${url}`);
    const buf = new Uint8Array(await res.arrayBuffer());
    await checkPinned(buf, spec.file_sha256?.[graph!], `${spec.key} ${graph}`);
    const ai = ((await webgpuInfo()).info ?? {}) as Record<string, unknown>;
    const adapter = [ai.vendor, ai.architecture, ai.description]
      .filter((v): v is string => typeof v === "string" && v.length > 0).join(", ") || "an adapter that gives no name";
    const open = async (gpu: boolean): Promise<{ s: ComparedSession; ms: number }> => {
      const ort = await loadOrt(gpu);
      ort.env.wasm.numThreads = resolveThreads();
      ort.env.wasm.proxy = false;
      const t = performance.now();
      // WebGPU alone, not WebGPU then WASM: if the WebGPU backend cannot start, creation fails here rather than opening
      // a WASM session that would be timed as WebGPU. Nodes the WebGPU provider has no kernel for still run on the CPU,
      // one by one, as ONNX Runtime always places them.
      const session = await withTimeout(
        ort.InferenceSession.create(buf.slice(), { executionProviders: [gpu ? "webgpu" : "wasm"], logSeverityLevel: 3 }),
        SESSION_CREATE_TIMEOUT_MS,
        `ONNX session creation for ${graph} on ${gpu ? "WebGPU" : "WASM"} exceeded ${SESSION_CREATE_TIMEOUT_MS / 1000}s`);
      const s = { ort, session };
      opened.push(s);
      return { s, ms: performance.now() - t };
    };
    const w = await open(false);
    const a = await scoreAndTime(w.s, file, w.ms);
    const g = await open(true);
    const b = await scoreAndTime(g.s, file, g.ms);
    return { ...head, rows: a.rows, bytes: buf.byteLength, adapter, out: compareScored(a, b, file),
             wasm: a.times, webgpu: b.times };
  } catch (e) {
    return { ...head, error: (e as Error)?.message ?? String(e) };
  } finally {
    // Released, unlike the page's cached sessions: nothing else holds these two.
    for (const s of opened) await s.session.release().catch(() => undefined);
  }
}
