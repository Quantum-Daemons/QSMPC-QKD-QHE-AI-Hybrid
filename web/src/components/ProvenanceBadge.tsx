// Where did this number come from?
//
// This project mixes real cryptography with simulated physics and, in places, with cost models.
// That mixture is defensible only if a reader can tell, per result, which one they are looking at.
// The badge has exactly five states and every one of them carries its evidence:
//
//   MEASURED (local WebGPU)          computed in this tab on a real GPU adapter, every node there by ORT's own log
//   MEASURED (WebGPU, partly)        the same, but ORT placed some nodes on its WASM CPU provider (CS17)
//   MEASURED (local WASM)    computed in this tab on the WebAssembly runtime
//   MEASURED (plain JS)      computed in this tab as a hand-written JS loop; no ORT, no wasm, no GPU
//   SIMULATED                no computation of the advertised kind happened
//
// This list said "exactly four" and then named REMOTE while omitting measured-js - the count was right
// only because one member was added and another removed and the header was updated for neither. It sat
// twenty lines above the comment explaining both changes, which is the failure mode worth noting: a
// summary at the top of a file drifts from the definition below it precisely because the definition is
// what gets edited.
//
// SIMULATED is not a failure state and is used deliberately. QKD has no browser API and cannot have
// one, so every QKD number here comes from an analytic channel model. Zama's own documentation says
// the TFHE-rs WASM build "does not support FHE computations". Labelling what has no browser path
// SIMULATED is the accurate description, and the badge exists so nothing has to be taken on trust.
// Browser MPC is no longer on that list: the 2PC runs Polytune in WebAssembly, labelled "real protocol,
// notional parties" (StageBadge), since JIFF went unmaintained and the PSE MPC Framework was sunset.
import { useEffect, useState } from "react";

import { onnxStatus, webgpuInfo } from "../lib/onnxInference";
import { describePlacement, type OrtPlacement, placementKind } from "../lib/ortPlacement";

// `measured-js` exists because the other three were being asked to cover a case none of them fit.
// The bundled distilled model is real and it is measured, but it is a hand-written loop over plain
// JS numbers -- no ORT, no wasm module, no GPU. It was reporting `measured-wasm`, so a pipeline run
// that never touched WebAssembly rendered as "MEASURED (local WASM)". The claim was wrong in the
// direction that flatters, which is the direction this project cares about.
// `remote` was REMOVED in Round 24d. It described a Hugging Face ZeroGPU Space that was never
// wired, and nothing in this app ever set it - a type member no code path can produce is the same
// defect as a metric with no reader, which this project treats as serious. The decision behind
// the removal is in docs/deliverable-verification.md: the public demo is zero-server by design,
// so a REMOTE provenance contradicts the architecture rather than extending it. Re-add it in the
// same commit that first sets it, never before.
// `measured-webgpu-partial` (batch 39, CS17) is the third backend state the WebGPU title below asked for. It is
// set from ORT's own placement log and from nothing else (`provenanceForBackend`): a session whose log was not
// read stays `measured-webgpu` with the title that says per-node placement is unknown.
export type Provenance =
  "measured-webgpu" | "measured-webgpu-partial" | "measured-wasm" | "measured-js" | "simulated";

const LABEL: Record<Provenance, string> = {
  "measured-webgpu": "MEASURED (local WebGPU)",
  "measured-webgpu-partial": "MEASURED (WebGPU, partly)",
  "measured-wasm": "MEASURED (local WASM)",
  "measured-js": "MEASURED (plain JS)",
  simulated: "SIMULATED",
};

const TITLE: Record<Provenance, string> = {
  // "on a real GPU adapter" is established - `requestAdapter()` returned one and software
  // rasterisers are declined by name. "every operator ran there" is established only when ONNX
  // Runtime's placement log was read and put every node there; without that log the title says so.
  "measured-webgpu":
    "Computed in this browser tab with the WebGPU provider requested and a real, non-software GPU " +
    "adapter accepted. ONNX Runtime's placement log is read when the session is created: when it was " +
    "read, every node of the optimised graph is on WebGPU; when it was not, which operators fell back " +
    "to the WebAssembly runtime is not known. Timings are wall-clock.",
  "measured-webgpu-partial":
    "Computed in this browser tab with the WebGPU provider and a real, non-software GPU adapter, but " +
    "ONNX Runtime's own placement log put some nodes of the optimised graph on its WebAssembly CPU " +
    "provider, named in the detail (compute operators apart from shape operators; the copy nodes ORT " +
    "inserts between the two are not counted). Timings are wall-clock and include both.",
  "measured-wasm": "Computed in this browser tab on the WebAssembly runtime. Timings are wall-clock.",
  "measured-js":
    "Computed in this browser tab in plain JavaScript arithmetic - a real model, really evaluated, " +
    "but with no WebAssembly or GPU involved. Timings are wall-clock.",
  simulated:
    "No computation of the advertised kind was performed. The value comes from an analytic model " +
    "or a cost model, not from running the primitive.",
};

export type ProvenanceEvidence = Record<string, string | number | boolean | null | undefined>;

export function ProvenanceBadge({
  kind, detail, evidence, inline = false,
}: {
  kind: Provenance;
  detail?: string;
  evidence?: ProvenanceEvidence;
  inline?: boolean;
}) {
  const [open, setOpen] = useState(false);
  const [env, setEnv] = useState<ProvenanceEvidence>({});

  useEffect(() => {
    // Evidence is read from the runtime, not passed in by the caller that wants to look good.
    let alive = true;
    (async () => {
      const s = onnxStatus();
      const gpu = kind === "measured-webgpu" || kind === "measured-webgpu-partial" ? await webgpuInfo() : {};
      if (!alive) return;
      setEnv({
        crossOriginIsolated: typeof globalThis !== "undefined"
          ? (globalThis as any).crossOriginIsolated === true : false,
        wasmThreads: s.threads,
        onnxBackend: s.backend,
        modelKey: s.modelKey,
        modelBytes: s.bytes,
        servedFromCache: s.fromCache,
        modelSha256: s.sha256,
        loadMs: s.loadMs != null ? Math.round(s.loadMs) : null,
        onnxError: s.error,
        onnxPlacement: s.placement ? describePlacement(s.placement) : undefined,
        gpuAdapter: (gpu as any)?.info
          ? [(gpu as any).info.vendor, (gpu as any).info.architecture].filter(Boolean).join(" ")
          : undefined,
        shaderF16: (gpu as any)?.shaderF16,
      });
    })();
    return () => { alive = false; };
  }, [kind]);

  const rows = Object.entries({ ...env, ...(evidence ?? {}) })
    .filter(([, v]) => v !== undefined && v !== null && v !== "");

  return (
    <span className={`prov prov-${kind}${inline ? " prov-inline" : ""}`}>
      <button
        type="button"
        className="prov-chip"
        title={TITLE[kind]}
        aria-expanded={open}
        onClick={() => setOpen((v) => !v)}
      >
        {LABEL[kind]}
        {detail ? <span className="prov-detail"> · {detail}</span> : null}
        <span className="prov-caret">{open ? "▾" : "▸"}</span>
      </button>
      {open && (
        <span className="prov-evidence">
          {rows.length === 0
            ? <em>no runtime evidence captured</em>
            : rows.map(([k, v]) => (
                <span key={k} className="prov-kv">
                  <code>{k}</code>: {String(v)}
                </span>
              ))}
        </span>
      )}
    </span>
  );
}

/**
 * Pick the provenance for an in-browser result from what the runtime actually reports.
 *
 * Note the ordering: an ONNX load error demotes to `simulated`, because a page that could not load
 * its model but still shows a number is showing a number that came from somewhere else.
 */
export function browserProvenance(): Provenance {
  const s = onnxStatus();
  if (s.error || !s.loaded) return "simulated";
  return provenanceForBackend(s.backend, s.placement);
}

/**
 * The badge state for a session's backend and ORT's placement (CS17). WebGPU with a placement that put a node on
 * the CPU provider is the partial state; a placement with no WebGPU node never reaches here as "onnx-webgpu"
 * (`loadModel` reports it as WASM); no placement keeps the plain WebGPU state and its cautious title.
 */
export function provenanceForBackend(backend: string | null | undefined,
                                     placement: OrtPlacement | null | undefined): Provenance {
  if (backend !== "onnx-webgpu") return "measured-wasm";
  return placement && placementKind(placement) === "partly-webgpu" ? "measured-webgpu-partial" : "measured-webgpu";
}

/** The detail line for a WebGPU session's placement, or undefined when there is none to state. */
export function placementDetail(placement: OrtPlacement | null | undefined): string | undefined {
  return placement ? describePlacement(placement) : undefined;
}
