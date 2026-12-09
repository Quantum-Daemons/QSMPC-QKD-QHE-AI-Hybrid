// Where ONNX Runtime Web actually placed a session's nodes (checklist CS17, Round 86 batch 39).
//
// The badge said "MEASURED (local WebGPU)" for any session created with the WebGPU provider and a real adapter,
// and its title admitted that "which ones did is not measured". A probe on 2026-12-07 measured it for every
// shipped graph (ONNX Runtime Web 1.31.1, headless Chrome on an NVIDIA Blackwell adapter, isFallbackAdapter
// false): the int8 ResNet-18 runs all 20 of its ConvInteger nodes on the CPU provider, the Telemanom
// forecaster half its nodes, the GNNs 34 of 340 (mostly shape operators) and the fp32 image graphs one Concat.
// A two-state badge cannot say that.
//
// ORT prints the placement itself, once per session, from session_state.cc VerifyEachNodeIsAssignedToAnEp,
// when the session's logSeverityLevel is 0 (the global env.logLevel is not needed; measured the same day):
//
//   [V:onnxruntime:, session_state.cc:1578 VerifyEachNodeIsAssignedToAnEp] Node placements
//   [V:onnxruntime:, session_state.cc:1581 VerifyEachNodeIsAssignedToAnEp]  All nodes placed on [WebGpuExecutionProvider]. Number of nodes: 8
// or, when they are split,
//   [V:...]  Node(s) placed on [CPUExecutionProvider]. Number of nodes: 40
//   [V:...]   ConvInteger (node_Conv_292_quant)          <- one line per node
//   [V:...]  Node(s) placed on [WebGpuExecutionProvider]. Number of nodes: 176
//
// Every line arrives as one string through console.error. The counts are ORT's OPTIMISED graph, after
// fusion and constant folding, and include the MemcpyFromHost / MemcpyToHost nodes ORT inserts at each
// CPU/GPU boundary (57 of the int8 ResNet-18's 176): those copy tensors and compute nothing, so the badge
// counts graph nodes without them and says so.
//
// This module is pure apart from `withOrtLogCapture`, which takes the console it patches as a parameter so a
// test can hand it a fake one.

export type OrtPlacement = {
  /** ORT's own count on the WebGPU provider, Memcpy nodes included (int8 ResNet-18: 176). */
  webgpuNodes: number;
  /** ORT's own count on the CPU provider (the WASM build's CPU EP), Memcpy nodes included (int8 ResNet-18: 40). */
  cpuNodes: number;
  /** Memcpy nodes ORT inserted, by the provider that runs them; not part of the model's graph. */
  memcpyNodes: { webgpu: number; cpu: number };
  /** The CPU provider's nodes by operator type, Memcpy excluded. Empty when ORT printed only a count. */
  cpuOpTypes: Record<string, number>;
  /** Providers other than these two, if ORT ever names one (kept rather than dropped). */
  otherNodes: number;
};

const ORT_PLACEMENT_TAG = "VerifyEachNodeIsAssignedToAnEp]";
const HEAD = /(All nodes|Node\(s\)) placed on \[([A-Za-z]+)\]\. Number of nodes: (\d+)/;
// A node line is the tag, three or more spaces, the op type, a space and the node name in parentheses.
const NODE = /^\s{3,}([A-Za-z][A-Za-z0-9_]*) \((.*)\)\s*$/;
const MEMCPY = new Set(["MemcpyFromHost", "MemcpyToHost"]);

/**
 * Read ORT's placement lines. Returns null when they are not there (logging off, or an ORT version that
 * words them differently): no placement is better than a wrong one, and the caller then claims less.
 */
export function parseOrtPlacement(lines: readonly string[]): OrtPlacement | null {
  const p: OrtPlacement = { webgpuNodes: 0, cpuNodes: 0, memcpyNodes: { webgpu: 0, cpu: 0 }, cpuOpTypes: {}, otherNodes: 0 };
  let provider: string | null = null;
  let heads = 0;
  for (const raw of lines) {
    const at = raw.indexOf(ORT_PLACEMENT_TAG);
    if (at < 0) continue;
    const text = raw.slice(at + ORT_PLACEMENT_TAG.length);
    const h = HEAD.exec(text);
    if (h) {
      heads++;
      provider = h[2];
      const n = Number(h[3]);
      if (provider === "WebGpuExecutionProvider") p.webgpuNodes += n;
      else if (provider === "CPUExecutionProvider") p.cpuNodes += n;
      else p.otherNodes += n;
      continue;
    }
    const m = NODE.exec(text);
    if (!m || provider === null) continue;
    if (MEMCPY.has(m[1])) {
      if (provider === "WebGpuExecutionProvider") p.memcpyNodes.webgpu++;
      else if (provider === "CPUExecutionProvider") p.memcpyNodes.cpu++;
      continue;
    }
    if (provider === "CPUExecutionProvider") p.cpuOpTypes[m[1]] = (p.cpuOpTypes[m[1]] ?? 0) + 1;
  }
  return heads > 0 ? p : null;
}

/**
 * Operators that compute shapes and indices rather than the model's values. ORT's own warning says it puts
 * "shape related ops" on the CPU on purpose, so a CPU Concat is not the same claim as a CPU ConvInteger.
 * Deliberately narrow: Slice, Gather, Transpose and Split move the model's values and are counted as compute,
 * so an op this list does not know reads as compute, the side that claims less for the GPU.
 */
export const SHAPE_OPS: ReadonlySet<string> = new Set([
  "Shape", "Size", "Reshape", "Unsqueeze", "Squeeze", "Flatten", "Concat", "ConstantOfShape", "Expand", "Range",
]);

export function cpuOpsByKind(p: OrtPlacement): { compute: [string, number][]; shape: [string, number][] } {
  const order = (a: [string, number], b: [string, number]) => b[1] - a[1] || a[0].localeCompare(b[0]);
  const all = Object.entries(p.cpuOpTypes);
  return {
    compute: all.filter(([op]) => !SHAPE_OPS.has(op)).sort(order),
    shape: all.filter(([op]) => SHAPE_OPS.has(op)).sort(order),
  };
}

/** Graph nodes (Memcpy excluded) on each provider, as the badge counts them. */
export function graphNodes(p: OrtPlacement): { webgpu: number; cpu: number; total: number } {
  // ORT lists nodes (and so the Memcpy ones) only for a split graph; an "All nodes placed" graph has none to
  // subtract. Each Memcpy node comes off the count of the provider it was listed under.
  const cpu = p.cpuNodes - p.memcpyNodes.cpu;
  const webgpu = p.webgpuNodes - p.memcpyNodes.webgpu;
  return { webgpu, cpu, total: webgpu + cpu + p.otherNodes };
}

export type PlacementKind = "all-webgpu" | "partly-webgpu" | "no-webgpu";

export function placementKind(p: OrtPlacement): PlacementKind {
  const g = graphNodes(p);
  if (g.webgpu <= 0) return "no-webgpu";
  return g.cpu > 0 || p.otherNodes > 0 ? "partly-webgpu" : "all-webgpu";
}

const list = (ops: [string, number][]) => ops.map(([op, n]) => `${n} ${op}`).join(", ");

/**
 * The third state's text: "WebGPU, partly: 119 of 159 nodes; on the WASM CPU provider: compute 20 ConvInteger,
 * 18 DynamicQuantizeLinear, 1 MatMulInteger; shape 1 Concat". When ORT printed only counts, the op types are
 * said to be unknown rather than left out.
 */
export function describePlacement(p: OrtPlacement): string {
  const g = graphNodes(p);
  const kind = placementKind(p);
  if (kind === "all-webgpu") return `WebGPU: all ${g.total} nodes`;
  if (kind === "no-webgpu") return `no node on WebGPU: all ${g.total} on the WASM CPU provider`;
  const { compute, shape } = cpuOpsByKind(p);
  const parts: string[] = [];
  if (compute.length) parts.push(`compute ${list(compute)}`);
  if (shape.length) parts.push(`shape ${list(shape)}`);
  const ops = parts.length ? parts.join("; ") : `${g.cpu} nodes (types not printed)`;
  return `WebGPU, partly: ${g.webgpu} of ${g.total} nodes; on the WASM CPU provider: ${ops}`;
}

type ConsoleLike = Pick<Console, "log" | "info" | "warn" | "error" | "debug">;
const METHODS = ["log", "info", "warn", "error", "debug"] as const;
// ORT's own log lines below error severity: verbose, info and warning. The prefix may carry an ANSI colour code.
const ORT_QUIET = /^(?:\x1b\[[0-9;]*m)?\d{4}-\d\d-\d\d \d\d:\d\d:\d\d\.\d+ \[[VIW]:onnxruntime:/;

let captureQueue: Promise<unknown> = Promise.resolve();
/** Where the ORE quiet-line filter writes while a capture is running; null outside a capture (lines dropped). */
let activeSink: string[] | null = null;
const ORT_QUIET_MARK = Symbol("ortQuietFilterInstalled");
type FilteredConsole = ConsoleLike & { [ORT_QUIET_MARK]?: true };

/**
 * ONE wrapper per console, installed the first time and left in place.
 *
 * The per-call patch this replaced failed from the second WebGPU session on (measured 2026-12-07): ONNX Runtime keeps
 * a reference to the console function it first logged through, so the second create wrote its placement lines into the
 * FIRST capture's array - lines that were collected, then gone - and `parseOrtPlacement` saw nothing. A stable wrapper
 * that reads `activeSink` at call time routes every session's lines to whichever capture is running, and drops them
 * (never forwards) when none is. ORT's own errors ([E:...) and every other component's output pass through untouched.
 */
function installFilter(con: FilteredConsole) {
  if (con[ORT_QUIET_MARK]) return;
  for (const k of METHODS) {
    const orig = con[k] as (...a: unknown[]) => void;
    con[k] = (...args: unknown[]) => {
      if (args.length === 1 && typeof args[0] === "string" && ORT_QUIET.test(args[0])) {
        if (activeSink) activeSink.push(args[0]);
        return;
      }
      orig.apply(con, args);
    };
  }
  con[ORT_QUIET_MARK] = true;
}

/**
 * Run `fn` (a session create) with ORT's verbose and warning lines collected instead of printed.
 *
 * With the default console the filter is installed once and stays (see installFilter); with an explicit console (tests)
 * the methods are replaced for the duration of `fn` and restored in `finally`. Captures are serialised: a second one
 * waits for the first, so two creates cannot interleave their lines and have one session's placement read as the
 * other's. Anything that is not an ORT line below error severity (another component's console.error, ORT's own errors)
 * is passed through unchanged.
 */
export function withOrtLogCapture<T>(fn: () => Promise<T>, con?: ConsoleLike): Promise<{ value: T; lines: string[] }> {
  const run = async () => {
    const lines: string[] = [];
    if (con === undefined) {
      installFilter(console as FilteredConsole);
      activeSink = lines;
      try {
        return { value: await fn(), lines };
      } finally {
        activeSink = null;
      }
    }
    const saved = METHODS.map((k) => [k, con[k]] as const);
    for (const [k, orig] of saved) {
      con[k] = (...args: unknown[]) => {
        if (args.length === 1 && typeof args[0] === "string" && ORT_QUIET.test(args[0])) { lines.push(args[0]); return; }
        (orig as (...a: unknown[]) => void).apply(con, args);
      };
    }
    try {
      return { value: await fn(), lines };
    } finally {
      for (const [k, orig] of saved) con[k] = orig;
    }
  };
  const next = captureQueue.then(run, run);
  captureQueue = next.catch(() => undefined);
  return next;
}
