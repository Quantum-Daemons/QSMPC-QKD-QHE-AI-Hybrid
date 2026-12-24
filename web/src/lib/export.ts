// Client-side download helpers: CSV, JSON, high-DPI PNG (DOM + SVG), and a real
// animated GIF of the orchestration run. All export runs in the browser (no server),
// so it works identically on the public demo VPS.
import { toPng, toCanvas } from "html-to-image";
import Papa from "papaparse";

// gif.js encodes discrete frames -> a real animated GIF. The worker is bundled by Vite.
import GIF from "gif.js";
import gifWorkerUrl from "gif.js/dist/gif.worker.js?url";

// html-to-image scans document.styleSheets for web fonts and logs console errors when cssRules throws while a
// sheet is not readable. The app uses only system fonts, so every call skips that scan.
const SKIP_FONTS = { skipFonts: true };

export function downloadBlob(blob: Blob, filename: string): void {
  const url = URL.createObjectURL(blob);
  const a = document.createElement("a");
  a.href = url;
  a.download = filename;
  a.click();
  URL.revokeObjectURL(url);
}

export function downloadJSON(data: unknown, filename = "qsh-export.json"): void {
  downloadBlob(new Blob([JSON.stringify(data, null, 2)], { type: "application/json" }), filename);
}

/** The CSV's columns: every key of every row, in first-seen order. Papa.unparse takes its header from
 *  the FIRST object alone, so a field that only later rows carry (a measured row's `max_abs_error`,
 *  a published model's `revision`) was silently dropped from the file while the JSON export kept it. */
export function csvColumns(rows: Record<string, unknown>[]): string[] {
  const seen = new Set<string>();
  for (const r of rows) for (const k of Object.keys(r)) seen.add(k);
  return [...seen];
}

export function downloadCSV(rows: Record<string, unknown>[], filename = "qsh-export.csv"): void {
  const csv = Papa.unparse(rows, { columns: csvColumns(rows) });
  downloadBlob(new Blob([csv], { type: "text/csv;charset=utf-8" }), filename);
}

export function downloadText(text: string, filename: string, mime = "text/plain"): void {
  downloadBlob(new Blob([text], { type: mime }), filename);
}

// High-DPI factor: 2x on standard displays, more on Retina/high-DPI.
const hiDPI = () => Math.max(2, Math.ceil((window.devicePixelRatio || 1) * 2));

// Capture any DOM node (e.g. the React-Flow DAG or a chart card) to a crisp PNG.
export async function downloadNodePNG(node: HTMLElement, filename = "qsh.png"): Promise<void> {
  const dataUrl = await toPng(node, {
    pixelRatio: hiDPI(),
    backgroundColor: "#0a0e1a",
    cacheBust: true,
    ...SKIP_FONTS,
  });
  const a = document.createElement("a");
  a.href = dataUrl;
  a.download = filename;
  a.click();
}

// Rasterize a standalone <svg> to a high-DPI PNG (chart export fallback).
export async function downloadSVGasPNG(svg: SVGSVGElement, filename = "chart.png"): Promise<void> {
  const scale = hiDPI();
  const xml = new XMLSerializer().serializeToString(svg);
  const url = URL.createObjectURL(new Blob([xml], { type: "image/svg+xml;charset=utf-8" }));
  const img = new Image();
  const rect = svg.getBoundingClientRect();
  await new Promise<void>((res, rej) => { img.onload = () => res(); img.onerror = rej; img.src = url; });
  const canvas = document.createElement("canvas");
  canvas.width = (rect.width || 640) * scale;
  canvas.height = (rect.height || 360) * scale;
  const ctx = canvas.getContext("2d")!;
  ctx.fillStyle = "#0a0e1a";
  ctx.fillRect(0, 0, canvas.width, canvas.height);
  ctx.drawImage(img, 0, 0, canvas.width, canvas.height);
  URL.revokeObjectURL(url);
  canvas.toBlob((b) => b && downloadBlob(b, filename), "image/png");
}

// Records frames of a DOM node and encodes a high-quality animated GIF.
// Used to capture the run's figure animating through its stages.
//
// The node is looked up at each capture (Round 81). The E2E page shows its figure in tabs, and only
// the shown tab is in the document, so a node fixed when the run started was detached as soon as the
// visitor switched views. Each frame is of the figure on show, and a frame is skipped while none is.
export class FrameRecorder {
  private frames: HTMLCanvasElement[] = [];
  constructor(private node: () => HTMLElement | null) {}

  async capture(): Promise<void> {
    const node = this.node();
    if (!node || !node.isConnected || node.offsetWidth === 0) return;
    // pixelRatio 1.5 keeps GIF size sane while staying crisp
    const canvas = await toCanvas(node, { pixelRatio: 1.5, backgroundColor: "#0a0e1a", cacheBust: true, ...SKIP_FONTS });
    this.frames.push(canvas);
  }

  get count(): number {
    return this.frames.length;
  }

  async encodeGIF(filename = "orchestration.gif", delayMs = 600): Promise<void> {
    if (this.frames.length === 0) return;
    // As large as the largest frame, each frame drawn at its top left: a GIF has one size, and the
    // two E2E views differ in height, so a run that switched views mid-way has frames of both.
    const w = Math.max(...this.frames.map((f) => f.width));
    const h = Math.max(...this.frames.map((f) => f.height));
    const gif = new GIF({ workers: 2, quality: 1, width: w, height: h, workerScript: gifWorkerUrl });
    for (const f of this.frames) gif.addFrame(f.width === w && f.height === h ? f : padded(f, w, h), { delay: delayMs, copy: true });
    await new Promise<void>((resolve) => {
      gif.on("finished", (blob: Blob) => { downloadBlob(blob, filename); resolve(); });
      gif.render();
    });
  }

  /** The same frames as a WebM, with the browser's own encoder (Round 86). MediaRecorder stamps frames by the clock, so this takes `delayMs` per frame. */
  async encodeWebM(filename = "orchestration.webm", delayMs = 400): Promise<void> {
    if (this.frames.length === 0) return;
    const mimeType = webmType();
    if (!mimeType) throw new Error("this browser cannot write WebM");
    // VP8 and VP9 want even dimensions, and the frames' sizes are whatever the figure measured.
    const w = Math.max(...this.frames.map((f) => f.width)), h = Math.max(...this.frames.map((f) => f.height));
    const canvas = document.createElement("canvas");
    canvas.width = w + (w % 2);
    canvas.height = h + (h % 2);
    const ctx = canvas.getContext("2d")!;
    const paint = (f: HTMLCanvasElement) => {
      ctx.fillStyle = "#0a0e1a";
      ctx.fillRect(0, 0, canvas.width, canvas.height);
      ctx.drawImage(f, 0, 0);
    };
    paint(this.frames[0]);
    const stream = canvas.captureStream(0);
    const track = stream.getVideoTracks()[0] as MediaStreamTrack & { requestFrame?: () => void };
    const recorder = new MediaRecorder(stream, { mimeType, videoBitsPerSecond: 8_000_000 });
    const chunks: Blob[] = [];
    recorder.ondataavailable = (e) => { if (e.data.size > 0) chunks.push(e.data); };
    const stopped = new Promise<void>((resolve) => { recorder.onstop = () => resolve(); });
    recorder.start();
    for (const f of this.frames) {
      paint(f);
      track.requestFrame?.();
      await new Promise((r) => setTimeout(r, delayMs));
    }
    recorder.stop();
    await stopped;
    stream.getTracks().forEach((t) => t.stop());
    downloadBlob(new Blob(chunks, { type: "video/webm" }), filename);
  }
}

/** The WebM type this browser's MediaRecorder can write, or null where it has none. */
export function webmType(): string | null {
  if (typeof MediaRecorder === "undefined") return null;
  return ["video/webm;codecs=vp9", "video/webm;codecs=vp8", "video/webm"].find((t) => MediaRecorder.isTypeSupported(t)) ?? null;
}

/** A frame on a w x h canvas of the page background, at the top left. */
function padded(frame: HTMLCanvasElement, w: number, h: number): HTMLCanvasElement {
  const c = document.createElement("canvas");
  c.width = w;
  c.height = h;
  const ctx = c.getContext("2d")!;
  ctx.fillStyle = "#0a0e1a";
  ctx.fillRect(0, 0, w, h);
  ctx.drawImage(frame, 0, 0);
  return c;
}
