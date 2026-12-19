// D1 v2's card on the genomics page's Models section (Round 86, batch 45; the owner's choices of 2026-11-26 and
// 2026-12-13): the pre-registered result, a window's pooled map and one person's difference from it in 2D and as a
// height surface, a classical-MDS illustration that rests on an ASSUMED contact-to-distance conversion, and the twelve
// windows' linear model run under CKKS in this tab. On since 2026-12-19, the day the owner gave the authors (`d1v2CardEnabled`).
import { useEffect, useMemo, useRef, useState } from "react";
import { encryptedLinear, type FHEResult } from "../lib/clientFHE";
import { assumedDistances, blockModel, classicalMds, decodeEntry, D1V2_PATH, type D1v2Payload } from "../lib/d1v2";
import { DivergenceSurface3D } from "./Lazy3D";

const MARGIN_NOTE = 0.005;   // below this gain over the best single variant, the card says one variant explains the label

function heat(canvas: HTMLCanvasElement | null, m: Float64Array, n: number, diverging: boolean) {
  if (!canvas) return;
  const ctx = canvas.getContext("2d");
  if (!ctx) return;
  const img = ctx.createImageData(n, n);
  let lo = Infinity, hi = -Infinity, peak = 0;
  for (const v of m) if (Number.isFinite(v)) { lo = Math.min(lo, v); hi = Math.max(hi, v); peak = Math.max(peak, Math.abs(v)); }
  for (let k = 0; k < n * n; k++) {
    const v = m[k];
    let r = 107, g = 114, b = 128;                          // missing: grey
    if (Number.isFinite(v)) {
      if (diverging) {
        const t = peak ? v / peak : 0;
        const a = Math.min(1, Math.abs(t));
        [r, g, b] = t >= 0 ? [255, Math.round(255 * (1 - 0.6 * a)), Math.round(255 * (1 - 0.6 * a))]
                           : [Math.round(255 * (1 - 0.7 * a)), Math.round(255 * (1 - 0.4 * a)), 255];
      } else {
        const t = hi > lo ? (v - lo) / (hi - lo) : 0;
        [r, g, b] = [Math.round(20 + 235 * t), Math.round(30 + 170 * t * t), Math.round(90 + 60 * (1 - t))];
      }
    }
    img.data.set([r, g, b, 255], 4 * k);
  }
  ctx.putImageData(img, 0, 0);
}

function Mds({ ref_, hap, n }: { ref_: Float64Array; hap: Float64Array; n: number }) {
  const pts = useMemo(() => [ref_, hap].map((m) => classicalMds(assumedDistances(m, n), n, 2)), [ref_, hap, n]);
  const W = 300, H = 300, pad = 14;
  const all = pts.flat();
  const xs = all.map((p) => p[0]), ys = all.map((p) => p[1]);
  const x0 = Math.min(...xs), x1 = Math.max(...xs), y0 = Math.min(...ys), y1 = Math.max(...ys);
  const sx = (x: number) => pad + ((x - x0) / ((x1 - x0) || 1)) * (W - 2 * pad);
  const sy = (y: number) => H - pad - ((y - y0) / ((y1 - y0) || 1)) * (H - 2 * pad);
  const path = (p: number[][]) => p.map((q, i) => `${i ? "L" : "M"}${sx(q[0]).toFixed(1)},${sy(q[1]).toFixed(1)}`).join(" ");
  return (
    <figure style={{ margin: 0 }}>
      <svg role="img" aria-label="Classical MDS of the window, reference and haplotype, on an assumed distance" width={W} height={H}
           style={{ display: "block", background: "var(--panel)", border: "1px solid var(--border)" }}>
        <path d={path(pts[0])} fill="none" stroke="var(--muted)" strokeWidth={1.5} />
        <path d={path(pts[1])} fill="none" stroke="var(--accent)" strokeWidth={1.5} strokeDasharray="4 3" />
      </svg>
      <figcaption className="small muted" style={{ maxWidth: W }}>
        <b>Illustration, not a structure.</b> The first two classical-MDS coordinates of the 128 bins, reference (solid)
        and haplotype (dashed). AkitaV2 predicts contacts, not distances: the distances here are an ASSUMED conversion,
        d = exp(&minus;v / 3) of the predicted value v, chosen for this picture.
      </figcaption>
    </figure>
  );
}

export function D1v2Card() {
  const [open, setOpen] = useState(false);
  const [data, setData] = useState<D1v2Payload | null>(null);
  const [buf, setBuf] = useState<ArrayBuffer | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [win, setWin] = useState(0);
  const [who, setWho] = useState("");
  const [hap, setHap] = useState(0);
  const [person, setPerson] = useState(0);
  const [run, setRun] = useState<FHEResult | null>(null);
  const [busy, setBusy] = useState(false);
  const refCanvas = useRef<HTMLCanvasElement>(null), diffCanvas = useRef<HTMLCanvasElement>(null);

  useEffect(() => {
    if (!open || data) return;
    const base = import.meta.env.BASE_URL;
    (async () => {
      const p: D1v2Payload = await (await fetch(`${base}${D1V2_PATH}`)).json();
      const b = await (await fetch(`${base}${D1V2_PATH.replace(/[^/]+$/, p.maps.file)}`)).arrayBuffer();
      const hex = [...new Uint8Array(await crypto.subtle.digest("SHA-256", b))].map((x) => x.toString(16).padStart(2, "0")).join("");
      if (hex !== p.maps.sha256) throw new Error(`the maps file's SHA-256 is ${hex.slice(0, 12)}..., not the payload's`);
      setData(p); setBuf(b); setWho(p.people.find((q) => q.showcase)?.id ?? "");
    })().catch((e) => setError(String(e)));
  }, [open, data]);

  const n = data?.maps.bins ?? 0;
  const maps = useMemo(() => {
    if (!data || !buf) return null;
    const entry = (kind: string, person?: string, h?: number) => data.maps.index.find(
      (e) => e.window === win && e.kind === kind && (person === undefined || (e.person === person && e.haplotype === h)));
    const r = entry("reference"), d = entry("haplotype-minus-reference", who, hap);
    if (!r || !d) return null;
    const ref = decodeEntry(buf, r, n), diff = decodeEntry(buf, d, n);
    return { ref, diff, hapMap: ref.map((v, i) => v + diff[i]) };
  }, [data, buf, win, who, hap, n]);

  useEffect(() => {
    if (!maps) return;
    heat(refCanvas.current, maps.ref, n, false);
    heat(diffCanvas.current, maps.diff, n, true);
  }, [maps, n]);

  if (!open) {
    return (
      <div className="model-block">
        <p className="small muted">D1 v2: AkitaV2's predicted 3D-genome divergence of 1000 Genomes haplotypes from the GRCh38
          reference, and a pre-registered linear model of it (about 0.9 MB, fetched when opened).</p>
        <button className="btn" onClick={() => setOpen(true)}>Show D1 v2</button>
      </div>
    );
  }
  if (error) return <p className="small" style={{ color: "var(--danger)" }}>D1 v2 could not be read: {error}</p>;
  if (!data || !buf) return <p className="muted small">Loading D1 v2…</p>;

  const w = data.windows[win];
  const single = data.windows.filter((x) => x.figures.ref_test_r2 - x.figures.ref_best_single_r2 < MARGIN_NOTE).map((x) => x.window);
  const runCkks = async () => {
    setBusy(true); setRun(null);
    try {
      const { W, b, x } = blockModel(data.windows, data.people[person]);
      setRun(await encryptedLinear(W, b, x));
    } finally { setBusy(false); }
  };
  const p = data.people[person];

  return (
    <div className="model-block">
      <strong>{data.title}</strong>
      <p className="small">{data.what_it_is}</p>
      <p className="small muted">Pre-registered in <code>{data.preregistration.file}</code> (SHA-256{" "}
        <code>{data.preregistration.sha256.slice(0, 12)}…</code>), frozen before any label was computed. Criterion 1
        (at least six of twelve windows at a test R² of 0.5 or more, above both comparators):{" "}
        <b>{data.criteria.criterion_1_met ? "met" : "not met"}</b>, {data.criteria.qualifying_windows.length} of{" "}
        {data.windows.length}. Criterion 2 (under CKKS within 10<sup>&minus;4</sup> of plaintext, in Python):{" "}
        <b>{data.criteria.ckks_python.max_abs_error <= 1e-4 ? "met" : "not met"}</b>, largest difference{" "}
        {data.criteria.ckks_python.max_abs_error.toExponential(1)} over {data.criteria.ckks_python.individuals} test people.</p>

      <div className="table-scroll">
        <table className="small">
          <caption className="muted">Test R² of the primary label, its comparators and the best single variant, by window</caption>
          <thead><tr><th>Window</th><th>GRCh38</th><th>Model</th><th>Super-population</th><th>Best single variant</th><th>Variants</th><th>Qualifies</th></tr></thead>
          <tbody>
            {data.windows.map((x) => (
              <tr key={x.window}>
                <td>{x.window}</td>
                <td>{x.chr}:{(x.start / 1e6).toFixed(2)}–{(x.end / 1e6).toFixed(2)} Mb</td>
                <td>{x.figures.ref_test_r2.toFixed(3)}</td>
                <td>{x.figures.ref_super_population_r2.toFixed(3)}</td>
                <td>{x.figures.ref_best_single_r2.toFixed(3)}</td>
                <td>{x.variants.length}</td>
                <td>{x.qualifies ? "yes" : "no"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="small muted">In windows {single.join(", ")} one variant explains nearly all of the label: the model's
        gain over the best single variant is under {MARGIN_NOTE}. The label is a prediction, so a few variants that move
        the predicted map dominate it; this does not say the variants move anyone's chromatin.</p>

      <div style={{ display: "flex", gap: 12, flexWrap: "wrap", alignItems: "center", marginTop: 8 }}>
        <label className="small">Window{" "}
          <select value={win} onChange={(e) => setWin(Number(e.target.value))}>
            {data.windows.map((x) => <option key={x.window} value={x.window}>{x.window}: {x.chr}</option>)}
          </select>
        </label>
        <label className="small">Person{" "}
          <select value={who} onChange={(e) => setWho(e.target.value)}>
            {data.people.filter((q) => q.showcase).map((q) => <option key={q.id} value={q.id}>{q.id} ({q.super_population})</option>)}
          </select>
        </label>
        <label className="small">Haplotype{" "}
          <select value={hap} onChange={(e) => setHap(Number(e.target.value))}>
            <option value={0}>first</option><option value={1}>second</option>
          </select>
        </label>
      </div>
      {maps && (
        <>
          <div style={{ display: "flex", gap: 16, flexWrap: "wrap", marginTop: 8 }}>
            <figure style={{ margin: 0 }}>
              <canvas ref={refCanvas} width={n} height={n} role="img" aria-label={`The reference's predicted map, window ${w.window}`}
                      style={{ width: 256, height: 256, imageRendering: "pixelated", border: "1px solid var(--border)" }} />
              <figcaption className="small muted">GRCh38's predicted map, {w.chr}, {data.maps.bin_bp / 1024} kb bins</figcaption>
            </figure>
            <figure style={{ margin: 0 }}>
              <canvas ref={diffCanvas} width={n} height={n} role="img" aria-label={`The haplotype's difference from the reference, window ${w.window}`}
                      style={{ width: 256, height: 256, imageRendering: "pixelated", border: "1px solid var(--border)" }} />
              <figcaption className="small muted">{who}, haplotype {hap + 1}, minus the reference (red more, blue less)</figcaption>
            </figure>
            <Mds ref_={maps.ref} hap={maps.hapMap} n={n} />
          </div>
          <DivergenceSurface3D values={maps.diff} n={n} label={`The difference map of window ${w.window} as a height surface`}
            caption={`${who}'s haplotype ${hap + 1} minus the reference, window ${w.window}, as a height surface: the same values as the 2D map, turnable.`} />
          <p className="small muted">{data.maps.note}</p>
        </>
      )}

      <div style={{ marginTop: 10 }}>
        <label className="small">Person for the encrypted run{" "}
          <select value={person} onChange={(e) => { setPerson(Number(e.target.value)); setRun(null); }}>
            {data.people.map((q, i) => <option key={q.id} value={i}>{q.id} ({q.super_population})</option>)}
          </select>
        </label>{" "}
        <button className="btn" onClick={runCkks} disabled={busy}>{busy ? "Running under CKKS…" : "Run the twelve windows' model under CKKS"}</button>
      </div>
      {run && (
        <div className="table-scroll">
          <table className="small">
            <caption className="muted">{p.id}: the label, the plaintext model and the decrypted CKKS output, by window
              (largest difference {run.maxAbsError.toExponential(1)}, {Math.round(run.fheMs)} ms in this tab)</caption>
            <thead><tr><th>Window</th><th>Label</th><th>Plaintext</th><th>CKKS</th></tr></thead>
            <tbody>
              {data.windows.map((x, r) => (
                <tr key={x.window}><td>{x.window}</td><td>{p.label[r].toFixed(5)}</td>
                  <td>{run.plainLogits[r].toFixed(5)}</td><td>{run.logits[r].toFixed(5)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      )}
      <p className="small muted" style={{ marginTop: 8 }}>{data.model_credit} {data.data_credit}</p>
    </div>
  );
}
