// The encrypted decision's error against its plaintext margin, row by row (Round 86, batch 24; the owner's choice of
// 2026-12-03, the first of the four 2D figures). It reads the same points as the encrypted-agreement figure it sits
// under: for a two-class model each point is the decision logit (class 1 minus class 0), encrypted and in plaintext
// (`scoreKind: "logit"`), so the plaintext margin is |plain| and the encryption's error in the decision is |enc - plain|.
// The decision flips exactly when the error reaches the margin with the opposite sign, so a point below the line y = x
// is a row whose decision the encryption could not have changed, and its height below the line is the room left.
// The points are drawn on a canvas, as the agreement figure's are: finance hands over 8,192 rows.
import { useId, useMemo } from "react";
import { CartesianGrid, Customized, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, XAxis, YAxis } from "recharts";
import { CanvasMarks, type MarkSeries } from "./CanvasMarks";
import { ChartReadout, HINT_POINTER } from "./ChartReadout";
import type { EncryptedAgreementPlot } from "./VerificationChart";

/** The smallest error the log axis shows: an exact match (error 0) is drawn on this floor, and the caption counts them. */
const FLOOR = 1e-12;
const MARK_GREEN = "#3fb68b";
const MARK_RED = "#ff6b6b";
const AXIS = { fontSize: 10, fill: "#8a94a6" };
const GRID = "#2a3040";
const NO_POINTS: never[] = [];

export interface MarginPoint { margin: number; error: number; flipped: boolean }

/** The rows of a two-class (decision-logit) figure with a plaintext margin above zero; null for any other figure. */
export function errorMarginPoints(plot: EncryptedAgreementPlot): MarginPoint[] | null {
  if (plot.scoreKind !== "logit") return null;
  const out: MarginPoint[] = [];
  for (const p of plot.points) {
    if (!Number.isFinite(p.enc) || !Number.isFinite(p.plain) || p.plain === 0) continue; // a tie carries no decision
    out.push({ margin: Math.abs(p.plain), error: Math.abs(p.enc - p.plain), flipped: Math.sign(p.enc) !== Math.sign(p.plain) });
  }
  return out;
}

function decades(lo: number, hi: number): number[] {
  const out: number[] = [];
  for (let e = Math.floor(Math.log10(lo)); e <= Math.ceil(Math.log10(hi)); e++) out.push(10 ** e);
  return out.length > 1 ? out : [10 ** (Math.floor(Math.log10(lo)) - 1), 10 ** Math.ceil(Math.log10(hi))];
}

export default function ErrorMarginChart({ plot }: { plot: EncryptedAgreementPlot }) {
  const captionId = useId();
  const pts = useMemo(() => errorMarginPoints(plot), [plot]);
  const marks = useMemo<MarkSeries[]>(() => {
    if (!pts) return [];
    const kept = pts.filter((p) => !p.flipped).map((p) => ({ x: p.margin, y: Math.max(p.error, FLOOR) }));
    const flips = pts.filter((p) => p.flipped).map((p) => ({ x: p.margin, y: Math.max(p.error, FLOOR) }));
    return [{ name: "decision kept (circle)", fill: MARK_GREEN, shape: "circle", points: kept },
            ...(flips.length ? [{ name: "decision flipped (cross)", fill: MARK_RED, shape: "cross" as const, points: flips }] : [])];
  }, [pts]);
  if (!pts || pts.length === 0) return null;
  let exact = 0, flipped = 0, worstRatio = 0, lo = Infinity, hi = 0;
  // Loops, not spreads: finance hands over 8,192 rows.
  for (const p of pts) {
    if (p.error === 0) exact++;
    if (p.flipped) flipped++;
    worstRatio = Math.max(worstRatio, p.error / p.margin);
    lo = Math.min(lo, p.margin, Math.max(p.error, FLOOR));
    hi = Math.max(hi, p.margin, p.error);
  }
  const ticks = decades(lo, hi);
  const domain: [number, number] = [ticks[0], ticks[ticks.length - 1]];
  const fmt = (v: number) => v.toExponential(0);
  return (
    <figure style={{ margin: "10px 0 0" }}>
      <ChartReadout hint={HINT_POINTER}>
        <ResponsiveContainer width="100%" height={260}>
          <ScatterChart role="img" title="Each row's error in the encrypted decision against its plaintext margin, with the line where a decision would flip"
                        aria-describedby={captionId} margin={{ top: 6, right: 10, bottom: 14, left: 4 }}>
            <CartesianGrid stroke={GRID} strokeDasharray="2 4" />
            <XAxis type="number" dataKey="x" name="plaintext margin" scale="log" domain={domain} ticks={ticks} tickFormatter={fmt} tick={AXIS} allowDataOverflow
                   label={{ value: "plaintext margin, |decision logit|", position: "insideBottom", offset: -10, fill: "#8a94a6", fontSize: 12 }} />
            <YAxis type="number" dataKey="y" name="error in the decision" scale="log" domain={domain} ticks={ticks} tickFormatter={fmt} tick={AXIS} width={60} allowDataOverflow
                   label={{ value: "|encrypted - plaintext|", angle: -90, position: "insideLeft", offset: 12, fill: "#8a94a6", fontSize: 12 }} />
            <ReferenceLine segment={[{ x: domain[0], y: domain[0] }, { x: domain[1], y: domain[1] }]} stroke={MARK_RED} strokeDasharray="4 3" ifOverflow="hidden" />
            <Scatter name="decision kept (circle)" data={NO_POINTS} fill={MARK_GREEN} shape="circle" isAnimationActive={false} />
            <Customized component={<CanvasMarks series={marks} xName="plaintext margin" yName="error in the decision" format={(v: number) => v.toExponential(3)} />} />
          </ScatterChart>
        </ResponsiveContainer>
      </ChartReadout>
      <figcaption id={captionId} className="small muted" style={{ marginTop: 4 }}>
        The same {pts.length.toLocaleString("en-US")} rows, each at its plaintext margin (the distance of its decision logit from zero) against its
        error under encryption, both on log axes. A row on or above the dashed line y = x could have flipped, and{" "}
        {flipped === 0 ? "none is there" : `${flipped.toLocaleString("en-US")} did (crosses)`}; the largest error is{" "}
        {worstRatio === 0 ? "0" : worstRatio.toExponential(1)} of its row&apos;s margin.
        {exact > 0 ? ` ${exact.toLocaleString("en-US")} rows matched exactly and are drawn at ${FLOOR.toExponential(0)}.` : ""}
        {(plot.undecidableRows ?? 0) > 0 ? " Rows the plaintext model ties are left out: they carry no decision." : ""}
      </figcaption>
    </figure>
  );
}
