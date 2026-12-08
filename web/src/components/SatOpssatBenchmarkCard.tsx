// The OPS-SAT-AD paper's thirty detectors beside this page's models, AUC PR against F1 (Round 86, batch 24; the owner's
// choice of 2026-12-03, the 2D figures from published, licensed numbers). The published points are Table 3 of Ruszczak
// et al. (2025) as printed, read from web/public/data/satellite/opssat_ad_benchmark.json; this page's points are the
// registry's recorded figures for its tree model and its CKKS student and the QCNN record's seed-0 figures. Same split,
// same AUC PR (scikit-learn's average precision, as the paper's code computes it); the F1s are at different thresholds.
// A reference beside published numbers, not a ranking.
import { useEffect, useId, useState } from "react";
import { CartesianGrid, Legend, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { numberFormatter } from "../lib/tooltipFormat";
import { ChartReadout, HINT_POINTER, ReadoutTooltip } from "./ChartReadout";
import { MarksHidden } from "./VerificationChart";
import CardExport from "./CardExport";
import Details from "./Details";
import StageBadge from "./StageBadge";
import { modelsFor } from "../lib/config";

interface Row { model: string; supervised: boolean; AUCPR: number; AUCROC: number; Accuracy: number; F1: number; Precision: number | null; Recall: number; MCC: number }
interface Benchmark {
  what: string;
  source: { citation: string; doi: string; read_at: string; read: string; licence: string; licence_url: string; table: string; correction: string;
    metrics_code: { repository: string; file: string; commit: string; licence: string; auc_pr: string; f1: string } };
  rows: Row[];
}
interface QcnnRecord { figures: { qcnn_seed0: { average_precision: number; minority_f1: number }; test_rows: number } }

interface Point { name: string; aucpr: number; f1: number; kind: string }

const f3 = (v: number) => v.toFixed(3);

export default function SatOpssatBenchmarkCard() {
  const captionId = useId();
  const [b, setB] = useState<Benchmark | null>(null);
  const [q, setQ] = useState<QcnnRecord | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    const get = (path: string) => fetch(`${import.meta.env.BASE_URL}${path}`).then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))));
    Promise.all([get("data/satellite/opssat_ad_benchmark.json"), get("data/satellite/satellite_qcnn_opssat.json")])
      .then(([bench, qcnn]) => { if (live) { setB(bench as Benchmark); setQ(qcnn as QcnnRecord); } })
      .catch((e: unknown) => { if (live) setFailed(String(e)); });
    return () => { live = false; };
  }, []);
  if (failed) {
    return <div className="card" id="sat-opssat-benchmark" style={{ marginTop: 14 }}><h3>The OPS-SAT-AD benchmark&apos;s detectors beside this page&apos;s models</h3>
      <p className="small" style={{ color: "var(--danger)" }}>Its figures did not load ({failed}).</p></div>;
  }
  if (!b || !q) return null;
  const specs = modelsFor("satellite_comms");
  const achieved = (key: string) => specs.find((m) => m.key === key)?.achieved as Record<string, unknown> | undefined;
  const teacher = achieved("satellite_comms.opssat");
  const student = achieved("satellite_comms.opssat_student");
  const ours: Point[] = [];
  if (typeof teacher?.auc_pr === "number" && typeof teacher?.f1 === "number") ours.push({ name: "this page: OPS-SAT detector, gradient-boosted trees", aucpr: teacher.auc_pr, f1: teacher.f1, kind: "this page" });
  if (typeof student?.auc_pr === "number" && typeof student?.student_metric === "number") ours.push({ name: "this page: OPS-SAT student, under CKKS", aucpr: student.auc_pr, f1: student.student_metric, kind: "this page" });
  ours.push({ name: "this page: QCNN (seed 0)", aucpr: q.figures.qcnn_seed0.average_precision, f1: q.figures.qcnn_seed0.minority_f1, kind: "this page" });
  const sup: Point[] = b.rows.filter((r) => r.supervised).map((r) => ({ name: r.model, aucpr: r.AUCPR, f1: r.F1, kind: "published, supervised" }));
  const unsup: Point[] = b.rows.filter((r) => !r.supervised).map((r) => ({ name: r.model, aucpr: r.AUCPR, f1: r.F1, kind: "published, unsupervised" }));
  const tick = { fill: "var(--muted)", fontSize: 11 };
  const s = b.source;
  const rows = [...b.rows.map((r) => ({ detector: r.model, source: `${s.table}, ${r.supervised ? "supervised" : "unsupervised"}`, auc_pr: r.AUCPR, f1: r.F1 })),
    ...ours.map((p) => ({ detector: p.name, source: "this project's record", auc_pr: Number(p.aucpr.toFixed(6)), f1: Number(p.f1.toFixed(6)) }))];
  return (
    <div className="card" id="sat-opssat-benchmark" style={{ marginTop: 14 }}>
      <h3>The OPS-SAT-AD benchmark&apos;s detectors beside this page&apos;s models <StageBadge kind="offline" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        The {b.rows.length} detectors of the dataset&apos;s own paper ({s.table}: each one model for all channels, {b.rows.filter((r) => r.supervised).length} supervised
        and {b.rows.filter((r) => !r.supervised).length} unsupervised) on its own test split of {q.figures.test_rows} segments, as printed, beside the
        figures this project recorded for this page&apos;s models on the same split. AUC PR is the same computation on both sides (scikit-learn&apos;s
        average precision, as the paper&apos;s code computes it); F1 is the anomaly class&apos;s, but at different thresholds (each published
        detector&apos;s own predictions, this page&apos;s recorded rules), so the vertical axis is the less comparable one. A reference beside
        published numbers, not a ranking.
      </p>
      <ChartReadout hint={HINT_POINTER}>
        <MarksHidden>
          <ResponsiveContainer width="100%" height={300}>
            <ScatterChart accessibilityLayer={false} role="img" aria-describedby={captionId} title="AUC PR against F1 for the OPS-SAT-AD paper's thirty detectors and this page's three models" margin={{ top: 10, right: 16, bottom: 28, left: 6 }}>
              <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
              <XAxis type="number" dataKey="aucpr" name="AUC PR" domain={[0.2, 1]} ticks={[0.2, 0.4, 0.6, 0.8, 1]} tick={tick}
                label={{ value: "AUC PR (average precision)", position: "insideBottom", offset: -16, fill: "var(--muted)", fontSize: 12 }} />
              <YAxis type="number" dataKey="f1" name="F1" domain={[0, 1]} ticks={[0, 0.2, 0.4, 0.6, 0.8, 1]} tick={tick}
                label={{ value: "F1, anomaly class", angle: -90, position: "insideLeft", offset: 14, fill: "var(--muted)", fontSize: 12 }} />
              <Tooltip content={<ReadoutTooltip />} cursor={{ strokeDasharray: "3 3" }}
                formatter={numberFormatter((v: number, n: string) => [f3(Number(v)), n])}
                labelFormatter={(_l: unknown, payload: readonly { payload?: Point }[]) => {
                  const p = payload?.[0]?.payload;
                  return p ? `${p.name} (${p.kind})` : "";
                }} />
              <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 12 }} />
              <Scatter name="published, supervised (circle)" data={sup} fill="var(--accent)" shape="circle" isAnimationActive={false} />
              <Scatter name="published, unsupervised (triangle)" data={unsup} fill="var(--muted)" shape="triangle" isAnimationActive={false} />
              <Scatter name="this page (diamond)" data={ours} fill="var(--warn)" shape="diamond" isAnimationActive={false} />
            </ScatterChart>
          </ResponsiveContainer>
        </MarksHidden>
      </ChartReadout>
      <p id={captionId} className="small muted">
        Published: {s.citation}, {s.table}, read at <a href={s.read_at} target="_blank" rel="noreferrer">PubMed Central</a> on {s.read} ({s.licence});
        {" "}{s.correction}. Their metrics as the paper&apos;s code computes them: <span className="mono">{s.metrics_code.auc_pr}</span> and{" "}
        <span className="mono">{s.metrics_code.f1}</span> (<a href={s.metrics_code.repository} target="_blank" rel="noreferrer">kplabs-pl/OPS-SAT-AD</a>,
        {" "}{s.metrics_code.file} at <span className="mono">{s.metrics_code.commit.slice(0, 7)}</span>, {s.metrics_code.licence}). This page&apos;s figures are the
        registry&apos;s and the QCNN record&apos;s, recorded offline, not run in this tab. A later paper reports more on the same
        split by other metrics, OpsSatNet (Sensors 26(19):6126, 2026-09-27, CC BY 4.0) at F1 0.960 &plusmn; 0.009 over five runs and a
        plain CNN on the raw signal at AUC-ROC 0.995, but no AUC PR, so neither is drawn here.
      </p>
      <Details summary="The same figures, as a table">
        <div style={{ overflowX: "auto" }}>
          <table className="table small">
            <thead><tr><th scope="col">Detector</th><th scope="col">From</th><th scope="col">AUC PR</th><th scope="col">F1</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={`${r.source}-${r.detector}`}>
                  <th scope="row" style={{ textAlign: "left", fontWeight: 500 }}>{r.detector}</th>
                  <td>{r.source}</td><td>{f3(r.auc_pr)}</td><td>{f3(r.f1)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Details>
      <CardExport name="satellite_comms-opssat-benchmark" label="the OPS-SAT-AD benchmark beside this page's models" rows={rows} json={{ benchmark: b, this_page: ours }} />
    </div>
  );
}
