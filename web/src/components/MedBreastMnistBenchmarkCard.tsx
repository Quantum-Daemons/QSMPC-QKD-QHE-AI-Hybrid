// MedMNIST v2's BreastMNIST results beside this page's models, AUC against accuracy (Round 86, batch 24; the owner's
// choice of 2026-12-03, the 2D figures from published, licensed numbers). The published points are Table 3 of Yang et
// al. (2023) as printed (web/public/data/medical/medmnist_v2_breastmnist.json, CC BY 4.0); this page's points are the
// registry's AUCs (and the ResNets' accuracies), with the students' accuracies as their published evaluation samples
// record them (pinned by SHA-256 to the files the registry pins). Same 156-image test split and the same two metrics as
// MedMNIST's evaluator computes them. A reference beside published numbers, not a ranking.
import { useEffect, useId, useState } from "react";
import { CartesianGrid, Legend, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis } from "recharts";
import { numberFormatter } from "../lib/tooltipFormat";
import { ChartReadout, HINT_POINTER, ReadoutTooltip } from "./ChartReadout";
import { MarksHidden } from "./VerificationChart";
import CardExport from "./CardExport";
import Details from "./Details";
import StageBadge from "./StageBadge";
import { modelsFor } from "../lib/config";

interface Row { method: string; AUC: number; ACC: number }
interface Pinned { accuracy: number; graph: string; eval_sample_sha256: string; hf_repo_id: string; hf_revision: string }
interface Benchmark {
  source: { citation: string; doi: string; read_at: string; read: string; licence: string; table: string;
    metrics_code: { repository: string; file: string; commit: string; licence: string; auc: string; acc: string } };
  rows: Row[];
  this_page_accuracy: { note: string; models: Record<string, Pinned> };
}
interface Point { name: string; auc: number; acc: number; kind: string }

const NAMES: Record<string, string> = {
  "medical_fl.resnet18": "this page: ResNet-18 (28)",
  "medical_fl.resnet50": "this page: ResNet-50 (28)",
  "medical_fl.student": "this page: CKKS student (14x14)",
  "medical_fl.square_student": "this page: square student (14x14)",
  "medical_fl.encoder_square_head": "this page: encoder and square head",
};
const f3 = (v: number) => v.toFixed(3);

export default function MedBreastMnistBenchmarkCard() {
  const captionId = useId();
  const [b, setB] = useState<Benchmark | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    fetch(`${import.meta.env.BASE_URL}data/medical/medmnist_v2_breastmnist.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((j: Benchmark) => { if (live) setB(j); })
      .catch((e: unknown) => { if (live) setFailed(String(e)); });
    return () => { live = false; };
  }, []);
  if (failed) {
    return <div className="card" id="med-breastmnist-benchmark" style={{ marginTop: 14 }}><h3>MedMNIST v2&apos;s BreastMNIST results beside this page&apos;s models</h3>
      <p className="small" style={{ color: "var(--danger)" }}>Its figures did not load ({failed}).</p></div>;
  }
  if (!b) return null;
  const specs = modelsFor("medical_fl");
  const ours: Point[] = [];
  for (const key of Object.keys(NAMES)) {
    const a = specs.find((s) => s.key === key)?.achieved as Record<string, unknown> | undefined;
    const acc = typeof a?.accuracy === "number" ? a.accuracy : b.this_page_accuracy.models[key]?.accuracy;
    if (typeof a?.auc === "number" && typeof acc === "number") ours.push({ name: NAMES[key], auc: a.auc, acc, kind: "this page" });
  }
  const published: Point[] = b.rows.map((r) => ({ name: r.method, auc: r.AUC, acc: r.ACC, kind: "published" }));
  const tick = { fill: "var(--muted)", fontSize: 11 };
  const s = b.source;
  const rows = [...published, ...ours].map((p) => ({ model: p.name, from: p.kind === "published" ? `${s.table}` : "this project's record", auc: Number(p.auc.toFixed(6)), accuracy: Number(p.acc.toFixed(6)) }));
  return (
    <div className="card" id="med-breastmnist-benchmark" style={{ marginTop: 14 }}>
      <h3>MedMNIST v2&apos;s BreastMNIST results beside this page&apos;s models <StageBadge kind="offline" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        The {b.rows.length} methods MedMNIST v2 reports for BreastMNIST ({s.table}) beside this page&apos;s five models, all on the official
        test split of 156 images and with the same two metrics as MedMNIST&apos;s evaluator computes them: the area under the ROC curve, and
        accuracy with the benign probability above 0.5 (for two classes, the larger of the two outputs). The ResNets are the same
        architectures at 28 pixels under a different stem and training schedule, so close but not like for like; the students
        and the encoder are other models, the students at 14 pixels. A reference beside published
        numbers, not a ranking.
      </p>
      <ChartReadout hint={HINT_POINTER}>
        <MarksHidden>
          <ResponsiveContainer width="100%" height={280}>
            <ScatterChart accessibilityLayer={false} role="img" aria-describedby={captionId} title="AUC against accuracy for MedMNIST v2's seven BreastMNIST methods and this page's five models" margin={{ top: 10, right: 16, bottom: 28, left: 6 }}>
              <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />
              <XAxis type="number" dataKey="auc" name="AUC" domain={[0.75, 0.95]} ticks={[0.75, 0.8, 0.85, 0.9, 0.95]} tick={tick}
                label={{ value: "AUC (ROC)", position: "insideBottom", offset: -16, fill: "var(--muted)", fontSize: 12 }} />
              <YAxis type="number" dataKey="acc" name="accuracy" domain={[0.65, 0.9]} ticks={[0.65, 0.7, 0.75, 0.8, 0.85, 0.9]} tick={tick}
                label={{ value: "accuracy", angle: -90, position: "insideLeft", offset: 14, fill: "var(--muted)", fontSize: 12 }} />
              <Tooltip content={<ReadoutTooltip />} cursor={{ strokeDasharray: "3 3" }}
                formatter={numberFormatter((v: number, n: string) => [f3(Number(v)), n])}
                labelFormatter={(_l: unknown, payload: readonly { payload?: Point }[]) => {
                  const p = payload?.[0]?.payload;
                  return p ? `${p.name} (${p.kind})` : "";
                }} />
              <Legend verticalAlign="top" height={28} wrapperStyle={{ fontSize: 12 }} />
              <Scatter name="MedMNIST v2 (circle)" data={published} fill="var(--accent)" shape="circle" isAnimationActive={false} />
              <Scatter name="this page (diamond)" data={ours} fill="var(--warn)" shape="diamond" isAnimationActive={false} />
            </ScatterChart>
          </ResponsiveContainer>
        </MarksHidden>
      </ChartReadout>
      <p id={captionId} className="small muted">
        Published: {s.citation}, {s.table}, read at <a href={s.read_at} target="_blank" rel="noreferrer">nature.com</a> on {s.read} ({s.licence}). The
        metrics as MedMNIST&apos;s code computes them: <span className="mono">{s.metrics_code.auc}</span> and <span className="mono">{s.metrics_code.acc}</span>
        {" "}(<a href={s.metrics_code.repository} target="_blank" rel="noreferrer">MedMNIST/MedMNIST</a>, {s.metrics_code.file} at{" "}
        <span className="mono">{s.metrics_code.commit.slice(0, 7)}</span>, {s.metrics_code.licence}). This page&apos;s figures are the registry&apos;s, except the students&apos; accuracy: {b.this_page_accuracy.note}.
      </p>
      <Details summary="The same figures, as a table">
        <div style={{ overflowX: "auto" }}>
          <table className="table small">
            <thead><tr><th scope="col">Model</th><th scope="col">From</th><th scope="col">AUC</th><th scope="col">Accuracy</th></tr></thead>
            <tbody>
              {rows.map((r) => (
                <tr key={`${r.from}-${r.model}`}>
                  <th scope="row" style={{ textAlign: "left", fontWeight: 500 }}>{r.model}</th>
                  <td>{r.from}</td><td>{f3(r.auc)}</td><td>{f3(r.accuracy)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
      </Details>
      <CardExport name="medical_fl-breastmnist-benchmark" label="MedMNIST v2's BreastMNIST results beside this page's models" rows={rows} json={{ benchmark: b, this_page: ours }} />
    </div>
  );
}
