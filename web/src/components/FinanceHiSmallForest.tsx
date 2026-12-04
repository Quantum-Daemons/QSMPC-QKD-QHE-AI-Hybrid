// AMLworld HI-Small's published minority-class F1s beside this page's models, as a forest plot that is also its table
// (Round 86, batch 24; the owner's choice of 2026-12-03, the 2D figures from published, licensed numbers). Two papers
// under CC BY 4.0 (web/public/data/finance/amlworld_hi_small_published.json) and this page's registry figures, each
// group on its own split and protocol, so the rows are grouped by source and never ranked across groups.
import { useEffect, useState } from "react";
import CardExport from "./CardExport";
import StageBadge from "./StageBadge";
import { modelsFor } from "../lib/config";

interface PaperRow { method: string; f1: number; sd: number }
interface Paper { id: string; citation: string; url: string; licence: string; table: string; read: string; protocol: string; note?: string; rows: PaperRow[] }
interface Published { what: string; papers: Paper[] }

/** One row: a mean and a spread, which for a paper is one standard deviation each side and for this page its seeds' range. */
interface Line { group: string; name: string; f1: number; lo: number; hi: number; spread: string }

const X0 = 20, X1 = 85; // the axis, in percent: every figure here lies inside it

function Mark({ line }: { line: Line }) {
  const x = (v: number) => `${((Math.min(Math.max(v, X0), X1) - X0) / (X1 - X0)) * 100}%`;
  return (
    <svg width="100%" height="14" role="img" aria-label={`${line.name}: ${line.f1.toFixed(2)} percent, ${line.spread}`} style={{ display: "block", minWidth: 120 }}>
      <line x1="0" x2="100%" y1="7" y2="7" stroke="var(--border)" strokeWidth="1" />
      <line x1={x(line.lo)} x2={x(line.hi)} y1="7" y2="7" stroke="var(--muted)" strokeWidth="2" />
      <circle cx={x(line.f1)} cy="7" r="4" fill={line.group === "this page" ? "var(--warn)" : "var(--accent)"} />
    </svg>
  );
}

// The booster by its inputs: the QCNN comparison's "Gradient-boosted trees" (test AP 0.270) is another model, on the
// circuit's eight inputs, and the two read as one (the content review of 2026-12-04).
const THIS_PAGE: { key: string; name: string }[] = [
  { key: "finance_aml.gbm", name: "gradient-boosted trees, 114 inputs" },
  { key: "finance_aml.mlp_large", name: "MLP" },
  { key: "finance_aml.gnn_compact", name: "compact GNN" },
  { key: "finance_aml.gnn", name: "Multi-PNA+EU, IBM's code" },
  { key: "finance_aml.gnn_causal", name: "Multi-PNA+EU, causal protocol" },
];

export default function FinanceHiSmallForest() {
  const [p, setP] = useState<Published | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    fetch(`${import.meta.env.BASE_URL}data/finance/amlworld_hi_small_published.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((j: Published) => { if (live) setP(j); })
      .catch((e: unknown) => { if (live) setFailed(String(e)); });
    return () => { live = false; };
  }, []);
  if (failed) {
    return <div className="card" id="finance-hi-small-forest" style={{ marginTop: 14 }}><h3>Published HI-Small F1s beside this page&apos;s models</h3>
      <p className="small" style={{ color: "var(--danger)" }}>Its figures did not load ({failed}).</p></div>;
  }
  if (!p) return null;
  const specs = modelsFor("finance_aml");
  const ours: Line[] = [];
  for (const m of THIS_PAGE) {
    const a = specs.find((s) => s.key === m.key)?.achieved as Record<string, unknown> | undefined;
    if (typeof a?.minority_class_f1 !== "number") continue;
    const f1 = a.minority_class_f1 * 100;
    // A record names its seeds' range itself (the MLP), or lists the seeds (IBM's two models, `seeds[].test_minority_f1`):
    // reading only the first showed IBM's five seeds as "one run" (the content review of 2026-12-04).
    const listed = Array.isArray(a.seeds)
      ? (a.seeds as Record<string, unknown>[]).map((s) => s?.test_minority_f1).filter((v): v is number => typeof v === "number")
      : [];
    const lo0 = typeof a.min_of_seeds_minority_f1 === "number" ? a.min_of_seeds_minority_f1 : listed.length > 1 ? Math.min(...listed) : null;
    const hi0 = typeof a.max_of_seeds_minority_f1 === "number" ? a.max_of_seeds_minority_f1 : listed.length > 1 ? Math.max(...listed) : null;
    const seeded = lo0 != null && hi0 != null;
    ours.push({ group: "this page", name: m.name, f1, lo: seeded ? lo0 * 100 : f1, hi: seeded ? hi0 * 100 : f1,
                spread: seeded ? `seeds ${(lo0 * 100).toFixed(2)} to ${(hi0 * 100).toFixed(2)}` : "one run" });
  }
  const groups: { title: string; detail: string; lines: Line[] }[] = [
    ...p.papers.map((paper) => ({
      title: `${paper.citation} (${paper.licence})`,
      detail: `${paper.table}; ${paper.protocol}.`,
      lines: paper.rows.map((r) => ({ group: paper.id, name: r.method, f1: r.f1, lo: r.f1 - r.sd, hi: r.f1 + r.sd, spread: `plus or minus ${r.sd.toFixed(2)}` })),
    })),
    { title: "This page's models", detail: "the registry's recorded figures on this project's held-out window, the last 30 percent of the transactions in time order; a range is over the model's seeds.", lines: ours },
  ];
  const rows = groups.flatMap((g) => g.lines.map((l) => ({ group: g.title, model: l.name, minority_f1_percent: Number(l.f1.toFixed(2)), spread: l.spread })));
  return (
    <div className="card" id="finance-hi-small-forest" style={{ marginTop: 14 }}>
      <h3>Published HI-Small F1s beside this page&apos;s models <StageBadge kind="offline" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        Minority-class F1 on AMLworld HI-Small as two papers print it, beside this page&apos;s recorded figures. Each group has its own split
        and protocol, so the rows are read within a group and not ranked across groups: the second paper re-runs Multi-GNN at 49.28 under its
        split, where the first reports Multi-PNA+EU at 68.16 under its own. The dot is the mean, the bar one standard deviation each side for
        a paper and the seeds&apos; range for this page, on an axis from {X0} to {X1} percent.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="table small">
          <thead><tr><th scope="col">Model</th><th scope="col">F1 (%)</th><th scope="col" style={{ minWidth: 140 }}>{X0} to {X1} percent</th></tr></thead>
          {groups.map((g) => (
            <tbody key={g.title}>
              <tr><th scope="rowgroup" colSpan={3} style={{ textAlign: "left" }}>{g.title}<div className="muted small" style={{ fontWeight: 400 }}>{g.detail}</div></th></tr>
              {g.lines.map((l) => (
                <tr key={`${g.title}-${l.name}`}>
                  <th scope="row" style={{ textAlign: "left", fontWeight: 500 }}>{l.name}</th>
                  <td>{l.f1.toFixed(2)} <span className="muted">({l.spread})</span></td>
                  <td><Mark line={l} /></td>
                </tr>
              ))}
            </tbody>
          ))}
        </table>
      </div>
      <p className="small muted" style={{ marginBottom: 0 }}>
        Sources: {p.papers.map((paper, i) => <span key={paper.id}>{i ? "; " : ""}<a href={paper.url} target="_blank" rel="noreferrer">{paper.url.replace(/^https:\/\//, "")}</a>, read {paper.read}</span>)}.
        {" "}{p.papers[0].note ? `The first paper's note: ${p.papers[0].note}.` : ""}
      </p>
      <CardExport name="finance_aml-hi-small-forest" label="the published HI-Small F1s beside this page's models" rows={rows} json={{ published: p, this_page: ours }} />
    </div>
  );
}
