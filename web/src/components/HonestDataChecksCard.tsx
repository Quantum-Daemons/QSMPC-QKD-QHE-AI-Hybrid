// Batch 41's three checks on honest data (Round 86; the owner's choice of 2026-12-10 to show them on one card). Each was
// pre-registered and frozen before it ran: references/telecom-qkd-honest-false-alarms-preregistration.md (P1),
// references/telecom-qkd-detector-qber-shift-preregistration.md (P2) and
// references/telecom-nidd-pq-tls-flows-preregistration.md (P4). scripts/export_outside_data_cards.py writes the file this
// reads from their records, and every figure below is read from it.
import { useEffect, useState } from "react";
import CardExport from "./CardExport";
import StageBadge from "./StageBadge";

type KN = [number, number];
interface Light {
  alarms: KN; raises: boolean; restored: boolean | null;
  recalibrated: KN; recalibrated_interval_contains_nominal: boolean; recalibrated_p_above_held_out: number | null;
}
interface Credit { dataset: string; licence: string; licence_url: string; download: string; citation: string }
interface Honest {
  false_alarms: {
    preregistration: string; record: string; nominal_rate: number; level_per_test: number;
    held_out: Record<"A" | "B0" | "B50", KN>; transients: Record<string, KN>; transients_raise: boolean;
    classical_light: Record<"B0" | "B50", Record<string, Light>>; decision: { H1: string; H2: string };
  };
  qber_shift: {
    preregistration: string; record: string; rows_per_level: number; levels: number[];
    read_as_normal: { forest: number[]; student: number[] }; levels_read_as_attack: { forest: number; student: number };
    decision: { forest: string; student: string };
  };
  pq_tls: {
    preregistration: string; record: string; groups: Record<"A" | "B" | "C", string>; sessions_per_group: number;
    read_as_benign: Record<string, number[]>; client_bytes_median: Record<"A" | "B" | "C", number>; flow_tool: string;
    decision: string;
  };
  attribution: Record<string, Credit>;
}

const n0 = (v: number) => Math.round(v).toLocaleString("en-US");
const of = ([k, n]: KN) => `${n0(k)} of ${n0(n)}`;
const pct0 = (v: number) => `${(100 * v).toFixed(0)}%`;
const either = (xs: number[]) => (xs.length === 1 ? n0(xs[0]) : `${n0(Math.min(...xs))} or ${n0(Math.max(...xs))}`);
const list = (xs: string[]) => (xs.length < 2 ? xs.join("") : `${xs.slice(0, -1).join(", ")} and ${xs[xs.length - 1]}`);
const dbm = (key: string) => key.replace(/dbm$/, "");
const WORDS = ["no", "one", "two", "three", "four", "five", "six", "seven", "eight", "nine", "ten"];
const word = (n: number) => WORDS[n] ?? n0(n);
const Word = (n: number) => { const w = word(n); return w.charAt(0).toUpperCase() + w.slice(1); };

export default function HonestDataChecksCard() {
  const [d, setD] = useState<Honest | null>(null);
  useEffect(() => {
    let live = true;
    fetch(`${import.meta.env.BASE_URL}data/telecom/honest_data_checks.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then((j: Honest | null) => { if (live && j?.false_alarms && j?.qber_shift && j?.pq_tls) setD(j); })
      .catch(() => undefined);
    return () => { live = false; };
  }, []);
  if (!d) return null;
  const f = d.false_alarms, q = d.qber_shift, t = d.pq_tls;
  const transients = Object.values(f.transients);
  const tk = transients.map(([k]) => k), tn = transients[0]?.[1] ?? 0;
  const raising = (fam: "B0" | "B50") => Object.entries(f.classical_light[fam]).filter(([, v]) => v.raises).map(([c]) => dbm(c));
  const lights = [...Object.values(f.classical_light.B0), ...Object.values(f.classical_light.B50)];
  const worst = lights.reduce((a, b) => (b.alarms[0] / b.alarms[1] > a.alarms[0] / a.alarms[1] ? b : a));
  const allRestored = lights.filter((x) => x.raises).every((x) => x.restored === true);
  // A restoration the rule accepts while the recalibrated rate's 95% interval still excludes the nominal rate.
  const narrow = (["B0", "B50"] as const).flatMap((fam) => Object.entries(f.classical_light[fam])
    .filter(([, v]) => v.raises && v.restored === true && !v.recalibrated_interval_contains_nominal)
    .map(([c, v]) => `at ${dbm(c)} dBm ${fam === "B0" ? "with no added fibre" : "with 50 km"} the recalibrated monitor still ` +
      `alarms on ${of(v.recalibrated)} rows, a rate whose 95% interval excludes the nominal ${pct0(f.nominal_rate)}` +
      (v.recalibrated_p_above_held_out === null ? "" : ` (p = ${v.recalibrated_p_above_held_out.toFixed(4)} against the held-out ` +
        `rate, above the per-test level of ${f.level_per_test.toFixed(4)})`)));
  const levels = q.levels;
  const benignAll = Object.values(t.read_as_benign).every((xs) => xs.every((x) => x === t.sessions_per_group));
  const total = Object.keys(t.groups).length * t.sessions_per_group;
  const models = Object.keys(t.read_as_benign).length;
  const bytes = t.client_bytes_median;
  const rows = [
    { check: "A QBER monitor on IrelandQCI's honest rows",
      found: `on the held-out half of each calibration condition, ${of(f.held_out.A)}, ${of(f.held_out.B0)} and ` +
        `${of(f.held_out.B50)} rows alarm (nominal ${pct0(f.nominal_rate)}). ${Word(transients.length)} kinds of attenuation ` +
        `transient: ${n0(Math.min(...tk))} to ${n0(Math.max(...tk))} of ${n0(tn)}, ` +
        `${f.transients_raise ? "some" : "none"} significantly above the held-out rate. Classical light injected into the fibre raises it at ` +
        `${list(raising("B0"))} dBm with no added fibre and ${list(raising("B50"))} dBm with 50 km (up to ${of(worst.alarms)}); ` +
        `${allRestored ? "recalibrating on the new condition's own rows restores every one under the pre-registered rule" : "recalibrating does not restore every one"}` +
        `${allRestored && narrow.length ? `, though ${narrow.join(", and ")}` : ""}`,
      decision: f.decision.H1 === "holds" && f.decision.H2 === "holds"
        ? "a shift raises false alarms and recalibrating restores the rate: both pre-registered claims hold"
        : "the pre-registered claims do not both hold" },
    { check: "The page's QKD-attack detector, only its QBER input at honest commercial levels",
      found: `at ${word(levels.length)} honest levels from ${levels[0].toFixed(4)} to ${levels[levels.length - 1].toFixed(4)} ` +
        `(each the median QBER of one IrelandQCI file's rows with a key), the random forest reads ` +
        `${either(q.read_as_normal.forest)} and its CKKS student ${either(q.read_as_normal.student)} of ` +
        `${n0(q.rows_per_level)} rows as normal; the other six inputs are synthetic`,
      decision: q.decision.forest === "fails" && q.decision.student === "fails" &&
        q.levels_read_as_attack.forest === 0 && q.levels_read_as_attack.student === 0
        ? "neither model reads an honest level as an attack" : "a model reads an honest level as an attack" },
    { check: `The page's ${word(models)} 5G-NIDD models on benign TLS 1.3 flows`,
      found: `${list(Object.values(t.groups))}: ${n0(t.sessions_per_group)} sessions each. The client sends a median of ` +
        `${n0(bytes.A)}, ${n0(bytes.B)} and ${n0(bytes.C)} bytes, and ` +
        `${benignAll ? `every model reads all ${n0(total)} flows as Benign` : "the models' readings differ"}`,
      decision: t.decision === "fails" ? "no group's Benign rate differs" : "a group's Benign rate differs" },
  ];
  const credits = Object.values(d.attribution);
  return (
    <div className="card" id="telecom-honest-data" style={{ marginTop: 14 }}>
      <h3>Three checks on honest data <StageBadge kind="offline" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        On honest data every alarm is a false alarm, so these figures say how often a detector would stop a working link,
        not how well it catches attacks. Each check was pre-registered and frozen before it ran.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="table small">
          <thead><tr><th>Check</th><th>What it found</th><th>Decided</th></tr></thead>
          <tbody>
            {rows.map((r) => <tr key={r.check}><td>{r.check}</td><td>{r.found}</td><td>{r.decision}</td></tr>)}
          </tbody>
        </table>
      </div>
      <p className="muted small" style={{ marginTop: 6 }}>
        Pre-registered (<code>{f.preregistration}</code>, <code>{q.preregistration}</code>, <code>{t.preregistration}</code>);
        records <code>{f.record}</code>, <code>{q.record}</code> and <code>{t.record}</code>. The TLS flows are loopback
        sessions inside one local container, not 5G traffic: only the difference between the key exchanges is the subject.
        Flow features by {t.flow_tool}, run in that container; no capture or flow row is shipped.
      </p>
      <p className="muted small" style={{ marginTop: 4 }}>
        Data: {credits.map((x, i) => (
          <span key={x.dataset}>{i ? "; " : null}{x.citation} (<a href={x.licence_url} target="_blank" rel="noreferrer">{x.licence}</a>)</span>
        ))}. Figures only: no row of any file is shipped.
      </p>
      <CardExport name="telecom_ids-honest-data-checks" label="the three checks on honest data" rows={rows} json={d} />
    </div>
  );
}
