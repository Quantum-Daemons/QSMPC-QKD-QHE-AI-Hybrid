// QSDC models not on this page's QSDC figure (Round 86, batch 42; the owner's choice of 2026-12-10: QSDC extensions A, B
// and C, each pre-registered and frozen, computation only, in a table that shares no axis with the page's figures). Each
// rests on a security model or formula the figure does not use, so the figure gains no line and no point. Pre-registered in
// references/satellite-qsdc-zaunders-preregistration.md, references/satellite-qsdc-zhang2022-preregistration.md and
// references/satellite-qsdc-qmf-frames-preregistration.md, whose "On the page" sections fix the table's title and each
// row's label; scripts/export_outside_data_cards.py reads those and the three records into the file this card reads, and
// every figure below comes from it.
import { useEffect, useState } from "react";
import CardExport from "./CardExport";
import StageBadge from "./StageBadge";

interface Credit { dataset: string; licence: string; licence_url: string; download: string; citation: string }
interface SeriesSummary { frames: number; sent: number; decoded: number; delivered_bits: number; stopped_at: number | null }
interface Fixed { label: string; preregistration: string; record: string; checks_passed: number; checks: number }
interface QsdcModels {
  title: string;
  squeezed_light: Fixed & {
    highest_measured_loss_db: number; capacity_at_highest_loss: number[]; squeezing_db: number[]; stated_capacity: number;
    stated_capacity_sd: number; block_from_stated_repetition: number; stated_block: number; stated_repetition: number;
    repetition_from_stated_capacity: number; repetition_difference: number; gate: { excess_noise: number; passed: boolean }[];
  };
  two_way_eq10: Fixed & {
    table2_ratio_range: [number, number]; table2_within_rounding: number; table2_points: number;
    table2_outside_rounding_db: number[]; zero_capacity_loss_db: number; stated_tolerance_db: number;
    table1: { loss_db: number; stated_bps: number; bound_bps: number }[]; page_eq8_bracket_at_15_8_db: number;
    eq10_bound_at_15_8_db_bps: number;
  };
  qmf_frames: Fixed & { frame_bits: number; series: Record<"flat" | "worse" | "better", SeriesSummary> };
  attribution: Record<string, Credit>;
}

const n0 = (v: number) => Math.round(v).toLocaleString("en-US");
const sci = (v: number) => v.toExponential(2);
const pct0 = (v: number) => `${(100 * v).toFixed(0)}%`;
const pct1 = (v: number) => `${(100 * Math.abs(v)).toFixed(1)}%`;
const rate = (bps: number) => (bps >= 1000 ? `${(bps / 1000).toFixed(1)} kbps` : `${bps < 10 ? bps.toFixed(2) : bps.toFixed(1)} bps`);
const both = (xs: string[]) => xs.join(" and ");
const passing = (m: Fixed) => (m.checks_passed === m.checks
  ? `All ${m.checks} pre-registered checks pass.`
  : `${m.checks_passed} of ${m.checks} pre-registered checks pass.`);

export default function SatQsdcModelsCard() {
  const [d, setD] = useState<QsdcModels | null>(null);
  useEffect(() => {
    let live = true;
    fetch(`${import.meta.env.BASE_URL}data/satellite/qsdc_models.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then((j: QsdcModels | null) => { if (live && j?.title && j.squeezed_light && j.two_way_eq10 && j.qmf_frames) setD(j); })
      .catch(() => undefined);
    return () => { live = false; };
  }, []);
  if (!d) return null;
  const a = d.squeezed_light, b = d.two_way_eq10, c = d.qmf_frames;
  const [r0, r1] = b.table2_ratio_range;
  const [t6, t15] = b.table1;
  const { flat, worse, better } = c.series;
  const refused = a.gate.filter((g) => !g.passed).map((g) => pct0(g.excess_noise));
  const missed = a.gate.filter((g) => g.passed && g.excess_noise > 0).map((g) => pct0(g.excess_noise));
  const outside = b.table2_outside_rounding_db.map((x) => `${x} dB`);
  const rows = [
    { model: "Squeezed-light direct communication (Zaunders et al. 2026)", label: a.label,
      here: `At ${a.highest_measured_loss_db} dB: ${both(a.capacity_at_highest_loss.map(sci))} bits per use for ` +
        `${both(a.squeezing_db.map(String))} dB of squeezing, within the stated ${sci(a.stated_capacity)} ± ` +
        `${sci(a.stated_capacity_sd)}. The block for the stated repetition, ${n0(a.block_from_stated_repetition)}, is the ` +
        `stated one; the repetition from the stated capacity is ${n0(a.repetition_from_stated_capacity)}, ` +
        `${pct1(a.repetition_difference)} below the stated ${n0(a.stated_repetition)}, kept as a known difference. The ` +
        `shot-noise gate refuses ${both(refused)} excess noise${missed.length ? ` and misses ${both(missed)}` : ""}. No value ` +
        `above ${a.highest_measured_loss_db} dB, and none in bits per second or for latency: the paper states no bit rate ` +
        `and measures no latency. ${passing(a)}` },
    { model: "Two-way QSDC, Eq. 10 (Zhang et al. 2022)", label: b.label,
      here: `Table 2 comes out at ${r0.toFixed(3)} to ${r1.toFixed(3)} times the printed values; ` +
        `${b.table2_within_rounding} of ${b.table2_points} points fall within the printed rounding, the ` +
        `${outside.length === 1 ? "one" : "ones"} at ${both(outside)} outside, as was known before registration. The ` +
        `capacity reaches zero at ${b.zero_capacity_loss_db.toFixed(2)} dB (stated: ${b.stated_tolerance_db} dB). The ` +
        `stated ${rate(t6.stated_bps)} and ${rate(t15.stated_bps)} sit under bounds of ${rate(t6.bound_bps)} and ` +
        `${rate(t15.bound_bps)}. At ${t15.loss_db} dB the page's formula (Qi et al. 2019, Eq. 8) has a bracket of ` +
        `${b.page_eq8_bracket_at_15_8_db.toFixed(2)}, so it gives no capacity there, where Eq. 10 allows ` +
        `${rate(b.eq10_bound_at_15_8_db_bps)}; the two are never drawn on one set of axes. ${passing(b)}` },
    { model: "Quantum-memory-free frames and key pool (Zhang et al. 2022)", label: c.label,
      here: `${n0(c.frame_bits)}-bit frames. Flat at 6 dB: ${flat.decoded} of ${flat.sent} frames decode and ` +
        `${n0(flat.delivered_bits)} message bits arrive. Worse, from 6 to 18 dB: ${worse.decoded} of ${worse.sent} decode, ` +
        `${n0(worse.delivered_bits)} message bits arrive and the closed form stops the series at frame ${worse.stopped_at}. ` +
        `Better, from 18 to 6 dB: ${better.stopped_at === 0 ? "stopped at frame 0, where the scheme cannot run, so it never " +
          "starts and the check that frame 0 prepares fails" : `${better.decoded} of ${better.sent} decode`}. ${passing(c)}` },
  ];
  const credits = Object.values(d.attribution);
  return (
    <div className="card" id="satellite-qsdc-models" style={{ marginTop: 14 }}>
      <h3>{d.title} <StageBadge kind="simulated" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        This page&apos;s QSDC figure, &ldquo;QSDC secrecy capacity against downlink range (model)&rdquo; in the Downlink
        tab of a run, draws Qi et al. 2019&apos;s two-way formula (Eq. 8). Each model below rests on a security model or a
        formula that figure does not use, so none is drawn on its axes. The figures are this project&apos;s code run on
        each paper&apos;s stated equations and values.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="table small">
          <thead><tr><th>Model</th><th>Labelled, as pre-registered</th><th>What this project&apos;s code gives</th></tr></thead>
          <tbody>
            {rows.map((r) => <tr key={r.model}><td>{r.model}</td><td>{r.label}</td><td>{r.here}</td></tr>)}
          </tbody>
        </table>
      </div>
      <p className="muted small" style={{ marginTop: 6 }}>
        Pre-registered and frozen before each ran (<code>{a.preregistration}</code>, <code>{b.preregistration}</code>,{" "}
        <code>{c.preregistration}</code>); records <code>{a.record}</code>, <code>{b.record}</code> and{" "}
        <code>{c.record}</code>. A check that fails stays reported as failing.
      </p>
      <p className="muted small" style={{ marginTop: 4 }}>
        Sources: {credits.map((x, i) => (
          <span key={x.dataset}>{i ? "; " : null}<a href={x.download} target="_blank" rel="noreferrer">{x.citation}</a> (<a href={x.licence_url} target="_blank" rel="noreferrer">{x.licence}</a>)</span>
        ))}.
      </p>
      <CardExport name="satellite_comms-qsdc-models" label="the three QSDC models kept off the figure" rows={rows} json={d} />
    </div>
  );
}
