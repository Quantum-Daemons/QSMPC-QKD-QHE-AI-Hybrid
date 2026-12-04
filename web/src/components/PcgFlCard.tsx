// The heart-sound federation (Round 86): the PhysioNet/CinC Challenge 2016 recordings, each source held out in turn,
// trained offline on this project's GPU and recorded. Every figure is read from web/public/data/medical/pcg_fl.json
// except the Challenge's own baseline, which carries its source; nothing here runs in the visitor's tab.
import { useEffect, useState } from "react";
import CardExport from "./CardExport";
import KeyPoints from "./KeyPoints";
import StageBadge from "./StageBadge";
import type { Stat } from "../lib/cxrFl";
import { heldOutShift, PCG_RANDOM, PCG_SOURCES, pcgFlRows, type PcgFl } from "../lib/pcgFl";

const f3 = (v: number) => v.toFixed(3);
const pct = (v: number) => `${(100 * v).toFixed(0)}%`;
const stat = (s?: Stat) => (!s ? "-" : s.sd == null ? f3(s.mean) : `${f3(s.mean)} ± ${f3(s.sd)}`);

export default function PcgFlCard() {
  const [c, setC] = useState<PcgFl | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  useEffect(() => {
    let live = true;
    fetch(`${import.meta.env.BASE_URL}data/medical/pcg_fl.json`)
      .then((r) => (r.ok ? r.json() : Promise.reject(new Error(`HTTP ${r.status}`))))
      .then((j: PcgFl) => { if (live) setC(j); })
      .catch((e: unknown) => { if (live) setFailed(String(e)); });
    return () => { live = false; };
  }, []);
  if (failed) {
    return <div className="card" id="pcg-fl" style={{ marginTop: 14 }}><h3>Heart-sound federation</h3><p className="small" style={{ color: "var(--danger)" }}>Its recorded figures did not load: {failed}.</p></div>;
  }
  if (!c) return null;
  const held = PCG_SOURCES.filter((s) => c.summary[s]);
  const random = c.summary[PCG_RANDOM]?.pooled;
  const mean = (f: (s: string) => number | undefined) => {
    const v = held.map(f).filter((x): x is number => x != null);
    return v.reduce((a, b) => a + b, 0) / v.length;
  };
  const pooledMean = mean((s) => c.summary[s].pooled?.auroc.mean);
  const fedMean = mean((s) => c.summary[s].fedavg?.auroc.mean);
  const shares = held.map((s) => c.sources[s].abnormal / c.sources[s].recordings);
  const n = c.training_recording_counts;
  // Below 0.5 in every seed, arm by arm: the sentence listed b, c, d and e "in every seed" from an OR of the two arms'
  // means, while b and c fall below 0.5 under FedAvg alone and score about 0.62 pooled (the medical content review of
  // 2026-12-05).
  const everySeedBelow = (st?: { mean: number; per_seed?: number[] }) =>
    st != null && (st.per_seed?.length ? st.per_seed.every((v) => v < 0.5) : st.mean < 0.5);
  const bothBelow = held.filter((s) => everySeedBelow(c.summary[s].pooled?.auroc) && everySeedBelow(c.summary[s].fedavg?.auroc));
  const fedOnlyBelow = held.filter((s) => !everySeedBelow(c.summary[s].pooled?.auroc) && everySeedBelow(c.summary[s].fedavg?.auroc));
  const pooledOnlyBelow = held.filter((s) => everySeedBelow(c.summary[s].pooled?.auroc) && !everySeedBelow(c.summary[s].fedavg?.auroc));
  const where = [
    bothBelow.length ? `on ${bothBelow.join(" and ")} under both arms` : "",
    fedOnlyBelow.length ? `on ${fedOnlyBelow.join(" and ")} under FedAvg alone` : "",
    pooledOnlyBelow.length ? `on ${pooledOnlyBelow.join(" and ")} pooled alone` : "",
  ].filter(Boolean).join(", and ");
  const worst = held.reduce((w, s) => ((c.summary[s].pooled?.auroc.mean ?? 1) < (c.summary[w].pooled?.auroc.mean ?? 1) ? s : w), held[0]);
  const band = c.band_mean?.summary;
  const bandPooled = band ? heldOutShift(c.summary, band, "pooled") : null;
  const bandFed = band ? heldOutShift(c.summary, band, "fedavg") : null;
  const bandBelow = band ? held.filter((s) => (band[s]?.pooled?.auroc.mean ?? 1) < 0.5) : [];
  return (
    <div className="card" id="pcg-fl" style={{ marginTop: 14 }}>
      <h3>Heart-sound federation, each source held out <StageBadge kind="offline" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        Normal against abnormal heart sounds on the PhysioNet/CinC Challenge 2016 recordings: six databases collected by different teams, with different
        stethoscopes and populations, and abnormal recordings from {pct(Math.min(...shares))} to {pct(Math.max(...shares))} of each. Each database is held out once; a small
        CNN ({c.recipe.params.toLocaleString("en-US")} parameters) on {c.recipe.window_s}-second log-mel windows is trained on the other five, pooled and under FedAvg with
        each database as a site, and scored on the held-out one, recording by recording. {c.recipe.epochs} epochs or rounds, {c.recipe.seeds.length} seeds.
        Trained on this project&apos;s GPU and recorded: nothing here ran in your tab, and the weights are not published.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="table small">
          <thead>
            <tr><th rowSpan={2}>Held out</th><th rowSpan={2}>Recordings</th><th rowSpan={2}>Abnormal</th><th colSpan={2}>AUROC on the held-out source</th><th colSpan={2}>Mean of sensitivity and specificity</th></tr>
            <tr><th>pooled</th><th>FedAvg</th><th>pooled</th><th>FedAvg</th></tr>
          </thead>
          <tbody>{held.map((s) => {
            const r = c.summary[s], src = c.sources[s];
            return (
              <tr key={s}>
                <td>{s}</td><td>{src.recordings.toLocaleString("en-US")}</td><td>{pct(src.abnormal / src.recordings)}</td>
                <td>{stat(r.pooled?.auroc)}</td><td>{stat(r.fedavg?.auroc)}</td><td>{f3(r.pooled?.macc.mean ?? NaN)}</td><td>{f3(r.fedavg?.macc.mean ?? NaN)}</td>
              </tr>
            );
          })}</tbody>
        </table>
      </div>
      <p className="muted small" style={{ margin: "6px 0 10px" }}>
        Mean over the seeds, ± their standard deviation. A recording&apos;s score is the mean of its windows&apos; logits; the threshold is 0, with a loss that weights the
        classes evenly. The data name no patients, so a source&apos;s recordings are not independent where a patient has several.
      </p>
      <KeyPoints title="What it shows" items={[
        <><b>A new source is hard.</b> Held out, the sources average {f3(pooledMean)} pooled and {f3(fedMean)} federated. With the recordings split at random instead, so that one patient&apos;s recordings can fall on both sides, the same network reaches {f3(random?.auroc.mean ?? NaN)}: most of that gap is the change of source, not the model.</>,
        <><b>On some sources the score turns round.</b> Below 0.5, a held-out source&apos;s abnormal recordings score lower than its normal ones: so it went {where || "nowhere"}, in every seed. The lowest pooled figure is {worst}, {f3(c.summary[worst].pooled?.auroc.mean ?? NaN)}, on {c.sources[worst].recordings.toLocaleString("en-US")} recordings with {pct(c.sources[worst].abnormal / c.sources[worst].recordings)} abnormal.{" "}
          {worst === "e"
            ? <>Its collectors recorded the healthy volunteers in a laboratory with a microphone or a piezoelectric sensor and the patients with coronary artery disease in hospital with a Littmann stethoscope (Liu et al., Physiological Measurement 2016), so inside e the recording setting goes with the label, and what separates the classes in the other sources does not carry over.</>
            : <>What the network took from the other sources does not carry over to it.</>}</>,
        <><b>The Challenge saw the same.</b> Its example algorithm, scored leaving one database out, ranged from 0.47 to 0.86 in this mean of sensitivity and specificity, 0.59 ± 0.15 on average (Clifford et al., Computing in Cardiology 2016).</>,
        ...(bandPooled && bandFed ? [<><b>One remedy helped on average, not everywhere.</b> Removing each mel band&apos;s mean over the window before it is standardised, which takes out a stethoscope&apos;s or a room&apos;s constant colouring (the reasoning of cepstral mean normalisation), moved the mean held-out AUROC from {f3(bandPooled.before)} to {f3(bandPooled.after)} pooled and from {f3(bandFed.before)} to {f3(bandFed.after)} under FedAvg. Pooled, it rose on {bandPooled.rose.join(", ")} and fell on {bandPooled.fell.join(", ")}{bandPooled.same.length ? <>, and moved less than {bandPooled.within} on {bandPooled.same.join(", ")}</> : null}; {bandBelow.length ? <>{bandBelow.join(", ")} stayed below 0.5</> : <>no source stayed below 0.5</>}. Koike et al. (EMBC 2021) found that standardising the spectrogram raised the recall on all six held-out databases; here the gain is not on every source.</>] : []),
        <><b>Federation is not a cure for a source shift.</b> FedAvg was below pooled training on {held.filter((s) => (c.summary[s].fedavg?.auroc.mean ?? 0) < (c.summary[s].pooled?.auroc.mean ?? 0)).length} of {held.length} held-out sources. It weights each site by its size, so the largest database dominates the average, and a site whose abnormal share differs from the rest pulls the model its own way.</>,
      ]} />
      <div className="note" style={{ marginTop: 10, fontSize: 12 }}>
        <KeyPoints title="What it does not show" items={[
          <><b>Labels from the contributors.</b> Normal recordings came from healthy subjects and abnormal ones mostly from patients with valve defects or coronary artery disease; no finer diagnosis is given.</>,
          <><b>Three counts of one training set.</b> The released files list {n.released_zip.toLocaleString("en-US")} recordings, all used here; the PhysioNet page says {n.physionet_page_introduction.toLocaleString("en-US")} and {n.physionet_page_announcement.toLocaleString("en-US")}, and the Challenge paper&apos;s table {n.cinc_2016_paper_table_1.toLocaleString("en-US")}.</>,
          <><b>Recorded, not run here, and not a device.</b> The training ran offline ({c.environment.gpu}, driver {c.environment.driver}, PyTorch {c.environment.torch}). Nothing on this page is a diagnosis.</>,
        ]} />
      </div>
      <p className="muted small" style={{ marginTop: 6 }}>
        Data: {c.attribution.provider}, <a href={c.attribution.download} target="_blank" rel="noreferrer">{c.attribution.dataset}</a>, under the <a href={c.attribution.licence_url} target="_blank" rel="noreferrer">{c.attribution.licence}</a>; {c.attribution.citation}; {c.attribution.platform_citation}.
      </p>
      <CardExport name="medical_fl-heart-sound-federation" label="the heart-sound federation table" rows={pcgFlRows(c)} json={c} />
    </div>
  );
}
