// The lending page's results (Round 86): the simulated market, the private check and where the work ran.
//
// Every number comes from the run. The self-tests against the clear margin exist only because both parties are in this tab, and the card says so; the limits are part of the result.
import { useId, useMemo } from "react";
import {
  CartesianGrid, ComposedChart, ErrorBar, Legend, Line, LineChart, ReferenceLine, ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis,
} from "recharts";
import { numberFormatter } from "../lib/tooltipFormat";
import { ChartReadout, HINT_KEYBOARD, HINT_POINTER, ReadoutTooltip } from "./ChartReadout";
import Details from "./Details";
import KeyPoints from "./KeyPoints";
import FhevmBeside from "./FhevmBeside";
import StageBadge from "./StageBadge";
import { MarksHidden } from "./VerificationChart";
import type { LendingMarketReport, LendingPrivateReport, LendingSweepReport } from "../lib/lending/report";

const tick = { fill: "var(--muted)", fontSize: 11 };
const grid = <CartesianGrid stroke="var(--border)" strokeDasharray="3 3" />;
const axisLabel = (value: string) => ({ value, position: "insideBottom" as const, offset: -8, fill: "var(--muted)", fontSize: 11 });
// An axis title centred on its axis (Round 86). Recharts anchors an "insideLeft" title at its start, which its own position
// attributes set over any text-anchor given, so a rotated title ran from the plot's middle up past the chart's top: "borrow rate
// (% a year)" and "margin from both shares" were cut off there (the layout scan's first pass over this page, 2026-11-21). Drawn
// here instead, at Recharts' own 5-unit inset, centred both ways.
type AxisBox = { x?: number; y?: number; width?: number; height?: number };
const yLabel = (value: string, side: "left" | "right" = "left") => ({
  value,
  content: ({ viewBox: box }: { viewBox?: unknown }) => {
    const viewBox = box as AxisBox | undefined;
    const { x = 0, y = 0, width = 0, height = 0 } = viewBox ?? {};
    const cx = side === "left" ? x + 5 + 5.5 : x + width - 5 - 5.5, cy = y + height / 2;
    return <text x={cx} y={cy} transform={`rotate(${side === "left" ? -90 : 90}, ${cx}, ${cy})`} textAnchor="middle" dominantBaseline="central"
      fill="var(--muted)" fontSize={11}>{value}</text>;
  },
});
const money = (v: number) => v.toLocaleString("en-US", { maximumFractionDigits: 0 });
const mb = (bytes: number) => `${(bytes / 1e6).toFixed(2)} MB`;
const ms = (v: number) => `${v.toFixed(0)} ms`;
const short = (v: number) => (Math.abs(v) >= 1e6 ? `${+(v / 1e6).toFixed(1)}M` : Math.abs(v) >= 1e3 ? `${+(v / 1e3).toFixed(0)}k` : String(v));

const COMMON_LIMITS = [
  <><b>A bounded mask.</b> The mask is a real number of limited width, so it hides the margin statistically, not perfectly. Gazelle-style masking over the plaintext ring is perfect and costs about two million AND gates per ciphertext in this circuit library.</>,
  <><b>What is post-quantum.</b> ML-KEM (with X25519 alongside as a hedge), ML-DSA and CKKS rest on lattice assumptions. The garbled circuit's oblivious transfers rest on discrete logs: in a deployment the sealed session would keep them from outsiders, but a counterparty that records them could open them with a future quantum computer. In this tab they stay in memory.</>,
  <><b>A simulated market.</b> There is no chain, no oracle and no real price here: the prices are generated, the parameters illustrative, and the mechanics re-derived from Aave V3's public contracts, with none of their code. Aave V4's target health factor and auction-style bonus are not modelled.</>,
];

const KEYHOLDER_LIMITS = [
  <><b>Why a separate key holder.</b> Liquidations are carried out by third parties, without the borrower taking part, so a check cannot wait on the borrower. Carol holds the key instead, and Bob is needed only for his one submission. Confidential-DeFi systems use a threshold network for this, such as Zama&apos;s KMS in the FHEVM table above. node-seal has no threshold CKKS, so here Carol is one party standing in for such a committee.</>,
  <><b>Two parties must not collude.</b> The pool holds Bob's ciphertext and Carol the key, so together they see everything. Carol must never hold his ciphertext unmasked: here only the pool keeps it, and a deployment would enforce that with access control.</>,
  <><b>Semi-honest.</b> Nothing proves that Bob encrypted his real balances, which takes commitments and zero-knowledge proofs.</>,
  ...COMMON_LIMITS,
  <><b>What leaks by design.</b> The bit is published and signed, and a liquidation is settled in the open. In production so far, confidential lending hides deposits (Zama, Morpho and Steakhouse, June 2026), and this project found no primary source for a confidential liquidation running in production.</>,
];

const COMMITTEE_LIMITS = [
  <><b>Why a committee.</b> Liquidations are carried out by third parties, so a check cannot wait on the borrower, and here no single party holds the key either. Three members make a collective BGV key on Lattigo v6.2.0, each holding a Shamir share of its secret, and any two re-encrypt each masked margin to Carol with Lattigo&apos;s public-key switch. Zama&apos;s KMS, in the FHEVM table above, uses more nodes; three and two keep this tab&apos;s run short.</>,
  <><b>Who must not collude.</b> The pool and any two members together could decrypt Bob&apos;s ciphertexts, and the pool and Carol together hold both shares of the margin. A deployment would keep them apart and enforce that only masked margins are re-encrypted.</>,
  <><b>Passive members, and no robustness.</b> Lattigo&apos;s multiparty protocols are secure against members who follow them: nothing proves a share was computed correctly, and a member who withholds its share stops the check. Each member shares once per ciphertext, as Lattigo&apos;s SECURITY.md requires after the attacks it cites on repeated shares: the pool adds a fresh encryption of zero to every margin, and the members refuse a ciphertext they have already shared for.</>,
  <><b>Semi-honest.</b> Nothing proves that Bob encrypted his real balances, which takes commitments and zero-knowledge proofs.</>,
  <><b>A perfect mask.</b> The mask is uniform modulo the plaintext modulus, so what Carol decrypts is uniform whatever the margin, unlike the bounded real mask of the CKKS arrangements. The price is fixed point: balances at 2<sup>-20</sup> of a unit and weights at 2<sup>-19</sup>, so the margin carries a rounding error, reported below.</>,
  <><b>What is post-quantum.</b> ML-KEM (with X25519 alongside as a hedge), ML-DSA and BGV rest on lattice assumptions; the committee&apos;s 260-bit modulus at N = 16384 is inside the HomomorphicEncryption.org standard&apos;s post-quantum bound of 411 bits. The garbled circuit&apos;s oblivious transfers rest on discrete logs, as in the other arrangements.</>,
  COMMON_LIMITS[2],
  <><b>All in this tab.</b> The members, Carol and the pool are one tab, and the committee&apos;s keys are one instance of the threshold module, so the checks run in order on one worker.</>,
  <><b>What leaks by design.</b> The bit is published and signed, and a liquidation is settled in the open.</>,
];

const BILATERAL_LIMITS = [
  <><b>Why the thresholds are the pool's secret here.</b> On a public chain they are public, and then Bob can compute his margin himself: the mask and the circuit would hide nothing from anyone. This check suits a lender whose thresholds are its own, and a Bob who should learn no more than the answer.</>,
  <><b>Bob has to answer.</b> He holds the key, so every check waits on him, and he is the party who loses by a liquidation. He could refuse or go offline, so a deployment would need a rule that no answer counts as a default.</>,
  <><b>Semi-honest.</b> Nothing proves that Bob encrypted his real balances, which takes commitments and zero-knowledge proofs, and a malicious Bob could probe the thresholds with crafted ciphertexts, as MUSE (USENIX Security 2021) does to model weights.</>,
  ...COMMON_LIMITS,
  <><b>What leaks by design.</b> The bit reaches both parties, repeated bits narrow the thresholds down, and a liquidation is settled in the open.</>,
];

export default function LendingPanels({ market, sweep, check, ran, state, custody }: { market?: LendingMarketReport; sweep?: LendingSweepReport; check?: LendingPrivateReport; ran: boolean; state: string; custody: string }) {
  // The run's own arrangement once it has one, and the control's before it does.
  const held = check?.custody ?? market?.cfg.custody ?? custody;
  return (
    <>
      {market ? <Market report={market} check={check} /> : ran && state !== "running" ? (
        <div className="card"><h3>The market, this run</h3><p className="small" style={{ color: "var(--danger)" }}>The market stage produced nothing: see the log above.</p></div>
      ) : null}
      {check ? <PrivateCheck report={check} /> : market && state !== "running" ? (
        <div className="card"><h3>Private liquidation check</h3><p className="small" style={{ color: "var(--danger)" }}>The private check did not finish: see the log above.</p></div>
      ) : null}
      {/* Zama's FHEVM beside the check, cited and not run (Round 86); the canvas's modelled view draws its flow. */}
      <FhevmBeside custody={held} />
      {sweep ? <Sweep report={sweep} /> : null}
      {market ? <WhereItRan market={market} sweep={sweep} check={check} /> : null}
      <div className="note" style={{ marginTop: 14, fontSize: 12 }}>
        <KeyPoints title="What this page does and does not show" items={held === "borrower" ? BILATERAL_LIMITS : held === "committee" ? COMMITTEE_LIMITS : KEYHOLDER_LIMITS} />
      </div>
    </>
  );
}

function Market({ report, check }: { report: LendingMarketReport; check?: LendingPrivateReport }) {
  const { run, cfg } = report;
  const rows = useMemo(() => {
    let cumulative = 0;
    return run.utilisation.map((u, hour) => {
      cumulative += run.liquidatedPerHour[hour];
      return {
        hour, asset1: (100 * run.prices[0][hour]) / run.prices[0][0], asset2: (100 * run.prices[1][hour]) / run.prices[1][0],
        health: Number.isFinite(run.bobHealth[hour]) ? run.bobHealth[hour] : null,
        utilisation: 100 * u, rate: 100 * run.borrowRate[hour], liquidated: cumulative,
      };
    });
  }, [run]);
  const safe = check?.outcomes.filter((o) => !o.flag && Number.isFinite(o.healthFactor)).map((o) => ({ hour: o.hour, safe: o.healthFactor })) ?? [];
  const flagged = check?.outcomes.filter((o) => o.flag).map((o) => ({ hour: o.hour, flagged: o.healthFactor })) ?? [];
  const repaid = run.events.reduce((s, e) => s + e.repaid, 0);
  const bobEvents = run.events.filter((e) => e.borrower === 0).length;
  const shock = cfg.shock_fraction > 0 ? <ReferenceLine x={cfg.shock_hour} stroke="var(--danger)" strokeDasharray="4 3" /> : null;
  // Padded at both ends, so the first and last hour sit clear of the y axes' lowest ticks: "720" met the right axis's "0" in the corner.
  // allowDuplicatedCategory off: each series' readout is then looked up by its own hour, not by position. The checks are
  // their own short arrays, and by position hour 2 read the check made at hour 206 (the DeFi content review of 2026-12-05).
  const xAxis = <XAxis dataKey="hour" type="number" domain={[0, run.hours]} padding={{ left: 10, right: 10 }} tick={tick} label={axisLabel("hour")}
    allowDuplicatedCategory={false} />;
  return (
    <div className="card" id="lending-market">
      <h3>The market, this run <StageBadge kind="simulated" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        {run.events.length.toLocaleString("en-US")} liquidations over {run.hours} hours among {run.borrowers} borrowers, {bobEvents} of them Bob&apos;s, repaying {money(repaid)} stable units and leaving {money(run.badDebt)} of bad debt.
        Utilisation peaked at {(100 * Math.max(...run.utilisation)).toFixed(1)}% and the borrow rate at {(100 * Math.max(...run.borrowRate)).toFixed(2)}% a year.
        The pool&apos;s books balanced to within {run.maxAccountingGap.toExponential(1)} stable units at every hour.
      </p>
      <div className="grid cols-2">
        <figure className="chart-figure">
          <figcaption className="small muted"><b>Generated prices, rebased to 100.</b> The dashed line is the stated fall.</figcaption>
          <ChartReadout hint={HINT_KEYBOARD}>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={rows} accessibilityLayer title="Generated prices of the two collateral assets over the simulated month, rebased to 100" margin={{ top: 8, right: 12, bottom: 18, left: 4 }}>
                {grid}{xAxis}
                <YAxis tick={tick} domain={["auto", "auto"]} />
                <Tooltip content={<ReadoutTooltip labelName="hour" />} formatter={numberFormatter((v: number) => v.toFixed(1))} />
                <Legend verticalAlign="top" wrapperStyle={{ fontSize: 11 }} />
                {shock}
                <Line type="linear" dataKey="asset1" name="asset 1" stroke="var(--accent)" dot={false} strokeWidth={1.5} isAnimationActive={false} />
                <Line type="linear" dataKey="asset2" name="asset 2" stroke="var(--accent-2)" dot={false} strokeWidth={1.5} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </ChartReadout>
        </figure>
        <figure className="chart-figure">
          <figcaption className="small muted"><b>Bob&apos;s health factor, before each hour&apos;s liquidation.</b> Marks are the private checks, drawn at the clear value for reference: a cross is a check the circuit answered &quot;can be liquidated&quot;. The line ends where his position closes.</figcaption>
          <ChartReadout hint={HINT_KEYBOARD}>
            <MarksHidden>
            <ResponsiveContainer width="100%" height={220}>
              <ComposedChart accessibilityLayer title="Bob's health factor over the simulated month, with the private checks marked" margin={{ top: 8, right: 12, bottom: 18, left: 4 }}>
                {grid}{xAxis}
                <YAxis tick={tick} domain={[0, "auto"]} />
                <Tooltip content={<ReadoutTooltip labelName="hour" />} formatter={numberFormatter((v: number) => v.toFixed(3))} />
                <Legend verticalAlign="top" wrapperStyle={{ fontSize: 11 }} />
                <ReferenceLine y={1} stroke="var(--danger)" strokeDasharray="4 3" label={{ value: "liquidation below 1", fill: "var(--danger)", fontSize: 10, position: "insideBottomRight" }} />
                <Line data={rows} type="linear" dataKey="health" name="health factor" stroke="var(--accent)" dot={false} strokeWidth={1.5} isAnimationActive={false} connectNulls={false} />
                <Scatter data={safe} dataKey="safe" name="check: safe (circle)" fill="var(--accent-2)" shape="circle" isAnimationActive={false} />
                <Scatter data={flagged} dataKey="flagged" name="check: can be liquidated (cross)" fill="var(--danger)" shape="cross" isAnimationActive={false} />
              </ComposedChart>
            </ResponsiveContainer>
            </MarksHidden>
          </ChartReadout>
        </figure>
        <figure className="chart-figure">
          <figcaption className="small muted"><b>The pool.</b> Above {(cfg.optimal_utilisation * 100).toFixed(0)}% utilisation the second slope of the rate applies, and borrowers start repaying.</figcaption>
          <ChartReadout hint={HINT_KEYBOARD}>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={rows} accessibilityLayer title="Pool utilisation and borrow rate over the simulated month" margin={{ top: 8, right: 12, bottom: 18, left: 4 }}>
                {/* recharts 3 reads the grid's horizontal lines from the axis its yAxisId names; recharts 2 took the
                    first, the utilisation axis. */}
                <CartesianGrid yAxisId="u" stroke="var(--border)" strokeDasharray="3 3" />{xAxis}
                <YAxis yAxisId="u" tick={tick} domain={[0, 100]} label={yLabel("utilisation (%)")} />
                <YAxis yAxisId="r" orientation="right" tick={tick} domain={[0, "auto"]} label={yLabel("borrow rate (% a year)", "right")} />
                <Tooltip content={<ReadoutTooltip labelName="hour" />} formatter={numberFormatter((v: number) => v.toFixed(2))} />
                <Legend verticalAlign="top" wrapperStyle={{ fontSize: 11 }} />
                <Line yAxisId="u" type="linear" dataKey="utilisation" name="utilisation" stroke="var(--accent)" dot={false} strokeWidth={1.5} isAnimationActive={false} />
                <Line yAxisId="r" type="linear" dataKey="rate" name="borrow rate" stroke="var(--warn)" dot={false} strokeWidth={1.5} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </ChartReadout>
        </figure>
        <figure className="chart-figure">
          <figcaption className="small muted"><b>Debt repaid by liquidation, cumulative.</b> In stable units, over every borrower.</figcaption>
          <ChartReadout hint={HINT_KEYBOARD}>
            <ResponsiveContainer width="100%" height={220}>
              <LineChart data={rows} accessibilityLayer title="Cumulative debt repaid by liquidation over the simulated month" margin={{ top: 8, right: 12, bottom: 18, left: 4 }}>
                {grid}{xAxis}
                <YAxis tick={tick} tickFormatter={short} domain={[0, "auto"]} />
                <Tooltip content={<ReadoutTooltip labelName="hour" />} formatter={numberFormatter((v: number) => money(v))} />
                {shock}
                <Line type="stepAfter" dataKey="liquidated" name="repaid by liquidation" stroke="var(--danger)" dot={false} strokeWidth={1.5} isAnimationActive={false} />
              </LineChart>
            </ResponsiveContainer>
          </ChartReadout>
        </figure>
      </div>
      <Details summary={`Liquidations, one row each (${run.events.length})`}>
        <div style={{ overflowX: "auto" }}>
          <table className="table small">
            <thead><tr><th>Hour</th><th>Borrower</th><th>Health factor before</th><th>Debt repaid</th><th>Collateral value the borrower lost</th>
              <th>To the liquidator</th><th>To the protocol (fee)</th><th>Bad debt</th></tr></thead>
            <tbody>
              {run.events.map((e, i) => (
                <tr key={i}><td>{e.hour}</td><td>{e.borrower === 0 ? "Bob" : `#${e.borrower}`}</td><td>{e.hfBefore.toFixed(3)}</td><td>{money(e.repaid)}</td><td>{money(e.seizedValue)}</td><td>{money(e.liquidatorValue)}</td><td>{money(e.protocolFee)}</td><td>{money(e.badDebt)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
      </Details>
    </div>
  );
}

function PrivateCheck({ report: r }: { report: LendingPrivateReport }) {
  const captionId = useId();
  const n = r.outcomes.length;
  const safe = r.outcomes.filter((o) => !o.flag).map((o) => ({ clear: o.clearMargin, shares: o.reconstructedMargin }));
  const flagged = r.outcomes.filter((o) => o.flag).map((o) => ({ clear: o.clearMargin, shares: o.reconstructedMargin }));
  const all = r.outcomes.map((o) => o.clearMargin);
  const lo = Math.min(0, ...all), hi = Math.max(0, ...all);
  const pad = (hi - lo) * 0.05 || 1;
  const bilateral = r.custody === "borrower";
  const held = bilateral ? "Bob" : "Carol";
  const c = r.committee;
  const costs: [string, string][] = c ? committeeCosts(r, c) : [
    ["Per check", `${mb(r.ckksBytes / n)} of sealed CKKS traffic${bilateral ? `, ${r.signatureBytes.toLocaleString("en-US")} B of it Bob's ${r.signature} signature` : ""}; ${(r.andGates / n).toLocaleString("en-US")} AND gates and ${mb(r.gcBytes / n)} of garbled-circuit traffic in ${Math.round(r.gcMessages / n).toLocaleString("en-US")} messages${bilateral ? "" : `; ${r.signatureBytes.toLocaleString("en-US")} B for Carol's ${r.signature} signature on the bit (${(r.signatureBytes + 1).toLocaleString("en-US")} B with the bit, as below)`}`],
    ["Keys", bilateral
      ? `${mb(r.keyBytes)} of public and rotation keys, once per key pair; ${r.pool.workers === 1 ? "one key pair" : `${r.pool.workers} key pairs here, one per worker`}, ${ms(r.keygenMs)} to set up the slowest`
      : `${mb(r.keyBytes)} of Carol's public and rotation keys, sent once. Her one key pair is loaded on ${r.pool.workers === 1 ? "the worker" : `each of the ${r.pool.workers} workers`}, ${ms(r.keygenMs)} for the slowest, which only a tab holding every party can do`],
    ["Time, summed over the checks", `CKKS ${ms(r.ckksMs)}, the circuits ${ms(r.gcMs)}, ML-DSA and sealing ${ms(r.pqcMs)}`],
    ["Wall-clock", `${ms(r.pool.wallMs)} in ${r.pool.ranIn}`],
    ["The mask", `uniform on [-2^${r.maskBits}, 2^${r.maskBits}), on every slot; this run's bound on the statistical distance from any margin of no larger magnitude, summed over all the slots it masks, is 2^${(r.statisticalDistanceLog2 ?? -Infinity).toFixed(1)}`],
    ["Noise floor", `the shares and the clear margin differ by at most ${(r.maxAbsError * 1000).toFixed(3)} stable units. A margin closer to zero than that can come out either way`],
  ];
  return (
    <div className="card" id="lending-private-check" style={{ marginTop: 14 }}>
      <h3>Private liquidation check <StageBadge kind="notional" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        {c ? (
          <>Bob encrypted his two collateral amounts and his scaled debt once, each in its own ciphertext under the committee&apos;s collective BGV key, which no one holds, signed them and sent them to the pool over their sealed session. After that he took no part.
          At each checked hour the pool applied what had been settled in the open, multiplied by the public weights, each asset&apos;s price times its liquidation threshold and the interest index, and added a mask it kept and a fresh encryption of zero.
          Two of the {c.members} members, a different pair at each check, re-encrypted that ciphertext to Carol&apos;s own key, each flooding its share; the pool combined the shares and sealed the result to Carol.
          Carol decrypted only the masked margin; the pool and Carol put their shares into a garbled circuit, which told both whether the margin is negative, a health factor below 1, and Carol signed that bit.</>
        ) : bilateral ? (
          <>At each checked hour Bob encrypted his two collateral amounts and his scaled debt under his own CKKS key, signed the ciphertext and sent it over the session sealed under the PQC key.
          The pool applied its weights, each asset&apos;s public price times its private liquidation threshold and the public interest index, and added a mask it kept.
          Bob decrypted the masked margin, and the two of them put their shares into a garbled circuit, which told both whether the margin is negative: a health factor below 1.</>
        ) : (
          <>Bob encrypted his two collateral amounts and his scaled debt once, under Carol&apos;s public key, signed the ciphertext and sent it to the pool over their sealed session. After that he took no part.
          At each checked hour the pool applied what had been settled in the open, multiplied by the public weights, each asset&apos;s price times its liquidation threshold and the interest index, and added a mask it kept.
          Carol decrypted only the masked margin; the pool and Carol put their shares into a garbled circuit, which told both whether the margin is negative, a health factor below 1, and Carol signed that bit.</>
        )}
      </p>
      <p style={{ margin: "6px 0 10px" }}>
        {r.flagged} of {n} checks: can be liquidated.{" "}
        <span className={`badge-state ${r.allAgree ? "done" : "error"}`}>{r.allAgree ? `all ${n} match the check in the clear` : "DISAGREES with the check in the clear"}</span>{" "}
        {r.bitSignaturesVerified != null && (
          <span className={`badge-state ${r.bitSignaturesVerified ? "done" : "error"}`}>{r.bitSignaturesVerified ? "every bit's signature verifies" : "A SIGNATURE ON A BIT DOES NOT VERIFY"}</span>
        )}
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="table small">
          <thead><tr><th>Hour</th><th>Health factor (clear)</th><th>Margin (clear)</th><th>Margin from both shares</th><th>Difference</th><th>The circuit&apos;s answer</th></tr></thead>
          <tbody>
            {r.outcomes.map((o) => (
              <tr key={o.hour}>
                <td>{o.hour}</td><td>{o.healthFactor.toFixed(4)}</td><td>{(o.clearMargin * 1000).toFixed(2)}</td><td>{(o.reconstructedMargin * 1000).toFixed(2)}</td><td>{(o.absError * 1000).toFixed(3)}</td>
                <td>{o.flag ? "can be liquidated" : "safe"}{o.agrees ? "" : " (differs from the clear answer)"}</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="muted small" style={{ margin: "6px 0 10px" }}>
        In stable units. The clear columns and the sum of the shares are a self-test, possible only because both parties are in this tab. In a deployment neither party would see them: {c
          ? <>Carol sees the margin plus a mask uniform modulo a {Math.round(Math.log2(c.plainModulus))}-bit prime, in one slot, every other slot zero; the members and the pool see ciphertext; the pool and Carol each receive the one bit.</>
          : <>{held} sees the masked margin, about 2^{r.maskBits - 1} in size at every slot, and the pool sees ciphertext; each receives the one bit.</>}
      </p>
      <figure className="chart-figure">
        <figcaption id={captionId} className="small muted"><b>The margin from both shares against the margin in the clear,</b> in thousands of stable units, one point per check. A point on the diagonal is a check that came out the same; a cross is one the circuit answered &quot;can be liquidated&quot;.</figcaption>
        <ChartReadout hint={HINT_POINTER}>
          <MarksHidden>
          <ResponsiveContainer width="100%" height={240}>
            <ScatterChart accessibilityLayer={false} role="img" title="Margin reconstructed from both shares against the margin in the clear, per check" aria-describedby={captionId} margin={{ top: 8, right: 12, bottom: 18, left: 4 }}>
              {grid}
              <XAxis type="number" dataKey="clear" name="clear margin" domain={[lo - pad, hi + pad]} padding={{ left: 10, right: 10 }} tick={tick} tickFormatter={(v: number) => v.toFixed(0)} label={axisLabel("margin in the clear")} />
              <YAxis type="number" dataKey="shares" name="from both shares" domain={[lo - pad, hi + pad]} tick={tick} tickFormatter={(v: number) => v.toFixed(0)} label={yLabel("margin from both shares")} />
              <Tooltip content={<ReadoutTooltip />} formatter={numberFormatter((v: number) => v.toFixed(5))} />
              <Legend verticalAlign="top" wrapperStyle={{ fontSize: 11 }} />
              <ReferenceLine segment={[{ x: lo - pad, y: lo - pad }, { x: hi + pad, y: hi + pad }]} stroke="var(--muted)" strokeDasharray="4 4" />
              <Scatter name="safe (circle)" data={safe} fill="var(--accent-2)" shape="circle" isAnimationActive={false} />
              {flagged.length > 0 && <Scatter name="can be liquidated (cross)" data={flagged} fill="var(--danger)" shape="cross" isAnimationActive={false} />}
            </ScatterChart>
          </ResponsiveContainer>
          </MarksHidden>
        </ChartReadout>
      </figure>
      <table className="table small" style={{ marginTop: 10 }}>
        <tbody>{costs.map(([k, v]) => <tr key={k}><th scope="row" style={{ textAlign: "left", fontWeight: 500 }}>{k}</th><td>{v}</td></tr>)}</tbody>
      </table>
      <h4 style={{ margin: "12px 0 4px" }}>Who sent what</h4>
      <div style={{ overflowX: "auto" }}>
        <table className="table small">
          <thead><tr><th>From, to</th><th>What</th><th>When</th><th>Size</th></tr></thead>
          <tbody>{whoSentWhat(r).map(([route, what, when, size]) => <tr key={route + what}><td>{route}</td><td>{what}</td><td>{when}</td><td>{size}</td></tr>)}</tbody>
        </table>
      </div>
    </div>
  );
}

/** The committee's rows of the costs table, read from the run. */
function committeeCosts(r: LendingPrivateReport, c: NonNullable<LendingPrivateReport["committee"]>): [string, string][] {
  const n = r.outcomes.length;
  const per = (f: (o: LendingPrivateReport["outcomes"][number]) => number) => r.outcomes.reduce((s, o) => s + f(o), 0) / n;
  const pairs = [...new Set(r.outcomes.map((o) => (o.committee?.active ?? []).join(" and ")))];
  return [
    ["Per check", `${mb(r.ckksBytes / n)} of threshold-BGV traffic: the evaluated ciphertext's second half to each of the two members (${mb(per((o) => o.committee?.c1Bytes ?? 0))} each), their flooded shares back (${mb(per((o) => o.committee?.shareBytes ?? 0))} each) and the re-encrypted margin sealed to Carol; ${(r.andGates / n).toLocaleString("en-US")} AND gates and ${mb(r.gcBytes / n)} of garbled-circuit traffic in ${Math.round(r.gcMessages / n).toLocaleString("en-US")} messages; ${r.signatureBytes.toLocaleString("en-US")} B for Carol's ${r.signature} signature on the bit (${(r.signatureBytes + 1).toLocaleString("en-US")} B with the bit, as below)`],
    ["The committee", `${c.members} members, any ${c.threshold} of whom re-encrypt; the pairs this run: ${pairs.join(", ")}. BGV at N = ${(2 ** c.logN).toLocaleString("en-US")}, a ${c.logQ.toFixed(0)}-bit Q and a ${Math.round(Math.log2(c.plainModulus))}-bit prime t`],
    ["The flooding", `each member adds ${c.floodBits}-bit uniform noise to its share, from the browser's CSPRNG: ${c.statSecBits} bits of statistical distance over the whole share, against the analytic worst case of the evaluated noise, 2^${c.noiseBoundLog2.toFixed(1)}`],
    ["Keys", `${mb(c.publicKeyBytes)} for the committee's collective public key and ${mb(c.carolPublicKeyBytes)} for Carol's, made in ${ms(c.keyGenMs + c.carolKeyGenMs)}; each member's Shamir share stays with it, which only a tab holding every party can show`],
    ["Time, summed over the checks", `threshold BGV ${ms(r.ckksMs)} (of it the members' flooding ${ms(r.outcomes.reduce((s, o) => s + c.threshold * (o.committee?.floodMs ?? 0), 0))}), the circuits ${ms(r.gcMs)}, ML-DSA and sealing ${ms(r.pqcMs)}`],
    ["Wall-clock", `${ms(r.pool.wallMs)} in ${r.pool.ranIn}: the committee's keys are one instance of the threshold module`],
    ["The mask", `uniform modulo t, in slot 0 only, so what Carol decrypts is uniform whatever the margin; every other slot decrypted to zero at ${r.outcomes.filter((o) => o.committee?.restZero).length} of ${n} checks`],
    ["Noise floor", `fixed point, balances at 2^-${c.balanceBits} of a unit and weights at 2^-${c.weightBits}: the shares and the clear margin differ by at most ${(r.maxAbsError * 1000).toFixed(3)} stable units. A margin closer to zero than that can come out either way`],
  ];
}

/** The run's own messages, grouped: every row is read from what the checks reported. A committee's members are grouped as "each active member", since the pair changes. */
function whoSentWhat(r: LendingPrivateReport): [string, string, string, string][] {
  const n = r.outcomes.length;
  const rows: [string, string, string, string][] = [];
  // The keys and the pool and Carol's own handshake too: the run's largest transfer was in neither table (the DeFi content
  // review of 2026-12-05). A committee's keys are in its costs, made where its members are.
  if (!r.committee && r.keyBytes > 0) {
    rows.push(r.custody === "borrower"
      ? ["Bob to the pool", "his CKKS public and rotation keys", "once per key pair", mb(r.keyBytes)]
      : ["Carol to Bob and the pool", "her CKKS public key (Bob encrypts under it) and rotation keys", "once, at the start", mb(r.keyBytes)]);
  }
  if (r.setup) rows.push(["Bob to the pool", r.committee ? "his ciphertexts, signed and sealed" : "his ciphertext, signed and sealed", "once, at the start", mb(r.setup.submissionBytes)]);
  if (r.setup) rows.push(["the pool and Carol", "a second PQC handshake: her encapsulation and X25519 keys, the pool's ciphertext and X25519 key", "once, at the start",
    `${(r.setup.linkBytes.ek + r.setup.linkBytes.ct).toLocaleString("en-US")} B`]);
  const party = (p: string) => (p.startsWith("member ") ? "each active member" : p);
  const order: string[] = [];
  const sized = new Map<string, { route: string; bytes: number; count: number }>();
  for (const o of r.outcomes) {
    for (const m of o.messages) {
      const key = m.what;
      if (!sized.has(key)) { order.push(key); sized.set(key, { route: `${party(m.from)} to ${party(m.to)}`, bytes: 0, count: 0 }); }
      const e = sized.get(key)!;
      e.bytes += m.bytes;
      e.count += 1;
    }
  }
  for (const what of order) {
    const e = sized.get(what)!;
    const each = e.bytes / e.count;
    rows.push([e.route, what, `each of the ${n} checks`, each >= 1e5 ? mb(each) : `${Math.round(each).toLocaleString("en-US")} B`]);
  }
  rows.push([r.custody === "borrower" ? "the pool and Bob" : "the pool and Carol", "the garbled circuit's messages", `each of the ${n} checks`, mb(r.gcBytes / n)]);
  return rows;
}

function Sweep({ report }: { report: LendingSweepReport }) {
  const { rows, seeds } = report;
  const data = rows.map((r) => ({ ...r, label: `${r.multiplier}x`, band: [r.repaidPct - r.repaidP10, r.repaidP90 - r.repaidPct] }));
  return (
    <div className="card" id="lending-sweep" style={{ marginTop: 14 }}>
      <h3>Volatility against liquidations <StageBadge kind="simulated" /></h3>
      <figure className="chart-figure">
        <figcaption className="small muted">
          <b>{seeds} generated price paths at each multiple of the configured volatility,</b> with no scripted fall, so that only volatility moves. Line: the mean share of opening debt repaid by liquidation, which can pass 100% because borrowers borrow again as their collateral rises. Bars: its 10th and 90th percentiles over the paths. Second line: the share of the paths that end with bad debt, debt left after a borrower&apos;s collateral is used up. This model&apos;s own behaviour at illustrative parameters, and a statement about no live market.
        </figcaption>
        <ChartReadout hint={HINT_KEYBOARD}>
          <ResponsiveContainer width="100%" height={240}>
            <LineChart data={data} accessibilityLayer title="Share of opening debt liquidated and share of paths with bad debt, against the volatility multiple" margin={{ top: 8, right: 12, bottom: 18, left: 4 }}>
              {grid}
              <XAxis dataKey="label" padding={{ left: 14, right: 14 }} tick={tick} label={axisLabel("volatility, as a multiple of the configured one")} />
              <YAxis tick={tick} domain={[0, "auto"]} label={yLabel("per cent")} />
              <Tooltip content={<ReadoutTooltip labelName="volatility" />} formatter={numberFormatter((v: number) => (Array.isArray(v) ? "" : `${v.toFixed(1)}%`))} />
              <Legend verticalAlign="top" wrapperStyle={{ fontSize: 11 }} />
              <Line type="monotone" dataKey="repaidPct" name="opening debt liquidated" stroke="var(--danger)" strokeWidth={2} isAnimationActive={false}>
                <ErrorBar dataKey="band" width={4} strokeWidth={1} stroke="var(--danger)" direction="y" />
              </Line>
              <Line type="monotone" dataKey="pathsWithBadDebtPct" name="paths ending with bad debt" stroke="var(--warn)" strokeWidth={2} isAnimationActive={false} />
            </LineChart>
          </ResponsiveContainer>
        </ChartReadout>
      </figure>
    </div>
  );
}

function WhereItRan({ market, sweep, check }: { market: LendingMarketReport; sweep?: LendingSweepReport; check?: LendingPrivateReport }) {
  const p = sweep?.pool, c = check?.pool;
  const worker = (name: string, q: NonNullable<typeof p>) => `${name} in ${q.ranIn}: ${q.speedUp.toFixed(1)} cores' worth of work at once, ${(100 * q.utilisation).toFixed(0)}% busy, of ${q.logicalCores} logical cores`;
  const rows: [string, string][] = [
    ["Web Workers", [c && worker("the private checks", c), p && worker("the sweep", p)].filter(Boolean).join("; ") + ". The worker pool takes at most half the logical cores"],
    ...(check?.committee
      ? [["WebAssembly, from Go", "Lattigo v6.2.0 for threshold BGV: the committee's keys, Bob's encryption, the pool's evaluation, the members' re-encryption and Carol's decryption, in one instance on one worker"] as [string, string]]
      : [["WebAssembly, from C++", check ? "SEAL for CKKS (node-seal 7.1.0): one instance per worker. Its wasm build has one thread, so each check runs on one core and the speed-up comes from the worker pool" : "the private check did not run"] as [string, string]]),
    ["WebAssembly, from Rust", check ? "Polytune for the garbled circuit: one instance per worker, with both parties on that worker's thread" : "the private check did not run"],
    ["WebGPU", `not used. Neither ${check?.committee ? "Lattigo's wasm build" : "SEAL"} nor Polytune has a GPU path, and the market is a few milliseconds of arithmetic`],
    ["The page's thread", `the market (${market.simulateMs.toFixed(1)} ms), the handshake, the signature on the record and the charts`],
  ];
  return (
    <div className="card" id="lending-resources" style={{ marginTop: 14 }}>
      <h3>Where this ran</h3>
      <p className="muted small" style={{ marginTop: 4 }}>All of it in this browser tab. Nothing on this page is sent to a server.</p>
      <table className="table small">
        <tbody>{rows.map(([k, v]) => <tr key={k}><th scope="row" style={{ textAlign: "left", fontWeight: 500 }}>{k}</th><td>{v}</td></tr>)}</tbody>
      </table>
    </div>
  );
}
