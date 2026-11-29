// Config-editable Parameters panel — grouped numeric/selection inputs whose defaults come from config
// (config.defaults.json / /api/config) and whose edits flow into the run config via usePipelineRun's
// buildConfig(). Editing a value + re-running demonstrably changes the run (browser-verifiable). "Reset to
// defaults" restores the config values. No hardcoded parameter values live here — only labels + UI step/min.
import {
  hasTrainedQcnn, qcnnWidths, readsInferenceBackend, runsFibreQkd, runsQsmpc, type usePipelineRun,
} from "../lib/usePipelineRun";
import { atmosphericLossDb, channelLossDb, fibreIntensities, FREE_SPACE, freeSpaceLink, qsdcLink } from "../lib/quantumSim";
import { benchCfg, lendingCfg, linkProfiles, profileValues, qkdCfg } from "../lib/config";
import { rangeAtElevationKm } from "../lib/satNetwork";

/** The downlink's atmosphere at a slant range for a given anchor, from the model a run uses, so the
 *  tooltip cannot quote a stale figure. Round 77. */
function atmosphereDbAt(distanceKm: number, anchorDb: number): string {
  return atmosphericLossDb({ ...FREE_SPACE, distanceKm,
    freeSpace: { ...FREE_SPACE.freeSpace!, atmosphericDb: anchorDb } }).toFixed(1);
}

/** The slant range at which the satellite sinks to an elevation, for the default orbit and station:
 *  the network model's own `rangeAtElevationKm`, not a second copy of it. */
function rangeAtElevation(elevationDeg: number): number {
  const fs = FREE_SPACE.freeSpace!;
  return rangeAtElevationKm(elevationDeg, Number(fs.orbitAltitudeKm), Number(fs.stationAltitudeKm ?? 0));
}

/** The range-dependent part of the downlink budget - diffraction plus the receiver optics - in dB,
 *  from the same `channelLossDb` a run uses, so the tooltip cannot quote a stale literal. It said
 *  "16.5 dB" until Round 75, the diffraction term at the previous 1.2 m aperture. */
function fixedFreeTermsDb(distanceKm: number): string {
  return channelLossDb(freeSpaceLink({ distanceKm, atmosphericDb: 0, pointingDb: 0, eveFraction: 0 })).toFixed(1);
}

/** QSDC secrecy capacity at a stated link, signed to four places - the same `qsdcLink` the
 *  satellite stage runs, so a tooltip cannot quote a figure the page would not produce. */
function csAt(distanceKm: number, atmosphericDb: number, pointingDb: number, eveFraction: number): string {
  const v = qsdcLink(freeSpaceLink({ distanceKm, atmosphericDb, pointingDb, eveFraction })).cs;
  return `${v >= 0 ? "+" : ""}${v.toFixed(4)}`;
}

type Run = ReturnType<typeof usePipelineRun>;
// `max` exists because QCNN qubits drives a 2^n state vector evaluated several times per run and
// had no upper bound at all: typing ~24 allocates ~16.7M complex amplitudes and hangs the tab.
type Field = [label: string, key: string, step: number, min: number, title?: string, max?: number];

export default function ParameterPanel({ run }: { run: Run }) {
  const { params, setParams, resetParams, usecase, optiqkd, qkd } = run;
  const p = params as Record<string, number | string>;
  /**
   * The QSMPC op the run will ACTUALLY perform, mirroring `clientCompute`:
   * `config.qsmpc_op || (usecase === "genomics" ? "sum" : "psi")`.
   *
   * The inert-control guards below used to key off the raw control value, which is "" by default -
   * so on genomics the resolved op is `sum` while `p.qsmpc_op` is "", and on finance the resolved op
   * is `psi` while nothing marked the secure-sum-only fields inert. Dimming has to follow what runs,
   * not what the select happens to display.
   */
  const resolvedOp = String(p.qsmpc_op || (usecase === "genomics" ? "sum" : "psi"));
  /**
   * Under "pqc-only" the QKD stages return at once (`qkd_key_agreement` and `satellite_qkd` in clientCompute), so nothing
   * reads these fields. The satellite's channel fields are not in the list: the QSDC stage reads them either way.
   */
  const qkdOff = qkd === "pqc-only";
  const pqcOnlyWhy = "No effect under PQC-only - no QKD stage runs, so nothing reads this. ";
  const qkdOnly = (key: string) => key.startsWith("qkd_") || key.startsWith("sat_stike_") || key === "sat_pulses" || key === "sat_block_passes" || key === "sat_block_seconds";
  /**
   * Commit a numeric edit, CLAMPED to that field's own min/max.
   *
   * This was `parseFloat(v) || 0`, which substituted 0 for an empty field regardless of the bounds
   * the field itself declares - and 0 is out of range for nearly all of them. The worst case was
   * `qrng_eps_log2` (min -128, max -1): clearing the box wrote 0, i.e. **eps = 2^0 = 1**, a
   * vacuous Leftover-Hash-Lemma bound. Measured on the live demo before this fix: the run then
   * reported `qrng_lhl_max_bits` 7389 against 7309 at eps 2^-40 - clearing the field GAINED 80 bits
   * of extractable key by deleting the security parameter. That is the dangerous direction, because
   * the failure makes the output look better rather than worse.
   *
   * An unparseable value falls back to `min`, which for every field here is the conservative end.
   */
  const setNum = (k: string, v: string, min: number, max?: number) => {
    const n = parseFloat(v);
    const safe = Number.isFinite(n)
      ? Math.min(max ?? Infinity, Math.max(min, n))
      : min;
    setParams({ ...params, [k]: safe });
  };

  const numField = ([label, key, step, min, title, max]: Field) => {
    // A field whose value the current selection makes unreadable is greyed out with the reason,
    // rather than left editable and silently ignored. Both cases below are real: the LHL eps is
    // only consumed by the Toeplitz/seedless extractors, and aml_transactions is only read on the
    // PSI branch of the QSMPC stage.
    const inertBecause =
      qkdOff && qkdOnly(key)
        ? pqcOnlyWhy.trim()
      : key === "qrng_eps_log2" && p.qrng_post === "von_neumann"
        ? "No effect on the von Neumann extractor - switch QRNG extractor to Toeplitz or seedless to use the LHL eps."
      : key === "aml_transactions" && resolvedOp === "sum"
        ? "No effect while QSMPC op is Secure sum - only the PSI branch sizes its sets from this."
      : key === "qkd_opt_samples" && !optiqkd
        ? "No effect while Optimize QKD is off - only the OptiQKD search reads this, and it is off by default."
      : (key === "qkd_block_pa_bits" || key === "qkd_block_seconds") && p.qkd_protocol === "e91"
        ? "No effect on E91 - no finite-key bound is modelled for an entangled source, so its key stays asymptotic."
      : key === "qkd_block_pa_bits" && p.qkd_block !== "pa_bits"
        ? "No effect unless Key block is 'privacy-amplification block' - the bits it sets are that block's size."
      : key === "qkd_block_seconds" && p.qkd_block !== "seconds"
        ? "No effect unless Key block is 'seconds of link time'."
      : (key === "sat_block_passes" || key === "sat_block_seconds") && p.qkd_protocol === "e91"
        ? "No effect on E91 - no finite-key bound is modelled for an entangled source, so its key stays asymptotic."
      : key === "sat_block_passes" && p.sat_block !== "passes"
        ? "No effect unless Key block is 'passes pooled' - the default block is one pass."
      : key === "sat_block_seconds" && p.sat_block !== "seconds"
        ? "No effect unless Key block is 'seconds at this range' - the default block is one pass."
      : null;
    const dim = inertBecause !== null;
    return (
      <div key={key} style={{ minWidth: 120, flex: "1 1 120px" }}>
        <label className="muted" htmlFor={`pp-${key}`} style={{ fontSize: 12, opacity: dim ? 0.45 : 1 }}
          title={inertBecause ?? title}>{label}</label>
        <input id={`pp-${key}`} name={key} type="number" step={step} min={min} max={max} disabled={dim}
          value={p[key] as number} style={{ width: "100%", opacity: dim ? 0.45 : 1 }} onChange={(e) => setNum(key, e.target.value, min, max)} />
      </div>
    );
  };

  const fieldset = (title: string, children: React.ReactNode) => (
    <fieldset key={title} style={{ flex: "1 1 210px", minWidth: 190, border: "1px solid var(--border, #33384a)",
      borderRadius: 8, padding: "4px 10px 10px" }}>
      <legend className="muted" style={{ fontSize: 12, padding: "0 4px" }}>{title}</legend>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 8 }}>{children}</div>
    </fieldset>
  );

  // The lending page has one market and no channel: only these reach `simulate` and the private check.
  if (usecase === "defi_lending") {
    const market: Field[] = [
      ["Borrowers", "lending_borrowers", 1, 2, "borrowers in the pool, Bob among them. The pool's supply grows with them, so the utilisation a run starts at stays the same", lendingCfg().max_borrowers],
      ["Bob's opening LTV (%)", "lending_bob_ltv_pct", 1, 10, "Bob's opening debt as a share of his collateral's value. Liquidation starts where his health factor falls below 1", 80],
      ["Shock hour", "lending_shock_hour", 1, 1, "the hour of the one stated price fall", lendingCfg().hours - 1],
      ["Shock size (%)", "lending_shock_pct", 1, 0, "how far both assets fall at that hour; 0 turns it off", 90],
      ["Volatility (x)", "lending_vol_mult", 0.25, 0, "a multiple of both assets' configured volatility. The sweep below keeps its own axis", 8],
      ["Private checks", "lending_checks", 1, 2, "evenly spaced hours at which Bob's position is checked under encryption, and the first hour he can be liquidated. A closed position is not checked", 16],
      ["RNG seed", "seed", 1, 1, "the price path and the borrowers. The CKKS keys, masks and shares come from the browser's CSPRNG and take no draw from it"],
    ];
    return (
      <div style={{ marginTop: 10 }}>
        <div className="btn-row" style={{ justifyContent: "space-between", alignItems: "center" }}>
          <span className="muted" style={{ fontSize: 12 }}>Parameters — defaults from config; edits apply on the next Run.</span>
          <button className="btn ghost" onClick={resetParams} style={{ fontSize: 12 }}>Reset to defaults</button>
        </div>
        <div style={{ display: "flex", flexWrap: "wrap", gap: 12, marginTop: 8 }}>
          {fieldset("Market", [
            ...market.map(numField),
            <div key="lending_market" style={{ minWidth: 220, flex: "1 1 220px" }}>
              <label className="muted" htmlFor="pp-lending-market" style={{ fontSize: 12 }}
                title="Illustrative parameters, or Aave V3 Ethereum Core's own for WETH and WBTC as collateral and USDC as debt, read on chain at one pinned block: liquidation thresholds, bonus, the USDC rate curve, the reserve factor and the opening oracle prices. The borrowers, the price path and the fall stay generated.">
                Market parameters</label>
              <select id="pp-lending-market" name="lending_market" value={String(p.lending_market ?? "illustrative")} style={{ width: "100%" }}
                onChange={(e) => setParams({ ...params, lending_market: e.target.value })}>
                <option value="illustrative">Illustrative (no live market's)</option>
                <option value="aave_v3_core">Aave V3 Ethereum Core, block 26,492,593</option>
              </select>
            </div>,
          ])}
          {fieldset("Who holds the key", (
            <div style={{ minWidth: 220, flex: "1 1 220px" }}>
              <label className="muted" htmlFor="pp-custody" style={{ fontSize: 12 }}
                title="Carol is a separate key holder, standing in for the threshold committees confidential-DeFi systems use: Bob encrypts once and can go offline, and thresholds are public. The committee runs such a threshold: no one holds the key, and any 2 of 3 members re-encrypt each masked margin to Carol, on threshold BGV. With Bob, a bilateral lender's arrangement, he answers every check and the pool's thresholds are its own.">Key holder</label>
              <select id="pp-custody" name="lending_custody" value={String(p.lending_custody)} style={{ width: "100%" }}
                onChange={(e) => setParams({ ...params, lending_custody: e.target.value })}>
                <option value="keyholder">Carol, a separate key holder (thresholds public)</option>
                <option value="committee">A 2-of-3 committee, re-encrypting to Carol (threshold BGV)</option>
                <option value="borrower">Bob, bilateral (thresholds the pool's own)</option>
              </select>
            </div>
          ))}
        </div>
      </div>
    );
  }

  // Which stages a use case runs decides which fields can affect anything at all (FLOWS in
  // clientCompute.ts). A field that no stage reads is the same defect as a select that changes no
  // number: it invites a visitor to adjust something and then shows them an unchanged result.
  //
  // satellite_comms is the sharpest case. It runs `satellite_qkd`, which reads config.sat_* keys
  // that do not exist in makeDefaultParams at all, so the entire QKD-channel group was inert there
  // -- four fields, never any effect, on every run since the page was written.
  //
  // These now ASK the flow rather than restating it as three use-case lists. The lists had already
  // drifted: FLOWS.demo runs both qsmpc_compute and private_inference and appeared in neither, so
  // the Generic demo hid three controls its own pipeline went on to read. `buildConfig` gates on the
  // same predicates, so what is shown and what is sent cannot disagree.
  const fibreQkd = runsFibreQkd(usecase);
  const qsmpc = runsQsmpc(usecase);
  // Whether a stage READS the backend key, not whether the stage named `private_inference`
  // runs. Telecom reads it from `qml_ids`, so gating on the name hid the control entirely.
  const inference = readsInferenceBackend(usecase);

  const groups: { title: string; fields: Field[] }[] = [];
  if (fibreQkd) groups.push(
    { title: "QKD channel", fields: [
      ["QKD pulses", "qkd_pulses", 10000, 1,
       "channel uses the BB84 run samples: they measure the QBER and decide the abort, and they are the "
       + "key's block only when Key block is 'this run's pulses'"],
      ["Distance (km)", "qkd_distance_km", 5, 1, "fibre distance - raises loss + QBER. No block carries a key beyond about 300 km at these detector settings, so the field stops at 500", 500],
      // Both feed intrinsicQber. The misalignment cap of 0.5 is where the composed error saturates;
      // Eve alone reaches at most 0.25 (f = 1), composed independently with the channel's own error.
      ["Eve fraction", "qkd_eve", 0.05, 0, "intercept-resend fraction (0-1) - raises QBER", 1],
      // Round 80: the size of the key's block, each read only by the Key block choice that uses it.
      ["PA block (bits)", "qkd_block_pa_bits", 1000000, 1000,
       "key-basis detections in the privacy-amplification block, when Key block is 'privacy-amplification "
       + "block': the block finite-key analyses state, 1e7 in Rusca et al. 2018's Table I. The pulses it "
       + "takes follow from the channel: about 5.3e9, 5.3 s at 1 GHz, at 50 km", 1e11],
      ["Block seconds", "qkd_block_seconds", 1, 0.001,
       "seconds of link time in the key's block, when Key block is 'seconds of link time', at the "
       + "assumed clock", 1e6],
      ["Misalignment", "qkd_misalignment", 0.005, 0, "baseline optical error", 0.5],
      // THE CONTROL THE PANEL ALREADY CLAIMED EXISTED. `SdnControlPlanePanel` told the visitor twice
      // that skr/eskr "scale exactly with the Source rate control in the Parameters panel", and no
      // such control was ever rendered - the rate came from baked config. Seven inert controls have
      // been found in this project; that was the inverse, and worse, because the sentence sent a
      // reader looking for something that was not there.
      //
      // In MHz because that is the unit the panel prints, and the key name carries it so the one
      // conversion in `clientCompute.ts` cannot be silently wrong.
      ["Source rate (MHz)", "qkd_source_rate_mhz", 10, 1,
       "ASSUMED source repetition rate. No QKD hardware exists in this project and nothing here "
       + "measures a clock, so bit/s figures are this run's per-pulse bound multiplied by whatever "
       + "you set here. Default 1 GHz is the clock Rusca et al. 2018 state for the detector set "
       + "this page uses, a simulation set rather than a measured link. Their 100 ns dead time "
       + "makes the per-pulse bound depend on it as well: moving this moves the bound, skr, eskr "
       + "and the channel time together"]] });
  // The satellite channel, which `satellite_qkd` and `qsdc_telemetry` have always read and nothing
  // ever rendered. Without these the QSDC abort threshold could not be reached from the UI: Eve was
  // pinned at 0, so free-space QBER stayed near 0.033 against a 0.11 abort threshold.
  if (!fibreQkd) groups.push(
    { title: "Free-space channel", fields: [
      ["Downlink (km)", "sat_distance_km", 50, 1,
       "ground-to-LEO slant range - raises loss + QBER, and lowers the satellite: at the "
       + `${FREE_SPACE.freeSpace!.orbitAltitudeKm} km orbit the range implies the elevation. Past `
       + `${Math.round(rangeAtElevation(Number(p.sat_min_elevation_deg ?? 10)))} km the satellite is below the `
       + `minimum elevation, and past the horizon (${Math.round(rangeAtElevation(0))} km) there is no line `
       + "of sight: the run says so, and the Network tab on the satellite card shows how a relay "
       + "satellite or a constellation bridges it"],
      ["Eve fraction", "sat_eve", 0.05, 0,
       // COMPUTED, not quoted. These figures were literals (+0.4944, -0.6283) written under the
       // pooled-entropy formula without detector efficiency, and at 1 km with 2.0 + 1.0 dB the
       // current model gives -0.5984 with NO eavesdropper - so the tooltip described a delivery
       // that setting cannot produce. `csAt` runs the same function the satellite stage runs.
       "intercept-resend fraction (0-1). On the DEFAULT 800 km downlink this link is already "
       + "loss-limited at Eve=0 - its secrecy-capacity bound is negative before she arrives - so raising "
       + "this cannot flip the abort from link-limited to attributable. It takes BOTH a short range "
       + `and a near-zero budget: at 1 km with 0 + 0 dB the clean link's Eq. 8 bound is ${csAt(1, 0, 0, 0)} `
       + `bit per received carrier, and Eve at 0.40 drives it to ${csAt(1, 0, 0, 0.4)} - an abort this link would NOT `
       + "have suffered on its own, which is the one case that reports an eavesdropper. BB84 above "
       + "detects her at that fraction at any range", 1],
      ["Pulses", "sat_pulses", 500000, 1, "channel uses for the free-space downlink"],
      ["Quasi-QSDC key pool (Mbit)", "sat_stike_pool_mbit", 16, 0,
       "the pre-shared key one-way quasi-QSDC (STIKE, Pan et al. 2025) pads the telemetry with when two-way QSDC cannot close. "
       + "A frame reserves a key as long as its spread codeword and spends only the bits of the pulses Bob retained, so this "
       + "has to hold the reservation, not the spend. 0 means no pool: the telemetry falls back to the PQC session key"],
      ["Votes per telemetry bit", "sat_stike_votes", 2, 3,
       "how many retained pulses each telemetry bit gets on average in quasi-QSDC: the spreading. Bob takes the majority. "
       + "Fewer votes reserve and spend less key, and below a few leave bits with no retained pulse at all"],
      // The two fixed dB that decided every abort this page has ever shown. `channelLossDb` caps the
      // diffraction term inside the near field. At the defaults the floor is 4.9 dB at the zenith (1.87
      // dB of air and 3 dB of pointing), and with the detector g = 6.14 at zero range (Round 84; this
      // read "8 dB at ANY range ... g >= 79", from an older budget): at the default budget
      // C_s is negative at every range (Round 75's Micius budget; it read g >= 15.8 with a 4.0 dB
      // detector and no optics term, and before 2026-10-24 g >= 6.31 and a pooled tolerance). So
      // `qsdc_eavesdrop_detected` (= abort AND NOT link-limited) was 0
      // at every setting the page offered, the diagram's ABORTED branch was unreachable, and the
      // inline eavesdrop check named in the page subtitle could not be demonstrated. These select a
      // LINK, not a physics: the defaults are Liao et al. 2017's Micius downlink.
      ["Atmospheric (dB)", "sat_atmospheric_db", 0.5, 0,
       "the atmosphere at 1200 km, where Liao et al. (Nature 549, 43, 2017) estimate 3 to 8 dB for "
       + "Micius; the default is the 5.5 dB midpoint, and the 8 dB upper value is its own Downlink "
       + "profile. A downlink crosses the atmosphere once, near the ground, so this does not scale "
       + "with kilometres: it scales with the air mass of the elevation the range implies (Kasten "
       + `& Young 1989). At this value that is ${atmosphereDbAt(800, Number(p.sat_atmospheric_db ?? 5.5))} dB at `
       + `800 km and ${atmosphereDbAt(1, Number(p.sat_atmospheric_db ?? 5.5))} dB at the zenith. `
       + "Over Liao's 19 December 2016 pass the midpoint gives 1% fewer detections than were "
       + "counted. Qi et al. (Light Sci. Appl. 8, 22, "
       + "2019) ran QSDC over 1.5 km of fibre with 25.1 dB of total system loss; what sets Eve's "
       + "advantage there is the back channel, about 4.1 dB (g = 2.57), and the secrecy-capacity bound turns "
       + "positive here only when g is comparably small. Lowering this and Pointing is not enough on "
       + `its own: at 800 km diffraction and the receiver optics already take ${fixedFreeTermsDb(800)} dB, `
       + `so even a 3 dB budget leaves C_s at ${csAt(800, 1.5, 1.5, 0)}`, 20],
      ["Pointing (dB)", "sat_pointing_db", 0.5, 0,
       "fixed pointing and tracking loss (Liao et al. 2017: less than 3 dB), not scaled with "
       + "elevation. With the zenith atmosphere it is the floor under total channel loss: the "
       + "diffraction term falls to zero in the near field, these two do not", 20],
      // Round 77. Liao: "A single-orbit experiment ends when the satellite reaches 10 deg elevation
      // angle"; Sidhu et al. (arXiv:2602.11833, 2026) impose the same 10 degrees.
      ["Min elevation (deg)", "sat_min_elevation_deg", 1, 0,
       "no link below this elevation: the run reports no key and says why. Liao et al. (2017) end "
       + "each pass at 10 degrees and Sidhu et al. (arXiv:2602.11833, 2026) impose the same. Lower "
       + "it to see a longer pass through more air; past the horizon there is no link at any setting",
       89],
      // Round 78, the user's choice. Off by default: Xinglong's field stop is unpublished.
      ["Field stop (urad)", "sat_field_stop_urad", 1, 0,
       "the receiver's field-stop radius for an optional turbulence coupling loss; 0 turns it off. As "
       + "the satellite sinks, the seeing-limited image grows (r0 shrinks as sin(elevation)^(3/5), the "
       + "image is 0.98 lambda / r0 across) and a small stop loses its edge. Relative to the zenith, "
       + "because the station's measured optics already include the coupling there. Xinglong's stop is "
       + "not published; at 10 urad and Xinglong's 1.7 arcsec seeing it adds 0.1 dB at 645 km and 1.2 "
       + "dB at 1200 km. Zvenigorod's receiver accepts 25 urad, where it adds almost nothing", 200],
      // Round 79: the size of the key block, each read only by the Key block choice that uses it.
      ["Passes pooled", "sat_block_passes", 1, 1,
       "passes peaking at this range pooled into one key block, when Key block is 'passes pooled'. "
       + "A pass too low or too short for a key of its own can carry one pooled: Sidhu et al. (npj "
       + "Quantum Inf. 8, 18, 2022, Fig. 6) model systems with no key from one pass that make one "
       + "from two, and the run reports how many passes this link needs", 1000],
      ["Block seconds", "sat_block_seconds", 10, 1,
       "seconds of link time held at this range, when Key block is 'seconds at this range'. A low "
       + "orbit holds a range for seconds, not minutes, so this reads as a link that stays put - and "
       + "no flown experiment computed a finite key on a few seconds of a pass. The run reports how "
       + "many seconds a key would need", 100000],
      // Its own key, not the fibre page's. `qkd_distance_km` vs `sat_distance_km` exists because a
      // previous round evaluated the free-space MODEL at the fibre page's PARAMETERS and produced a
      // number that moved, which is harder to catch than one that does not. A single shared source
      // rate would rebuild exactly that.
      ["Source rate (MHz)", "sat_source_rate_mhz", 10, 1,
       "ASSUMED source repetition rate for the downlink. Its default is the Micius source's "
       + "100 MHz (Liao et al. 2017), the link the rest of this channel is taken from. Still an "
       + "assumption: no clock is measured anywhere in this project"]] });
  // "QSDC abort at QBER" (qsdc_threshold) was REMOVED here. Once the abort criterion became
  // secrecy capacity - Cs = 1 - h(e) - g*h(e), Qi et al. 2019 - nothing read config.qsdc_threshold,
  // so the control sat in this panel moving no surface on the page. There is no QBER threshold to
  // set under the corrected criterion; the tolerance is derived from the link's own loss. An inert
  // control is worse than a missing one because it reads as a knob that works.
  groups.push(
    { title: "OptiQKD (AI-QKD)", fields: [
      ["Opt samples", "qkd_opt_samples", 8, 4,
       "evaluation budget for the coordinate-ascent search, about budget / 8 rounds, stopping at the first round that improves nothing, so a larger budget can change nothing - enable 'Optimize QKD' to use it"]] },
    { title: "QRNG", fields: [
      // The Toeplitz extractor is O(n^2) and synchronous. Unbounded, this freezes the tab exactly
      // as the QCNN qubit count used to: ~4e9 operations at 32768 bits.
      ["QRNG bits", "qrng_bits", 512, 64,
       "quantum-random bits generated + health-checked per run - capped at 16384 because the "
       + "Toeplitz extractor is quadratic and runs on the main thread", 16384],
      // The comment here used to say this "moves the extracted bit count", and Round 20 restored the
      // field on that basis. It does not, at any setting this spinner can reach. It moves the LHL
      // BOUND (min-entropy + 2*eps_log2 + 2); delivered output is min(bound, requested), and
      // requested is the smaller one until qrng_bits drops below about 80 - which, with min 64 and
      // step 512, means 64 is the only reachable value where the delivered count changes at all.
      // Measured: at 1024 bits every eps from -1 to -128 returns byte-identical output.
      //
      // So the run now reports the bound itself as qrng_lhl_max_bits. The parameter is real - it is
      // the extractor's security level - and this is the observable it actually moves.
      ["LHL eps (log2)", "qrng_eps_log2", 1, -128,
       "extractor security 2^eps, consumed only by the Toeplitz and seedless extractors. Moves the "
       + "leftover-hash-lemma ceiling reported as qrng_lhl_max_bits; it shortens the delivered "
       + "output only when that ceiling falls below the bits you asked for", -1]] },
    { title: "Quantum / run", fields: [
      // On a page with trained weights this row is REPLACED by a select of the widths that ship -
      // see `qcnnWidths` below. It stays a free number in the configured range only where no trained circuit exists,
      // because there the width drives the untrained fallback and the benchmark row, where any value
      // is meaningful.
      ...(hasTrainedQcnn(usecase) ? [] : [
      ["Comparison qubits", "qubits", 1, benchCfg().quantum_qubits_min,
       "qubits of the untrained QOTP + Clifford+T comparison circuit behind the QSMPC-FHE row - not a "
       + `QCNN and not a classifier; capped at ${benchCfg().quantum_qubits_max}: the simulator is exact, so cost is 2^n`,
       benchCfg().quantum_qubits_max] as Field]),
      // min 1, not 0. quantumSim's rng() does `(seed >>> 0) || 1`, so seed 0 and seed 1 produced
      // byte-identical runs everywhere: the field's own minimum was a duplicate of the value one
      // step above it, and anyone comparing "seed 0" with "seed 1" was comparing a run with itself.
      ["RNG seed", "seed", 1, 1,
       "run reproducibility seed (starts at 1: the generator maps 0 to 1, so they are not distinct)"]] },
  );
  if (usecase === "telecom_ids") groups.push({ title: "IDS",
    // 250 full-batch gradient iterations over 8 x n x 0.75 rows, synchronously: same hang class.
    fields: [["Samples / class", "n_per_class", 50, 20,
              "QML-IDS training samples per attack class - capped at 2000; training is synchronous",
              2000]] });
  // Nothing is trained here, and the earlier tooltip said this figure trained the fraud model. Its
  // only reader sizes the PSI sets (clientCompute's `perParty`), and that reader lives in the `psi`
  // branch -- so under QSMPC op = "Secure sum" the field is inert. Say both things.
  if (usecase === "finance_aml") groups.push({ title: "Data",
    fields: [["AML transactions", "aml_transactions", 500, 200,
              "sizes the per-party PSI sets (about n/20 each, 20-2000). It does not train anything: "
              + "the fraud model is the published GBM. Only read when QSMPC op is PSI"]] });

  return (
    <div style={{ marginTop: 10 }}>
      <div className="btn-row" style={{ justifyContent: "space-between", alignItems: "center" }}>
        <span className="muted" style={{ fontSize: 12 }}>Parameters — defaults from config; edits apply on the next Run.</span>
        <button className="btn ghost" onClick={resetParams} style={{ fontSize: 12 }}>Reset to defaults</button>
      </div>
      <div style={{ display: "flex", flexWrap: "wrap", gap: 12, marginTop: 8 }}>
        {groups.map((g) => fieldset(g.title, g.fields.map(numField)))}
        {fieldset("Protocol", (
          <>
            {qsmpc && (
            <div style={{ minWidth: 120, flex: "1 1 120px" }}>
              <label className="muted" htmlFor="pp-op" style={{ fontSize: 12 }}>QSMPC op</label>
              <select id="pp-op" name="qsmpc_op" value={p.qsmpc_op as string} style={{ width: "100%" }}
                onChange={(e) => setParams({ ...params, qsmpc_op: e.target.value })}>
                <option value="">{usecase === "genomics" ? "Secure sum" : "PSI"} (use-case default)</option><option value="psi">PSI</option><option value="sum">Secure sum</option>
              </select>
            </div>)}
            {inference && (
            <div style={{ minWidth: 120, flex: "1 1 120px" }}>
              <label className="muted" htmlFor="pp-inf" style={{ fontSize: 12 }}>Inference</label>
              <select id="pp-inf" name="inference" value={p.inference as string} style={{ width: "100%" }}
                onChange={(e) => setParams({ ...params, inference: e.target.value })}>
                <option value="ckks">CKKS (FHE)</option>
                {/* Offered ONLY where trained weights actually ship. Genomics reaches the
                    private-inference stage but has no `qcnn_weights.json`, so selecting QCNN there
                    fell back to CKKS while two panels announced a quantum circuit had decided - a
                    control that changes nothing, which this project removes rather than explains. */}
                {/* "QCNN (QHE)" until 2026-10-30: the trained circuit applies no QOTP and no
                    homomorphic step - it runs on the plaintext features in this tab. */}
                {hasTrainedQcnn(usecase) && <option value="qcnn">QCNN (trained, not encrypted)</option>}
                {hasTrainedQcnn(usecase) && <option value="qcnn-ckks">QCNN (trained, under CKKS)</option>}
              </select>
            </div>)}
            {/* QCNN WIDTH, offered as the widths that actually ship rather than as 2..14.
                The number input let a visitor pick any width from 2 to 14 while exactly two trained
                circuits existed per page; every other value silently loaded the 8-wire file. The run
                then reported `qcnn_qubits` as the width that RAN, so the control and the metric
                disagreed and nothing on the page said which was which.
                The floor is the feature count - a wire carries a feature or is padded - so telecom
                (7 features) offers 7 and 8. Finance and medical offered 8 and 9 until Round 84, and
                their ninth wire carried no feature and was never convolved, so 9 gave the same class
                as 8 on every row: a second option that changes nothing is the inert-control defect,
                so a use case with ONE trained width names it rather than offering a choice.
                `qcnnWidths` is gated against the files on disk in both directions. */}
            {hasTrainedQcnn(usecase) && qcnnWidths(usecase).length > 1 && (
            <div style={{ minWidth: 120, flex: "1 1 120px" }}>
              <label className="muted" htmlFor="pp-qubits" style={{ fontSize: 12 }}
                title="Wires in the trained QCNN, simulated exactly on 2^n amplitudes in the clear or evaluated under CKKS on its input, so it is classically simulable at this size. Only widths with a shipped circuit are offered: a width with no artifact would silently load a different one. Telecom's 7 and 8 are different trained circuits, each with Hur, Kim and Park's two-qubit block on every neighbouring pair of wires.">QCNN qubits</label>
              <select id="pp-qubits" name="qubits" value={String(p.qubits)} style={{ width: "100%" }}
                onChange={(e) => setParams({ ...params, qubits: Number(e.target.value) })}>
                {qcnnWidths(usecase).map((w) => (
                  <option key={w} value={w}>{w} wires</option>
                ))}
              </select>
            </div>)}
            {hasTrainedQcnn(usecase) && qcnnWidths(usecase).length === 1 && (
            <div style={{ minWidth: 120, flex: "1 1 120px" }}>
              <span className="muted" style={{ fontSize: 12 }}
                title="One trained width ships for this use case: one wire per feature the circuit encodes, so a wider register would only add wires that carry no feature. The circuit is simulated exactly on 2^n amplitudes in the clear, or evaluated under CKKS on its input, so it is classically simulable at this size.">QCNN qubits</span>
              <div style={{ fontSize: 13, padding: "3px 0" }}>{qcnnWidths(usecase)[0]} wires (the one trained width)</div>
            </div>)}
            {/* Only the secure-sum path reads it, and only genomics/finance run that path. The old
                label promised a prime and accepted any integer: additive sharing over Z_100 is not
                a field, so the value is snapped to the next prime on entry rather than trusted. */}
            {/* `prime` is read ONLY on the secure-sum branch of the QSMPC stage, so on finance and the
                generic demo - where the resolved op is PSI - it was a live, undimmed field that
                changed nothing in the run. This panel already owns the mechanism for that case and
                had not applied it here. Dimmed with the reason rather than removed, because the
                field is genuinely load-bearing on genomics. */}
            {qsmpc && (() => {
              const primeInert = resolvedOp !== "sum"
                ? "No effect while QSMPC op resolves to PSI - only the secure-sum branch shares over this field."
                : null;
              return (
            <div style={{ minWidth: 120, flex: "1 1 120px" }}>
              <label className="muted" htmlFor="pp-prime"
                style={{ fontSize: 12, opacity: primeInert ? 0.45 : 1 }}>QSMS prime (0=auto)</label>
              <input id="pp-prime" name="prime" type="number" step={2} min={0} value={p.prime as number}
                style={{ width: "100%", opacity: primeInert ? 0.45 : 1 }}
                aria-disabled={primeInert ? true : undefined}
                title={primeInert ?? "Snapped to the next prime: secure summation shares over a prime field, and a composite modulus is not one."}
                onChange={(e) => setNum("prime", e.target.value, 0)} />
            </div>);
            })()}
            <div style={{ minWidth: 120, flex: "1 1 120px" }}>
              <label className="muted" htmlFor="pp-ext" style={{ fontSize: 12 }}>QRNG extractor</label>
              <select id="pp-ext" name="qrng_post" value={p.qrng_post as string} style={{ width: "100%" }}
                onChange={(e) => setParams({ ...params, qrng_post: e.target.value })}>
                <option value="von_neumann">von Neumann</option><option value="toeplitz">Toeplitz (LHL)</option><option value="seedless">seedless (2-source)</option>
              </select>
            </div>
            {/* THE LINK, BY PROFILE (Round 77). Each option is a JSON file under
                src/qsh/config/profiles/downlink/, values with their sources; choosing one loads its
                values into the controls above, which then override it. A new file is a new option,
                with no code change. */}
            {!fibreQkd && (() => {
              const profiles = linkProfiles("downlink");
              const chosen = profiles[String(p.sat_profile)];
              return (
            <div style={{ minWidth: 220, flex: "2 1 220px" }}>
              <label className="muted" htmlFor="pp-satprofile" style={{ fontSize: 12 }}
                title={chosen ? `${chosen.source}. ${chosen.note ?? ""}` : undefined}>Downlink profile</label>
              <select id="pp-satprofile" name="sat_profile" value={String(p.sat_profile)} style={{ width: "100%" }}
                onChange={(e) => {
                  const v = profileValues("downlink", e.target.value);
                  if (!v) return;
                  setParams({ ...params, sat_profile: e.target.value,
                    sat_atmospheric_db: Number(v.atmospheric_db), sat_pointing_db: Number(v.pointing_db),
                    sat_min_elevation_deg: Number(v.min_elevation_deg), sat_vacuum_decoy: v.vacuum_decoy ? 1 : 0,
                    sat_source_rate_mhz: Number(v.source_rate_hz) / 1e6,
                    sat_field_stop_urad: Number(v.field_stop_urad ?? 0) });
                }}>
                {Object.values(profiles).map((pr) => <option key={pr.id} value={pr.id}>{pr.label}</option>)}
              </select>
            </div>);
            })()}
            {/* THE FIBRE KEY'S BLOCK (Round 80): the same choice the satellite's Key block makes, for a
                link that holds its distance. QKDConfig.finite_key_block records the default and why. */}
            {fibreQkd && (() => {
              const e91 = p.qkd_protocol === "e91" || qkdOff;   // dims for either reason; `why` says which
              const why = qkdOff ? pqcOnlyWhy : e91 ? "No effect on E91 - no finite-key bound is modelled for an entangled source, so its key stays asymptotic. " : "";
              return (<>
            <div style={{ minWidth: 200, flex: "2 1 200px" }}>
              <label className="muted" htmlFor="pp-qkdblock" style={{ fontSize: 12, opacity: e91 ? 0.45 : 1 }}
                title={why + "The block the finite key is computed on (Rusca et al. 2018's one-decoy formula, which a 2026 review, Rev. Mod. Phys. 98, 035003, finds is not a rigorous bound as published): a privacy-amplification block of key-basis detections, as finite-key analyses state it; a time of link at the assumed clock; or this run's own pulses."}>Key block</label>
              <select id="pp-qkdblock" name="qkd_block" value={String(p.qkd_block)} style={{ width: "100%", opacity: e91 ? 0.45 : 1 }}
                aria-disabled={e91 ? true : undefined}
                onChange={(e) => setParams({ ...params, qkd_block: e.target.value })}>
                <option value="pa_bits">privacy-amplification block</option>
                <option value="seconds">seconds of link time</option>
                <option value="pulses">this run&apos;s pulses</option>
              </select>
            </div>
            <div style={{ minWidth: 140, flex: "1 1 140px" }}>
              <label className="muted" htmlFor="pp-qkdeps" style={{ fontSize: 12, opacity: e91 ? 0.45 : 1 }}
                title={why + "The secrecy parameter of the finite-key bound: the probability the key is not secret. Rusca et al. 2018 use 1e-9; smaller is stricter and costs key."}>Security parameter</label>
              <select id="pp-qkdeps" name="qkd_eps_sec" value={String(p.qkd_eps_sec)} style={{ width: "100%", opacity: e91 ? 0.45 : 1 }}
                aria-disabled={e91 ? true : undefined}
                onChange={(e) => setParams({ ...params, qkd_eps_sec: Number(e.target.value) })}>
                {[1e-6, 1e-9, 1e-10].map((v) => (
                  <option key={v} value={String(v)}>{v.toExponential(0)}{v === 1e-9 ? " (Rusca et al. 2018)" : ""}</option>
                ))}
              </select>
            </div>
            <StatisticsSelect id="pp-qkdstat" name="fk_deviation" value={String(p.fk_deviation)} dim={e91} why={why}
              dflt={qkdCfg().finite_key_deviation}
              onChange={(v) => setParams({ ...params, fk_deviation: v })} />
            {/* THE INTENSITY PAIR (Round 84, the user's choice: make both selectable). Two pairs that
                optimise different things on this fibre; QKDConfig.first_key_mu_signal has the trade. */}
            {(() => {
              const blockKey = fibreIntensities("block_key"), firstKey = fibreIntensities("first_key");
              const noDecoy = qkdOff ? pqcOnlyWhy : e91 ? "No effect on E91: an entangled source sends no signal or decoy pulses. " : "";
              return (
            <div style={{ minWidth: 220, flex: "2 1 220px" }}>
              <label className="muted" htmlFor="pp-qkdmu" style={{ fontSize: 12, opacity: e91 ? 0.45 : 1 }}
                title={noDecoy + `The mean photon numbers of the signal and the decoy the source sends. The two pairs answer different questions on this fibre, both found by the finite-key optimiser: ${blockKey.muSignal} / ${blockKey.muDecoy} carries more finite key on the default block, and ${firstKey.muSignal} / ${firstKey.muDecoy} needs the fewest pulses before any key exists. The default is the first.`}>Intensities (signal / decoy)</label>
              <select id="pp-qkdmu" name="qkd_intensities" value={String(p.qkd_intensities)} style={{ width: "100%", opacity: e91 ? 0.45 : 1 }}
                aria-disabled={e91 ? true : undefined}
                onChange={(e) => setParams({ ...params, qkd_intensities: e.target.value })}>
                <option value="block_key">{`${blockKey.muSignal} / ${blockKey.muDecoy}: more key per block`}</option>
                <option value="first_key">{`${firstKey.muSignal} / ${firstKey.muDecoy}: fewest pulses to a first key`}</option>
              </select>
            </div>);
            })()}</>);
            })()}
            {/* THE KEY BLOCK (Round 79). The key is the finite-key length of a block of link time;
                which block is the choice the published practice settles (QKDConfig.free_space_block). */}
            {!fibreQkd && (() => {
              const e91 = p.qkd_protocol === "e91" || qkdOff;   // dims for either reason; `why` says which
              const why = qkdOff ? pqcOnlyWhy : e91 ? "No effect on E91 - no finite-key bound is modelled for an entangled source, so its key stays asymptotic. " : "";
              return (<>
            <div style={{ minWidth: 200, flex: "2 1 200px" }}>
              <label className="muted" htmlFor="pp-satblock" style={{ fontSize: 12, opacity: e91 ? 0.45 : 1 }}
                title={why + "The block the finite key is computed on. One pass is the published practice: Micius (Liao et al. 2017, 2018), Tiangong-2 and the Micius-Zvenigorod session each computed a finite key over one pass, and Jinan-1 over fixed blocks inside one orbit. Pooling passes lets a pass too short for a key contribute to one (Sidhu et al. 2022). Seconds at this range is a link that holds its range, which a low orbit does not."}>Key block</label>
              <select id="pp-satblock" name="sat_block" value={String(p.sat_block)} style={{ width: "100%", opacity: e91 ? 0.45 : 1 }}
                aria-disabled={e91 ? true : undefined}
                onChange={(e) => setParams({ ...params, sat_block: e.target.value })}>
                <option value="pass">one pass peaking at this range</option>
                <option value="passes">passes pooled</option>
                <option value="seconds">seconds at this range</option>
              </select>
            </div>
            <div style={{ minWidth: 140, flex: "1 1 140px" }}>
              <label className="muted" htmlFor="pp-eps" style={{ fontSize: 12, opacity: e91 ? 0.45 : 1 }}
                title={why + "The secrecy parameter of the finite-key bound: the probability the key is not secret. Liao et al. 2017 set the statistical failure probability to 1e-9; smaller is stricter and costs key."}>Security parameter</label>
              <select id="pp-eps" name="sat_eps_sec" value={String(p.sat_eps_sec)} style={{ width: "100%", opacity: e91 ? 0.45 : 1 }}
                aria-disabled={e91 ? true : undefined}
                onChange={(e) => setParams({ ...params, sat_eps_sec: Number(e.target.value) })}>
                {[1e-6, 1e-9, 1e-10].map((v) => (
                  <option key={v} value={String(v)}>{v.toExponential(0)}{v === 1e-9 ? " (Liao et al. 2017)" : ""}</option>
                ))}
              </select>
            </div>
            <StatisticsSelect id="pp-satstat" name="sat_fk_deviation" value={String(p.sat_fk_deviation)} dim={e91} why={why}
              dflt={qkdCfg().free_space_finite_key_deviation}
              onChange={(v) => setParams({ ...params, sat_fk_deviation: v })} /></>);
            })()}
            {!fibreQkd && (
            <div style={{ minWidth: 160, flex: "1 1 160px" }}>
              <label className="muted" htmlFor="pp-vacuum" style={{ fontSize: 12 }}
                title="Micius sent a vacuum state as well as its decoy (50/25/25 per cent), so its receiver measures the vacuum yield and the bound is Ma et al. 2005's Vacuum+Weak estimate (Eqs. 34, 37). Without it the yield is left to Eve and the bound is the one-decoy Eq. (41), with the decoy taking the vacuum's share.">Decoy states</label>
              {(() => {
                // A profile whose shares leave no pulses for the vacuum cannot send it (Round 79):
                // the option is offered disabled, with the reason, and the run treats it as off.
                const v = profileValues("downlink", String(p.sat_profile));
                const noVacuum = v ? 1 - Number(v.p_signal) - Number(v.p_decoy) <= 1e-12 : false;
                return (
              <select id="pp-vacuum" name="sat_vacuum_decoy" value={noVacuum ? "0" : String(p.sat_vacuum_decoy)} style={{ width: "100%" }}
                onChange={(e) => setParams({ ...params, sat_vacuum_decoy: Number(e.target.value) })}>
                <option value="1" disabled={noVacuum}
                  title={noVacuum ? "This profile sends signal and decoy only, so there is no vacuum to measure." : undefined}>vacuum + one decoy</option>
                <option value="0">one decoy, no vacuum</option>
              </select>);
              })()}
            </div>)}
            <div style={{ minWidth: 120, flex: "1 1 120px" }}>
              <label className="muted" htmlFor="pp-proto" style={{ fontSize: 12, opacity: qkdOff ? 0.45 : 1 }}
                title={qkdOff ? pqcOnlyWhy.trim() : undefined}>QKD protocol</label>
              <select id="pp-proto" name="qkd_protocol" value={p.qkd_protocol as string} disabled={qkdOff}
                style={{ width: "100%", opacity: qkdOff ? 0.45 : 1 }}
                onChange={(e) => setParams({ ...params, qkd_protocol: e.target.value })}>
                <option value="bb84">BB84 (decoy)</option><option value="e91">E91 (CHSH)</option>
              </select>
            </div>
          </>
        ))}
      </div>
    </div>
  );
}

/** The statistics of a finite key (Round 82, the user's choice). One control per link since the #78 fix: the
 *  fibre's defaults to `QKDConfig.finite_key_deviation` (the union of two) and the satellite's to
 *  `QKDConfig.free_space_finite_key_deviation` (Chernoff), because a pass's small counts make the union the
 *  looser choice there. `dflt` names this link's default in the tooltip. */
function StatisticsSelect({ id, name, value, dim, why, dflt, onChange }: {
  id: string; name: string; value: string; dim: boolean; why: string; dflt: string; onChange: (v: string) => void;
}) {
  return (
    <div style={{ minWidth: 180, flex: "1 1 180px" }}>
      <label className="muted" htmlFor={id} style={{ fontSize: 12, opacity: dim ? 0.45 : 1 }}
        title={why + "How each count's expectation is bounded from what was observed. The published bounds (Lim et al. 2014, Rusca et al. 2018) move every count by the Hoeffding deviation of its basis total; Yin et al. 2020's variant of the Chernoff bound moves each by its own, far less for the small decoy and vacuum counts and more for counts over a quarter of their basis. 'Tighter of the two' bounds each both ways at half the failure probability and keeps the tighter: a union bound, the same security budget. It wins on the fibre; on a satellite pass Chernoff alone gives slightly more key, so each link has its own default (here: " + (dflt === "tighter" ? "tighter of the two" : dflt === "chernoff" ? "Chernoff" : "Hoeffding") + ")."}>Finite-key statistics</label>
      <select id={id} name={name} value={value} style={{ width: "100%", opacity: dim ? 0.45 : 1 }}
        aria-disabled={dim ? true : undefined} onChange={(e) => onChange(e.target.value)}>
        <option value="tighter">tighter of the two</option>
        <option value="chernoff">Chernoff (Yin 2020)</option>
        <option value="hoeffding">Hoeffding (published)</option>
      </select>
    </div>
  );
}
