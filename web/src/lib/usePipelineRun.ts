// Shared pipeline run-engine hook, used by both the generic E2E Orchestration page and
// the per-use-case pages. Encapsulates: crypto-agility options, advanced params, the
// Start/Stepwise/Pause/Resume/Step/Stop/Restart controls, the demo (client-side) vs backend
// (WS) transport branch, the live event stream, metrics, signature, and GIF/PNG frame capture.
import { useEffect, useMemo, useRef, useState, type RefObject } from "react";
import { api, type PipelineEvent, streamRun } from "./api";
import { multiPartyPsiCfg, benchCfg, dataCfg, idsCfg, lendingCfg, qkdCfg, qrngCfg, webCfg } from "./config";
import { FREE_SPACE } from "./quantumSim";
import { GENOMICS_DP } from "./clientDp";
import { assembleBenchmark, clientFlow, type PipelineControl, runClientPipeline } from "./clientCompute";
import { isClientDemo } from "./demoMode";
import { setRunStatus } from "./runStatus";

import { downloadCSV, downloadJSON, downloadNodePNG, FrameRecorder } from "./export";
import type { DiagramConfig } from "./useCaseFlows";
import { foldRun, stageMarks } from "./runTimeline";

/**
 * Whether a use case runs the stage that reads a given control.
 *
 * Derived from the FLOW, not from a hand-kept list of use-case ids, because the two disagreed. The
 * lists said QSMPC and inference belong to finance, medical and genomics; `FLOWS.demo` contains
 * `qsmpc_compute` AND `private_inference` and was in neither list. So the Generic demo hid three
 * controls that its own pipeline then read - and since `params` survives a use-case change on the
 * Orchestration page, whatever the previous use case had set is what the demo silently ran with.
 *
 * Asking the flow makes the panel and the run agree by construction: a control is shown exactly when
 * a stage exists to read it, and `buildConfig` ships it exactly when it is shown.
 */
export const runsQsmpc = (usecase: string) => clientFlow(usecase).includes("qsmpc_compute");
export const runsInference = (usecase: string) => clientFlow(usecase).includes("private_inference");
export const runsFibreQkd = (usecase: string) => clientFlow(usecase).includes("qkd_key_agreement");
/** Whether any quantum channel runs at all. The lending page has none, so its profile switch and QKD controls have nothing to read them. */
export const runsAnyQkd = (usecase: string) => clientFlow(usecase).some((s) => s === "qkd_key_agreement" || s === "satellite_qkd");

/** Stages whose implementation reads `config.inference` to choose a backend.
 *
 * `runsInference` above answers a different question - whether the use case runs the stage NAMED
 * `private_inference` - and using it to gate the Inference control conflated the two. Telecom reads
 * `config.inference` from `qml_ids`, so the control it depends on was never rendered: the page
 * offered no way to pick a backend at all, while the QCNN branch behind it sat ready. That is the
 * same inert-control failure as before with the halves swapped, and it survived the fix for the
 * first half because the reachability test asks about stages and artefacts, not about whether a
 * control exists to reach them.
 *
 * `tests/test_qcnn_reachable.py` now checks this list against the stage bodies that actually read
 * the key, so a stage gaining or losing the backend switch cannot leave this stale.
 */
export const INFERENCE_BACKEND_STAGES = ["private_inference", "qml_ids"];
export const readsInferenceBackend = (usecase: string) =>
  clientFlow(usecase).some((s) => INFERENCE_BACKEND_STAGES.includes(s));

/** Use cases that ship trained QCNN weights under `public/data/<dir>/qcnn_weights.json`.
 *
 * The same reasoning as the three predicates above, one level down. A backend option is honest only
 * when BOTH halves hold:
 *
 *   1. the artefact implementing it exists, and
 *   2. a stage the use case actually RUNS reads that artefact.
 *
 * Genomics failed the first half: it reaches `private_inference`, so `runsInference` is true and the
 * selector belongs on the page, but it ships no weights - its QCNN option fell back to CKKS while two
 * panels announced that a quantum circuit had decided the class.
 *
 * Telecom then failed the SECOND half, because this comment only stated the first. Adding
 * `telecom_ids` here and committing `qcnn_weights.json` satisfied condition 1, and the option duly
 * appeared - but `FLOWS.telecom_ids` runs `qml_ids`, not `private_inference`, and the QCNN branch
 * lived in the `private_inference` case. Same visible failure as genomics, opposite cause. tsc was
 * clean, every gate was green, and the weights were served with the right content-type; what surfaced
 * it was the deployed page never fetching them at all.
 *
 * `tests/test_qcnn_usecases.py` asserts this set against the files on disk (half 1) and
 * `tests/test_qcnn_reachable.py` asserts it against the stages in `FLOWS` (half 2), so training a
 * third circuit cannot leave the list stale, deleting one cannot leave it lying, and registering one
 * whose stage cannot reach it fails in CI rather than on the site.
 */
export const QCNN_USECASES = new Set(["finance_aml", "medical_fl", "telecom_ids"]);
export const hasTrainedQcnn = (usecase: string) => QCNN_USECASES.has(usecase);

/** The widths a trained circuit actually SHIPS for, per use case.
 *
 * The "QCNN qubits" control offered 2..14 on every page while exactly two artifacts existed for
 * telecom and one each for finance and medical. Every other width fell back to the 8-wire file in
 * silence: the control moved, the run reported `qcnn_qubits` as the width that actually ran, and the
 * two disagreed with no way for a visitor to tell. Round 40 made the control REACH the circuit;
 * it did not make the range honest.
 *
 * WHY THE SETS DIFFER, and it is a property of the data rather than a choice. A wire must carry a
 * feature or be padded, so the floor is the feature count: telecom has 7 features, medical 8 and
 * finance 8, and `qcnn_variational.py` refuses a narrower run outright ("8 features exceeds 7
 * wires"). Telecom can therefore be narrowed and the others can only be widened. Finance ships at
 * its floor: since Round 86's batch 6 (2026-11-26) it is the AMLworld circuit of the pre-registered
 * comparison, which encodes eight of AMLworld's inputs, one per wire, so its one trained width is 8;
 * from its Round 84 retrain until then it encoded the four columns the finance linear model reads,
 * at width 4.
 *
 * Kept beside `QCNN_USECASES` and gated the same way - `tests/test_qcnn_usecases.py` compares this
 * against `web/public/data/<dir>/qcnn_weights*.json` in BOTH directions, so adding a width without
 * declaring it, or declaring one without shipping it, fails in CI rather than on the site.
 *
 * ROUND 84 REMOVED 9 FROM FINANCE AND MEDICAL. Their ninth wire carried no feature and was pooled
 * into wire 0 without ever being convolved, so 8 and 9 wires gave identical classes on every bundled
 * row and identical metrics at five of five seeds: a choice that changed nothing. Telecom keeps both
 * of its widths because they are different trained circuits whose classes differ.
 */
export const QCNN_WIDTHS: Record<string, number[]> = {
  finance_aml: [8],
  medical_fl: [8],
  telecom_ids: [7, 8],
};
export const qcnnWidths = (usecase: string) => QCNN_WIDTHS[usecase] ?? [];

/** Use cases where a federated-training stage has both real data and somewhere to be rendered.
 *
 * The same rule as the predicates above, applied to an injected stage. `qfl` is `useState(true)` with
 * no writer, so the stage was injected into finance, genomics, telecom, satellite and the generic
 * demo as well - and in three of those it had neither half:
 *
 *   - No render target. `OrchestrationGraph`'s default flow has no `federated_training` node and
 *     `TwoPartyDiagram`'s federated step is medical-only, so the animation advanced to a stage no
 *     figure contained and every diagram row dimmed with nothing highlighted.
 *   - No real data. `realFederatedSet` maps only medical and finance to a bundled sample, so genomics,
 *     telecom and satellite trained on a synthetic two-cluster toy - whose accuracy was then handed to
 *     the agent panel as "federated accuracy" with no qualifier, on pages that never mention
 *     federation. The demo banner meanwhile still tells visitors federated training is the medical
 *     page's feature.
 *
 * Finance qualifies on both counts: `realFederatedSet` has its sample, and its diagram renders the
 * step. `tests/test_federated_scope.py` checks this set against the data map AND against both
 * figures, because for one round it checked only the data map. Finance was admitted on the sample
 * alone while `USECASE_SPECS.finance_aml` had no federated step and `OrchestrationGraph.FLOWS` had
 * no finance key - so the render half of the rule this comment states was false about the very use
 * case the comment cites, and CI was green. Measured on the deployed site: the stage started,
 * reported `federated_accuracy`, and no svg on the page contained the string "federat".
 */
export const FEDERATED_USECASES = new Set(["medical_fl", "finance_aml"]);
export const runsFederated = (usecase: string) => FEDERATED_USECASES.has(usecase);

const DEMO = isClientDemo();

// crypto-agility options for the pure static demo (mirror of /api/crypto-options)
export const DEMO_CRYPTO = {
  families: {
    kem: ["ml-kem-768+x25519", "ml-kem-1024+x25519"],
    qkd: ["bb84-decoy", "pqc-only"],
    fhe: ["tenseal-cpu", "openfhe-cpu"],
    mpc: ["mpyc-shamir"],
    sig: ["ml-dsa-65", "ml-dsa-87"],
  },
  defaults: { kem: "ml-kem-768+x25519", qkd: "bb84-decoy", fhe: "tenseal-cpu",
    mpc: "mpyc-shamir", sig: "ml-dsa-65" },
};

// Editable run parameters — defaults sourced from config (config.defaults.json / /api/config), so the
// WebUI Parameters panel starts from the backend defaults and any edit flows into the run config (no
// hardcoded literals here). Every field is overridable per run from the panel.
export const makeDefaultParams = () => ({
  // 1, not 0. Round 21 raised this field's `min` to 1 because quantumSim's rng() does
  // `(seed >>> 0) || 1` and maps both to the same stream - and left the DEFAULT at 0, so every
  // page shipped a field whose value sat below its own minimum, and "Reset to defaults"
  // restored an out-of-range value. Caught by capturing every input's value against its own
  // min/max rather than by reading either one alone.
  seed: 1,
  qkd_pulses: qkdCfg().pulses,
  // Round 80: the fibre key's block and its security parameter. See QKDConfig.finite_key_block.
  qkd_block: qkdCfg().finite_key_block,
  qkd_block_pa_bits: qkdCfg().finite_key_block_pa_bits,
  qkd_block_seconds: qkdCfg().finite_key_block_seconds,
  qkd_eps_sec: qkdCfg().finite_key_eps_sec,
  // Round 82: the fibre's finite-key statistics (QKDConfig.finite_key_deviation), and since the #78 fix the
  // satellite's own (QKDConfig.free_space_finite_key_deviation): one control each, so neither page's default
  // is the other's.
  fk_deviation: qkdCfg().finite_key_deviation,
  sat_fk_deviation: qkdCfg().free_space_finite_key_deviation,
  // Round 84: the fibre's intensity pair, "block_key" or "first_key" (QKDConfig.intensity_preset).
  qkd_intensities: qkdCfg().intensity_preset,
  qkd_distance_km: qkdCfg().distance_km,
  qkd_eve: qkdCfg().eve_intercept_fraction,
  qkd_misalignment: qkdCfg().misalignment,
  qkd_opt_samples: qkdCfg().optimize_n_samples,
  qrng_bits: qrngCfg().bits,
  n_per_class: idsCfg().n_per_class,
  aml_transactions: dataCfg().aml_transactions,
  // The lending page's market (Round 86). `lending/model.ts` `withRunParams` reads them; percentages because the panel shows them so.
  lending_borrowers: lendingCfg().borrowers,
  lending_bob_ltv_pct: lendingCfg().bob_initial_ltv * 100,
  lending_shock_hour: lendingCfg().shock_hour,
  lending_shock_pct: lendingCfg().shock_fraction * 100,
  lending_vol_mult: 1,
  lending_checks: lendingCfg().check_points,
  // Round 86: the genomics page's differential privacy, epsilon for the pooled count it releases (clientDp.ts).
  genomics_dp_epsilon: GENOMICS_DP.defaultEpsilon,
  lending_custody: lendingCfg().custody as string,   // "keyholder" | "borrower" | "committee"
  lending_market: "illustrative",                     // or a key of lending.market_presets: "aave_v3_core" (batch 6)
  qubits: benchCfg().quantum_qubits,
  qrng_eps_log2: qrngCfg().security_epsilon_log2,   // LHL extractor security 2^this (toeplitz/seedless)
  qsmpc_op: "",          // "" = the use case's default, which ParameterPanel names
  prime: 0,              // 0 = use config default
  inference: "ckks",     // "ckks" | "qcnn" | "qcnn-ckks" where a trained circuit ships
  qrng_post: qrngCfg().post_processing,             // "von_neumann" | "toeplitz" | "seedless"
  qkd_protocol: qkdCfg().protocol,                  // "bb84" (decoy) | "e91" (CHSH) — OptiQKD model
  // The satellite channel. `satellite_qkd` and `qsdc_telemetry` have read these four keys since the
  // page was written, and no default or control ever supplied them -- so Eve sat at 0, free-space
  // QBER never moved off ~0.033, and the inline eavesdrop check the page advertises could not fire
  // from any user action. Defaults come from the free-space channel model and config, not literals.
  sat_distance_km: FREE_SPACE.distanceKm,
  sat_eve: FREE_SPACE.eveFraction,
  sat_pulses: webCfg().demo_sat_pulses,
  sat_stike_pool_mbit: qkdCfg().stike_pool_bits / 1e6,
  sat_stike_votes: qkdCfg().stike_votes_per_bit,
  // The two fixed terms of the link budget, and the reason the eavesdrop check could never fire.
  // `channelLossDb` caps the diffraction term at the near field, so these floor total loss at 8 dB
  // no matter how short the range - with the detector's 3.0 dB, g >= 12.6 - and at the default
  // budget C_s is negative at every range (-1.01 at 0.1 km with no eavesdropper; it read 15.8 and
  // -3.70 before Round 75's Micius budget). Every abort was
  // therefore attributable to the budget rather than to Eve. (Corrected 2026-10-24: this comment
  // quoted g >= 6.31 and the pooled tolerance 1/(1+g), both from before detector efficiency entered
  // g and the per-basis entropy replaced the pooled one.) Exposing them lets a
  // visitor select a LINK (the Qi et al. 2019 demonstration was 4.1 dB on fibre) rather than edit
  // physics; the defaults are Liao et al. 2017's Micius downlink.
  sat_atmospheric_db: FREE_SPACE.freeSpace!.atmosphericDb,
  sat_pointing_db: FREE_SPACE.freeSpace!.pointingDb,
  // The two assumed source clocks, in MHz, one per channel. From config rather than a literal, so
  // the control opens on exactly the value `clientCompute.ts` would have used had nobody touched it
  // - a control whose default disagrees with the fallback behind it is a silent state change on
  // first render. Two keys because the two defaults have different provenance: the free-space
  // figure is the anchor experiment's own configuration, the fibre one is that clock carried over
  // to a channel it was not measured on.
  qkd_source_rate_mhz: qkdCfg().source_rate_hz / 1e6,
  sat_source_rate_mhz: qkdCfg().free_space_source_rate_hz / 1e6,
  // Round 77: the link a satellite run models - a profile under src/qsh/config/profiles/downlink/,
  // whose values every sat_* control overrides - the minimum elevation below which there is no link,
  // and whether the source sends the vacuum state (1) or one decoy only (0). Choosing a profile in
  // the Parameters panel loads its values into these controls. 1/0 rather than a boolean because the
  // Python stage reads the key with `bool()`, and the string "0" would read as true.
  sat_profile: qkdCfg().free_space_profile,
  sat_min_elevation_deg: FREE_SPACE.freeSpace!.minElevationDeg!,
  sat_vacuum_decoy: FREE_SPACE.vacuumDecoy ? 1 : 0,
  // The optional turbulence coupling's field-stop radius (Round 78); 0 = off, the default profile's.
  sat_field_stop_urad: FREE_SPACE.freeSpace!.fieldStopUrad ?? 0,
  // Round 79: the block the finite key is computed on - one pass peaking at the range, passes
  // pooled, or seconds held at the range - and its security parameter. See QKDConfig.free_space_block.
  sat_block: qkdCfg().free_space_block,
  sat_block_passes: qkdCfg().free_space_block_passes,
  sat_block_seconds: qkdCfg().free_space_block_seconds,
  sat_eps_sec: qkdCfg().free_space_eps_sec,
});

export const DEFAULT_PARAMS = makeDefaultParams();

export type PipelineParams = ReturnType<typeof makeDefaultParams>;

// `recordRef` is the DOM node captured for the animated-GIF and PNG exports: the figure on show on
// the Orchestration page (its architecture canvas or its stage-order graph), the canvas on a
// use-case page. Read at each capture, since the E2E page swaps the figure under it.
export function usePipelineRun(usecase: string, recordRef: RefObject<HTMLElement | null>) {
  // Seeded with the options the page would be given anyway (Round 86). They started empty and arrived
  // in an effect AFTER the first paint, so the page painted its selects at 42 px, then re-wrapped the
  // whole controls card when they filled: a layout shift of 0.18 to 0.23 on every use-case page and
  // the Orchestration page, measured on the deployed site at 1350 px. In the public demo these ARE the
  // options; in the full deployment the server's answer, below, replaces them.
  const [opts, setOpts] = useState<{ families: Record<string, string[]>; defaults: Record<string, string> }>(
    DEMO_CRYPTO,
  );
  const [kem, setKem] = useState(DEMO_CRYPTO.defaults.kem);
  const [qkd, setQkd] = useState(DEMO_CRYPTO.defaults.qkd);
  const [fhe, setFhe] = useState(DEMO_CRYPTO.defaults.fhe);
  const [mpc, setMpc] = useState(DEMO_CRYPTO.defaults.mpc);
  const [sig, setSig] = useState(DEMO_CRYPTO.defaults.sig);
  // Pinned: the browser's cost model reads "linear", and the Workload selector left in Round 18.
  const workload = "linear";
  // On by default where it is real. It runs a client-side FedAvg over the page's own bundled sample,
  // which is worth showing without making a visitor find a checkbox - but only two use cases HAVE such
  // a sample, so `buildConfig` gates the flag on `runsFederated`. The state is kept so the flag can
  // still be turned off programmatically for a test or a comparison.
  const [qfl, setQfl] = useState(true);
  // The medical CNN student under MPC: about 20 s in a worker, on by default, offered only where it can run.
  const [mpcCnn, setMpcCnn] = useState(true);
  // The published finance MLP under MPC: seconds in a worker, on by default, offered only where it can run.
  const [mpcMlp, setMpcMlp] = useState(true);
  const [mpcGnn, setMpcGnn] = useState(true);
  const [multiPsi, setMultiPsi] = useState(true);
  const [multiPsiParties, setMultiPsiParties] = useState(multiPartyPsiCfg().parties);
  const [optiqkd, setOptiqkd] = useState(false);         // "Optimize QKD (OptiQKD)" toggle (WS1 AI-QKD)
  // Which published model the orchestration's inference stage runs. "" = the registry's first
  // fetchable one for this use case, which is what every run used before this existed. Three use
  // cases publish more than one and could only ever exercise the first: medical has ResNet-18,
  // ResNet-50 and the CKKS student; satellite has four across two incomparable tasks.
  const [publishedModel, setPublishedModel] = useState("");
  // The backend the published ONNX models run on. "" = the config default (WASM); "webgpu" only when
  // the visitor selects it. A visitor's choice about their machine rather than the use case, so it
  // is NOT reset when the use case changes.
  const [onnxBackend, setOnnxBackend] = useState<"" | "webgpu">("");
  const [params, setParams] = useState({ ...DEFAULT_PARAMS });
  const resetParams = () => setParams({ ...makeDefaultParams() });

  const [runId, setRunId] = useState<string | null>(null);
  const [state, setState] = useState("idle");
  const [events, setEvents] = useState<PipelineEvent[]>([]);
  const [active, setActive] = useState<string | null>(null);
  const [done, setDone] = useState<Set<string>>(new Set());
  const [metrics, setMetrics] = useState<Record<string, any>>({});
  const [signature, setSignature] = useState<any>(null);
  const [artifacts, setArtifacts] = useState<Record<string, any>>({});
  const [benchmark, setBenchmark] = useState<any>(null);   // unified: assembled from the live run
  // THE TIMELINE (Round 86, the owner's choice of 2026-11-14): a position in the recorded log, as a count of events.
  // null follows the run; a number shows the canvas, the log and the metrics as they stood after that many events.
  const [cursor, setCursor] = useState<number | null>(null);
  const [gifBusy, setGifBusy] = useState(false);
  const [webmBusy, setWebmBusy] = useState(false);

  const stopRef = useRef<(() => void) | null>(null);
  const controlRef = useRef<PipelineControl | null>(null);
  // Which run owns the UI. Incremented by every `launch`, captured by that launch's handlers.
  //
  // WHY THIS EXISTS. `stop()` only sets a flag the pipeline reads BETWEEN stages, so a run stopped
  // mid-stage keeps executing to the end of that stage and then calls its `onEnd` - which used to
  // write its metrics, artifacts, signature and benchmark into state that a NEWER run already owned.
  // Pressing Restart during `private_inference` (seconds long: CKKS convolution, a garbled-circuit
  // argmax, three or four ONNX evaluations) therefore replaced the new run's results with the
  // previous run's, and flipped the badge to "stopped" while the new run was visibly still going.
  // The caption on the use-case page invites exactly that click. Comparing tokens makes a superseded
  // run inert rather than merely flagged.
  const runTokenRef = useRef(0);
  const logRef = useRef<HTMLDivElement>(null);
  const recorderRef = useRef<FrameRecorder | null>(null);
  const stageStartRef = useRef<Record<string, number>>({});
  const stageMsRef = useRef<Record<string, number>>({});

  useEffect(() => {
    const apply = (o: { families: Record<string, string[]>; defaults: Record<string, string> }) => {
      setOpts(o);
      setKem(o.defaults.kem); setQkd(o.defaults.qkd); setFhe(o.defaults.fhe);
      setMpc(o.defaults.mpc); setSig(o.defaults.sig);
    };
    if (DEMO) { apply(DEMO_CRYPTO); return; } // no backend in the public demo
    api.cryptoOptions().then(apply).catch(() => apply(DEMO_CRYPTO));
  }, []);

  useEffect(() => { logRef.current?.scrollTo(0, logRef.current.scrollHeight); }, [events]);

  // Clear the model choice when the use case changes.
  //
  // `/usecase/:id` matches the same route for every use case, so React Router does not remount this
  // hook - and the Orchestration page changes `usecase` without navigating at all. The chosen key
  // therefore survived into a use case that does not publish it, `browserModels(next).find(...)`
  // returned nothing, and the run reported "no published model registered for this use case" on a
  // page that has one. Observed: select the finance GBM, move to telecom, and telecom_ids.qml -
  // published, pinned and perfectly runnable - vanished.
  //
  // This is the same leak the Parameters controls had, one selector later. Anything keyed to the use
  // case has to be reset when the use case changes, or gated at the point of use.
  //
  // ROUND 43: that sentence states a rule about a SET and the code below it implemented one member.
  // `publishedModel` was cleared; the nine fields a run writes were not, because `reset()` is only
  // called from `launch()`. Measured on the deployed site: run `finance_aml` on `/orchestration`,
  // switch the selector to `demo`, and the QHE/FHE node still reads "(finance_aml.gbm on wasm)".
  // The caption was only the visible corner of it - `Orchestration.tsx` also offered the previous
  // run's events for export under the NEW use case's filename, and drew the old encrypted-agreement
  // chart under the new selection.
  //
  // It calls `reset()`, which is declared further down: legal because the effect body runs after
  // render, not during it, and `tsc` confirms. It cancels the in-flight run FIRST, because
  // `/usecase/:id` navigation is not blocked by `inFlight` the way the Orchestration selector is, so
  // a stage still running could otherwise write into the use case the visitor just switched to.
  useEffect(() => {
    stopRef.current?.();          // stop the previous run before its next stage lands
    runTokenRef.current += 1;     // and drop anything already in flight from it
    setPublishedModel("");
    reset();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [usecase]);

  // A flow with no quantum channel signs and draws "pqc-only", whatever the switch held on the last page.
  const effectiveQkd = runsAnyQkd(usecase) ? qkd : "pqc-only";
  const buildConfig = () => {
    // spread every numeric/editable param into the run config; the backend + demo read the keys they
    // know (ctx.config.get(key, <config default>)), so a Parameters-panel edit overrides the default.
    const { qsmpc_op, inference, prime, genomics_dp_epsilon, ...nums } = params;
    // `usecase` is READ by the run - `clientCompute`'s security facts pick the free-space channel
    // model with `config.usecase === "satellite_comms"` - and was never emitted here, so the key was
    // permanently `undefined` and the ternary permanently took the fibre branch. The satellite page
    // therefore printed a decoy-state tagged fraction of 7.26 computed over 50 km of FIBRE, using two
    // parameters that page does not even render, where the free-space downlink gives roughly 125.
    // A number labelled `measured` that describes a different channel is the defect class this
    // project treats as most serious, and it was caused by a missing key rather than by wrong maths.
    const c: Record<string, unknown> = { usecase, kem, qkd: effectiveQkd, fhe, mpc, sig, workload, ...nums };
    // Gated on the SAME predicates that decide whether the control is rendered, because `params`
    // survives a use-case change and the Orchestration page changes it without remounting. Set QSMPC
    // op = sum, Inference = qcnn and prime = 97 on Finance, then switch to Generic demo: the three
    // selects disappear and, before this gate, all three still reached the run. The demo flow reads
    // every one of them, so it performed a secure summation over Z97 with a QCNN readout, driven by
    // controls that were no longer on screen.
    if (runsQsmpc(usecase) && qsmpc_op) c.qsmpc_op = qsmpc_op;
    // `readsInferenceBackend`, not `runsInference`: the key is read by `qml_ids` too, and gating the
    // send on the stage NAME meant telecom's selection was dropped on the way to the run even once
    // the control was on screen and the branch existed. Three gates in series, each invisible alone.
    if (readsInferenceBackend(usecase) && inference) c.inference = inference;
    if (runsQsmpc(usecase) && prime > 0) c.prime = prime;
    // Read only on genomics, so sent only there: a run elsewhere never claims a privacy setting it does not use.
    if (usecase === "genomics") c.genomics_dp_epsilon = genomics_dp_epsilon;
    // Only when a choice was made. Absent, runPublishedModel falls to browserModel(usecase), so the
    // key never appears in a signed payload claiming a selection the visitor did not make.
    if (publishedModel) c.published_model = publishedModel;
    // Same rule: sent only when chosen, so a run's payload never claims a selection nobody made.
    if (onnxBackend === "webgpu") c.onnx_backend = "webgpu";
    // Gated on the same predicate style as the controls above: the flag reaches the run only where a
    // federated stage has real data and a figure to appear in.
    if (qfl && runsFederated(usecase)) c.qfl = true;
    if (mpcCnn && DEMO && usecase === "medical_fl") c.mpc_cnn = true;
    if (multiPsi && DEMO && usecase === "finance_aml") c.multi_party_psi = multiPsiParties;
    if (mpcMlp && DEMO && usecase === "finance_aml") c.mpc_mlp = true;
    if (mpcGnn && DEMO && usecase === "finance_aml") c.mpc_gnn = true;
    if (optiqkd) c.qkd_optimize = true;                  // run the AI-QKD parameter optimization this run
    // The full deployment's medical run takes its CNN path on MedMNIST, as the browser always runs the medical CNN
    // student. Until Round 86 nothing on the page reached that path: the Workload selector was gone and `workload`
    // stays "linear" for the cost model, so the full deployment ran a pixel-logistic model instead (a reader found it).
    // `dataset`, not `workload`: the browser's cost model keeps reading "linear".
    if (!DEMO && usecase === "medical_fl") c.dataset = "medmnist";
    return c;
  };

  /** Clear everything a run writes. ALL NINE fields, not the seven this used to clear.
   *
   *  `state` and `runId` were missing. From `launch()` that was invisible, because the next two
   *  statements set both - but the `[usecase]` effect above has no such follow-up, so resetting
   *  seven of nine would have left the badge reading `done` over an empty event log and a stale
   *  `runId` addressing a run belonging to another use case. Seven of nine is the same defect one
   *  layer in, which is why the set is derived from the writers rather than listed by hand:
   *  `handleEvent` writes active/done/events/metrics/state, the two `onEnd` blocks add
   *  artifacts/signature/benchmark, and `launch` adds runId.
   */
  const reset = () => {
    setEvents([]); setActive(null); setDone(new Set()); setMetrics({}); setSignature(null);
    setArtifacts({}); setBenchmark(null); setState("idle"); setRunId(null); setCursor(null);
    stageStartRef.current = {}; stageMsRef.current = {};
    recorderRef.current = new FrameRecorder(() => recordRef.current);
  };

  // assemble the unified benchmark from the finished run (prefer the server-assembled
  // `benchmark_result`; fall back to a client-side assembly for the pure demo / older runs)
  const finishBenchmark = (st: { metrics: Record<string, any>; artifacts: Record<string, any> }) => {
    // No model and no comparison circuit, so no row of the benchmark describes this run.
    if (!clientFlow(usecase).includes("quantum_comparison")) return;
    const server = (st.artifacts as any)?.benchmark_result;
    setBenchmark(server ?? assembleBenchmark(usecase, buildConfig(),
      { metrics: st.metrics, artifacts: st.artifacts, stageMs: stageMsRef.current }));
  };
  const captureFrame = () => { recorderRef.current?.capture().catch(() => {}); };

  // shared event handler for both transports (backend WS + client-side pipeline)
  const handleEvent = (e: PipelineEvent) => {
    setEvents((prev) => [...prev, e]);
    if (e.type === "stage_start") { setActive(e.stage); stageStartRef.current[e.stage] = e.t; }
    if (e.type === "stage_end") {
      setActive(null); setDone((p) => new Set(p).add(e.stage)); captureFrame();
      const s = stageStartRef.current[e.stage];          // recover per-stage duration (both transports)
      if (s != null) stageMsRef.current[e.stage] = Math.round((e.t - s) * 1000);
    }
    // "pausing"/"stopping" are honest intermediate states: the button has been pressed, the flag is
    // set, and the stage in flight runs to its end before the pipeline reads it. Only
    // `pipeline_pause_effective` means the run is actually sitting at the gate.
    if (e.type === "pipeline_pause") setState("pausing");
    if (e.type === "pipeline_pause_effective") setState("paused");
    if (e.type === "pipeline_stop_requested") setState("stopping");
    // The EFFECT. The client pipeline announces its halt through `onEnd`, which the backend
    // transport has no equivalent of - so over the API a stopped run told nobody it had stopped and
    // the badge stayed on "stopping". Reading it costs nothing on the client path, where `onEnd`
    // arrives immediately after and sets the same state.
    if (e.type === "pipeline_stop") setState("stopped");
    if (e.type === "pipeline_resume") setState("running");
    if (e.type === "metric") setMetrics((m) => ({ ...m, [String(e.data.name)]: e.data.value }));
  };

  const launch = async (startPaused: boolean) => {
    stopRef.current?.();
    reset();
    // Claim the UI for this run. Anything arriving from an earlier token is dropped, so the previous
    // run finishing its in-flight stage cannot write over these results.
    const token = ++runTokenRef.current;
    const mine = () => token === runTokenRef.current;
    const onEventOwned = (e: PipelineEvent) => { if (mine()) handleEvent(e); };
    setState(startPaused ? "paused" : "running");
    captureFrame();   // initial frame

    if (DEMO) {
      setRunId("client");
      controlRef.current = runClientPipeline(usecase, buildConfig(), {
        onEvent: onEventOwned,
        onEnd: (st) => {
          if (!mine()) return;
          setState(st.state); setMetrics(st.metrics); setArtifacts(st.artifacts ?? {});
          setSignature((st.artifacts as any)?.result_signature ?? null);
          finishBenchmark({ metrics: st.metrics, artifacts: st.artifacts ?? {} });
        },
      }, startPaused);
      stopRef.current = () => controlRef.current?.stop();
      return;
    }

    const { run_id } = await api.start(usecase, buildConfig(), startPaused);
    if (!mine()) return;                       // a newer run started while this awaited the server
    setRunId(run_id);
    stopRef.current = streamRun(run_id, onEventOwned, async () => {
      const st = await api.status(run_id).catch(() => null);
      if (st && mine()) {
        setState(st.state); setMetrics(st.metrics); setArtifacts((st.artifacts as any) ?? {});
        setSignature((st.artifacts as any)?.result_signature ?? null);
        finishBenchmark({ metrics: st.metrics, artifacts: (st.artifacts as any) ?? {} });
      }
    });
  };

  const start = () => launch(false);
  const startStepwise = () => launch(true);
  const pause = async () => { if (DEMO) { controlRef.current?.pause(); return; } if (runId) await api.pause(runId); };
  const resume = async () => { if (DEMO) { controlRef.current?.resume(); return; } if (runId) await api.resume(runId); };
  const step = async () => { if (DEMO) { controlRef.current?.step(); return; } if (runId) await api.step(runId); };
  const stop = async () => {
    // Do NOT set "stopped" here. Both pipelines emit `pipeline_stop_requested` (badge: stopping) and
    // reports "stopped" from `onEnd` once it has actually stopped, which is at the next stage
    // boundary. Setting it here is what made the badge say stopped while the run was still visibly
    // producing output.
    if (DEMO) { controlRef.current?.stop(); return; }
    if (runId) { setState("stopping"); await api.stop(runId); }
  };

  // The animation of a finished run is drawn by replaying its log (Round 86, the timeline): the figure is set to each
  // stage boundary in turn and captured once React has committed and painted it, so every frame shows its own moment
  // and the last one the finished run. The live recorder captures inside `handleEvent`, before React commits, so a
  // frame could show the moment before, and nothing captured after the run's last metrics. It is kept for an export
  // made while a run is still going.
  const nextPaint = () => new Promise<void>((resolve) => requestAnimationFrame(() => requestAnimationFrame(() => resolve())));
  const replayFrames = async (): Promise<FrameRecorder> => {
    const rec = new FrameRecorder(() => recordRef.current);
    const back = cursor;
    try {
      for (const at of stageMarks(events)) { setCursor(at); await nextPaint(); await rec.capture(); }
    } finally { setCursor(back); }
    return rec;
  };
  const framesForExport = async (): Promise<FrameRecorder | null> =>
    (inFlight ? recorderRef.current : events.length > 0 ? await replayFrames() : null);
  const downloadGif = async (filename: string) => {
    if (events.length === 0) return;
    setGifBusy(true);
    try { const rec = await framesForExport(); if (rec && rec.count > 0) await rec.encodeGIF(filename); }
    finally { setGifBusy(false); }
  };
  const downloadWebm = async (filename: string) => {
    if (events.length === 0) return;
    setWebmBusy(true);
    try { const rec = await framesForExport(); if (rec && rec.count > 0) await rec.encodeWebM(filename); }
    finally { setWebmBusy(false); }
  };
  const downloadPng = async (filename: string) => {
    if (recordRef.current) await downloadNodePNG(recordRef.current as HTMLElement, filename);
  };
  const downloadEvents = (filename: string) => downloadJSON(events, filename);
  const downloadMetricsCsv = (filename: string) =>
    downloadCSV(Object.entries(metrics).map(([metric, value]) => ({ metric, value })), filename);

  // The run's state for the sidebar (Round 80). Both run pages drew it as a chip fixed to the
  // bottom-right corner, which sat over the diagram, its legend and the Metrics table during every
  // run. Published here, once, so neither page can forget it; every in-flight state is shown,
  // "pausing" and "stopping" included, which the chip's exact-match test left out.
  const inFlight = !["idle", "done", "stopped", "error"].includes(state);

  // What the canvas, the log and the metrics table show: the run as it stands, or as it stood at the cursor. The cards
  // built from a run's artifacts are not replayed: they arrive whole at the end of the run.
  const marks = useMemo(() => stageMarks(events), [events]);
  const view = useMemo(() => {
    if (cursor == null || cursor >= events.length) return { active, done, metrics, events, at: events.length };
    return { ...foldRun(events, cursor), events: events.slice(0, cursor), at: cursor };
  }, [cursor, events, active, done, metrics]);
  useEffect(() => { logRef.current?.scrollTo(0, logRef.current.scrollHeight); }, [view.events.length]);

  // What the run's figures draw from: the crypto-agility selections, and the Parameters-panel
  // choices that change what crosses a lane. One object for both pages' canvases (Round 81): the
  // protocol and the QSMPC op live in params, not in the family selects, and passing only the family
  // is what once let an E91 run draw a BB84 arrow.
  const diagramConfig: DiagramConfig = useMemo(() => ({
    kem, qkd: effectiveQkd, sig, optiqkd, workload, mpcCnn: mpcCnn && DEMO, mpcMlp: mpcMlp && DEMO, mpcGnn: mpcGnn && DEMO, multiPsi: multiPsi && DEMO, multiPsiParties,
    qkdProtocol: String(params.qkd_protocol ?? ""),
    qsmpcOp: String(params.qsmpc_op ?? ""),
    inference: String(params.inference ?? ""),
    custody: String(params.lending_custody ?? ""),
  }), [kem, effectiveQkd, sig, optiqkd, workload, params, mpcCnn, mpcMlp, mpcGnn, multiPsi, multiPsiParties]);
  useEffect(() => {
    setRunStatus(inFlight ? { state, active } : null);
  }, [inFlight, state, active]);
  useEffect(() => () => setRunStatus(null), []);

  return {
    usecase, opts, kem, setKem, qkd, setQkd, fhe, setFhe, mpc, setMpc, sig, setSig,
    workload, qfl, setQfl, mpcCnn, setMpcCnn, mpcMlp, setMpcMlp, mpcGnn, setMpcGnn, multiPsi, setMultiPsi, multiPsiParties, setMultiPsiParties, optiqkd, setOptiqkd,
    publishedModel, setPublishedModel, onnxBackend, setOnnxBackend,
    params, setParams, resetParams,
    runId, state, events, active, done, metrics, signature, artifacts, benchmark, diagramConfig,
    cursor, setCursor, marks, view,
    gifBusy, webmBusy, logRef, captureFrame,
    start, startStepwise, pause, resume, step, stop,
    downloadGif, downloadWebm, downloadPng, downloadEvents, downloadMetricsCsv,
    running: state === "running", paused: state === "paused",
    // `running` and `paused` are exact-match, so the transitional "pausing"/"stopping" states are
    // neither - which would have re-enabled Start and the published-model select mid-run. Button
    // enablement asks "is a run in flight", which is a different question from "is it producing
    // output right now", and conflating the two is what made the two new states unsafe to add.
    inFlight,
  };
}
