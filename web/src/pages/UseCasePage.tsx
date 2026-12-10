import { EncryptedAgreementChart, MeasuredAgainstPublished, NoEncryptedComparison, VerificationChart } from "../components/VerificationChart";
import { downloadJSON, webmType } from "../lib/export";
import { buildResultsBundle, loadedBundleAsset } from "../lib/resultsBundle";
import type { EncryptedAgreementPlot } from "../components/VerificationChart";
import { useEffect, useRef, useState } from "react";
import { Link, useParams } from "react-router";
import AgenticAIPanel from "../components/AgenticAIPanel";
import SdnControlPlanePanel from "../components/SdnControlPlanePanel";
import BenchmarkPanel from "../components/BenchmarkPanel";
import { ModelPanel } from "../components/ModelPanel";
import { ProvenanceBadge, type Provenance } from "../components/ProvenanceBadge";
import PipelineControls from "../components/PipelineControls";
import RunMonitor from "../components/RunMonitor";
import PartyLedger from "../components/PartyLedger";
import TimelineBar from "../components/TimelineBar";
import MpcCnnPanel from "../components/MpcCnnPanel";
import FedHeartPanel, { type FedHeartSitesMeta } from "../components/FedHeartPanel";
import CxrFlCard from "../components/CxrFlCard";
import CxrSplitInference from "../components/CxrSplitInference";
import SquareStudentCkks from "../components/SquareStudentCkks";
import EncoderSquareHeadCkks from "../components/EncoderSquareHeadCkks";
import Nodule3dCard from "../components/Nodule3dCard";
import PcgFlCard from "../components/PcgFlCard";
import MurmurDpCard from "../components/MurmurDpCard";
import SatBoundaryCard from "../components/SatBoundaryCard";
import SatOpssatBenchmarkCard from "../components/SatOpssatBenchmarkCard";
import FinanceHiSmallForest from "../components/FinanceHiSmallForest";
import MedBreastMnistBenchmarkCard from "../components/MedBreastMnistBenchmarkCard";
import SatelliteQcnnCard from "../components/SatelliteQcnnCard";
import SatVusPrCard from "../components/SatVusPrCard";
import SatThresholdsCard from "../components/SatThresholdsCard";
import SatJinanPassCard from "../components/SatJinanPassCard";
import NiddFederatedCard, { type NiddFederatedLive } from "../components/NiddFederatedCard";
import NiddCleanProtocolsCard from "../components/NiddCleanProtocolsCard";
import HonestDataChecksCard from "../components/HonestDataChecksCard";
import BusbraExternalCard from "../components/BusbraExternalCard";
import SatqkdCheckCard from "../components/SatqkdCheckCard";
import SatQsdcModelsCard from "../components/SatQsdcModelsCard";
import PfcpHeldOutDayCard from "../components/PfcpHeldOutDayCard";
import PfcpDatasetsAuditCard from "../components/PfcpDatasetsAuditCard";
import type { FedHeartDpResult, FedHeartResult } from "../lib/clientFedHeart";
import GenomicsDpCard, { type GenomicsDpArtifact } from "../components/GenomicsDpCard";
import FinanceAccuracyCost from "../components/FinanceAccuracyCost";
import GenomicsReferenceCurves from "../components/GenomicsReferenceCurves";
import FinanceQcnnComparisonCard from "../components/FinanceQcnnComparisonCard";
import FinanceDpCard, { type FinanceDpArtifact } from "../components/FinanceDpCard";
import VerificationsCard from "../components/VerificationsCard";
import PublishedComparisonCard from "../components/PublishedComparisonCard";
import BackendCompareCard from "../components/BackendCompareCard";
import DefiQcnnCard from "../components/DefiQcnnCard";
import { flambyRows, modelRows, PAGE_NOTES, qcnnRows } from "../lib/publishedComparisons";
import { useQcnnRecord } from "../lib/qcnnRecord";
import MpcGnnPanel from "../components/MpcGnnPanel";
import SatForecastResidual from "../components/SatForecastResidual";
import { ConfusionCard, PrsLocusCard } from "../components/ModelExplanations";
import MpcMlpPanel from "../components/MpcMlpPanel";
import QcnnCkksPanel from "../components/QcnnCkksPanel";
import QcnnCircuitCard from "../components/QcnnCircuitCard";
import TransactionGraphCard from "../components/TransactionGraphCard";
import MultiPsiPanel from "../components/MultiPsiPanel";
import LendingPanels from "../components/LendingPanels";
import QsdcLinkPanel from "../components/QsdcLinkPanel";
import type { LendingMarketReport, LendingPrivateReport, LendingSweepReport } from "../lib/lending/report";
import type { ForecastResidualReport, MpcCnnReport, MpcGnnReport, MpcMlpReport, MultiPsiReport, QcnnCkksReport, VerificationSummary } from "../lib/clientCompute";
import type { QcnnRescore } from "../lib/qcnnRescore";
import ShapPanel from "../components/ShapPanel";
import UseCaseCanvas, { type ModelledView } from "../components/UseCaseCanvas";
import { FHEVM_CAPTION, FHEVM_LEGEND, FHEVM_SPEC } from "../lib/fhevmModel";
import { USECASE_SPECS } from "../lib/useCaseFlows";
import { Qcnn3D, Qotp3D, Sat3D } from "../components/Lazy3D";

/** The 3D view's illustrative input, at module scope: an inline array literal is a new object on every
 *  render, and the page re-renders on every pipeline event, so the view rebuilt its WebGL renderer
 *  20 to 26 times per run until the browser refused new contexts. */
const QCNN3D_FEATURES = [0.3, -0.5, 0.8, 0.1, -0.9, 0.6, -0.2, 0.4];
/** The lending canvas's second view (Round 86, the owner's choice of 2026-11-21): the same check on Zama's FHEVM, modelled. */
const FHEVM_VIEW: ModelledView = { spec: FHEVM_SPEC, caption: FHEVM_CAPTION, legend: FHEVM_LEGEND, source: "Zama's documentation" };
import { FibreDistanceCharts, QsdcRangeChart } from "../components/QkdCharts";
import QrngHealthLive from "../components/QrngHealthLive";
import Bb84PhotonPanel from "../components/Bb84PhotonPanel";
import SatNetworkPanel from "../components/SatNetworkPanel";
import Tabs from "../components/Tabs";
import { satChannel } from "../lib/satLink";
import Details from "../components/Details";
import NotFound from "../components/NotFound";
import KeyPoints from "../components/KeyPoints";
import StageBadge from "../components/StageBadge";
import { FIBER, FREE_SPACE } from "../lib/quantumSim";
import { DEMO_BANNER, isClientDemo } from "../lib/demoMode";
import { hasTreeAttribution, modelsFor } from "../lib/config";
import { USECASE_META } from "../lib/useCases";
import { hasTrainedQcnn, usePipelineRun } from "../lib/usePipelineRun";
import { clientFlow } from "../lib/clientCompute";
import { NiddSquareNote, type NiddSquareShown } from "../components/NiddSquareNote";

const DEMO = isClientDemo();

/** Route entry. Resolves the id and renders nothing else, so the branch below never sits in front
 *  of a hook: UseCaseView owns every hook and is mounted or unmounted as a whole. Putting the guard
 *  inside UseCaseView instead would call fewer hooks on the invalid path, and React tears the tree
 *  down with "rendered fewer hooks than expected" the moment a valid id is edited into a bad one. */
export default function UseCasePage() {
  const { id } = useParams();
  // An unrecognised id used to render Finance under Finance's title while the address bar still
  // said something else, so a stale or mistyped link presented one industry's data as another's.
  // The route matches, so App's catch-all NotFound never fires; this page has to say so itself.
  // A page needs a canvas spec AND a page entry: the generic demo has the first since Round 81 (the E2E
  // page draws it) and no page of its own, so `/usecase/demo` stays unknown rather than half-drawn.
  if (!id || !(id in USECASE_SPECS) || !(id in USECASE_META)) return <UnknownUseCase id={id} />;
  return <UseCaseView usecase={id} />;
}

function UseCaseView({ usecase }: { usecase: string }) {
  const meta = USECASE_META[usecase];
  const diagramRef = useRef<HTMLDivElement>(null);
  const run = usePipelineRun(usecase, diagramRef);
  // The trained QCNN's recorded headline, for the published-figure table's QCNN rows (checklist CS13).
  const qcnnRecord = useQcnnRecord(usecase);
  // Before a run there is nothing to export: GIF silently did nothing (the recorder is only
  // built by launch()) and Metrics wrote an empty CSV. BenchmarkPanel already gates on
  // rows.length; these now match it.
  const hasRun = run.events.length > 0;
  // No model, no quantum channel and no benchmark row describes this page, so those panels do not appear on it.
  const lending = usecase === "defi_lending";
  // Which view the lending canvas draws: the run, or the same check on FHEVM, modelled. The run's view each time the page opens.
  const [canvasView, setCanvasView] = useState<"run" | "fhevm">("run");
  // The page is reused when the address moves to another use case, so the view goes back to the run there too.
  useEffect(() => setCanvasView("run"), [usecase]);
  const { events, active, done, metrics, signature, artifacts, state, logRef, gifBusy, webmBusy, benchmark,
    downloadGif, downloadWebm, downloadPng, downloadEvents, downloadMetricsCsv } = run;
  // The published-figure comparison's rows, drawn by its card and carried by Results (JSON): one list for both.
  const publishedComparison = [
    ...modelRows(modelsFor(usecase), artifacts?.verifications as VerificationSummary[] | undefined),
    ...(usecase === "medical_fl" && artifacts?.fedHeart ? flambyRows(artifacts.fedHeart as FedHeartResult) : []),
    ...qcnnRows(usecase, qcnnRecord, (artifacts?.qcnn_rescore as QcnnRescore | undefined) ?? null),
  ];

  return (
    <div>
      <h1 className="page-title">{meta.title}</h1>
      <p className="page-sub">{meta.blurb}</p>
      <p className="muted small" style={{ marginTop: -4 }}><b>Differential privacy:</b> {meta.privacy}</p>
      <div className="pill-row" style={{ marginBottom: 10 }}>
        <span className="tag">{meta.industry}</span>
      </div>
      {DEMO && <div className="note" style={{ marginBottom: 12 }}>🖥️ {DEMO_BANNER}</div>}

      {/* SECTION HEADINGS, for a screen reader's heading list (SC 1.3.1). Every card title on this
          page is an h3, in this file and in the components it renders, so the outline went from
          the page title straight to h3. Converting the card titles would change visual weight
          everywhere; these four h2s group them instead, hidden because the cards already read as
          sections to the eye. Round 74. */}
      <h2 className="sr-only">Architecture simulator</h2>
      {/* Live architecture simulator: Start/Stop/Restart/Pause/Step drive the canvas animation */}
      <PipelineControls run={run} />
      {/* `overflowX: "auto"` because this div hand-rolls the LOOK of `.card` and not its behaviour.
          `.card` carries `overflow-x: auto`, and its comment records the mobile audit that put it
          there - at 390px the document was 1326px wide, 936px of horizontal page scroll, "from two
          diagram SVGs (990px, 930px)" among others. The two-party diagram then here set `minWidth: 680`
          DELIBERATELY, so it scrolls inside its container rather than shrinking to ~4.5px labels,
          and its comment says that is "what `.card { overflow-x: auto }` already provides". It was
          right about the rule and wrong about this element: copying the panel background, radius and
          padding by hand reproduced the appearance and dropped the one property that mattered.
          Measured on the deploy at a 500px viewport before this: 204px of document overflow, and
          exactly ONE genuine cause once nav-internal scrollers are discounted - this SVG. */}
      <div ref={diagramRef} style={{ marginTop: 16, background: "var(--panel)", borderRadius: 10,
                                     padding: 8, overflowX: "auto" }}>
        {/* The run's own config object (usePipelineRun), the one the E2E page's canvas reads too. */}
        {/* The run as it stands, or as it stood at the timeline's position (Round 86). */}
        {lending && (
          <div className="ucc-views" role="group" aria-label="What the canvas draws">
            <button type="button" className="ucc-view" aria-pressed={canvasView === "run"} onClick={() => setCanvasView("run")}>This run</button>
            <button type="button" className="ucc-view" aria-pressed={canvasView === "fhevm"} onClick={() => setCanvasView("fhevm")}>FHEVM, modelled</button>
            {canvasView === "fhevm" && <StageBadge kind="modelled" />}
          </div>
        )}
        <UseCaseCanvas usecase={usecase} activeStage={run.view.active} doneStages={run.view.done} metrics={run.view.metrics}
          config={run.diagramConfig} model={lending && canvasView === "fhevm" ? FHEVM_VIEW : undefined} />
      </div>
      <TimelineBar events={events} cursor={run.cursor} setCursor={run.setCursor} marks={run.marks} inFlight={run.inFlight} />
      {/* THE REASON, VISIBLE - the same fix as `Orchestration.tsx`'s export row and for the same
          reason. `disabled` removes a button from the tab order, so a reason living only in `title`
          is reachable by hovering a mouse and by nothing else. Both pages were swept together
          because a fix applied to one export row and not the other is exactly how the agreement
          scatter went three rounds without the shape channel its four siblings were given. */}
      {!hasRun && (
        <p className="muted small" style={{ marginTop: 10, marginBottom: 0 }}>
          Run the simulator first - the animation, events and metrics exports stay unavailable until
          a run has produced events. The diagram image can be exported at any time.
        </p>
      )}
      <div className="btn-row" style={{ marginTop: 10 }}>
        <button className="btn ghost" onClick={() => downloadPng(`${usecase}-architecture.png`)}>⬇ Diagram (PNG)</button>
        <button className="btn ghost" onClick={() => downloadGif(`${usecase}-simulator.gif`)}
          disabled={gifBusy || !hasRun} title={hasRun ? undefined : "Run the simulator first"}>
          {gifBusy ? "Encoding…" : "⬇ Animation (GIF)"}
        </button>
        {webmType() ? (
          <button className="btn ghost" onClick={() => downloadWebm(`${usecase}-simulator.webm`)}
            disabled={webmBusy || !hasRun} title={hasRun ? "The same frames as the GIF, by the browser's own video encoder, about 0.4 s per frame" : "Run the simulator first"}>
            {webmBusy ? "Recording…" : "⬇ Animation (WebM)"}
          </button>
        ) : null}
        <button className="btn ghost" onClick={() => downloadEvents(`${usecase}-events.json`)}
          disabled={!hasRun} title={hasRun ? undefined : "Run the simulator first"}>⬇ Events (JSON)</button>
        <button className="btn ghost" onClick={() => downloadMetricsCsv(`${usecase}-metrics.csv`)}
          disabled={!hasRun} title={hasRun ? undefined : "Run the simulator first"}>⬇ Metrics (CSV)</button>
        <button className="btn ghost" onClick={() => downloadJSON(buildResultsBundle({ usecase, params: run.params,
            metrics, artifacts: artifacts ?? {}, events, bundleAsset: loadedBundleAsset(),
            publishedComparison: publishedComparison as unknown as Record<string, unknown>[] }), `${usecase}-results.json`)}
          disabled={!hasRun}
          title={hasRun ? "This run's parameters, metrics, log, its cards' rows, every model's re-scoring and the signed record; "
            + "its left_out list names each card it does not carry (a committed record's, or one run by its own button) and why"
            : "Run the simulator first"}>⬇ Results (JSON)</button>
        <span className="muted" style={{ fontSize: 12, alignSelf: "center" }}>
          ▶ Start plays the protocol · Pause/Step advance it · ↻ Restart replays
        </span>
      </div>

      <PartyLedger usecase={usecase} events={run.view.events} config={run.diagramConfig} />
      <RunMonitor events={run.view.events} metrics={run.view.metrics} signature={signature} logRef={logRef} />

      {/* The simulated channel across its whole range, beside the single run above. Computed from the
          same model functions the run calls, at this page's own parameter values. Round 58. */}
      {(usecase === "telecom_ids" || usecase === "satellite_comms") && (
        <div className="card">
          <h3>Simulated quantum channel across its range <StageBadge kind="simulated" /></h3>
          {usecase === "satellite_comms"
            ? (() => {
                // The run's own link - profile, minimum elevation and the rest - for every view below.
                const sat = satChannel(run.params as Record<string, any>);
                // Two tabs since Round 77: one downlink across its range, and what carries a key past
                // the horizon that downlink cannot see over.
                return (
                  <Tabs label="Satellite channel views" tabs={[
                    { id: "downlink", title: "Downlink", content: () => (
                      <>
                        <QsdcRangeChart channel={sat} />
                        <QsdcLinkPanel channel={sat} metrics={metrics} />
                        <Details summary="Downlink geometry in 3D">
                          <Sat3D slantKm={sat.distanceKm} orbitKm={Number(sat.freeSpace!.orbitAltitudeKm)}
                            minElevationDeg={Number(sat.freeSpace!.minElevationDeg)}
                            stationKm={Number(sat.freeSpace!.stationAltitudeKm ?? 0)} />
                        </Details>
                      </>
                    ) },
                    { id: "network", title: "Network", content: () => (
                      <SatNetworkPanel params={run.params as Record<string, any>} />
                    ) },
                  ]} />
                );
              })()
            : <FibreDistanceCharts misalignment={Number(run.params.qkd_misalignment ?? FIBER.misalignment)}
                eve={Number(run.params.qkd_eve ?? 0)}
                intensities={run.params.qkd_intensities as string | undefined} />}
        </div>
      )}

      <h2 className="sr-only">{lending ? "The market and the private check" : "Models and verification"}</h2>
      {lending && (
        <LendingPanels market={artifacts?.lending as LendingMarketReport | undefined}
          sweep={artifacts?.lending_sweep as LendingSweepReport | undefined}
          check={artifacts?.lending_private as LendingPrivateReport | undefined} ran={hasRun} state={state}
          custody={String(run.params.lending_custody)} />
      )}
      {lending && <DefiQcnnCard />}
      {/* What produced the inference on this page: the published ONNX model, the bundled real
          model, or placeholder weights. Read from the run's own metrics, not asserted. */}
      {/* BOTH inferences, because the run performs two and this panel used to name only one - the
          smaller one. It read "MEASURED (plain JS) - js-linear (bundled real model)" on a run that
          had also just executed a pinned ResNet-18, so the panel headed "Inference provenance"
          described the least of what the page had done and the published model appeared nowhere
          above the Models panel. They are different corpora and neither substitutes for the other,
          so both are labelled rather than merged into one badge. */}
      {(metrics?.inference_provenance || metrics?.published_model) && (
        <div className="card" style={{ display: "grid", gap: 8 }}>
          <strong style={{ fontSize: 13 }}>Inference provenance</strong>
          {metrics?.inference_provenance && (
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <span className="muted" style={{ fontSize: 12, minWidth: 190 }}>
                {String(metrics.inference_provenance_label ?? "Pipeline model, on this page's own data")}
              </span>
              <ProvenanceBadge
                kind={String(metrics.inference_provenance) as Provenance}
                detail={String(metrics.inference_backend ?? "")}
                evidence={{ model: metrics.inference_model ?? null }}
              />
            </div>
          )}
          {metrics?.published_model && (
            <div style={{ display: "flex", alignItems: "center", gap: 10, flexWrap: "wrap" }}>
              <span className="muted" style={{ fontSize: 12, minWidth: 190 }}>
                Published model, on its own corpus
              </span>
              {metrics.published_model_status === "failed" ? (
                <span className="small" style={{ color: "var(--warn)" }}>
                  {String(metrics.published_model)} did not run — no substitute is shown
                </span>
              ) : (
                <ProvenanceBadge
                  kind={(metrics.published_model_backend !== "onnx-webgpu" ? "measured-wasm"
                    : metrics.published_model_placement_kind === "partly-webgpu"
                      ? "measured-webgpu-partial" : "measured-webgpu") as Provenance}
                  detail={String(metrics.published_model_placement ?? metrics.published_model_backend ?? "")}
                  evidence={{
                    model: String(metrics.published_model),
                    revision: metrics.published_model_revision ?? null,
                    input: metrics.published_input_shape ?? null,
                    latency_ms: metrics.published_inference_ms ?? null,
                  }}
                />
              )}
            </div>
          )}
        </div>
      )}

      {/* The registry's models and their measured numbers, next to the published baselines - and a
          Run button per model, or the reason it has none. This absorbed PublishedModelPanel, which
          used to sit forty lines below and offer the same run again with different chrome. */}
      {/* The run's own verifications reach the IBM tab (Round 86): its teacher-student view draws the logits the run computed,
          and marks the row each student decrypted under MPC. */}
      {!lending && <ModelPanel usecase={usecase} verifications={artifacts?.verifications as VerificationSummary[] | undefined}
        decrypted={usecase === "finance_aml" ? {
          "finance_aml.gnn_compact": (artifacts?.mpc_gnn as MpcGnnReport | undefined)?.rowIndex,
          "finance_aml.mlp_large": (artifacts?.mpc_mlp as MpcMlpReport | undefined)?.rowIndex } : undefined} />}
      {hasTrainedQcnn(usecase) && <QcnnCircuitCard usecase={usecase} qubits={Number(run.params.qubits ?? 8)} hasComparison={clientFlow(usecase).includes("quantum_comparison")} />}
      {usecase === "genomics" && <PrsLocusCard />}
      {usecase === "telecom_ids" && <ConfusionCard />}
      {usecase === "telecom_ids" && <QrngHealthLive />}
      {usecase === "telecom_ids" && <Bb84PhotonPanel />}

      {/* XAI: signed SHAP attribution.
          Gated on an explanation EXISTING, not on `meta.inference`. The flag meant "has a
          classical-vs-quantum private-inference path", which is a different question: satellite runs
          a genuinely linear anomaly model and its attribution was computed and then dropped on the
          floor because the flag said no. Ask whether there is something to show. */}
      {/* What the in-run verification measured, drawn. Gated on a plot EXISTING rather than on the
          task type: a model whose sample ships no labels produces no plot and should render nothing
          rather than an empty axis. */}
      {/* The VERDICT belongs here, next to the chart. `artifacts.verification` is written whether or
          not the model matched its recorded figure, and the only component that rendered
          `matchesExpected` was `ModelEvalReport` - defined, never referenced, and tree-shaken out of
          the bundle. So a verification FAIL drew this card identically to a PASS, captioned
          "Re-scored in this tab", with the failing verdict reachable only as a raw `verification |
          FAIL` row in the metrics table. A card that looks the same whether the check passed or
          failed is worse than no card. */}
      {/* What PRIVATE inference produced. Its own card, gated only on its own artifact: nesting it
          inside the verification card above made a figure about the ENCRYPTED path conditional on
          the PLAINTEXT published model having produced a plot, which is a different question. */}
      {artifacts?.encrypted_agreement_plot ? (
        <div className="card">
          <h3 style={{ margin: "0 0 4px" }}>Private inference against plaintext, this run</h3>
          <EncryptedAgreementChart
            plot={artifacts.encrypted_agreement_plot as EncryptedAgreementPlot} />
        </div>
      ) : hasRun && !lending ? (
        <NoEncryptedComparison />
      ) : null}
      {/* Telecom's real-data detector (Round 86): a figure of its own beside the QKD student's, which reads synthetic
          telemetry. Since batch 12 the square network, which replaced the linear student here on the owner's choice of
          2026-11-28 after its pre-registered run; the caption's figures are the run's record's, from the network's file. */}
      {artifacts?.encrypted_agreement_plot_nidd ? (
        <div className="card">
          <h3 style={{ margin: "0 0 4px" }}>The 5G-NIDD detector&apos;s square network under CKKS, real 5G traffic, this run</h3>
          <EncryptedAgreementChart plot={artifacts.encrypted_agreement_plot_nidd as EncryptedAgreementPlot} />
          <NiddSquareNote square={artifacts.nidd_square as NiddSquareShown | undefined} />
        </div>
      ) : null}
      {/* The model 5G-NIDD's two base stations federated (Round 86, batch 6; the owner's choice of 2026-11-26): the offline
          comparison always, this run's replayed aggregation and CKKS figures once the pipeline has run. */}
      {usecase === "telecom_ids" && <NiddFederatedCard live={(artifacts?.nidd_federated as NiddFederatedLive | undefined) ?? null} />}
      {/* The 5G-NIDD models re-run under leakage-aware protocols (Round 86, batch 9), pre-registered: figures only. */}
      {usecase === "telecom_ids" && <NiddCleanProtocolsCard />}
      {/* Three checks against outside data (Round 86, batch 13): offline records, read from their page files. */}
      {usecase === "telecom_ids" && <PfcpHeldOutDayCard />}
      {usecase === "telecom_ids" && <PfcpDatasetsAuditCard />}
      {/* Batch 41's three checks on honest data (Round 86; the owner's choice of 2026-12-10 to show them on one
          card): a QBER monitor's false alarms, the QKD-attack detector at honest QBER, and the 5G-NIDD models on
          hybrid-key-exchange TLS flows. Figures only, read from their records. */}
      {usecase === "telecom_ids" && <HonestDataChecksCard />}

      {artifacts?.verification?.plot ? (
        <div className="card">
          <div style={{ display: "flex", alignItems: "center", gap: 8, marginBottom: 4 }}>
            <h3 style={{ margin: 0 }}>Verification, this run</h3>
            {artifacts.verification.matchesExpected != null && (
              <span className={`badge-state ${artifacts.verification.matchesExpected ? "done" : "error"}`}>
                {artifacts.verification.matchesExpected ? "PASS" : "FAIL"}
              </span>
            )}
          </div>
          <p className="muted small" style={{ marginTop: -4 }}>
            Re-scored in this tab on the model's own published evaluation sample
            ({artifacts.verification.split ?? "split not declared"}). Charts are drawn from the same
            arrays the metric was computed on.
          </p>
          <ReproducedFigure usecase={usecase} verification={artifacts.verification as Record<string, unknown>} />
          {artifacts.verification.matchesExpected === false && (
            <div className="note" style={{ marginBottom: 10, borderColor: "var(--danger)", color: "var(--danger)" }}>
              ⚠ This tab measured <b>{Number(artifacts.verification.score).toFixed(4)}</b> where{" "}
              <b>{Number(artifacts.verification.expected).toFixed(4)}</b> was recorded, over{" "}
              {String(artifacts.verification.n)} published rows. Something differs - preprocessing,
              quantisation, or the execution provider - so treat the number on this page as
              <b> unverified rather than as a result</b>, and read the chart below as what was actually
              computed here rather than as a reproduction of the published figure.
            </div>
          )}
          <VerificationChart
            res={artifacts.verification as never}
            modelKey={String(artifacts.verification.modelKey ?? "")}
            usecase={usecase}
          />
          {/* Measured against published, on ONE metric. The verification chart's own axes are
              precision/recall or per-class F1, neither of which a published aggregate belongs on -
              so the comparison the standing request asks for gets its own axis rather than a line
              drawn across a chart that means something else. */}
          {(() => {
            const spec = modelsFor(usecase).find(
              (m) => m.key === String(artifacts.verification.modelKey ?? ""));
            const rec = (spec?.achieved ?? {}) as Record<string, unknown>;
            const measured = typeof rec[spec?.metric?.name ?? ""] === "number"
              ? (rec[spec?.metric?.name ?? ""] as number) : null;
            return spec ? (
              <MeasuredAgainstPublished
                measured={measured}
                published={spec.metric?.baseline ?? null}
                ceiling={spec.metric?.ceiling ?? null}
                metric={spec.metric?.name ?? ""}
                modelKey={spec.key}
                source={spec.metric?.baseline_source}
                caveat={spec.metric?.comparison_caveat || null}
              />
            ) : null;
          })()}
          {/* The sample's own note on why the figure is what it is. Unrendered, the finance student
              once showed 0.3337 here beside a recorded 0.0178 for the same metric, with nothing on
              screen to reconcile them. */}
          {artifacts.verification.note ? (
            <p className="muted" style={{ fontSize: 12, marginTop: 10 }}>
              <b>About this figure.</b> {String(artifacts.verification.note)}
            </p>
          ) : null}
          {artifacts.verification.provenance ? (
            <p className="muted" style={{ fontSize: 12, marginTop: 6 }}>
              {String(artifacts.verification.provenance)}
            </p>
          ) : null}
        </div>
      ) : null}
      {Array.isArray(artifacts?.verifications) && artifacts.verifications.length > 0
        ? <VerificationsCard usecase={usecase} list={artifacts.verifications as VerificationSummary[]} /> : null}
      <PublishedComparisonCard usecase={usecase} note={PAGE_NOTES[usecase]} rows={publishedComparison} />
      <BackendCompareCard usecase={usecase} />

      {/* `surfacedBackend` is the backend that RAN, not the control that was set. Passing
          `run.params.inference` here made the panel assert "the class comes from the quantum circuit"
          on a page where no trained weights ship, so the class had actually come from CKKS. The
          selector states an intention; only the artifact states what happened. */}
      {artifacts?.explanation?.top_features?.length ? (
        <ShapPanel
          explanation={artifacts?.explanation}
          provenance={artifacts?.explanation_provenance ?? null}
          baseline={artifacts?.explanation_baseline ?? null}
          // Only a published model that ran: a failed one is recorded under the same key, and the card said it "also ran
          // this page" (the content review of 2026-12-04, a run whose re-scoring failed to fetch its sample).
          publishedModel={metrics?.published_model && metrics?.published_model_status !== "failed"
            ? String(metrics.published_model) : null}
          surfacedBackend={artifacts?.primary_inference?.backend ?? null}
          isOfReportedClass={artifacts?.explanation_is_of_reported_class ?? null}
          hasTreeAttribution={hasTreeAttribution(usecase)}
          usecase={usecase}
          definitions={artifacts?.explanation_feature_definitions ?? null}
          otherModelNote={artifacts?.explanation_other_model_note ?? null}
        />
      ) : null}

      {usecase === "medical_fl" && artifacts?.mpc_cnn ? <MpcCnnPanel report={artifacts.mpc_cnn as MpcCnnReport} /> : null}
      {usecase === "medical_fl" && artifacts?.fedHeart ? <FedHeartPanel result={artifacts.fedHeart as FedHeartResult} sites={(artifacts.fedHeartSites as FedHeartSitesMeta | undefined) ?? null} dp={(artifacts.fedHeartDp as FedHeartDpResult | undefined) ?? null} /> : null}
      {usecase === "medical_fl" && <CxrFlCard />}
      {usecase === "medical_fl" && <CxrSplitInference />}
      {usecase === "medical_fl" && <SquareStudentCkks />}
      {usecase === "medical_fl" && <EncoderSquareHeadCkks />}
      {usecase === "medical_fl" && <Nodule3dCard />}
      {usecase === "medical_fl" && <PcgFlCard />}
      {usecase === "medical_fl" && <MurmurDpCard />}
      {usecase === "medical_fl" && <BusbraExternalCard />}
      {/* Round 86, batch 24: MedMNIST v2's BreastMNIST table beside this page's models, AUC against accuracy, no ranking. */}
      {usecase === "medical_fl" && <MedBreastMnistBenchmarkCard />}
      {usecase === "satellite_comms" && <SatVusPrCard />}
      {usecase === "satellite_comms" && <SatThresholdsCard />}
      {/* Jinan-1's measured pass against the downlink model (Round 86, batch 6): a post-hoc comparison, and it says so. */}
      {usecase === "satellite_comms" && <SatJinanPassCard />}
      {usecase === "satellite_comms" && <SatBoundaryCard />}
      {/* Round 86, batch 24: the OPS-SAT-AD paper's Table 3 beside this page's models, AUC PR against F1, no ranking. */}
      {usecase === "satellite_comms" && <SatOpssatBenchmarkCard />}
      {usecase === "satellite_comms" && <SatelliteQcnnCard />}
      {usecase === "satellite_comms" && <SatqkdCheckCard />}
      {/* Three QSDC models kept off the downlink figure (Round 86, batch 42; the owner's choice of 2026-12-10): each
          pre-registered, figures read from their records, a table with no axis. */}
      {usecase === "satellite_comms" && <SatQsdcModelsCard />}
      {usecase === "satellite_comms" && artifacts?.forecast_residual ? <SatForecastResidual report={artifacts.forecast_residual as ForecastResidualReport} /> : null}
      {usecase === "genomics" && artifacts?.genomicsDp ? <GenomicsDpCard dp={artifacts.genomicsDp as GenomicsDpArtifact} /> : null}
      {artifacts?.qcnn_ckks ? <QcnnCkksPanel report={artifacts.qcnn_ckks as QcnnCkksReport} rescore={(artifacts.qcnn_rescore as QcnnRescore | undefined) ?? null} /> : null}
      {usecase === "finance_aml" && artifacts?.mpc_mlp ? <MpcMlpPanel report={artifacts.mpc_mlp as MpcMlpReport} /> : null}
      {usecase === "finance_aml" && artifacts?.mpc_gnn ? <MpcGnnPanel report={artifacts.mpc_gnn as MpcGnnReport} /> : null}
      {usecase === "finance_aml" && state === "done" ? <FinanceAccuracyCost metrics={metrics} /> : null}
      {usecase === "genomics" && state === "done" ? <GenomicsReferenceCurves metrics={metrics} /> : null}
      {usecase === "finance_aml" && <TransactionGraphCard scoredRow={artifacts?.mpc_mlp ? (artifacts.mpc_mlp as MpcMlpReport).rowIndex : null} />}
      {usecase === "finance_aml" && <FinanceQcnnComparisonCard />}
      {/* Round 86, batch 24: two CC BY papers' HI-Small F1s beside this page's models, grouped by source, no ranking. */}
      {usecase === "finance_aml" && <FinanceHiSmallForest />}
      {usecase === "finance_aml" && artifacts?.financeDp ? <FinanceDpCard dp={artifacts.financeDp as FinanceDpArtifact} /> : null}
      {usecase === "finance_aml" && artifacts?.multi_party_psi ? <MultiPsiPanel report={artifacts.multi_party_psi as MultiPsiReport} /> : null}

      {!lending && <h2 className="sr-only">Benchmark</h2>}
      {/* Unified benchmark: auto-filled from the single Run above (no separate "Run benchmark" button).
          The MPC-FHE row is the live run's measured FHE-linear/MPC-non-linear split. */}
      {!lending && <BenchmarkPanel compact={!meta.inference} result={benchmark}
        clientComputeMs={benchmark?.client_compute_ms ?? null} />}

      {/* What the QSMPC-FHE row's circuit does, in 3D: the per-qubit reduced Bloch vectors of the real
          state-vector simulation (content), beside the one-time pad on a single qubit (illustration).
          Loaded on demand. Round 58. */}
      {meta.inference && (
        <div className="card" style={{ marginTop: 14 }}>
          <h3>Inside the QSMPC-FHE comparison <StageBadge kind="seeded" /></h3>
          <Qcnn3D features={QCNN3D_FEATURES} seed={1} />
          <Details summary="The quantum one-time pad on one qubit, in 3D (an illustration)">
            <Qotp3D x={0.3} />
          </Details>
        </div>
      )}

      <h2 className="sr-only">{lending ? "Agentic AI" : "Agentic AI and the QKD control plane"}</h2>
      {/* Agentic AI · quantum-safe MCP — per-industry panel, fed by THIS run's live metrics (Round 10).
          MCP is a per-use-case cross-cutting layer here.
          It is an application-plane SAE: see the control-plane panel directly below, which is the
          element that actually manages key associations (ETSI GS QKD 015 puts application interfaces
          out of scope of the control interface). */}
      <AgenticAIPanel inline usecase={usecase} defaultPrompt={meta.agenticPrompt}
        mcpToolName={meta.agenticTool} runContext={{ metrics, benchmark }} />

      {usecase === "medical_fl" && (
        <div className="note" style={{ marginTop: 12, fontSize: 12 }}>
          {/* 167 words became four points; the history of the removed selector moved into a fold. */}
          <KeyPoints items={[
            "Federated learning runs on every run here, with no toggle: FedAvg across four real hospitals (UCI Heart Disease, as FLamby's Fed-Heart-Disease prepares it), each alone and all pooled beside it. The private-inference models below read other corpora.",
            "Federated averaging is not a privacy guarantee by itself: the pairwise masks hide each hospital's update from the aggregator, but the trained model can still leak its training data (gradient inversion and similar attacks). The FedAvg model carries no differential-privacy budget; the record-level arm in the four-hospital card is the one that does (epsilon 8 down to 1, delta 1e-6; the rows together spend more than any one of them, as the card states).",
            <><b>The encrypted path evaluates the published student itself</b>: all 3,226 parameters, from its pinned Hugging Face revision. CKKS evaluates the convolution and both dense layers, each layer&apos;s bias added under encryption and every slot but its outputs masked and flooded, so the client decrypts each layer&apos;s outputs and nothing else; it decrypts after every layer, applies ReLU and average pooling in plaintext, and takes the CNN&apos;s argmax in the clear. The garbled-circuit argmax runs on the bundled Wisconsin logistic regression, not on the CNN, over logits the client has already decrypted, so in this tab it hides nothing from the key holder. &quot;The CNN student under MPC&quot;, below, is the path that does not decrypt an activation.</>,
            // The student's: `fhe_total_rotations` counts the CNN student's (28), not the regression's few beside it (the
            // medical content review of 2026-12-05).
            "The run reports the rotations the encrypted student performed, because key-switching - one per rotation - is what dominates CKKS inference cost; the bundled regression beside it adds a few of its own.",
            "Nothing is multiplied by a cost model; if the weights cannot be fetched, the run says so rather than substituting invented ones.",
            "MedMNIST, the source of the published models' images, is not intended for clinical use, and nothing on this page is a diagnosis.",
          ]} />
          <Details summary="Why there is no Workload selector">
            It offered Linear against CNN, and once CNN began running the real student, Linear was the
            only fabricated option left - an 8-feature dot product with a hand-written weight pattern
            matching no trained model. The im2col patches are packed into a single ciphertext and
            reduced by rotate-and-add.
          </Details>
        </div>
      )}

      {!lending && <SdnControlPlanePanel
        usecase={usecase}
        // The satellite pipeline runs its QKD stage over FREE_SPACE, not the fibre channel the
        // qkd_distance_km parameter drives, so feeding that parameter here drew a 50 km terrestrial
        // fibre span underneath an 800 km free-space downlink. Take the distance from whichever
        // channel this use case actually models.
        //
        // And take it from the RUN, not from the config default. Reading FREE_SPACE.distanceKm here
        // fixed the wrong-CHANNEL bug and left a wrong-VALUE one: setting Downlink to 2000 km moved
        // the QKD stage and the diagram while this panel kept printing a single 800 km span, so two
        // panels described different geometries for the same run.
        distanceKm={usecase === "satellite_comms"
          ? Number(run.params.sat_distance_km ?? FREE_SPACE.distanceKm)
          : Number(run.params.qkd_distance_km ?? FIBER.distanceKm)}
        // A downlink is one line of sight: there is no mid-span trusted relay to insert, however
        // long it is. Terrestrial fibre is the opposite, which is why the relay caveat exists.
        maxSpanKm={usecase === "satellite_comms" ? Infinity : undefined}
        // secure_key_bits is the key material this run actually produced, which is what the
        // controller's allocation budget is denominated in. `skr_per_pulse` is per-pulse and is not.
        keyBudgetBits={Number(metrics.secure_key_bits ?? 0)}
        // From the RUN's own metrics, not from the params. The panel must render what ran, and a
        // visitor can edit the params after a run without re-running.
        secretKeyRatePerPulse={Number(metrics.skr_per_pulse ?? 0)}
        // No rate before a run, not a rate of 0: `?? 0` printed "0 MHz" on an idle page while a run
        // reports 100 MHz (Round 84). The panel says "not yet run" instead.
        sourceRateHz={metrics.source_rate_hz != null ? Number(metrics.source_rate_hz) : null}
        // THE BLOCK'S PULSES on the satellite (Round 79): the key budget above is the finite key of
        // a block of link time, a pass by default, so the channel time the panel divides consumed
        // bits by must be that block's. The sampled run's own 2e7 pulses would put a pass's budget
        // over a fifth of a second and inflate expected_consumption two-thousandfold.
        pulses={Number(metrics.qkd_block_pulses ?? metrics.qkd_pulses ?? 0)}
        // And the run's own figure for that time, so the panel prints the metric rather than a
        // second computation of it under the same name (Round 84).
        channelSeconds={metrics.channel_time_s != null ? Number(metrics.channel_time_s) : null}
        // The run's own loss for `phys_channel_att` (Round 84): the downlink's free-space budget, where
        // the panel applied the fibre's 0.2 dB/km (160 dB at 800 km).
        channelLossDb={metrics.channel_loss_db != null ? Number(metrics.channel_loss_db) : null}
        // And the block's kind, so skr says whether the run's range is a pass's closest approach.
        blockKind={metrics.qkd_block as string | undefined}
        decoyStates={metrics.qkd_decoy_states as string | undefined}
        qkdEnabled={run.qkd !== "pqc-only"} />}

      <div className="note" style={{ marginTop: 16, fontSize: 12 }}>
        {/* "the benchmark below fills in" sat BELOW the benchmark (fixed in Round 58). */}
        State: <b>{state}</b>. The diagram at the top is a live simulator of this use case&apos;s parties — each protocol step lights up as
        the pipeline runs, and every panel on this page fills in from that same run (one Run, one result). Demo mode
        computes entirely in the browser, with every party in this tab (no server compute); the full deployment adds
        the server-side backends and the real MCP server.{" "}
        {/* Only on the pages that run the split (Round 86): it was static, so the satellite and telecom pages,
            which run no 2PC, said "in this tab only the argmax runs as MPC". And it says what that argmax does. */}
        {["finance_aml", "medical_fl", "genomics"].includes(usecase) && (
          <div className="muted" style={{ marginTop: 6, fontSize: 12 }}>
            Hybrid split: linear layers to FHE and non-linear ones to MPC, the line of work from Gazelle to BLB
            and the preprint <i>EncFormer</i>. In this tab the pipeline&apos;s argmax runs as MPC over scores the client
            has already decrypted, so it measures the protocol&apos;s cost and hides nothing; the MPC panels below run
            whole networks with their ReLUs in garbled circuits (finance&apos;s MLP and compact GNN, medical&apos;s CNN
            student), and finance&apos;s square network runs its square under CKKS, not MPC. See <code>references/</code>.
          </div>
        )}
      </div>

      {/* The run's status is shown in the sidebar (lib/runStatus.ts) since Round 80. */}
    </div>
  );
}

/** Shown when /usecase/<id> names something that does not exist.
 *
 *  Deliberately not a redirect to Finance. Substituting a working page for a wrong address hides
 *  the error at exactly the moment it matters — the visitor reads real numbers and a real dataset
 *  provenance line belonging to an industry they did not ask for. */
/**
 * Which figure the verification reproduces, when the model card above prints a different one for
 * the same metric (Round 84). The tab re-scores the PUBLISHED graph and checks it against that
 * graph's own recorded figure; the card's figures come from the training run. On OPS-SAT the two
 * were 0.9509 and 0.9660 on the same 529 rows, and the page showed the second while reproducing the
 * first, with nothing to say which was which (scratchpad audit82/factcheck-satellite.md, A3). The
 * gap was put down to the export until Round 86, which traced it to the sample: its features were
 * rounded to 6 decimals, which flipped 8 decisions. This still says which figure ran here wherever
 * the two differ.
 */
export function ReproducedFigure({ usecase, verification }: { usecase: string; verification: Record<string, unknown> }) {
  const spec = modelsFor(usecase).find((m) => m.key === String(verification.modelKey ?? ""));
  const metric = String(verification.metricName ?? "");
  const expected = typeof verification.expected === "number" ? verification.expected : null;
  const n = Number(verification.n ?? 0);
  const rec = (spec?.achieved ?? {}) as Record<string, unknown>;
  const card = typeof rec[metric] === "number" ? (rec[metric] as number) : null;
  // Different only if they differ by at least half a row: rounding is not a second figure.
  if (!spec || expected == null || card == null || !(n > 0) || Math.abs(card - expected) < 0.5 / n) return null;
  // The AUC interval's class counts as the last resort: they are the test split the record's figures were scored on, and
  // without them the ResNet-18 read "the card does not record how many rows" beside "114 + 42 test images" (the medical
  // content review of 2026-12-05).
  const ci = rec.auc_ci_95 as { n_pos?: unknown; n_neg?: unknown } | undefined;
  const ciRows = typeof ci?.n_pos === "number" && typeof ci?.n_neg === "number" ? ci.n_pos + ci.n_neg : null;
  const cardRows = [rec.n_test_segments, rec.n_test, rec.n_eval].find((v): v is number => typeof v === "number") ?? ciRows;
  const netRows = metric === "accuracy" ? Math.round(Math.abs(card - expected) * n) : null;
  return (
    <p className="small" style={{ marginTop: 4 }}>
      <b>Which figure this reproduces.</b> This tab runs the published ONNX graph and checks it against{" "}
      <b>{expected.toFixed(4)}</b>, that graph&apos;s own <code>{metric}</code> on these {n.toLocaleString()} rows,
      recorded when the sample was built. The model card above prints <b>{card.toFixed(4)}</b> for{" "}
      <code>{metric}</code>:{" "}
      {cardRows === n
        ? <>the same {n.toLocaleString()} rows, scored in training by the model before its export to ONNX; the
            published graph run here decides differently on {netRows != null ? <>a net {netRows} of them</> : <>some of them</>}.
            Both figures stand: this run verifies the graph the page runs, and nothing was retrained to make them agree.</>
        : cardRows != null
          ? <>scored over {cardRows.toLocaleString()} rows where this sample has {n.toLocaleString()}, so the two are
              not scored on the same rows, which on its own can explain the gap.</>
          : <>the card does not record how many rows that figure was scored on, so the two cannot be
              reconciled from this page.</>}
    </p>
  );
}

function UnknownUseCase({ id }: { id?: string }) {
  return (
    <NotFound title="No such use case"
      lead={<>{id ? <>This app has no use case with the id <code>{id}</code>.</> : <>No use case id was given.</>}
        {" "}These are the pages and use cases it does have:</>} />
  );
}
