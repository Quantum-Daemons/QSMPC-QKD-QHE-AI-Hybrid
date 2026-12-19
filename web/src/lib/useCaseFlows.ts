// The five use cases' stages, as the architecture canvas draws them (Round 80), and since Round 81
// the generic demo's, which the E2E page's canvas draws.
//
// Moved here from `components/TwoPartyDiagram.tsx` when the owner chose an animated architecture
// canvas over the sequence diagram that file drew. The labels, the `ok` verdicts and the `hidden`
// rules are that diagram's, unchanged: each encodes a defect found and fixed in an earlier round (the
// observed inference backend rather than the control, the three QSDC states, the eavesdropper tag
// read from the run, the quantum channel dropped under a PQC-only profile), and the canvas shows
// every one of them, in its stage list and on its channels. What is new is where each step happens:
// `canvasRow` below says which component on which side runs it, and which way its exchange goes.
// Grounded in references/ (Li and Deng QHE-FL, Sutradhar QSMS, the linear-FHE / non-linear-MPC split).

import { appConfig } from "./config";
import { nameOfKey } from "./modelNames";

export type Kind = "local-a" | "local-b" | "local-wide" | "q-arrow" | "c-arrow" | "c-bidir"
  | "fhe-arrow" | "mpc-bidir" | "compare";
export type M = Record<string, any>;
/** The crypto-agility selections for the run being drawn.
 *
 *  `qkd` and `qkdProtocol` are different things, and conflating them is what kept the E91 selection
 *  invisible. `qkd` is the crypto-agility FAMILY and only ever holds `bb84-decoy` or `pqc-only` - it
 *  answers "is there a quantum channel at all". `qkdProtocol` is the Parameters-panel choice
 *  (`bb84` | `e91`) and is what `clientCompute` actually branches on. The diagram was handed only the
 *  family, so `qkdName()`'s `e91` branch below was unreachable: the run emitted `chsh_s`, which only
 *  E91 produces, while the arrow above it still read "BB84 decoy-state". */
export interface DiagramConfig {
  kem?: string; qkd?: string; sig?: string;
  qkdProtocol?: string;
  /** `psi` | `sum`, or absent for the use case's default. The QSMPC step reads this. */
  qsmpcOp?: string;
  /** Whether the run tuned the channel with OptiQKD. The checkbox genuinely changes the run -
   *  it emits a measured SKR improvement and a convergence count - and the diagram used to show
   *  nothing at all, so ticking it appeared to do nothing to the architecture it describes. */
  optiqkd?: boolean;
  /** `linear` | `cnn`. On medical this selects a real encrypted CONVOLUTION over a packed
   *  ciphertext instead of a dot product, which is a different computation crossing the same
   *  arrow - so the arrow has to say which one it carried. */
  workload?: string;
  /** `` | `ckks` | `qcnn`. Which inference backend the run surfaces as primary. */
  inference?: string;
  /** The medical CNN student runs under MPC on this run. */
  mpcCnn?: boolean;
  /** The finance page's published MLP runs under MPC on this run. */
  mpcMlp?: boolean;
  /** The finance page's compact GNN runs under MPC on this run. */
  mpcGnn?: boolean;
  multiPsi?: boolean;
  /** How many banks the finance page's PSI under MPC runs among, as the control is set (Round 86). */
  multiPsiParties?: number;
  /** The lending page: who holds the CKKS key. */
  custody?: string;
}
export interface Step {
  stageId: string;
  /** Fixed, or derived from the config when the operation itself changes the channel's nature. */
  kind: Kind | ((c: DiagramConfig) => Kind);
  label: (m: M, c: DiagramConfig) => string;
  /** Drawn only when this returns false. Used to drop the quantum arrow under a PQC-only profile. */
  hidden?: (c: DiagramConfig) => boolean;
  /**
   * Did the step SUCCEED, as distinct from having finished? The completion tick means only that the
   * stage ran without throwing, but it renders immediately after a measured value, so a reader reads
   * it as a verdict on that value. With an eavesdropper at 0.35 the BB84 row drew
   * "QBER 0.1 ✓" while the same page's posture table reported 0 secure bits - the diagram and the
   * table disagreed about one run. Return false and the step is marked as completed-but-failed.
   */
  ok?: (m: M, c: DiagramConfig) => boolean;
  /**
   * The badge word when `ok` is false (Round 85). "failed" by default, and it read like an error on
   * outcomes the model produces by design: the satellite's QSDC withheld because the link budget cannot
   * carry it (33 of 38 combinations in a pairwise walk of that page), a QKD block with a zero finite
   * key. The colour and the missing tick stay; the word says what happened.
   */
  failWord?: string;
  /**
   * The step's own row on the canvas, where its stage id would draw another computation's (Round 86). The
   * finance page's PSI among banks under MPC is a `qsmpc_compute` stage like genomics' secure sum, and was drawn
   * as one: seven parties, the configured secure-sum count, splitting values into shares, beside a label saying
   * three banks and one garbled circuit.
   */
  row?: (m: M, c: DiagramConfig) => CanvasRow;
}
/** What became of the telemetry once two-way QSDC would not carry it (Round 86). */
const quasiTag = (m: M): string => {
  const status = String(m["stike_status"] ?? "");
  if (status === "delivered") {
    return ` · one-way, by STIKE with a pre-shared key: Eq. 3 bound ${f(m, "stike_secrecy_per_signal")} bit per signal pulse, `
      + `${f(m, "stike_key_consumed_bits")} key bits spent, ${f(m, "stike_key_regenerated_bits")} regenerated`;
  }
  if (status === "no_secure_rate") return " · one-way quasi-QSDC refused: no positive key rate · telemetry falls back to the PQC session key";
  if (status === "pool_too_small") return " · one-way quasi-QSDC not attempted: the key pool is too small · telemetry falls back to the PQC session key";
  if (status === "undecodable") return " · one-way quasi-QSDC could not decode · telemetry falls back to the PQC session key";
  return " · telemetry withheld, falls back to the PQC session key";
};

/** The badge word of a step that ran and did not succeed: its own word, else "failed". */
export const failWordOf = (step: Step): string => step.failWord ?? "failed";
/** A party, as the canvas heads its column. */
export interface Party { name: string; sub: string }
export interface Spec {
  a: Party; b: Party; steps: Step[];
  /** The two columns' heads, where a run's configuration changes who stands there. */
  parties?: (c: DiagramConfig) => { a: Party; b: Party };
  /** The side whose input the private inference protects: it encrypts and decrypts, the other side
   *  evaluates. Finance's input is Bank B's transaction, scored by Bank A's fraud model. */
  inferenceClient?: "a" | "b";
  /** How the two sides meet, the first sentence of the canvas's caption. One sentence served all
   *  five until Round 81, and it put the satellite and its ground station "over a WAN". */
  meet: (c: DiagramConfig) => string;
}

// The protocol names used to be hardcoded here, so selecting ml-kem-1024 still drew "ML-KEM-768",
// selecting e91 still drew "BB84", and selecting pqc-only still drew a quantum arrow with an
// em-dash QBER. The diagram is the most-looked-at part of the page; it must show what actually ran.
const KEM_LABEL: Record<string, string> = {
  "ml-kem-768+x25519": "ML-KEM-768 + X25519",
  "ml-kem-1024+x25519": "ML-KEM-1024 + X25519",
};
export const kemName = (c: DiagramConfig) =>
  KEM_LABEL[String(c.kem ?? "")] ?? (c.kem ? String(c.kem).toUpperCase() : "hybrid KEM");
const sigName = (c: DiagramConfig) => (c.sig ? String(c.sig).toUpperCase() : "ML-DSA");
// The protocol wins over the family. `clientCompute` branches on `qkd_protocol`, so that is what the
// visitor actually ran; the family only decides whether a quantum channel exists at all.
export const qkdName = (c: DiagramConfig) => {
  const p = String(c.qkdProtocol ?? "");
  if (p === "e91") return "E91 (entanglement / CHSH)";
  if (p === "bb84") return "BB84 decoy-state";
  const q = String(c.qkd ?? "");
  if (q.startsWith("bb84")) return q.includes("decoy") ? "BB84 decoy-state" : "BB84";
  return q || "QKD";
};
export const pqcOnly = (c: DiagramConfig) => String(c.qkd ?? "") === "pqc-only";
/** The lending page's bilateral arrangement: Bob holds the key. */
const bilateral = (c: DiagramConfig) => c.custody === "borrower";
/** The lending page's committee: no one holds the key, and two of three members re-encrypt to Carol. */
const committee = (c: DiagramConfig) => c.custody === "committee";

/** The OptiQKD suffix for a QKD arrow: the measured improvement once a run has produced one,
 *  otherwise just that tuning is enabled. Reads the run's metrics rather than restating the
 *  checkbox, so the arrow cannot claim an optimisation that has not happened yet. It names what the
 *  percentage is (Round 84): the asymptotic per-pulse bound at the tuned parameters, the bound the
 *  run's `skr_per_pulse` comes from, with nothing applied to the run. "surrogate SKR" dated from when
 *  the optimiser scored its own copy of that bound. */
/** The eavesdropper the run actually simulated, or nothing when there was none.
 *
 * Before the run there is no fraction to report, so this stays empty rather than asserting either
 * way - the arrow is dim at that point and the QBER beside it is an em dash. */
const eveTag = (m: M) => {
  // One key for both channels: only one QKD stage runs per use case, and the fibre and free-space
  // stages report the same quantity - the intercept-resend fraction that was simulated.
  //
  // Not named `f`: that is the metric formatter declared below, and shadowing it inside a label
  // helper is a trap for whoever next wants to format something here. `f` is used for the value so
  // a step-produced 0.30000000000000004 renders as 0.3.
  const eve = m["qkd_eve_fraction"];
  return eve == null || Number(eve) <= 0 ? "" : ` (w/ eavesdropper ${f(m, "qkd_eve_fraction")})`;
};

const optiTag = (m: M, c: DiagramConfig) => {
  if (!c.optiqkd) return "";
  const pct = m["qkd_skr_improvement_pct"];
  const evals = m["qkd_convergence_evals"];
  if (pct == null) return " · OptiQKD on";
  return ` · OptiQKD ${Number(pct) >= 0 ? "+" : ""}${pct}% asymptotic SKR, not applied`
    + (evals == null ? "" : ` (${evals} evals)`);
};

// The QSMPC step. `clientCompute:896` resolves `config.qsmpc_op || (genomics ? "sum" : "psi")`, so
// the diagram has to resolve it the same way or it describes a computation that did not happen.
//
// The KIND was `q-arrow` for a secure sum, on the grounds that "a secure sum runs over a d-qudit GHZ
// state". That is true of the BACKEND and false of the browser, which is the only thing this diagram
// draws: `clientCompute` computes additive shares mod p and its own log line calls that "the classical
// equivalent of the backend's Shamir + d-level QFT over a GHZ state, which needs qudits no browser can
// prepare". `q-arrow` is styled in `--quantum` with the same dash and arrowhead as the QKD rows, and
// the legend labels that exact style "quantum (BB84 decoy-state)" - so the genomics page drew a
// classical modular sum as a quantum channel, and so did finance whenever Secure sum was selected.
// One line wide, two pages deep.
//
// `mpc-bidir` is the honest style: additive secret-sharing IS secret-share traffic, and the legend
// already names it. PSI stays classical-bidirectional - it is the OPRF exchange of oprfPsi.ts, whose
// three messages are sealed under the session key.
const qsmpcOpOf = (c: DiagramConfig, usecaseDefault: "psi" | "sum") =>
  (String(c.qsmpcOp ?? "") === "psi" || String(c.qsmpcOp ?? "") === "sum")
    ? (String(c.qsmpcOp) as "psi" | "sum")
    : usecaseDefault;
const qsmpcKind = (dflt: "psi" | "sum") => (c: DiagramConfig): Kind =>
  qsmpcOpOf(c, dflt) === "sum" ? "mpc-bidir" : "c-bidir";
const qsmpcLabel = (dflt: "psi" | "sum") => (m: M, c: DiagramConfig) =>
  qsmpcOpOf(c, dflt) === "sum"
    // What was pooled, from the run (Round 80): the cohorts' allele counts on genomics, stand-ins on
    // a use case with none. The label used to say neither, beside cohort headers saying allele counts.
    ? `secure sum of ${m["qsms_inputs"] === "allele_counts" ? "allele counts"
        : m["qsms_inputs"] === "stand_ins" ? "stand-in values" : "inputs"} over GF(${f(m, "qsms_prime")}) · pooled = ${f(m, "secure_sum")}`
    : `OPRF PSI (RFC 9497) · shared flagged = ${f(m, "psi_intersection_size")}`;

const f = (m: M, k: string, d = "—") => {
  const v = m[k];
  if (v == null) return d;
  if (typeof v === "number")
    return Math.abs(v) >= 1e-3 || v === 0 ? String(Number(v.toFixed(5))) : v.toExponential(2);
  return String(v);
};

/**
 * A key-agreement step succeeded only if it yielded key material. The QBER alone cannot say so: the
 * GLLP zero-key point measured in this repository is the decoy-state bound's channel-dependent zero-key point, BELOW the textbook BB84 bound of
 * 0.11, so a QBER inside [0.098, 0.11) looks acceptable against the textbook figure while the
 * decoy-state estimate returns nothing. Ask the run what it produced instead of re-deriving it.
 */
const qkdOk = (m: M) => {
  const bits = m["secure_key_bits"];
  return typeof bits === "number" ? bits > 0 : true;   // no measurement yet -> do not claim failure
};
/** A QKD step whose finite key is zero distilled nothing: the block is too short, or the error too
 *  high, for the bound to leave a key. A result of the model, worded as one. */
const QKD_NO_KEY = "no key";

// The MPC-FHE private inference, drawn as its two halves (the 2026 hybrid: linear→FHE, non-linear→MPC).
// Both map to the backend `private_inference` stage, so they light up together when it runs and the
// labels fill from the live `fhe_linear_ms` / `mpc_nonlinear_ms` / `mpc_comm_kb` metrics.
// The FHE arrow names the computation it carried, not just "CKKS ct". Workload=cnn packs im2col
// patches into one ciphertext and reduces them by rotate-and-add; workload=linear is a packed dot
// product. Those are different operations over the same wire, and the run counts the rotations for
// each, so the arrow reports the count rather than leaving the selector invisible here.
const HYBRID_INFERENCE: Step[] = [
  { stageId: "private_inference", kind: "fhe-arrow",
    label: (m, c) => {
      // Total across every CKKS layer once the full student runs encrypted, not just
      // the conv block: 28 for this student since its dense layers were packed (Round 84; 152 row
      // at a time) against 3 for a lone dot product.
      const rot = m["fhe_total_rotations"] ?? m["fhe_conv_rotations"] ?? m["fhe_dense_rotations"];
      const shape = m["fhe_conv_output_shape"];
      // The medical page evaluates the published student's conv and dense layers under CKKS,
      // decrypting between layers (ReLU and pooling run in the clear, in the client); every other
      // use case runs its linear model as a packed dot product. Name whichever actually happened.
      // The decryption note is its own separator-delimited part, so the canvas lane (first two parts)
      // keeps the shape and the stage list below it carries the rest.
      const kindTxt = shape ? `CNN layers under CKKS ${shape} · decrypted between layers` : "CKKS dot product";
      // Finance since F7b (Round 86): the square network, end to end under CKKS, no layer decrypted and no rotation.
      if (m["inference_model"] === "finance_aml.square_network") {
        return `FHE · square network under CKKS, end to end · ${f(m, "fhe_linear_ms")} ms, measured`;
      }
      // The ms carry their cost-model scale: `fhe_linear_ms` is the measured time times
      // `fhe_bench_scale` (x9 on the generic demo, x1 where a student sets the size, and x1 on genomics,
      // which prices the weighted sum it runs),
      // while the rotation count beside it is raw.
      // Round 86 (fact-check C4): with the student encrypted, `fhe_linear_ms` is the student PLUS the bundled
      // Wisconsin regression, while the rotation count is the student's alone; name each part. And a scale of 1 is a
      // measurement, which "at x1 cost-model scale" contradicted beside a log saying nothing is scaled.
      const scaled = Number(m["fhe_bench_scale"]) !== 1;
      const scaleTxt = scaled ? ` at x${f(m, "fhe_bench_scale")} cost-model scale` : ", measured";
      const student = m["fhe_encrypted_student_ms"];
      if (shape && student != null) {
        const rest = Math.round((Number(m["fhe_linear_ms"]) - Number(student)) * 100) / 100;
        return `FHE-linear · ${kindTxt} · the student ${f(m, "fhe_encrypted_student_ms")} ms`
          + (rot == null ? "" : ` in ${rot} rotations`)
          + ` · the bundled Wisconsin regression ${rest} ms${scaleTxt}`;
      }
      // Measured first when a scale was applied (PF3, Round 86): the canvas led with the projection.
      const timing = scaled && m["fhe_linear_measured_ms"] != null
        ? `${f(m, "fhe_linear_measured_ms")} ms measured, ${f(m, "fhe_linear_ms")} ms${scaleTxt}`
        : `${f(m, "fhe_linear_ms")} ms${scaleTxt}`;
      return `FHE-linear · ${kindTxt} · ${timing}`
        + (rot == null ? "" : ` · ${rot} rotations`);
    } },
  { stageId: "private_inference", kind: "mpc-bidir",
    // KiB: `mpc_comm_kb` is bytes / 1024.
    label: (m) => (Number(m["fhe_bench_scale"]) !== 1 && m["mpc_nonlinear_measured_ms"] != null
      ? `${mpcPart(m)} · shares · ${f(m, "mpc_nonlinear_measured_ms")} ms · ${f(m, "mpc_comm_measured_kb")} KiB measured; `
        + `${f(m, "mpc_nonlinear_ms")} ms · ${f(m, "mpc_comm_kb")} KiB at x${f(m, "fhe_bench_scale")} cost-model scale`
      : `${mpcPart(m)} · shares · ${f(m, "mpc_nonlinear_ms")} ms · ${f(m, "mpc_comm_kb")} KiB`
        + (Number(m["fhe_bench_scale"]) !== 1 ? `, both at x${f(m, "fhe_bench_scale")} cost-model scale` : ", measured"))
      + (m["fhe_encrypted_student_ms"] != null ? " · the Wisconsin regression's argmax" : "") },
];

// The QSMPC-FHE comparison row. The `quantum_comparison` stage simulates an UNTRAINED QOTP +
// Clifford+T circuit on random input: the pad is never undone, so its output follows the key rather
// than the input, and it predicts nothing. It is not a QCNN and not a private inference, and no
// advantage or security score is derived from it. Rendered as a full-width bar because it is not an
// exchange between the parties.
// `inference` picks which backend the run SURFACES as primary (clientCompute reads it at the
// private_inference stage). The class this bar prints came from that backend - CKKS, or the trained
// QCNN, which runs unencrypted - never from the comparison circuit, and the bar says so.
const QSMPC_COMPARE: Step = {
  stageId: "quantum_comparison", kind: "compare",
  label: (m, c) => {
    // Read the OBSERVED backend, never the control. `config.inference` says what was asked for;
    // `primary_inference_backend` says what ran. Those differ whenever QCNN is selected on a use
    // case that ships no trained weights, and keying this label off the control printed "QCNN
    // surfaced as primary" for a class CKKS had produced. The comment below used to name that exact
    // defect class while the code above it committed the error.
    // "" and "ckks" are the SAME run - clientCompute does `config.inference || "ckks"`, so there is
    // no per-use-case default behind the empty value; the label says so rather than implying one.
    const ran = m["primary_inference_backend"];
    const primary = ran === "qcnn-trained" ? "page class from the trained QCNN (unencrypted, not this circuit)"
      : ran === "qcnn-ckks" ? "page class from the trained QCNN under CKKS (not this circuit)"
      // Telecom's CKKS student does report a class (`encrypted_student_class`, Round 86), so "no CKKS class to
      // report" was false there.
      : ran == null ? (m["encrypted_student_class"] != null
        // "Not this circuit", as the QCNN branches say: the comparison circuit predicts nothing (the telecom review).
        ? `the CKKS student's class ${m["encrypted_student_class"]} (not this circuit), a check of the encrypted tier`
        : "no CKKS or trained-QCNN class to report")
      : String(c.inference ?? "").startsWith("qcnn") ? "page class from CKKS (QCNN selected, no trained weights ship)"
      : String(c.inference ?? "") === "ckks" ? "page class from CKKS"
      : "page class from CKKS (default)";
    const cls = m["primary_inference_class"];
    // No "advantage N/10" suffix: the quantum-advantage score is retired from display and this stage
    // no longer emits `quantum_advantage_score` (see `quantumAdvantage` in clientCompute.ts).
    return `QSMPC-FHE comparison · untrained QOTP + Clifford+T circuit · ${f(m, "qsmpc_t_gates")} T-gates counted`
      + ` · ${primary}`
      + (cls == null ? "" : ` · class ${cls}`);
  },
};

/**
 * The published model, run in this browser, drawn on whichever stage carries it.
 *
 * Local to party A because it is not a protocol exchange: nothing crosses the wire for it. It is
 * here because the diagram is the most-looked-at part of the page and it was the one place a visitor
 * could not tell that the pinned model on Hugging Face had anything to do with the run. The Models
 * panel further down would execute it; the animation above never mentioned it.
 *
 * Four states, and they must not collapse into each other: not reached yet, ran, failed, and none
 * registered. The last two are the ones worth distinguishing - a use case with no published model is
 * a documented decision, while a published model that failed to run is a defect.
 */
const publishedStep = (stageId: string): Step => ({
  stageId,
  // Full width, not a party-sized box: this label is about 460 units long and a `local-a` box is
  // 300, so it used to spill past both edges and lose its first 17 characters off the viewBox.
  kind: "local-wide",
  label: (m) => {
    const status = m["published_model_status"];
    // "Hub model": genomics registers a model, its published effect weights, served with the page and not on the Hub
    // (the genomics content review of 2026-12-05).
    if (status === "none") return "Hub model · none for this use case";
    if (status === "withheld") return "published model · withheld until re-pinned on the Hub";
    // The run's metrics carry the registry key; the step names the model (the owner's choice of 2026-12-02).
    const key = m["published_model"];
    const name = key == null ? null : nameOfKey(String(key));
    if (status === "failed") return `published model ${name} · DID NOT RUN (no substitute shown)`;
    if (name == null) return "published model · —";
    // Forecasters report absolute error against the target their sample ships; classifiers a class.
    const mae = m["published_row_mae"];
    const cls = m["published_predicted_class"];
    const outcome = mae != null ? `abs err ${f(m, "published_row_mae")}`
      : cls != null ? `class ${m["published_predicted_class_name"] ?? cls}`
      : "";
    return `published ${name} @ ${f(m, "published_model_revision")} · ${f(m, "published_model_backend")}`
      + ` · ${f(m, "published_input_shape")} · ${f(m, "published_inference_ms")} ms`
      + (outcome ? ` · ${outcome}` : "");
  },
});

/**
 * Federated training, drawn from the aggregation the run REPORTS rather than a string kept here.
 *
 * This label used to read "federated train + pairwise masking (demo keys)". `clientQFL` generated no
 * masks, no pairwise seeds and no key material - it was a size-weighted plaintext mean, and the only
 * `mask` in `clientCompute.ts` belonged to the QSMPC secret-sharing branch, a different stage. So the
 * diagram named a cryptographic property that no code provided, which is the worst thing this figure
 * can do: it is the most-looked-at part of the page and a visitor has no other way to learn what the
 * aggregation was.
 *
 * Keying it off `qfl_aggregation` - emitted by the stage that did the work - applies the same rule as
 * the inference label above ("read the OBSERVED backend, never the control"). A hand-kept string here
 * can drift from the algorithm; a measured one cannot.
 *
 * Shared by medical and finance so the two cannot disagree about one function's behaviour.
 */
const FEDERATED_STEP: Step = {
  stageId: "federated_training",
  kind: "c-bidir",
  // The accuracy carries its denominator, read from the run. It was added when the bundled samples
  // were 16 and 12 rows and a score rested on 4 or 3 held-out rows; they are 400 rows each now, an
  // 80-row held-out split, and the denominator still says how much a score rests on.
  // "untrained" is w = 0, which predicts class 0 for every row (sigmoid(0) = 0.5 is not above 0.5):
  // the all-class-0 rate, not the majority rate, and the label says which.
  // The medical page federates four real hospitals since Round 86 (clientFedHeart.ts), and says so: FLamby's metric,
  // each hospital alone against federated against pooled, the comparison the published cases make.
  label: (m) => m?.federated_hospitals
    ? `federated train · ${f(m, "federated_hospitals")} real hospitals (UCI Heart Disease) · ${f(m, "qfl_aggregation")} `
      + `· FLamby's metric: the hospitals alone ${f(m, "federated_alone_accuracy")} on average, federated `
      + `${f(m, "federated_accuracy")}, pooled ${f(m, "federated_pooled_accuracy")}`
    : `federated train · ${f(m, "qfl_aggregation")} · acc `
      + `${f(m, "federated_baseline_accuracy")} untrained (every row class 0) -> ${f(m, "federated_accuracy")} `
      + `on ${f(m, "federated_eval_rows")} held-out rows${m?.federated_rows_class_balanced ? " of a 50/50 draw" : ""}`,
};

/** The caption's first sentence for parties that compute together over a network.
 *
 *  Each says what holds and what does not. It read "No trusted third party and no raw data shared"
 *  for all four, which overstated two of them: the PSI was then an HMAC whose key both banks held, so
 *  over a small ID space either could recover the other's list from the tags; and every federated mask
 *  was derived from the one session key, which the aggregator also holds. Since Round 84 the PSI is an
 *  OPRF and each pair of clients agrees its own mask seed by X25519 (and, since Round 86 batch 46, ML-KEM-768). */
// "over a network under the session key" until Round 86, which read as if every lane were sealed. Only
// the PSI's messages are (PSI_HOLDS says so); the handshake, the federated updates and the signature are not.
/** The MPC half's name: the browser's run records that only its argmax runs as MPC (`mpc_part`); the server's does not. */
const mpcPart = (m: Record<string, unknown>) => (m["mpc_part"] === "argmax" ? "MPC argmax" : "MPC-non-linear");
const overWan = (who: string, what: string) => () =>
  `${who} would meet over a network; here they are parts of this tab. ${what}`;
// Side A is the OPRF client and side B the server in both specs that use it (oprfPsi.ts), so the
// sentence names the sides rather than the banks: the generic demo's parties use it too.
const PSI_HOLDS = "In the PSI, side A blinds its IDs and side B evaluates them under an OPRF key only B holds "
  + "(RFC 9497 over ristretto255), so A learns the shared IDs and the size of B's list and B only the "
  + "size of A's; the messages are sealed under the session key, and the PSI is semi-honest and not "
  + "post-quantum.";
/** The federated masks' caveat, said once for both pages that run secure aggregation. Round 86 added it because the PSI
 *  carried "not post-quantum" and the masks, whose seeds were then X25519 alone, did not; batch 46 put ML-KEM-768 into
 *  the seeds, so it now says what that covers and what it does not. */
const FL_SEEDS = "A seed comes from both X25519 and ML-KEM-768, so breaking X25519, as a quantum computer could, does "
  + "not recover it. The ML-KEM half lies outside the analysis of the masking this follows (Bonawitz et al., "
  + "CCS 2017), and the masked updates are not sealed.";

export const USECASE_SPECS: Record<string, Spec> = {
  defi_lending: {
    a: { name: "Alice: the pool", sub: "the stored ciphertext, public prices and thresholds" },
    b: { name: "Carol: the key holder", sub: "the CKKS secret key · one party, for a committee" },
    parties: (c) => bilateral(c)
      ? { a: { name: "Alice: the pool", sub: "prices, its own thresholds, the index · no balances" },
          b: { name: "Bob: a borrower", sub: "collateral, debt, the CKKS secret key" } }
      : committee(c)
        ? { a: { name: "Alice: the pool", sub: "the stored ciphertexts, public prices and thresholds" },
            b: { name: "Carol, with a 2-of-3 committee", sub: "no one holds the BGV key · two members re-encrypt to her" } }
        : { a: { name: "Alice: the pool", sub: "the stored ciphertext, public prices and thresholds" },
            b: { name: "Carol: the key holder", sub: "the CKKS secret key · one party, for a committee" } },
    inferenceClient: "b",
    meet: (c) => (bilateral(c)
      ? "Alice's pool and Bob, one of its borrowers, exchange ciphertexts over a session sealed under the PQC key. Bob's balances stay under his CKKS key, the pool's liquidation "
        + "thresholds stay with the pool, and Bob has to answer every check."
      : committee(c)
        ? "Bob encrypts his balances once under a committee's collective BGV key, which no one holds, and can go offline. The pool computes on those ciphertexts at public prices and "
          + "thresholds and masks the margin; any two of the three members re-encrypt it to Carol, who receives it over a session sealed under a second PQC handshake. The pool and two "
          + "members must not collude."
        : "Bob encrypts his balances once under Carol's public key and can go offline. The pool computes on that ciphertext at public prices and thresholds, and only masked margins reach "
          + "Carol, over a session of their own sealed under a second PQC handshake. The pool and Carol must not collude.")
      + " The market around them is simulated.",
    steps: [
      { stageId: "pqc_handshake", kind: "c-bidir", label: (_m, c) => bilateral(c) ? `PQC handshake — ${kemName(c)}` : `PQC handshakes, Bob with the pool and the pool with Carol — ${kemName(c)}` },
      { stageId: "lending_market", kind: "local-wide",
        label: (m) => `Simulated market · ${f(m, "lending_hours")} h · ${f(m, "lending_liquidations")} liquidations · generated prices`
          + (m.lending_market && m.lending_market !== "illustrative" ? " · Aave V3 Core parameters" : "") },
      { stageId: "private_liquidation", kind: "local-wide", hidden: bilateral,
        label: (m, c) => `Bob encrypts once under ${committee(c) ? "the committee's" : "Carol's"} key, then goes offline · ${f(m, "lending_bob_submissions")} submission` },
      { stageId: "private_liquidation", kind: "fhe-arrow",
        label: (m, c) => committee(c)
          ? `The margin under threshold BGV, re-encrypted to Carol by 2 of 3 · ${f(m, "lending_checks")} checks · ${f(m, "lending_bgv_mb")} MB`
          : `The margin under CKKS · ${f(m, "lending_checks")} checks · ${f(m, "lending_ckks_mb")} MB sealed` },
      { stageId: "private_liquidation", kind: "mpc-bidir",
        label: (m) => `Its sign in a garbled circuit · ${f(m, "lending_flagged")} of ${f(m, "lending_checks")} can be liquidated`,
        ok: (m) => m.lending_checks_agree == null || Number(m.lending_checks_agree) === 1, failWord: "disagrees with the clear check" },
      { stageId: "sign_result", kind: "c-bidir", label: (_m, c) => `${sigName(c)}-signed record of the run` },
    ],
  },
  finance_aml: {
    a: { name: "Bank A", sub: "blacklist + fraud model · LAN" },
    b: { name: "Bank B", sub: "candidate accounts · LAN" },
    inferenceClient: "b",
    meet: overWan("Bank A and Bank B", `${PSI_HOLDS} Each pair of federated clients agrees its mask seed by `
      + "ML-KEM-768 with X25519, so Bank B, the aggregator, receives only the public keys, the ML-KEM ciphertexts "
      + "and the masked updates and cannot remove a mask alone; every client runs in this tab, and there is no "
      + "dropout recovery or authentication of the public keys. " + FL_SEEDS),
    steps: [
      { stageId: "pqc_handshake", kind: "c-bidir", label: (_m, c) => `PQC handshake — ${kemName(c)}` },
      { stageId: "qkd_key_agreement", kind: "q-arrow", label: (m, c) => `${qkdName(c)} · QBER ${f(m, "qber")}${optiTag(m, c)}`, hidden: pqcOnly, ok: qkdOk, failWord: QKD_NO_KEY },
      { stageId: "qsmpc_compute", kind: qsmpcKind("psi"), label: qsmpcLabel("psi") },
      { stageId: "qsmpc_compute", kind: "mpc-bidir", hidden: (c) => !c.multiPsi,
        // Every bank is a party to one garbled circuit (Polytune), whose only output is the accounts all of them hold.
        row: (m, c) => ({ a: "brings its account list into the circuit", b: "one garbled circuit: only the accounts all hold leave it",
                          flow: "ab", channel: "mpc",
                          many: { noun: "bank", count: runCount(m, "mpsi_parties", Number(c.multiPsiParties ?? (appConfig() as any).multi_party_psi?.parties ?? 3)) } }),
        label: (m) => m["mpsi_ran"] == null
          ? "PSI among three to five banks · one garbled circuit"
          : Number(m["mpsi_ran"]) === 1
            ? `PSI among ${f(m, "mpsi_parties")} banks · ${f(m, "mpsi_intersection")} accounts held by all · ${f(m, "mpsi_mb")} MB`
            : "PSI among banks · did not finish" },
      // Their own rows: these steps run CKKS layers and garbled-circuit ReLUs, not the argmax alone, and the default row's
      // share letters read crossed against the banks' (the content review of the other pages, 2026-12-05).
      { stageId: "private_inference", kind: "mpc-bidir", hidden: (c) => !c.mpcMlp,
        row: () => ({ a: "CKKS linear layers; a share of each garbled ReLU",
                      b: "encrypts the row; decrypts masked layers; ReLU shares", flow: "both", channel: "mpc" }),
        label: (m) => m["mpc_mlp_ran"] == null
          ? "Published MLP under MPC · a held-out row, CKKS and garbled circuits"
          : Number(m["mpc_mlp_ran"]) === 1
            ? `MLP under MPC · ${f(m, "mpc_mlp_relu_count")} ReLUs in garbled circuits · ${f(m, "mpc_mlp_gc_mb")} MB · class ${f(m, "mpc_mlp_class")}`
            : "MLP under MPC · did not finish" },
      { stageId: "private_inference", kind: "mpc-bidir", hidden: (c) => !c.mpcGnn,
        row: () => ({ a: "CKKS linear maps; a share of each garbled ReLU",
                      b: "encrypts the neighbourhood; decrypts masked layers; ReLU shares", flow: "both", channel: "mpc" }),
        label: (m) => m["mpc_gnn_ran"] == null
          ? "Compact GNN under MPC · a held-out transaction and its capped neighbourhood"
          : Number(m["mpc_gnn_ran"]) === 1
            ? `GNN under MPC · ${f(m, "mpc_gnn_relu_count")} ReLUs in garbled circuits · ${f(m, "mpc_gnn_gc_mb")} MB · class ${f(m, "mpc_gnn_class")}`
            : "GNN under MPC · did not finish" },
      // Finance is in FEDERATED_USECASES, so `runClientPipeline` injects `federated_training` here -
      // before the first of private_inference/qml_ids/qsdc_telemetry/quantum_comparison. This spec
      // had no such step, and `OrchestrationGraph.FLOWS` had no finance key either, so the run
      // advanced to a stage NEITHER figure contained: measured live, the stage started at 3.999 s,
      // reported accuracy, and no svg on the page contained the string "federat". That is the exact
      // "no render target" defect `usePipelineRun`'s FEDERATED_USECASES comment describes as the
      // reason the set exists - reintroduced by adding finance to the set on the data test alone.
      FEDERATED_STEP,
      ...HYBRID_INFERENCE,
      publishedStep("private_inference"),
      QSMPC_COMPARE,
      { stageId: "sign_result", kind: "c-bidir", label: (_m, c) => `${sigName(c)}-signed audit record + explanation` },
    ],
  },
  medical_fl: {
    // Plural since the canvas (Round 80): the federated stage runs four hospitals, and the canvas
    // draws all four; one of them is the endpoint of the two-party stages.
    a: { name: "Hospitals", sub: "patient data (never leaves) · LAN" },
    b: { name: "Aggregator", sub: "global model · LAN" },
    inferenceClient: "a",
    meet: overWan("The hospitals and the aggregator", "No patient row leaves a hospital, and each pair of "
      + "hospitals agrees its mask seed by ML-KEM-768 with X25519, so the aggregator, which receives only the "
      + "public keys, the ML-KEM ciphertexts and the masked updates, cannot remove a mask alone; the PQC session "
      + "key seeds no mask. All hospitals run in this tab, so it holds every private key, though the aggregator's "
      + "step reads none, and there is no dropout recovery, no malicious security and no authentication of the "
      + "public keys. " + FL_SEEDS),
    steps: [
      { stageId: "pqc_handshake", kind: "c-bidir", label: (_m, c) => `PQC handshake — ${kemName(c)}` },
      { stageId: "qkd_key_agreement", kind: "q-arrow", label: (m, c) => `${qkdName(c)} · QBER ${f(m, "qber")}${optiTag(m, c)}`, hidden: pqcOnly, ok: qkdOk, failWord: QKD_NO_KEY },
      FEDERATED_STEP,
      ...HYBRID_INFERENCE,
      // The student on a held-out image with its ReLUs and argmax in garbled circuits (Round 86). A second step, because the two steps above are the
      // layer-by-layer path, decrypted between layers, which still runs on every medical run.
      { stageId: "private_inference", kind: "mpc-bidir", hidden: (c) => !c.mpcCnn,
        label: (m) => m["mpc_cnn_relu_count"] == null
          ? "CNN under MPC · a held-out image, CKKS and garbled circuits"
          : `CNN under MPC · ${f(m, "mpc_cnn_relu_count")} ReLUs in garbled circuits · ${f(m, "mpc_cnn_gc_mb")} MB · class ${f(m, "mpc_cnn_class")}` },
      publishedStep("private_inference"),
      QSMPC_COMPARE,
      { stageId: "sign_result", kind: "c-bidir", label: (_m, c) => `${sigName(c)}-signed audit record + explanation` },
    ],
  },
  genomics: {
    // "Cohort 1" and "Cohort 2" until the canvas (Round 80), while the secure sum pooled four
    // cohorts. The canvas draws the four, and the other side is where the pooled count and the PRS
    // model are: the two-party stages run between a cohort and that site.
    // Not "(never leave)" (Round 84): the caption below says one step sums both shares of every cohort.
    a: { name: "Cohorts", sub: "allele counts, as two shares mod p · LAN" },
    b: { name: "Analysis site", sub: "pooled count, PRS model · LAN" },
    inferenceClient: "a",
    meet: overWan("The cohorts and the analysis site", "Each cohort splits its allele count into two "
      + "additive shares mod p and only shares are summed, though in this demo one step receives both "
      + "shares of every cohort."),
    steps: [
      { stageId: "pqc_handshake", kind: "c-bidir", label: (_m, c) => `PQC handshake — ${kemName(c)}` },
      { stageId: "qkd_key_agreement", kind: "q-arrow", label: (m, c) => `${qkdName(c)} · QBER ${f(m, "qber")}${optiTag(m, c)}`, hidden: pqcOnly, ok: qkdOk, failWord: QKD_NO_KEY },
      { stageId: "qsmpc_compute", kind: qsmpcKind("sum"), label: qsmpcLabel("sum") },
      ...HYBRID_INFERENCE,
      publishedStep("private_inference"),
      QSMPC_COMPARE,
      { stageId: "sign_result", kind: "c-bidir", label: (_m, c) => `${sigName(c)}-signed audit record` },
    ],
  },
  telecom_ids: {
    a: { name: "Carrier", sub: "QKD Tx + IDS plane · LAN" },
    // The SECOND unconditional eavesdropper claim on this page, and it outlived the fix to the
    // first. The arrow's tag now reads the fraction the run reports, so at `qkd_eve` 0.0 - the
    // default - it correctly says nothing; this box went on calling the far end "Eve" and its link
    // "QKD Rx (eavesdropper)" on the same clean run. Found by an over-broad browser assertion that
    // scanned every svg rather than the arrow, which is the one time that is worth doing.
    //
    // Party names are static (the Spec type has no metrics), so the honest form is one that is true
    // either way: this page's subject is watching the link for intrusion, and whether anyone is on
    // it is what the run decides. The arrow says which.
    b: { name: "Remote site", sub: "QKD Rx · link monitored for intrusion" },
    // Not "no raw data shared ... over a WAN": nothing here is computed jointly, and what crosses to
    // the remote site is the key and the record. Nor "the IDS classifies the link's telemetry"
    // (Round 84): `clientTrainScoreIDS(seed, n_per_class)` takes no QKD input. It trains and scores on
    // rows `clientIDS.genData` generates from the class signatures in this tab, so neither this
    // link's QBER nor the Eve control reaches the IDS result.
    meet: (c) => `The carrier and the remote site share a fibre link${pqcOnly(c) ? "" : " with QKD on it"}, `
      + "and the carrier runs an IDS: in this tab it trains and scores on synthetic attack telemetry it "
      + "generates, so this link's QBER and the eavesdropper setting do not feed it.",
    steps: [
      { stageId: "pqc_handshake", kind: "c-bidir", label: (_m, c) => `PQC handshake — ${kemName(c)}` },
      // "(w/ eavesdropper)" used to be unconditional here while `qkd_eve` defaults to 0.0, so the
      // page whose subject is intrusion detection drew an attack that had not been simulated. The
      // suffix now reads the fraction the stage REPORTS, which is the same rule the federated and
      // inference labels follow: describe the run, never the intent.
      { stageId: "qkd_key_agreement", kind: "q-arrow",
        label: (m, c) => `${qkdName(c)}${eveTag(m)} · QBER ${f(m, "qber")}${optiTag(m, c)}`,
        hidden: pqcOnly, ok: qkdOk, failWord: QKD_NO_KEY },
      { stageId: "qml_ids", kind: "local-a", label: (m) => `IDS stage: classical softmax attack detection · macro-F1 ${f(m, "ids_macro_f1")}` },
      // The stage's encrypted tier, in its two halves (Round 86, batch 4). Since round86-batch3 the published student
      // scores one held-out row under CKKS with every score masked, and its argmax runs in a garbled circuit on the two
      // shares; the canvas drew the stage as one local box until the deployed walk of 2026-11-24 found it.
      { stageId: "qml_ids", kind: "fhe-arrow",
        label: (m) => (m["encrypted_student_ms"] == null
          ? "CKKS student · one held-out row, every score masked"
          : `CKKS student · one held-out row · ${f(m, "encrypted_student_ms")} ms · every score masked`) },
      { stageId: "qml_ids", kind: "mpc-bidir",
        label: (m) => (m["encrypted_argmax_gc_ms"] == null
          ? "argmax in a garbled circuit, on shares of the masked scores"
          : `argmax in a garbled circuit · ${f(m, "encrypted_argmax_gc_ms")} ms · class ${f(m, "encrypted_student_class")}`) },
      publishedStep("qml_ids"),
      QSMPC_COMPARE,
      { stageId: "sign_result", kind: "c-bidir", label: (_m, c) => `${sigName(c)}-signed audit record` },
    ],
  },
  satellite_comms: {
    // The link is a DOWNLINK (Liao et al. 2017's Micius), satellite to ground, for the key and for
    // the telemetry QSDC carries. The sequence diagram drew both arrows ground to satellite and
    // called the ground station "telemetry uplink"; the canvas draws them the way they run.
    a: { name: "Ground station", sub: "telescope and detectors · receives the downlink" },
    b: { name: "LEO satellite", sub: "QKD source, telemetry · free-space downlink" },
    // A satellite and its ground station do not meet over a WAN, and the telemetry IS the data that
    // crosses: the caption said both until Round 81.
    meet: (c) => pqcOnly(c)
      ? "The LEO satellite sends its telemetry down to the ground station under the PQC session key."
      // "the key comes down the quantum channel" until Round 84: in the browser the QKD stage yields a
      // key LENGTH and no key bytes, and the session key is the PQC handshake's (Overview's key-source row).
      : "The LEO satellite and the ground station meet over a free-space downlink while the satellite is in view: "
        + "a QKD key length is modelled for the downlink (in this tab the session key is the PQC handshake's), "
        + "and the telemetry goes by two-way QSDC where the link can carry it, else by one-way quasi-QSDC from a pre-shared "
        + "key pool, else under the PQC session key.",
    steps: [
      { stageId: "pqc_handshake", kind: "c-bidir", label: (_m, c) => `PQC handshake — ${kemName(c)}` },
      { stageId: "satellite_qkd", kind: "q-arrow", label: (m, c) => `free-space ${qkdName(c)}${eveTag(m)} (${f(m, "channel_loss_db")} dB) · QBER ${f(m, "qber")}${optiTag(m, c)}`,
        ok: qkdOk, failWord: QKD_NO_KEY,
        hidden: pqcOnly },
      // (Round 86) What happened to the telemetry once two-way QSDC would not carry it is the second half of this label.
      // The abort has to reach the arrow. With Eve at 0.5 the log said "QSDC ABORTED: error 0.158 >
      // 0.11 - telemetry withheld" while this label read "QSDC direct telemetry · secrecy 0
      // bit/carrier" with a done tick beside it - which reads as delivered-but-not-secret, the
      // opposite of what happened. The eavesdropper test (an analytic secrecy-capacity bound with
      // Eve's error included; no check carriers are sampled) is this page's headline feature and
      // the diagram was the one surface that did not show it firing.
      //
      // AND THE FIX DID NOT FIX IT. Keying the abort off `qsdc_eavesdrop_detected` moved it onto a
      // metric that is `abort && !lossLimited`, and `lossLimited` is 1 at every setting this demo
      // offered: the link budget floors loss at 5 dB atmospheric + 3 dB pointing, so g >= 6.31 and
      // C_s > 0 needs h(e) < 1/(1+g) = 0.137 while the misalignment floor of 0.025 alone gives
      // h(0.025) = 0.169. Measured on the deployed site at 1 km with Eve at 1.0 - minimum range,
      // maximum eavesdropper - the log read "QSDC NOT AVAILABLE on this link ... Telemetry falls
      // back to the PQC session key" while this label read "QSDC direct telemetry · secrecy 0
      // bit/carrier ✓". The ABORTED branch was unreachable, so the symptom above survived its own
      // repair, and the sign clamp on `qsdc_eq8_bound` rendered -5.2033 as "0".
      //
      // Three states now, because there are three: delivered; withheld because the LINK cannot
      // carry it; withheld because of an attack this link would not have suffered on its own.
      // `ok` marks the two withheld states completed-but-failed, so the tick stops reading as a
      // verdict on a delivery that did not happen.
      // Under a PQC-only profile the browser SKIPS QSDC (clientCompute's `qsdc:` block): there is no
      // quantum channel to carry the telemetry, so it travels under the PQC session key. Both figures
      // still drew a quantum arrow there, labelled with an em-dash secrecy, which is the channel the
      // run had just said did not exist (Round 80, found drawing the canvas). The kind follows the
      // profile, as the QSMPC step's does, and the label says what happened.
      // A FOURTH STATE in the full deployment (Round 84): its Python stage decides on a finite check
      // subset and reports `qsdc_statistics_limited` for a block too short to certify an error rate,
      // which this label drew as "QSDC direct telemetry", a delivery. The browser's verdict is
      // asymptotic and never emits it.
      { stageId: "qsdc_telemetry",
        kind: (c) => (pqcOnly(c) ? "c-arrow" : "q-arrow"),
        ok: (m) => Number(m["stike_delivered"]) === 1 || (Number(m["qsdc_link_budget_limited"]) !== 1
          && Number(m["qsdc_eavesdrop_detected"]) !== 1 && Number(m["qsdc_statistics_limited"]) !== 1),
        // All three of those withhold the telemetry from two-way QSDC, which then goes by one-way quasi-QSDC
        // if the link and the key pool allow, else under the PQC session key.
        failWord: "withheld",
        label: (m, c) => pqcOnly(c)
          ? "telemetry under the PQC session key · QSDC skipped: a PQC-only profile has no quantum channel"
          : (Number(m["qsdc_eavesdrop_detected"]) === 1
          // "over threshold" was accurate while the abort compared a scalar QBER. It no longer
          // does: the criterion is secrecy capacity Cs <= 0, and Cs depends on channel loss via
          // g = Q_Eve/Q_Bob, so an error rate WELL under the old 0.11 can still abort. Naming
          // the real quantity keeps the diagram and the metrics table telling one story.
          ? `QSDC ABORTED · eavesdropper · Eq. 8 bound ${f(m, "qsdc_eq8_bound")} bit per received carrier at error `
            + `${f(m, "qsdc_error_rate")} (g=${f(m, "qsdc_eve_gain_g")}) · telemetry withheld`
          : Number(m["qsdc_statistics_limited"]) === 1
            ? `QSDC WITHHELD · statistics-limited: the block is too short to certify an error rate · Eq. 8 bound `
              + `${f(m, "qsdc_eq8_bound")} bit per received carrier at the certified bound · telemetry withheld, falls back to the PQC session key`
          : Number(m["qsdc_link_budget_limited"]) === 1
            // "at 24.5 dB (g=701.06)" paired the CHANNEL loss with a g that includes the detector's
            // 4.0 dB (10^(24.5/10) is 282, not 701), while the run log printed the same g at 28.5 dB.
            // Both now name the channel loss and say g carries the detector too. Round 58. Since
            // Round 75 g also leaves out the station's optics, as Qi et al.'s did, so the channel's
            // 32.2 dB and g = 532.66 (27.26 dB) differ by more than the detector: the label says both.
            // The lane shows the first two parts, so delivery stays second; the suffix no longer repeats "sent by" (the
            // satellite content review of 2026-12-05).
            ? `QSDC NOT AVAILABLE · ${Number(m["stike_delivered"]) === 1 ? "sent by quasi-QSDC · " : ""}link-budget limited · Eq. 8 bound ${f(m, "qsdc_eq8_bound")} `
              + `bit per received carrier at ${f(m, "channel_loss_db")} dB channel loss (g=${f(m, "qsdc_eve_gain_g")}: `
              + `the detector in, the station optics out)${quasiTag(m)}`
            : `QSDC direct telemetry · Eq. 8 bound ${f(m, "qsdc_eq8_bound")} bit per received carrier`) },
      publishedStep("qsdc_telemetry"),
      QSMPC_COMPARE,
      { stageId: "sign_result", kind: "c-bidir", label: (_m, c) => `${sigName(c)}-signed audit record` },
    ],
  },
  // The E2E page's generic flow (Round 81), so that page's canvas has something to draw for every
  // entry in its selector. Its stages are clientCompute's `demo` flow: an OPRF PSI over two
  // generated account lists, then the MPC-FHE inference on synthetic features. No industry, so no
  // industry's names: the parties say what each holds.
  demo: {
    a: { name: "Party A", sub: "generic · a list, the input" },
    b: { name: "Party B", sub: "generic · a list, the model" },
    inferenceClient: "a",
    meet: overWan("Party A and Party B", PSI_HOLDS),
    steps: [
      { stageId: "pqc_handshake", kind: "c-bidir", label: (_m, c) => `PQC handshake — ${kemName(c)}` },
      { stageId: "qkd_key_agreement", kind: "q-arrow", label: (m, c) => `${qkdName(c)} · QBER ${f(m, "qber")}${optiTag(m, c)}`, hidden: pqcOnly, ok: qkdOk, failWord: QKD_NO_KEY },
      { stageId: "qsmpc_compute", kind: qsmpcKind("psi"), label: qsmpcLabel("psi") },
      ...HYBRID_INFERENCE,
      publishedStep("private_inference"),
      QSMPC_COMPARE,
      { stageId: "sign_result", kind: "c-bidir", label: (_m, c) => `${sigName(c)}-signed audit record` },
    ],
  },
};

/** Which way an exchange goes on the canvas: side A to side B, B to A, or both ways. */
export type Flow = "ab" | "ba" | "both";
/** What crosses: a classical message under the session key, photons (simulated), a CKKS
 *  ciphertext, or MPC secret shares. */
export type Channel = "classical" | "quantum" | "fhe" | "mpc" | "none";

/** Where a step happens on the architecture canvas. */
export interface CanvasRow {
  /** The component on each side that does the step, or absent where that side does nothing. */
  a?: string;
  b?: string;
  flow?: Flow;
  channel: Channel;
  /** Many parties on side A, each exchanging with side B: their noun and how many the run has. */
  many?: { noun: string; count: number };
  /** Not an exchange between the sides: the published model run in this tab, the comparison. */
  wide?: boolean;
}

/** How many parties a many-party stage has: the run's own count once it reports one, else the
 *  configured count it will run with. Never a number of this file's choosing. */
const runCount = (m: M, metric: string, configured: number): number => {
  const v = Number(m[metric]);
  return Number.isFinite(v) && v >= 2 ? v : configured;
};

/**
 * Which component on which side runs a step, and which way its exchange goes.
 *
 * Read from what the code does, stage by stage: the session key's consumer is the PSI, not the
 * federated masks (each pair of clients agrees its seed by ML-KEM-768 with X25519); the CKKS client encrypts its
 * input and decrypts the scores while the model's
 * holder evaluates the linear layer; the argmax runs as two-party MPC over additive shares between
 * notional parties in this one tab; the satellite's key and telemetry come DOWN the link.
 */
export function canvasRow(usecase: string, step: Step, kind: Kind, m: M, c: DiagramConfig = {}): CanvasRow {
  if (kind === "local-wide" || kind === "compare") return { wide: true, channel: "none" };
  if (step.row) return step.row(m, c);
  const client = USECASE_SPECS[usecase]?.inferenceClient ?? "a";
  const sides = (clientSide: string, serverSide: string) =>
    (client === "a" ? { a: clientSide, b: serverSide } : { a: serverSide, b: clientSide });
  const cfg = appConfig() as any;
  switch (step.stageId) {
    case "pqc_handshake":
      // No initiator/responder words: B sends the first message, its encapsulation key, so "A (initiator)" was backwards
      // (the satellite content review of 2026-12-05).
      return { a: "PQC: encapsulates", b: "PQC: decapsulates", flow: "both", channel: "classical" };
    case "qkd_key_agreement":
      return { a: "QKD source: prepares the states", b: "QKD detectors: measure and sift", flow: "ab", channel: "quantum" };
    case "satellite_qkd":
      return { a: "QKD receiver: telescope and detectors", b: "QKD source on board", flow: "ba", channel: "quantum" };
    case "qsdc_telemetry":
      return pqcOnly(c)
        ? { a: "receives the telemetry", b: "sends the telemetry", flow: "ba", channel: "classical" }
        : { a: "QSDC receiver: decodes the telemetry", b: "QSDC sender: encodes the telemetry", flow: "ba", channel: "quantum" };
    case "qsmpc_compute":
      // `mpc-bidir` is the secure SUM (qsmpcKind): every party splits its value into two additive
      // shares mod p, and the shares, never a value, are summed.
      return kind === "mpc-bidir"
        ? { a: "splits its value into two shares mod p", b: "sums the shares mod p", flow: "ab", channel: "mpc",
            many: { noun: usecase === "genomics" ? "cohort" : "party",
                    count: runCount(m, "qsms_parties", usecase === "genomics" ? Number(cfg.data?.genomics_biobanks ?? 4)
                      : Number(cfg.qsmpc?.n_parties ?? 5)) } }
        // The OPRF PSI (oprfPsi.ts): side A blinds and intersects, side B evaluates under its own key.
        : { a: "OPRF client: blinds its IDs, intersects", b: "OPRF server: evaluates under its own key",
            flow: "both", channel: "classical" };
    case "federated_training":
      return { a: "trains locally, masks its update", b: "FedAvg: sums the masked updates", flow: "both", channel: "classical",
               many: { noun: usecase === "medical_fl" ? "hospital" : "client",
                       count: runCount(m, "qfl_clients", Number(cfg.federated?.hospitals ?? 4)) } };
    case "private_inference":
      if (kind === "fhe-arrow")
        // Finance since F7b: the square network end to end, its square under CKKS too; the other pages a linear model.
        return { ...sides("CKKS: encrypts the input, decrypts the scores",
                          usecase === "finance_aml" ? "CKKS: evaluates the square network" : "CKKS: evaluates the linear layers"),
                 flow: "both", channel: "fhe" };
      // One share each, named by what it is rather than by a letter the banks also use (the same review).
      return { a: "MPC argmax: holds one share of the scores", b: "MPC argmax: holds the other share", flow: "both", channel: "mpc" };
    case "private_liquidation":
      return kind === "fhe-arrow"
        ? (bilateral(c)
          ? { ...sides("CKKS: encrypts its balances, decrypts the masked margin", "CKKS: adds the weights, masks the margin"), flow: "both", channel: "fhe" }
          : committee(c)
            ? { a: "BGV: settles, sums the weights, masks the margin", b: "2 of 3 members re-encrypt it; Carol decrypts the masked margin", flow: "ab", channel: "fhe" }
            : { a: "CKKS: settles, sums the weights, masks the margin", b: "CKKS: decrypts the masked margin", flow: "ab", channel: "fhe" })
        : { ...sides("garbled circuit: holds a share", "garbled circuit: holds a share"), flow: "both", channel: "mpc" };
    case "qml_ids":
      // The encrypted tier (round86-batch3): CKKS for the student's dot products, every score masked before the key
      // holder decrypts, then the argmax in a garbled circuit on the two shares; both parties are in this tab.
      if (kind === "fhe-arrow")
        return { ...sides("CKKS: encrypts the row, decrypts only masked scores", "CKKS: evaluates the student, masks every score"), flow: "both", channel: "fhe" };
      if (kind === "mpc-bidir")
        return { ...sides("garbled circuit: holds a share of each score", "garbled circuit: holds the other share"), flow: "both", channel: "mpc" };
      // Synthetic rows generated in the tab, not this link's telemetry (see the telecom `meet`).
      return { a: "IDS: classifies synthetic attack telemetry, not this link's", channel: "none" };
    case "sign_result":
      // "verifies the signature" until Round 86: B checks a signature under a key made for this run, which
      // shows the record is unchanged, not who signed it.
      return { a: "signs the record (key made for this run)", b: "checks it is unchanged", flow: "ab", channel: "classical" };
  }
  return kind === "local-a" ? { a: "runs locally", channel: "none" }
    : kind === "local-b" ? { b: "runs locally", channel: "none" }
    : { wide: true, channel: "none" };
}

/** The steps a run with this configuration draws, in order. */
export const visibleSteps = (usecase: string, c: DiagramConfig): Step[] =>
  (USECASE_SPECS[usecase]?.steps ?? []).filter((st) => !st.hidden?.(c));

/** A step's drawing kind under this configuration. */
export const kindOf = (s: Step, c: DiagramConfig): Kind => (typeof s.kind === "function" ? s.kind(c) : s.kind);

/** Whether a step reads the PQC session key. Two stages in clientCompute read `_sessionKey`: the
 *  OPRF PSI derives the two keys its three messages are sealed under (oprfPsi.ts,
 *  `psiTranscriptKeys`), and the DeFi lending check seals its two CKKS messages under keys derived
 *  from it (lending/privateCheck.ts), so the canvas's key bus runs to both. The federated masks take their seeds
 *  from an ML-KEM-768 + X25519 agreement per pair of clients (clientQFL.ts), and the secure sum reads no key. */
export const consumesSessionKey = (step: Step, row: CanvasRow): boolean =>
  (step.stageId === "qsmpc_compute" && row.channel === "classical")
  || (step.stageId === "private_liquidation" && row.channel === "fhe");

/** The kinds of lane a run with this configuration draws, and whether it draws the key bus: what the
 *  canvas's legend may list. The legend listed all five on every use case until Round 81, so the
 *  telecom and satellite canvases explained CKKS, MPC and key lanes neither has. */
export function drawnChannels(usecase: string, c: DiagramConfig = {}, m: M = {}): { lanes: Channel[]; keyBus: boolean } {
  return drawnChannelsOf(USECASE_SPECS[usecase], usecase, c, m);
}

/** The same for a spec that is not a use case's own: the lending page's modelled FHEVM view (fhevmModel.ts, Round 86). */
export function drawnChannelsOf(spec: Spec | undefined, usecase: string, c: DiagramConfig = {}, m: M = {}): { lanes: Channel[]; keyBus: boolean } {
  const rows = (spec?.steps ?? []).filter((st) => !st.hidden?.(c)).map((s) => ({ s, row: canvasRow(usecase, s, kindOf(s, c), m, c) }));
  const drawn = new Set(rows.filter(({ row }) => !row.wide && row.channel !== "none"
    && (row.many || (row.a && row.b && row.flow))).map(({ row }) => row.channel));
  return {
    lanes: (["classical", "quantum", "fhe", "mpc"] as Channel[]).filter((ch) => drawn.has(ch)),
    keyBus: rows.some(({ s }) => s.stageId === "pqc_handshake") && rows.some(({ s, row }) => consumesSessionKey(s, row)),
  };
}

/** The canvas's caption: how the parties meet, the inference split where the run performs one, and
 *  what is simulated. One text served every use case until Round 81, and on telecom and satellite it
 *  described an MPC-FHE inference neither run performs. */
export function captionOf(usecase: string, c: DiagramConfig = {}): string {
  const spec = USECASE_SPECS[usecase];
  if (!spec) return "";
  const infers = visibleSteps(usecase, c).some((s) => s.stageId === "private_inference");
  const quantum = visibleSteps(usecase, c).some((s) => kindOf(s, c) === "q-arrow");
  const idsTier = visibleSteps(usecase, c).some((s) => s.stageId === "qml_ids" && kindOf(s, c) === "mpc-bidir");
  return [
    spec.meet(c),
    // Genomics keeps its cut OUT of the ciphertext, so the evaluator never holds the cut or the super-population it names;
    // "biases included" said the opposite (the genomics content review of 2026-12-05).
    infers ? (usecase === "finance_aml" ? "MPC-FHE hybrid: the square network under CKKS end to end, its square included, decrypted by the client"
      : usecase === "genomics" ? "MPC-FHE hybrid: the weighted sum under CKKS, decrypted by the client, which subtracts its super-population's cut only after decryption, so the evaluator never holds the cut"
      : "MPC-FHE hybrid: linear layers under CKKS, biases included, decrypted by the client")
      + ", and the argmax as two-party MPC over the scores the client has decrypted, both parties in this tab, so the MPC measures the protocol's cost and hides nothing; the QSMPC-FHE bar is a simulated comparison circuit beside it, not a score." : "",
    idsTier ? "The IDS stage's encrypted tier: the published student's dot products under CKKS on one held-out row, every score masked before the key holder decrypts, and the argmax in a garbled circuit on the two shares, so only the class leaves it; both parties are in this tab, drawn as the carrier and the remote site." : "",
    pqcOnly(c) || !quantum ? "This profile has no quantum channel, and the proof of concept runs in this tab."
      : "The quantum channel is simulated, and the proof of concept runs in this tab.",
  ].filter(Boolean).join(" ");
}
