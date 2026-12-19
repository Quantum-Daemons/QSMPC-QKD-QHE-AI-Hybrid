// The models behind a use case, and what they actually score.
//
// Everything here comes from the model registry (src/qsh/models/registry.py -> config.defaults.json).
// No architecture name, parameter count, metric, baseline, dataset licence or Hub URL is written in
// this file, so the page cannot drift from what the training runs produced.
//
// Two display rules that are the entire point of the panel:
//
//   * A model that has never been trained shows "not trained" — never a baseline standing in for a
//     measurement. The published baseline is what we are aiming at, not what we achieved.
//   * The honest metric is shown next to the flattering one. In four of these five industries the
//     aggregate number looks excellent while the class that matters is broken, so showing only the
//     aggregate would be true and misleading at the same time.
import { modelsFor, recordHasTreeAttribution, type ModelSpec } from "../lib/config";
import { type ReactNode, useEffect, useState } from "react";
import type { VerificationSummary } from "../lib/clientCompute";
import { browserModels, evaluatePublishedModel, type ModelEvalResult, publishedSampleOf } from "../lib/onnxInference";
import { nameOnPage, shortTitle } from "../lib/modelNames";
import { replacementOf } from "../lib/pageEncryptedModels";
import { MODEL_RELATION, recordedMetric } from "../lib/publishedComparisons";
import IbmNeighbourhood, { type NeighbourhoodSample } from "./IbmNeighbourhood";
import TeacherStudentPlot, { type DecryptedRows } from "./TeacherStudentPlot";
import DegreeF1Table from "./DegreeF1Table";
import { AncestryStrataChart, RealDataScatter } from "./VerificationChart";
import RegistryNote from "./RegistryNote";
import Tabs from "./Tabs";
import { d1v2CardEnabled } from "../lib/d1v2";
import { D1v2Card } from "./D1v2Card";

const TIER_LABEL: Record<string, string> = {
  t1_crypto: "encrypted (FHE/MPC-feasible)",
  t2_industry: "industry model (plaintext)",
  t3_large: "large model (remote / WebGPU)",
};

/** The tier as the page states it: a model the page no longer encrypts does not carry "encrypted" (the owner's re-check
 *  of 2026-12-03 named that tag beside finance's replaced linear student). */
// An industry model the page itself scores under CKKS is not "plaintext": genomics' polygenic score (the genomics content
// review of 2026-12-05).
const tierOnPage = (usecase: string, spec: ModelSpec): string =>
  replacementOf(usecase, spec.key) ? "FHE/MPC-feasible, no longer encrypted on this page"
    : spec.tier === "t2_industry" && spec.runs_encrypted ? "industry model, scored under CKKS on this page"
    : TIER_LABEL[spec.tier] ?? spec.tier;

/** Metrics that flatter and must never appear without their honest counterpart beside them. */
// Exact names were not enough: the set matched only whole keys, so quantum_qnn_accuracy,
// quantum_svc_accuracy and quantum_*_binary_f1 escaped the companion label and were rendered in the
// headline block — an aggregate presented as the result, which is the thing this project reports
// per-class metrics to avoid. Matched by suffix now, so a prefixed aggregate cannot slip through.
const COMPANION_METRICS = new Set([
  "accuracy", "aggregate_accuracy", "auroc", "point_adjusted_f1", "auprc_baseline",
]);
const COMPANION_SUFFIXES = ["_accuracy", "_binary_f1", "_auroc", "_point_adjusted_f1"];
const isCompanion = (k: string) =>
  COMPANION_METRICS.has(k) || COMPANION_SUFFIXES.some((sfx) => k.endsWith(sfx));

/** Run metadata that lives in the same record but is not a model metric. */
const NOT_A_METRIC = new Set([
  "wall_clock_s", "resolution", "n_eval", "n_train", "n_test", "positive_rate",
  "decision_threshold", "best_val_auc",
  // Sample sizes, not scores. These render inline on the headline row instead, next to the
  // baseline, because that is where the comparison gets made and where the count has to be read.
  "n_events_scored", "n_scoring_units", "n_anomaly_intervals",
]);

/** What a record row counts over, where two rows of one card count over different sets: the chest X-ray card printed an
 *  int8 agreement of 1 beside 134 differing decisions with neither's scope (the medical content review of 2026-12-05). The
 *  sets are scripts/train/export_cxr_fedavg.py's: the export's 128 fixtures, and the official test split. */
const ROW_SCOPE: Record<string, string> = {
  "medical_fl.cxr_fedavg:export.int8_agreement": "over the export's 128 fixtures",
  "medical_fl.cxr_fedavg:int8_decisions_differing_at_operating_point": "over the official test split, at the operating point",
  // Two figures copied from the paper sat in the measured table with no reading (the satellite content review of
  // 2026-12-05). Both are ESA-ADB Table 2, all events but communication gaps; only the channel scope differs.
  "satellite_comms.telemanom:published_lightweight_f0_5": "published, NOT measured here: ESA-ADB Table 2, the lightweight channels, all events but communication gaps",
  "satellite_comms.telemanom:published_full_channel_f0_5": "published, NOT measured here: ESA-ADB Table 2, every channel, all events but communication gaps",
  // The student's record carries no flag counts; its teacher's record does, on the same test half and floor
  // (tests/test_r86_satellite_student_agreement_reading.py holds the two together). A student that never flags would agree
  // 0.9989 (the satellite content review of 2026-12-05).
  "satellite_comms.student:agreement": "the teacher flags 8,069 of these 7,364,160 steps at the same floor (its own record), so a student that never flags would agree 0.9989: agreement alone says little here, and the event-wise F0.5 rows are the comparison",
};

function fmt(v: unknown): string {
  if (typeof v === "number") {
    if (Number.isInteger(v)) return v.toLocaleString("en-US");
    // A small magnitude in scientific notation: the loop below printed a CKKS error of 6.14e-5 as "0.0001", and 3.24e-5
    // as "0.00003", beside cards printing the record's 6.14e-5 and 3.24e-5 (the medical content review of 2026-12-05).
    if (v !== 0 && Math.abs(v) < 1e-3) return v.toExponential(2);
    // Don't let a near-miss print as a clean 1.0000. The satellite student's teacher-agreement is
    // 0.999987, which toFixed(4) rounds to "1.0000" — read as exact agreement when it is not.
    // toPrecision(3) is no better here ("1.00"), so widen the decimals until the value stops
    // rendering as an exact 1 or 0.
    for (let d = 4; d <= 8; d++) {
      const r = v.toFixed(d);
      if (Number(r) !== 1 && Number(r) !== 0) return r;
    }
    return v.toExponential(2);
  }
  if (typeof v === "boolean") return v ? "yes" : "no";
  return String(v);
}

/** A published figure as it was published: fmt padded genomics' 0.626 to "0.6260", beside the same row's "0.626" (the
 * genomics content review of 2026-12-05). */
const asPublished = (v: unknown) => (typeof v === "number" ? v.toLocaleString("en-US", { maximumFractionDigits: 12 }) : fmt(v));

function MetricRows({ spec }: { spec: ModelSpec }) {
  const achieved = spec.achieved ?? null;
  if (!achieved) {
    return (
      <p className="muted small">
        {/* No target where the model has no published number: the Transformer IDS's note says there is no trustworthy
            single one (the telecom content review of 2026-12-05). */}
        Not trained in this build — no measured metrics.{spec.metric.baseline != null
          ? " The published baseline below is the target, not a result." : " Nor is there a published number to aim at; the note below says why."}
      </p>
    );
  }
  // Flatten one level of nesting before filtering. genomics.prs keeps every measured value under
  // `measured` (n_samples, global_high_risk_cut, by_super_population...) and its only numeric
  // top-level key is wall_clock_s, which NOT_A_METRIC excludes — so the filter returned nothing and
  // the component rendered an empty <table>, hiding the ancestry stratification that the model's own
  // registry note calls "the finding, not a footnote".
  const flat: Array<[string, number]> = [];
  // `not_measured` holds published baselines and nulls for things this build did NOT measure --
  // walking into it would present someone else's 0.628 as this run's result. `licence_audit` is
  // provenance, not a metric.
  // Feature attribution is per-FEATURE, not per-model, so it does not belong in a table of model
  // metrics: flattened it would add 21 rows named `classical_rf_impurity_importance.qber_mean` to
  // the headline block, and the string that says which of the two measures to trust would be
  // dropped entirely (`walk` keeps numbers only). Rendered as its own block below instead, with
  // both measures on one row per feature so the disagreement is the thing you see.
  const ATTRIBUTION_SUBTREES = new Set([
    "classical_rf_impurity_importance",
    "classical_rf_permutation_importance",
    "classical_rf_permutation_importance_std",
  ]);
  // `calibration` has its own table below this one, and walked here its 26 rows pushed the card's headline metric off the screen (the deployed finance page, Round 86).
  // `esa_scores` is the satellite forecaster's two arms at three floors (Round 86): sixty numbers that render as their
  // own table below, not as rows here. `training` is how the run went (epochs, losses), not a property of the model.
  // The 5G-NIDD blocks (Round 86) repeat a model's numbers per direction, class and set of rows; walked here they
  // were ninety rows above the headline. `RowsAsPublished` draws what they say, and the framing note states the rest.
  const NOT_A_SUBTREE = new Set(["cross_base_station", "without_ttl_and_hops", "contradictory_copies", "published_inputs_check", "test_rows_unseen_in_training", "flow_level_ceiling", "file_label_counterfactual", "not_measured", "licence_audit", "esa_scores", "training", "flag_counts", "auc_ci_95", "seed_spread", "calibration", ...ATTRIBUTION_SUBTREES]);
  const walk = (obj: Record<string, unknown>, prefix: string, depth: number) => {
    for (const [k, v] of Object.entries(obj)) {
      if (NOT_A_SUBTREE.has(k)) continue;
      const key = prefix ? `${prefix}.${k}` : k;
      if (typeof v === "number" && Number.isFinite(v)) {
        if (!NOT_A_METRIC.has(k) && !NOT_A_METRIC.has(key)) flat.push([key, v]);
      } else if (v && typeof v === "object" && !Array.isArray(v) && depth < 3) {
        walk(v as Record<string, unknown>, key, depth + 1);
      }
    }
  };
  walk(achieved as Record<string, unknown>, "", 0);
  // Strip the redundant `measured.` prefix now that nothing unmeasured can reach here.
  const numeric: Array<[string, number]> = flat.map(
    ([k, v]) => [k.startsWith("measured.") ? k.slice("measured.".length) : k, v]);
  // A record that measured nothing numeric must say why rather than render an empty table.
  const notMeasured = (achieved as Record<string, unknown>).not_measured as
    | { reason?: string } | undefined;
  if (numeric.length === 0) {
    return (
      <p className="muted small">
        No numeric metric recorded for this model.
        {notMeasured?.reason ? ` ${notMeasured.reason}` : ""}
      </p>
    );
  }
  // The teacher scoring 0 on the fidelity slice voids the comparison whatever the student scored:
  // at student 0 the delta cancels to 0, and at student > 0 it goes NEGATIVE and reads as the
  // encrypted student beating its own teacher. Records from earlier rounds carry only the narrower
  // `both_scored_zero`, so fall back to reading `teacher_metric` directly rather than trusting a
  // flag written under the old condition.
  const rec = achieved as Record<string, unknown>;
  const teacherZero = "teacher_metric" in rec
    ? (rec.teacher_scored_zero as boolean | undefined) ?? (rec.teacher_metric as number) === 0
    : false;
  const studentScored = ((rec.student_metric as number) ?? 0) > 0;
  // How many things the headline was divided by. `n_events_scored` is the teacher's own count;
  // `n_scoring_units` is the distillation slice's. Neither is `n_eval`, which counts samples — for
  // an event-wise metric those differ by five orders of magnitude (307,601 samples, 2 events).
  const scoredOver = (rec.n_events_scored as number | undefined)
    ?? (rec.n_scoring_units as number | undefined) ?? null;
  const scoredUnit = (rec.scoring_unit as string | undefined) ?? "labelled events";
  // A distillation record measures a DECISION metric, because agreement compares decisions. The
  // registry's headline for the same model is often score-based (auc, auc_pr), and the panel prints
  // that baseline underneath. Naming the recorded metric is what stops a 0.7308 accuracy being read
  // against a 0.901 AUC.
  const recordedMetric = rec.metric_name as string | undefined;
  const metricMismatch = recordedMetric != null && recordedMetric !== spec.metric.name;
  // The registry's declared metric is the headline by definition, whatever its name (Round 86): the chest X-ray model is
  // judged on `auroc`, which the companion list carries as the aggregate beside AUC-PR, and its row fell into the
  // companion block with no baseline and the caption "the same run reported on a different metric".
  const companionHere = (k: string) => k !== spec.metric.name && isCompanion(k);
  const headline = numeric.filter(([k]) => !companionHere(k));
  const companion = numeric.filter(([k]) => companionHere(k));
  // Where the teacher flags almost nothing, agreement is high whatever the student does (Round 86): finance's teacher flags 1,117 of 1,523,504
  // window rows, so a student that never flags would agree 0.9993, above this student's 0.9968. The counts are the measurement script's.
  const flags = rec.flag_counts as { teacher_flagged?: number; student_flagged?: number } | undefined;
  const nFlagged = rec.n_eval as number | undefined;
  const neverFlagsAgrees = flags?.teacher_flagged != null && nFlagged ? 1 - flags.teacher_flagged / nFlagged : null;
  // One training run on 156 test images: the interval is what that image count allows, and the seeds what a second run would (Round 86).
  const aucCi = rec.auc_ci_95 as { lo: number; hi: number; method: string; n_pos: number; n_neg: number } | undefined;
  const seeds = rec.seed_spread as { n_seeds: number; mean: number; sd: number; lo: number; hi: number } | undefined;
  // The declared metric is not among the measured ones, so no row carries the baseline.
  //
  // This is genuinely the right state for genomics - 1000 Genomes has no phenotype, so no AUROC is
  // computable and `genomics_prs.py` records `auroc=null` rather than inventing one - but the effect
  // on the page was that the published figure appeared NOWHERE except inside a long provenance
  // paragraph. The number a visitor would quote was the hardest one on the page to find, which is
  // exactly backwards. Rendered as its own row, labelled as external, so it is visible AND cannot be
  // mistaken for something this run produced.
  //
  // A distillation record stores the declared metric as `student_metric` (and `teacher_metric`),
  // naming it in `metric_name`, so a test for a key spelled `minority_class_f1` found none and the
  // finance student's card printed "published baseline, NOT measured here" two rows above the
  // measured `student minority_class_f1` (Round 84). The row that measures the declared metric is
  // its own key if present, else the student's when the record says that is what it measured.
  const declaredKey: string | null = numeric.some(([k]) => k === spec.metric.name) ? spec.metric.name
    : recordedMetric === spec.metric.name
      ? (["student_metric", "teacher_metric"].find((k) => numeric.some(([kk]) => kk === k)) ?? null)
      : null;
  const baselineOrphaned = spec.metric.baseline != null && declaredKey == null;

  // THE VERDICT, which is the one field that states what the comparison concluded and the one that
  // never reached the page. `quantum_beats_classical` is a BOOLEAN, and the walk above keeps
  // `typeof v === "number"` only, so it was dropped silently on every render. A record whose whole
  // framing is "architecture comparison, not a performance claim" published every input to the
  // comparison and not its result.
  //
  // DERIVED from the numbers the row prints rather than read from the flag, so a reader can check the
  // verdict against what it rests on. That is the whole value of the row.
  //
  // It is NOT an independent cross-check of the stored flag. `scripts/train/telecom_ids.py` writes the
  // flag from the same like-for-like numbers it records (and the measurement script writes both
  // together), so agreement is true by construction. The disagreement branch is kept because a
  // hand-edited or externally-produced `metrics.json` can still reach it.
  //
  // LIKE WITH LIKE since Round 86. The verdict compared the quantum models' macro F1 with the forest's
  // `classical_rf_macro_f1`, and those are not one quantity: both quantum models are binary, so their macro
  // F1 averages attack and normal, while the forest's averages eight classes, on a different draw. The
  // record now carries `quantum_comparison_like_for_like` - the forest trained and scored on each quantum
  // model's own split and labels - and the verdict is derived from that, split by split.
  type Split = { quantum_macro_f1: number; forest_macro_f1: number; constant_attack_macro_f1?: number; test_rows?: number };
  const lfl = rec.quantum_comparison_like_for_like as { qnn?: Split; qsvc?: Split } | undefined;
  const splits = lfl
    ? ([["the QNN", lfl.qnn], ["the kernel SVC", lfl.qsvc]] as [string, Split | undefined][])
        .filter((x): x is [string, Split] => !!x[1] && typeof x[1].quantum_macro_f1 === "number"
          && typeof x[1].forest_macro_f1 === "number")
    : [];
  const recordedVerdict = typeof rec.quantum_beats_classical === "boolean"
    ? (rec.quantum_beats_classical as boolean) : null;
  const verdict = splits.length
    ? (() => {
        const derived = splits.some(([, sp]) => sp.quantum_macro_f1 > sp.forest_macro_f1);
        return { splits, derived, recorded: recordedVerdict,
                 agrees: recordedVerdict == null || recordedVerdict === derived };
      })()
    : null;

  return (
    <table className="mini-table">
      {/* Column headers and a row header per metric (SC 1.3.1, checklist UX38): the key column of a
          key-value table named nothing, so a screen reader announced bare numbers. */}
      <thead><tr><th scope="col">metric</th><th scope="col" className="num">value</th><th scope="col">reading</th></tr></thead>
      <tbody>
        {baselineOrphaned && (
          <tr className="metric-companion">
            <th scope="row"><code>{spec.metric.name}</code></th>
            <td className="num">{asPublished(spec.metric.baseline)}</td>
            <td className="muted small">
              <strong>published baseline, NOT measured here</strong>
              {spec.metric.ceiling != null ? ` · ceiling ${spec.metric.ceiling}` : ""}
              {notMeasured?.reason ? ` — ${notMeasured.reason}` : ""}
            </td>
          </tr>
        )}
        {headline.map(([k, v]) => (
          <tr key={k} className={k === declaredKey ? "metric-headline" : undefined}>
            {/* `student_metric` / `teacher_metric` are opaque names: they say which model, never
                which quantity. The record knows, so print it. */}
            {/* The key with its quantity: the record's own "Reading these metrics" note names these rows by their keys,
                which the row hid behind "student accuracy" (the medical content review of 2026-12-05). */}
            <th scope="row"><code>{k === "student_metric" || k === "teacher_metric"
              ? `${k} (${recordedMetric ?? "metric"})` : k}</code></th>
            <td className="num">{fmt(v)}</td>
            <td className="muted small">
              {k === declaredKey && spec.metric.baseline != null
                ? `baseline ${spec.metric.baseline}${spec.metric.ceiling != null
                    ? ` · ceiling ${spec.metric.ceiling}` : ""}`
                : ""}
              {/* The sample size belongs on the row that shows the baseline, because that row is
                  where the comparison actually gets made. An event-wise score over 3 events and a
                  benchmark over hundreds render as the same kind of decimal. */}
              {k === declaredKey && scoredOver != null && (
                <> · <strong>over {scoredOver} {scoredUnit}</strong>
                  {scoredOver < 10 && " — too few to compare with the baseline"}</>
              )}
              {ROW_SCOPE[`${spec.key}:${k}`] ? <>{ROW_SCOPE[`${spec.key}:${k}`]}</> : null}
              {k === "auc" && aucCi && (
                <> · 95% CI {aucCi.lo.toFixed(3)} to {aucCi.hi.toFixed(3)} ({aucCi.method}, {aucCi.n_pos} + {aucCi.n_neg} test images, this training run)</>
              )}
              {k === "auc" && seeds && (
                <> · over {seeds.n_seeds} runs differing only in the seed, this one among them: mean {seeds.mean.toFixed(4)}, sd {seeds.sd.toFixed(4)}, range {seeds.lo.toFixed(4)} to {seeds.hi.toFixed(4)}</>
              )}
              {k === "agreement" && neverFlagsAgrees != null && (
                <>A student that never flags would agree {fmt(neverFlagsAgrees)}: the teacher flags {flags?.teacher_flagged?.toLocaleString("en-US")} of{" "}
                  {nFlagged?.toLocaleString("en-US")} rows, this student {flags?.student_flagged?.toLocaleString("en-US")}. Agreement alone says little here; the minority-class F1 rows are the comparison.</>
              )}
            </td>
          </tr>
        ))}
        {metricMismatch && (
          <tr className="metric-companion">
            <td colSpan={3} className="muted small">
              Fidelity here is measured as <code>{recordedMetric}</code>, while the baseline quoted below
              belongs to <code>{spec.metric.name}</code>. Those are different quantities and must not be read against
              each other: fidelity compares the student's <em>decisions</em> to the teacher's, and a decision
              carries no score to rank. Where the declared metric is computable it is recorded as its own row
              above — compare the baseline to that.
            </td>
          </tr>
        )}
        {teacherZero && (
          <tr className="metric-companion">
            <td colSpan={3} className="muted small">
              <strong>The teacher scores 0 on the fidelity slice, so there is no fidelity claim here.</strong>{" "}
              {studentScored
                ? <>Because the student scored above 0, <code>metric_delta</code> comes out negative. That does
                   not mean the encrypted student outperformed its teacher — it means the teacher caught nothing
                   on this slice, and a near-zero score is being compared against zero.</>
                : <>Neither model scored, so <code>metric_delta</code> is 0 by cancellation, not because
                   encryption was free.</>}{" "}
              The slice is a later window than the one the teacher's headline metric is computed over, so
              neither number is comparable to that headline.
            </td>
          </tr>
        )}
        {companion.map(([k, v]) => {
          // The caption is DERIVED, not hardcoded. It read "shown so the gap is visible" for every
          // companion on every model, which asserts the aggregate is the flattering number being
          // disclosed. That is true of most models here and FALSE of `telecom_ids.nidd`, whose macro
          // F1 sits above its aggregate accuracy - so the one model that needed the caveat was the
          // one the caption contradicted. Compare the two numbers and say which way round they are.
          // Compare against the DECLARED metric, not against "the only headline". Most records carry
          // several headline rows - ablations, counterfactuals, linear floors - so a
          // headline.length === 1 test falls back to the uninformative caption on every model that
          // has anything to compare, which is all of them. `spec.metric.name` is the one row the
          // registry says this model is judged on, and it is what the baseline is rendered against
          // two rows up, so it is the right thing for the companion to be read against too.
          const declared = headline.find(([k]) => k === declaredKey);
          const h = declared ? Number(declared[1]) : NaN;
          const c = Number(v);
          const known = Number.isFinite(h) && Number.isFinite(c);

          // THE CAPTION STATES THE RELATION AND STOPS THERE. It does not say which figure is
          // "flattering" or "pessimistic", and the first version of this derived caption did - which
          // was the same defect as the hardcoded string it replaced, one step further along.
          //
          // Round 50 replaced "shown so the gap is visible" because that asserted the companion is
          // always the flattering number, false for `telecom_ids.nidd`. The replacement derived the
          // DIRECTION from the values, which is sound, and then attached an INTERPRETATION to it,
          // which is not: flattering-versus-pessimistic only means anything when both rows estimate
          // the same quantity on the same scale.
          //
          // Measured on the deployed site: `medical_fl.resnet18` renders `auc` 0.9147 as its declared
          // metric and `accuracy` 0.8654 as the companion, and the caption announced the accuracy as
          // "the pessimistic figure". AUC is rank-based and accuracy is threshold-based; on an
          // imbalanced split AUC sits above accuracy by construction and neither is pessimistic about
          // the other. That model's own `metric_note` - rendered a few lines below by this same round -
          // says "Do not read the accuracy against the AUC baseline", so the caption contradicted the
          // caveat it was written to make visible.
          //
          // Comparability is not decidable from the key names, so the caption no longer claims it.
          // The relation is a fact and is stated; the reading is a judgement and belongs to
          // `metric_note`, which now has somewhere to appear.
          const relation = !known
            ? "the same run reported on a different metric"
            // Equal at the precision both rows print: within 5e-5 called 0.9867 "equal to" a 0.9866 beside it (the telecom
            // content review of 2026-12-05).
            : fmt(c) === fmt(h)
              ? `equal to ${spec.metric.name} here`
              : c > h
                ? `above ${spec.metric.name} here`
                : `below ${spec.metric.name} here`;
          const hasNote = typeof spec.achieved?.metric_note === "string";
          // The constant predictor beside an accuracy, where the record carries the scored split's base
          // rate (Round 86). Finance's teacher reads accuracy 0.9983 while predicting "legitimate" for
          // every row scores 0.9985, and "above minority_class_f1 here" alone said nothing about that.
          const p = Number(spec.achieved?.auprc_baseline);
          const majority = /accuracy$/.test(k) && Number.isFinite(p) && p > 0 && p < 1 ? Math.max(p, 1 - p) : null;
          const caption = `companion — ${relation}`
            + (majority != null ? `; predicting the majority class for every row scores ${fmt(majority)}` : "")
            + (hasNote && known ? "; see how to read these, below" : "");
          return (
            <tr key={k} className="metric-companion">
              <th scope="row"><code>{k}</code></th>
              <td className="num">{fmt(v)}</td>
              <td className="muted small">{caption}</td>
            </tr>
          );
        })}
        {verdict && (
          <tr className={verdict.agrees ? "metric-companion" : undefined}>
            <th scope="row"><code>quantum_beats_classical</code></th>
            <td className="num">{String(verdict.derived)}</td>
            <td className="muted small">
              On each quantum model&apos;s own split and binary labels, a forest trained the same way scores{" "}
              {verdict.splits.map(([name, sp], i) => (
                <span key={name}>{i ? "; and " : ""}<strong>{fmt(sp.forest_macro_f1)}</strong> against {name}&apos;s{" "}
                  {fmt(sp.quantum_macro_f1)}{sp.test_rows ? ` on ${sp.test_rows} test rows` : ""}
                  {typeof sp.constant_attack_macro_f1 === "number"
                    && Math.abs(sp.constant_attack_macro_f1 - sp.quantum_macro_f1) < 5e-7
                    ? <> - the score of predicting &quot;attack&quot; for every row</> : null}</span>
              ))}. Binary macro F1 averages the attack and normal classes; the{" "}
              <code>classical_rf_macro_f1</code> above averages all eight, on a different draw, and is
              not the comparator.
              {verdict.recorded != null && !verdict.agrees ? (
                <> — <strong>and this contradicts the stored</strong>{" "}
                <code>quantum_beats_classical: {String(verdict.recorded)}</code>, which can only
                happen if the record was edited outside the training script. The verdict above is
                derived from the two numbers in this table.</>
              ) : null}
            </td>
          </tr>
        )}
      </tbody>
    </table>
  );
}


/** Feature attribution for a tree-ensemble baseline: impurity and permutation, side by side.
 *
 * Why this is not the SHAP panel. Exact linear SHAP has a closed form only for a linear model; a
 * random forest has no such form, so the two standard tree measures are computed at training time
 * instead. They are shown TOGETHER because they disagree, and the disagreement carries the finding:
 * a feature the forest splits on often can still cost nothing to remove when another feature
 * separates the same class. Showing impurity alone would report such a feature as important.
 */
/** Probability calibration, where the record carries one.
 *
 * Shows the fitted Platt map and what it bought, INCLUDING any metric it cost. The "worse" branch
 * below is a GENERAL GUARD, not a finance fact: it fires off the recorded numbers whenever log-loss
 * moves the wrong way, because printing only the metrics that moved the right way is the reporting
 * failure this project documents elsewhere as pitfall P7. On finance it no longer fires.
 *
 * IT USED TO, AND WHY IT STOPPED IS THE POINT. Through Round 49 this panel rendered a map whose
 * log-loss was worse than not calibrating at all. Round 49 measured the cause and it was not the
 * base rate: `fit_platt` was being fitted on a probability rather than a log-odds, so with 90% of
 * the raw scores below 1e-4 the sigmoid was constant across nine of ten deciles and returned
 * 0.00090148 for all of them. The fix is `on_logit=True` in the trainer, and it is NOT confined to
 * the trainer - the map row below renders `a` and `b`, and those two floats mean a different
 * function depending on which argument they were fitted against, so this panel has to read
 * `c.on_logit` and say which. See references/finance-calibration-isotonic-vs-platt.md.
 *
 * No reliability diagram is drawn here even where the split supports one, because the CORP terms are
 * scalars and a curve would need a bin count this panel has no basis to choose. The record says per
 * page whether a curve would be defensible on that split, which is a different question from whether
 * this panel is the place for it.
 */
/** The same fit on the rows as published and on the rows used, where a record carries both (5G-NIDD, Round 86). */
function RowsAsPublished({ achieved }: { achieved: Record<string, unknown> }) {
  const copies = achieved.contradictory_copies as Record<string, any> | undefined;
  const published = copies?.as_published as Record<string, any> | undefined;
  if (!copies || !published) return null;
  const used = achieved as Record<string, any>;
  const f = (v: unknown) => (typeof v === "number" ? v.toFixed(4) : "-");
  const rows: Array<[string, unknown, unknown]> = [
    ["accuracy", published.accuracy, used.aggregate_accuracy],
    ["macro F1", published.macro_f1, used.macro_f1],
    ["the most any model reading these columns can score", published.flow_level_ceiling?.accuracy, used.flow_level_ceiling?.accuracy],
    ["accuracy with the file label restored (a leak)", published.accuracy_with_the_file_label, used.file_label_counterfactual?.accuracy],
    ["accuracy, trained on one base station, tested on the other", published.cross_base_station?.first_file_to_second?.accuracy, used.cross_base_station?.first_file_to_second?.accuracy],
    ["accuracy, the other way round", published.cross_base_station?.second_file_to_first?.accuracy, used.cross_base_station?.second_file_to_first?.accuracy],
  ];
  return (
    <div style={{ marginTop: 10 }}>
      <div className="muted small" style={{ marginBottom: 4 }}>
        <strong>The rows as published and the rows used</strong> — the same model on both
      </div>
      <table className="mini-table">
        <thead>
          <tr>
            <th scope="col">measure</th>
            <th scope="col">as published, {Number(published.n_samples).toLocaleString("en-US")} rows</th>
            <th scope="col">used, {Number(used.n_samples).toLocaleString("en-US")} rows</th>
          </tr>
        </thead>
        <tbody>
          {rows.map(([name, a, b]) => (
            <tr key={name}><th scope="row">{name}</th><td className="num">{f(a)}</td><td className="num">{f(b)}</td></tr>
          ))}
        </tbody>
      </table>
      {typeof copies.what_this_means === "string" && <p className="muted small">{copies.what_this_means}</p>}
      <p className="muted small">
        <a href="/walkthrough/" target="_blank" rel="noreferrer noopener">Check the two copies yourself</a>: 200 pairs of them, in
        Python, in this browser. It is served by this demo&apos;s own server, not by a third party, and downloads about 47
        MB if you open it.
      </p>
    </div>
  );
}

function CalibrationRows({ achieved }: { achieved: Record<string, unknown> }) {
  const c = achieved.calibration as Record<string, any> | undefined;
  if (!c || typeof c.a !== "number") return null;
  const f = (v: unknown, dp = 6) => (typeof v === "number" ? v.toFixed(dp) : "-");
  const worse = typeof c.log_loss_calibrated === "number" && typeof c.log_loss_raw === "number"
    && c.log_loss_calibrated > c.log_loss_raw;
  // Against giving every row the base rate, whose Brier score is CORP's uncertainty term (Round 86). Finance's student comes out negative.
  const unc = c.corp_calibrated?.unc;
  const skill = typeof c.brier_calibrated === "number" && typeof unc === "number" && unc > 0 ? 1 - c.brier_calibrated / unc : null;
  return (
    <div style={{ marginTop: 10 }}>
      <div className="muted small" style={{ marginBottom: 4 }}>
        <strong>Probability calibration</strong> — Platt, fitted on the validation split and scored on
        the held-out test split
      </div>
      <table className="mini-table">
        <thead><tr><th scope="col">term</th><th scope="col">raw to calibrated</th></tr></thead>
        <tbody>
          {/* The two floats are meaningless without the argument they were fitted against: the map
              is linear in whatever it is handed, so the same a and b describe a different function
              over a score than over its log-odds. `on_logit` travels with them in the weights JSON
              for exactly this reason, and rendering one form for both is the defect the flag exists
              to prevent. The published `formula` string is NOT rendered instead - it is symbolic in
              a and b, and this row is the only place in the app where the fitted floats appear. */}
          <tr><th scope="row">map</th><td className="mono">{c.on_logit
            ? `p = 1 / (1 + exp(${f(c.a, 4)}·logit(clip(s, ${c.logit_clip_eps}, 1 - ${c.logit_clip_eps})) + ${f(c.b, 4)})), logit(q) = log(q / (1 - q))`
            : `p = 1 / (1 + exp(${f(c.a, 4)}·s + ${f(c.b, 4)}))`}</td></tr>
          <tr><th scope="row">Brier</th>
              <td className="mono">{f(c.brier_raw)} → {f(c.brier_calibrated)}</td></tr>
          {skill != null && (
            <tr><th scope="row">Brier skill against the base rate</th>
                <td className="mono" style={skill < 0 ? { color: "var(--warn)" } : undefined}>
                  {skill >= 0 ? "+" : "-"}{Math.abs(skill).toFixed(4)}{skill < 0 ? " (worse than giving every row the base rate)" : ""}</td></tr>
          )}
          <tr><th scope="row">CORP miscalibration (MCB)</th>
              <td className="mono">{f(c.corp_raw?.mcb, 7)} → {f(c.corp_calibrated?.mcb, 7)}</td></tr>
          <tr><th scope="row">CORP discrimination (DSC)</th>
              <td className="mono">{f(c.corp_raw?.dsc, 7)} <span className="muted">unchanged</span></td></tr>
          <tr><th scope="row">log-loss</th>
              <td className="mono" style={worse ? { color: "var(--warn)" } : undefined}>
                {f(c.log_loss_raw)} → {f(c.log_loss_calibrated)}{worse ? " (worse)" : ""}</td></tr>
        </tbody>
      </table>
      {worse && (
        <p className="muted" style={{ fontSize: 12, marginTop: 4 }}>
          Calibration moved log-loss the wrong way here. Every term is shown anyway, because
          reporting only the metrics that moved the right way is the failure this project cites
          Arp et al. for. Two causes are worth separating before this is read as a property of the
          base rate: at a low base rate log-loss is dominated by the negatives, so a sigmoid that
          lowers mean squared error can still cost on the tails — but a map fitted on the wrong
          argument produces the same signature, and on finance that is what it turned out to be.
        </p>
      )}
      {/* The isotonic comparison is the RECORD's, not this panel's. Until Round 86 this paragraph
          was written out with the teacher's figures - "within noise", 9.09% of AUC-PR, 1.39M
          scores to 138 - and printed on every card with a calibration, so the CKKS student's card
          said the opposite of its own record, where isotonic scores better on both proper scoring
          rules. Each trainer writes `why_not_isotonic` from its own measurement. */}
      <p className="muted" style={{ fontSize: 12, marginTop: 4 }}>
        Platt is <i>strictly</i> monotone, so it reorders no rows: calibration fixes what a
        probability <i>means</i>, not how the rows are ordered.
        {typeof c.why_not_isotonic === "string" && c.why_not_isotonic
          ? <> Why Platt and not isotonic, from this model&apos;s own measurement: {c.why_not_isotonic}</>
          : null}
      </p>
    </div>
  );
}

function AttributionRows({ achieved }: { achieved: Record<string, unknown> }) {
  const num = (k: string) => (achieved[k] ?? null) as Record<string, number> | null;
  const perm = num("classical_rf_permutation_importance");
  const imp = num("classical_rf_impurity_importance");
  const std = num("classical_rf_permutation_importance_std");
  const note = achieved.classical_rf_attribution_note as string | undefined;
  // Same predicate `ShapPanel` points at, so the sentence and the block cannot disagree. Round 32
  // wrote that they shared one and they did not: this guard wanted both measures, the predicate
  // wanted one. Keeping the local `perm`/`imp` reads for the render below, but the CONDITION is
  // imported rather than restated - restating it is how the two drifted in the first place.
  if (!recordHasTreeAttribution(achieved) || !perm || !imp) return null;

  // Ranked by permutation importance, because that is the measure to read where they differ.
  const rows = Object.keys(perm).sort((a, b) => perm[b] - perm[a]);
  const max = Math.max(...rows.map((f) => Math.abs(perm[f])), 1e-9);

  return (
    <div style={{ marginTop: 10 }}>
      <div className="muted small" style={{ marginBottom: 4 }}>
        <strong>Which features this baseline needs</strong> — permutation importance on macro F1
        (held-out split), with impurity importance beside it
      </div>
      <table className="mini-table">
        <thead><tr><th scope="col">feature</th><th scope="col" className="num">permutation importance</th>
          <th scope="col"><span className="sr-only">relative size</span></th><th scope="col">impurity importance</th></tr></thead>
        <tbody>
          {rows.map((f) => {
            // Within one std of zero is not a small effect, it is no measured effect, and it has to
            // read differently from one. dark_count_rate is +0.0001 against a std of 0.0010.
            const indistinct = std ? Math.abs(perm[f]) <= std[f] : false;
            return (
              <tr key={f}>
                <th scope="row"><code>{f}</code></th>
                <td className="num">
                  {perm[f] >= 0 ? "+" : ""}{perm[f].toFixed(4)}
                  {std ? <span className="muted"> ± {std[f].toFixed(4)}</span> : null}
                </td>
                <td style={{ width: 90 }}>
                  <div style={{ background: "#1a2233", borderRadius: 4, height: 10 }}>
                    <div style={{ width: `${Math.max(2, (Math.abs(perm[f]) / max) * 100)}%`,
                      height: "100%", borderRadius: 4,
                      background: indistinct ? "#5a6478" : "#4f9dff" }} />
                  </div>
                </td>
                <td className="muted small">
                  impurity {imp[f]?.toFixed(4) ?? "n/a"}
                  {indistinct && " · within one std of zero — no measured effect"}
                </td>
              </tr>
            );
          })}
        </tbody>
      </table>
      {note ? <p className="muted small" style={{ marginTop: 4 }}>{note}</p> : null}
    </div>
  );
}


/** Published models the pipeline runs from their weights file rather than from an ONNX graph, under MPC. */
const RUNS_FROM_WEIGHTS = new Set(["finance_aml.gnn_compact"]);

/** Published models that run in a card of their own on the page, from the site's copy of their weights, and where. The 3D
 *  student's tab said it "cannot be run here" above the card that runs it (the medical content review of 2026-12-05). */
const RUNS_IN_ITS_CARD: Record<string, string> = {
  "medical_fl.nodule3d_square_student": "the 3D nodule card on this page runs it under CKKS from the site's own copy of "
    + "these weights, on twelve test crops, and compares the decrypted logits with the plaintext ones",
};

/** Run one published model in the browser, or say precisely why it cannot be run.
 *
 * Every reason below is a different fact about the model and they must not be collapsed into a
 * single "unavailable": a model nobody trained, a model whose weights are licence-blocked, and a
 * model that is published but ships no evaluation sample are three separate states, and flattening
 * them would hide which one applies.
 */
function ModelRunner({ usecase, spec }: { usecase: string; spec: ModelSpec }) {

  const fetchable = browserModels(usecase).some((m) => m.spec.key === spec.key);
  // Shipped with the page rather than from the Hub (PGS000783's weights), and scored under CKKS by the
  // page's own pipeline run. Until Round 86 these fell into "Cannot be run here: not published on
  // Hugging Face ... telecom's student instead ships bundled", which named telecom on every page and
  // told the genomics page that the score it runs could not be run. Telecom's student is published
  // and pinned since 2026-11-13, so it takes the published path below.
  if (spec.achieved && !spec.hf_repo_id && spec.runs_encrypted) {
    // Where the weights live is the data line's, below (the genomics content review of 2026-12-05 read it twice).
    return <p className="muted small"><em>Not run from this panel: the page&apos;s pipeline run scores it under CKKS.</em></p>;
  }
  const blocked =
    // "No trained artifact", not "never trained": IBM's Multi-PNA+EU was trained here as the finance networks' teacher
    // (its card's notes say so) and shipped nothing until #61 published it (2026-11-18), so "never trained"
    // contradicted the card it sat under (Round 86). The wording stays for any model trained here but not shipped.
    !spec.achieved ? (spec.metric.baseline != null
      ? "no trained artifact in this build, so there is nothing to run - the baseline above is the target, not a result"
      : "no trained artifact in this build, so there is nothing to run")
    : !spec.hf_repo_id ? "not published on Hugging Face, so this panel has no pinned artefact to fetch"
    : spec.hf_revision_stale && spec.pin_withdrawn_reason ? `its pin is withdrawn: ${spec.pin_withdrawn_reason}`
    : spec.hf_revision_stale ? "retrained since it was last published, so the pinned artefact no longer matches the metrics above and the pin was retired rather than pointed at stale weights"
    : !spec.hf_revision ? "published but not pinned to a commit, and the browser will not fetch an unpinned model"
    : !fetchable && !RUNS_FROM_WEIGHTS.has(spec.key) && !RUNS_IN_ITS_CARD[spec.key]
      ? "published, but it ships no browser-runnable ONNX graph at that revision"
    : null;

  if (blocked) return <p className="muted small"><em>Cannot be run here: {blocked}.</em></p>;

  if (RUNS_IN_ITS_CARD[spec.key]) {
    return <p className="muted small">Not run from this panel: {RUNS_IN_ITS_CARD[spec.key]}.</p>;
  }

  // The compact GNN (Round 86) has no graph a browser runtime loads: a GNN reads a transaction with its neighbourhood, and
  // the pipeline run fetches its pinned weights file and runs one of its held-out transactions under MPC. Until this
  // branch the panel told a page that runs it that it "cannot be run here".
  if (RUNS_FROM_WEIGHTS.has(spec.key)) {
    return <p className="muted small">
      Verified during the pipeline run: press <strong>Start</strong> with <em>GNN under MPC</em> ticked, as it is by default,
      and one of this model&apos;s held-out transactions
      ({spec.eval_split ?? "split not declared"}) runs in this tab from its pinned weights file, the linear maps under CKKS
      and the ReLUs and argmax in garbled circuits. The GNN panel then prints the logits it reconstructs beside the ones the
      trainer recorded for that transaction.
    </p>;
  }

  // Published and runnable, but with nothing of its own to be re-scored on, by design. Until Round 71
  // this fell through to the sentence below and promised a re-score the run then said it could not do.
  if (spec.eval_sample_reason) {
    return <p className="muted small">
      Not re-scored in this tab: it publishes no evaluation sample, by design - {spec.eval_sample_reason}.
    </p>;
  }

  // The standalone "run this model" button was REMOVED in Round 24j. It called exactly what the
  // E2E orchestration now calls on every run - evaluatePublishedModel on the whole held-out sample
  // - so it had become a second, manual path to the same check, with its own state and its own
  // chance to disagree. The run verifies every published model for this use case, not only the
  // selected one, so nothing is lost by deleting it: start the pipeline and the verification is
  // part of the result rather than a button somebody has to know to press.
  // WHICH FIGURE (Round 84): the re-score checks the published graph against that graph's own
  // recorded figure, and the figures above come from the training run. They can differ, and the run's
  // verification card names both when they do. OPS-SAT's did, 0.9660 against 0.9509, until Round 86
  // traced the gap to its sample's 6-decimal rounding rather than the export.
  // The forecaster student (Round 86) is scored from its weights, not its graph, and end to end under CKKS.
  if (spec.key === "satellite_comms.student") {
    return <p className="muted small">
      Verified during the pipeline run: press <strong>Start</strong> and this student&apos;s published stretch
      ({spec.eval_split ?? "split not declared"}) is scored in this tab from its published weights. Its forecast is
      summed as the generator summed it and thresholded with Telemanom&apos;s procedure, its flags are checked against the
      published digest, and its events are scored by ESA-ADB&apos;s rules. Then every forecast runs again under CKKS, and
      the run log says what the decrypted forecast changes.
    </p>;
  }
  return <p className="muted small">
    Verified during the pipeline run: press <strong>Start</strong> and this model is re-scored on its
    published evaluation sample ({spec.eval_split ?? "split not declared"}) in this tab, with the
    result reported in the run log. The re-score checks the published ONNX graph against that graph&apos;s
    own recorded figure; the figures above come from the training run, and where the two differ the
    verification card says which is which.
  </p>;
}

/**
 * The full result of running one published model, checked against its offline expectation.
 *
 * This was `PublishedModelPanel`, a second panel mounted about forty lines below this one on every
 * use-case page. The two offered the same ResNet-18 run twice with different chrome and word-for-word
 * duplicated copy, and only one of them explained the models it could NOT run. Merged into the panel
 * that lists every model: the reason ladder above says why a model has no button, and this says what
 * happened when one did.
 *
 * The comparison is the point. `expected` was measured offline by `scripts/prep_model_inputs.py` with
 * onnxruntime on exactly these rows, so a disagreement means something differs - preprocessing,
 * quantisation, execution provider - and the honest response is to withhold the number rather than
 * render it.
 */
// `ModelEvalReport` lived here: it rendered the PASS/FAIL verdict, the mismatch warning, the sample's
// own note and the provenance line. It was defined, never referenced, and therefore tree-shaken out of
// every shipped bundle - so a verification FAIL rendered exactly like a PASS and the only trace was a
// raw metrics row. All four now render in `UseCasePage`'s "Verification, this run" card, which is the
// surface that actually appears. Deleted rather than left in place, because an unreferenced component
// that looks like it handles a case is how the case went unhandled for several rounds.

/** ESA-ADB's readings of the satellite forecaster, per arm and error floor, beside the published figures (Round 86).

The record's headline is one cell of this table: the plain zero-order hold at the floor chosen on the validation months.
The replication arm applies the two steps of the published figure this project does not take as its own, ESA-ADB's
label-reading restoration of annotated samples and the paper's floor, so the table is where 0.968 is reproduced and
where a reader sees what each step contributes. Renders only where the record carries `esa_scores`. */
function EsaScoresRows({ spec }: { spec: ModelSpec }) {
  const achieved = (spec.achieved ?? {}) as Record<string, unknown>;
  const e = achieved.esa_scores as Record<string, any> | undefined;
  if (!e || typeof e !== "object") return null;
  const f3 = (v: unknown) => (typeof v === "number" ? v.toFixed(3) : "-");
  const ARMS: [string, string][] = [
    ["plain_zero_order_hold", "plain hold"],
    ["restored_annotated_samples", "ESA-ADB's prepared series"],
  ];
  // The two cells the record names: this project's result, and the replication of the published figure.
  const NAMED: Record<string, string> = {
    "plain_zero_order_hold.validation_floor": "this project's result",
    "restored_annotated_samples.paper_floor": "replication",
  };
  const RUNS: [string, string][] = [
    ["validation_floor", "floor from the validation months"],
    ["paper_floor", "the paper's floor"],
    ["no_floor", "no floor"],
    // The third reading (Round 86): no floor, a step flagged only where at least k channels flag it, k chosen on the
    // validation months.
    ["agreement", "no floor, channels agreeing"],
  ];
  const rows = ARMS.flatMap(([arm, armLabel]) => RUNS.flatMap(([run, runLabel]) => {
    const r = e[arm]?.[run];
    return r && typeof r.corrected_event_wise_f0_5 === "number" ? [{ key: `${arm}.${run}`, armLabel, runLabel, r }] : [];
  }));
  if (!rows.length) return null;
  const iso = e.windowed_iforest as Record<string, number> | undefined;
  const publishedAll = achieved.published_lightweight_f0_5;
  return (
    <div style={{ marginTop: 10 }}>
      <div className="muted small" style={{ marginBottom: 4 }}>
        <strong>ESA-ADB&apos;s scores for this model</strong> — corrected event-wise F0.5 over the test half&apos;s
        anomalies, and over all events but communication gaps as ESA-ADB&apos;s Table 2 counts them; one model,
        two input series, three error floors
      </div>
      <table className="mini-table">
        <thead><tr><th scope="col">input series · floor</th><th scope="col" className="num">anomalies</th>
          <th scope="col">tp / fp / fn</th><th scope="col" className="num">all events</th></tr></thead>
        <tbody>
          {rows.map(({ key, armLabel, runLabel, r }) => (
            <tr key={key} className={key === "plain_zero_order_hold.validation_floor" ? "metric-headline" : undefined}>
              <th scope="row">{armLabel} · {runLabel} ({typeof r.k === "number" ? `k = ${r.k} of 6, from the validation months` : r.floor})
                {NAMED[key] ? <> — <strong>{NAMED[key]}</strong></> : null}</th>
              <td className="num">{f3(r.corrected_event_wise_f0_5)}</td>
              <td className="mono">{r.tp} / {r.fp} / {r.fn}</td>
              <td className="num">{f3(r.all_events?.corrected_event_wise_f0_5)}</td>
            </tr>
          ))}
          {iso && typeof iso["f_0.50"] === "number" && (
            <tr className="metric-companion">
              <th scope="row">windowed isolation forest (trivial baseline)</th>
              <td className="num">{f3(iso["f_0.50"])}</td>
              <td className="mono">{iso.tp} / {iso.fp} / {iso.fn}</td>
              <td className="num">-</td>
            </tr>
          )}
          <tr className="metric-companion">
            <th scope="row">published: Telemanom-ESA-Pruned (ESA-ADB, not measured here) · 0.05/7</th>
            <td className="num">{f3(spec.metric.baseline)}</td>
            <td className="muted small">Supp. Table 9 / Table 2</td>
            <td className="num">{f3(publishedAll)}</td>
          </tr>
        </tbody>
      </table>
    </div>
  );
}

// Tab titles: `shortTitle` (lib/modelNames.ts), the names the page reads everywhere a model is named.

/** The Models section's first tab: every model on one row, so the page can be read before any tab is opened. */
function ModelOverview({ usecase, specs }: { usecase: string; specs: ModelSpec[] }) {
  const measured = (s: ModelSpec) => {
    const v = recordedMetric(s);
    return v != null ? fmt(v) : "not measured here";
  };
  return (
    <table className="mini-table">
      <caption className="small" style={{ captionSide: "top", textAlign: "left" }}>
        Each model&apos;s own tab holds its full record and its notes.
      </caption>
      <thead>
        <tr>
          <th scope="col" style={{ textAlign: "left" }}>Model</th>
          <th scope="col">Tier</th>
          <th scope="col">Metric</th>
          <th scope="col">This project</th>
          <th scope="col">Published</th>
          <th scope="col">Weights</th>
        </tr>
      </thead>
      <tbody>
        {specs.map((s) => (
          <tr key={s.key}>
            <th scope="row" style={{ textAlign: "left", fontWeight: 500 }}>{shortTitle(s)}</th>
            <td>{tierOnPage(usecase, s)}{s.runs_encrypted && !tierOnPage(usecase, s).includes("CKKS") ? ", CKKS-evaluable" : ""}</td>
            <td>{s.metric?.display ?? s.metric?.name ?? "-"}</td>
            <td>{measured(s)}</td>
            {/* With what the comparison card calls it: medical's students and encoder showed the ResNet-18's 0.9010 bare,
                which the card calls not comparable or a reference for them (the medical content review of 2026-12-05). */}
            <td>{s.metric?.baseline == null ? "none" : <>{asPublished(s.metric.baseline)}{MODEL_RELATION[s.key]?.relation === "citation"
              ? " (another model's, not comparable)" : MODEL_RELATION[s.key]?.relation === "reference" ? " (a reference)" : ""}</>}</td>
            <td>{s.hf_repo_id ? (s.hf_revision ? "on the Hub, pinned" : "on the Hub, not pinned") : "not on the Hub"}</td>
          </tr>
        ))}
      </tbody>
    </table>
  );
}

/** A visible line in the block of a model this page shows but no longer encrypts (the owner's re-check of 2026-12-03:
 *  finance's linear student kept the title "CKKS student" and a tier tag reading "encrypted", with what replaced it only in
 *  the collapsed registry note, three weeks after F7b's square network took over both encrypted paths). */
function ReplacedNote({ usecase, spec }: { usecase: string; spec: ModelSpec }) {
  const by = replacementOf(usecase, spec.key);
  if (!by) return null;
  return (
    <p className="muted small replaced-note">
      This page no longer encrypts this model: {by.label} replaced it in {by.where}
      {by.replacedOn ? ` on ${by.replacedOn}` : ""}. It stays published, and every run re-scores it on its own sample.
    </p>
  );
}

/** One model's block in the panel: its metrics, notes and how this page verifies it. */
function ModelBlock({ usecase, spec }: { usecase: string; spec: ModelSpec }) {
  return (
        <div key={spec.key} className="model-block">
          <div className="model-head">
            <strong>{nameOnPage(usecase, spec)}</strong>
            <span className="tag">{tierOnPage(usecase, spec)}</span>
            {/* "CKKS-evaluable", not "runs under CKKS": a page's CKKS check scores ONE student
                (`heldOutCorpus` in realData.ts names it - on satellite the OPS-SAT student, not the
                ESA-ADB one), so a tag saying every evaluable model runs under CKKS here would be
                false for the others. */}
            {spec.runs_encrypted ? <span className="tag">CKKS-evaluable</span> : null}
          </div>
          <p className="muted small">{spec.architecture}</p>
          <ReplacedNote usecase={usecase} spec={spec} />

          <MetricRows spec={spec} />

          {/* The published RandomForest had no attribution at all for four rounds while this page
              showed exact linear SHAP over a different model trained in the tab. Renders only where
              the record carries the two tree measures, so no other model grows an empty block. */}
          {spec.achieved
            ? <AttributionRows achieved={spec.achieved as Record<string, unknown>} />
            : null}

          {/* Renders only where the record carries a fitted map, so no model grows an empty block.
              Today that is finance; the other pages have no calibration fitted yet and say nothing
              rather than showing a placeholder. */}
          {spec.achieved
            ? <CalibrationRows achieved={spec.achieved as Record<string, unknown>} />
            : null}
          {spec.achieved
            ? <RowsAsPublished achieved={spec.achieved as Record<string, unknown>} />
            : null}

          <EsaScoresRows spec={spec} />

          {/* The one published model with no browser-runnable graph, so the in-run verification
              chart never fires for it. Its finding lives in the metric rows above and twenty rows
              hide it; this draws the same numbers. */}
          <AncestryStrataChart achieved={spec.achieved} />

          <p className="muted small">
            <strong>Data:</strong> {spec.dataset.name} — {spec.dataset.licence}{" "}
            <a href={spec.dataset.url} target="_blank" rel="noreferrer noopener">source</a>
            {/* Genomics' weights are served, not withheld: the payload ships them under this licence. */}
            {usecase === "genomics" && !spec.hf_repo_id
              ? " · not on the Hugging Face Hub: the published effect weights are served with this page"
              : !spec.dataset.publishable && " · weights not published (licence)"}
          </p>
          {/* The CC BY credit, rendered rather than merely recorded. Four corpora here carry the
              condition and this line is where a visitor meets it; the same string also goes into
              the Hugging Face model card and the evaluation sample's provenance, so all three
              surfaces a reader can reach carry the attribution instead of one of them. */}
          {spec.int8_withheld_reason && (
            <p className="muted small"><strong>No int8 graph:</strong> {spec.int8_withheld_reason}</p>
          )}
          {spec.dataset.attribution && (
            <p className="muted small"><strong>Attribution:</strong> {spec.dataset.attribution}</p>
          )}
          {spec.metric.baseline_source && (
            <RegistryNote label="Baseline" text={spec.metric.baseline_source} />
          )}
          {/* The ceiling's source, which reached the browser in config.defaults.json and was rendered nowhere until
              Round 86's batch 27: the panel printed "ceiling 0.789" without saying it is a preprint's figure under
              another protocol, which only the Hub card and the documents said. The same defect class as
              `metric_note` below; tests/test_every_registry_note_is_rendered.py now scans the metric's prose too. */}
          {spec.metric.ceiling != null && spec.metric.ceiling_source && (
            <RegistryNote label="Ceiling" text={spec.metric.ceiling_source} />
          )}
          {typeof spec.achieved?.baseline_gap_note === "string" && (
            <RegistryNote label="Gap to baseline" text={spec.achieved.baseline_gap_note} />
          )}
          {/* `metric_note` reached the browser in config.defaults.json and was rendered NOWHERE.
              SIX records carry one - finance_aml.scorecard, medical_fl.student,
              satellite_comms.opssat_student, satellite_comms.telemanom, telecom_ids.nidd and
              telecom_ids.student - each written by a trainer, checked by the prose gate, shipped in
              the bundle, and shown to nobody. It is the field that says WHICH of two recorded numbers
              answers WHICH question, so its absence is what let the companion caption above assert a
              direction the record contradicted. Sits above `notes` because it qualifies the table
              rather than the model. */}
          {typeof spec.achieved?.metric_note === "string" && (
            <RegistryNote label="Reading these metrics" text={spec.achieved.metric_note} />
          )}
          {/* THE SAME DEFECT AS `metric_note`, ON ITS SIBLINGS, FOUND ROUND 55.
              The comment above records `metric_note` being exported and rendered nowhere. That fix
              reached ONE field. `sample_size_note` (satellite_comms.telemanom, telecom_ids.nidd) and
              `classical_rf_attribution_note` (telecom_ids.qml) were exported the same way, by the
              same trainers, into the same bundle - and were still shown to nobody two rounds later.
              A fix reaching one of several twins is this project's most-repeated defect and this is
              it at field granularity; `tests/test_every_registry_note_is_rendered.py` now enumerates
              the fields from the config rather than from memory, so the next one cannot hide.
              `sample_size_note` is the load-bearing one: on telemanom it is the text saying three
              scored events cannot be compared with a full-partition benchmark. */}
          {typeof spec.achieved?.sample_size_note === "string" && (
            <RegistryNote label="Sample size" text={spec.achieved.sample_size_note} />
          )}
          {/* `classical_rf_attribution_note` renders once, under the forest's importance table it qualifies; it was also
              printed here, twice in one tab (the telecom content review of 2026-12-05). */}
          {spec.notes && <RegistryNote label="About this model" text={spec.notes} />}
          <ModelRunner usecase={usecase} spec={spec} />
          {spec.hf_repo_id && (
            <p className="muted small">
              <strong>Weights:</strong>{" "}
              <a href={`https://huggingface.co/${spec.hf_repo_id}`} target="_blank" rel="noreferrer noopener">
                {spec.hf_repo_id}
              </a>
              {spec.hf_revision
                ? <> · pinned to <code>{spec.hf_revision.slice(0, 12)}</code>{Object.keys(spec.file_sha256 ?? {}).length > 0 && " · each file fetched is checked against the SHA-256 recorded for this revision, and refused if it differs"}</>
                : <> · <em>no pinned revision; the browser will not fetch an unpinned model</em></>}
            </p>
          )}
        </div>
  );
}

/** IBM's Multi-PNA+EU under its two protocols (Round 86, the owner's choices of 2026-11-15 and 16): one tab with both. */
const IBM_KEYS = ["finance_aml.gnn", "finance_aml.gnn_causal"];

/** The neighbourhood a protocol sampled for its 16 transfers, drawn once the pipeline run has scored that sample: the
 *  fetch then comes from the run's own cache, and a visitor who never presses Start downloads nothing for it. */
function IbmSampleView({ spec, verified }: { spec: ModelSpec; verified: boolean }) {
  const [sample, setSample] = useState<NeighbourhoodSample | string | null>(null);
  useEffect(() => {
    if (!verified) return;
    let live = true;
    publishedSampleOf(spec).then((r) => {
      if (!live) return;
      if (r.kind === "ok" && (r.file as unknown as { kind?: string }).kind === "graph") setSample(r.file as unknown as NeighbourhoodSample);
      else setSample(r.kind === "error" ? r.reason : "the revision publishes no graph sample");
    });
    return () => { live = false; };
  }, [spec, verified]);
  if (!verified) return <p className="muted small">Press <strong>Start</strong>: the run scores this model on its 16 transfers, and what it read for each is then drawn here.</p>;
  if (sample === null) return <p className="muted small">Reading the sample the run scored...</p>;
  if (typeof sample === "string") return <p className="muted small">The neighbourhood view is not drawn: {sample}.</p>;
  return <IbmNeighbourhood sample={sample} />;
}

function IbmTab({ usecase, specs, verifications, decrypted }:
  { usecase: string; specs: ModelSpec[]; verifications?: VerificationSummary[]; decrypted?: DecryptedRows }) {
  const of = (key: string) => verifications?.find((v) => v.modelKey === key);
  const t = of("finance_aml.gnn");
  // Which seed taught each student, matched by the SHA-256 of the fit-window probabilities it was distilled toward
  // against the ones each seed's record lists, so the view never names a teacher from text that could drift.
  const ibmRec = specs.find((x) => x.key === "finance_aml.gnn")?.achieved as
    { selected_seed?: number; seeds?: { seed: number; fit_window_probs_sha256?: string }[] } | undefined;
  const taughtBy: Record<string, string> = {};
  // The teacher by its label, not "this model": the block sits under the causal protocol's card, whose selected seed is
  // 1, so "distilled from seed 1 of this model; this tab runs seed 4" read as that card's model (2026-12-04).
  const teacherLabel = specs.find((x) => x.key === "finance_aml.gnn")?.label ?? "IBM Multi-PNA+EU, IBM's protocol";
  for (const key of ["finance_aml.gnn_compact", "finance_aml.mlp_large"]) {
    const d = (modelsFor(usecase).find((x) => x.key === key)?.achieved as { distillation?: { teacher_probs_sha256?: string } } | undefined)?.distillation;
    const seed = ibmRec?.seeds?.find((x) => x.fit_window_probs_sha256 && x.fit_window_probs_sha256 === d?.teacher_probs_sha256)?.seed;
    taughtBy[key] = seed == null ? "distilled from a checkpoint this record does not list"
      : seed === ibmRec?.selected_seed ? `distilled from seed ${seed} of ${teacherLabel}, the one this tab runs`
      : `distilled from seed ${seed} of ${teacherLabel}; this tab runs its seed ${ibmRec?.selected_seed}, the best of five on validation`;
  }
  const teacher = t?.graphRows && t.decisionThreshold != null ? { ...t.graphRows, threshold: t.decisionThreshold } : null;
  return (
    <div>
      {specs.map((spec) => (
        <div key={spec.key} style={{ marginBottom: 14 }}>
          <ModelBlock usecase={usecase} spec={spec} />
          <IbmSampleView spec={spec} verified={!!of(spec.key)?.graphRows} />
        </div>
      ))}
      {specs.some((s) => s.key === "finance_aml.gnn") && (
        <div className="model-block">
          <strong>What the distillation keeps</strong>
          <TeacherStudentPlot teacher={teacher} teacherName="IBM Multi-PNA+EU" decrypted={decrypted} taughtBy={taughtBy} />
        </div>
      )}
      {/* Round 86 (the owner's choice of 2026-11-15): both IBM models, both protocols, by the receiver's in-degree. */}
      {specs.some((s) => s.key === "finance_aml.gnn") && (
        <div className="model-block"><DegreeF1Table /></div>
      )}
    </div>
  );
}

export function ModelPanel({ usecase, verifications, decrypted }:
  { usecase: string; verifications?: VerificationSummary[]; decrypted?: DecryptedRows }) {
  const specs = modelsFor(usecase);
  if (specs.length === 0) return null;
  const ibm = specs.filter((s) => IBM_KEYS.includes(s.key));
  const tabs: { id: string; title: string; content: () => ReactNode }[] = [
    { id: "overview", title: "Overview", content: () => <ModelOverview usecase={usecase} specs={specs} /> }];
  specs.forEach((spec) => {
    if (!IBM_KEYS.includes(spec.key)) {
      tabs.push({ id: spec.key, title: shortTitle(spec), content: () => <ModelBlock usecase={usecase} spec={spec} /> });
    } else if (spec.key === ibm[0].key) {
      tabs.push({ id: "ibm", title: "IBM Multi-PNA+EU",
                  content: () => <IbmTab usecase={usecase} specs={ibm} verifications={verifications} decrypted={decrypted} /> });
    }
  });
  // D1 v2 (Round 86, batch 45): on since 2026-12-19, the day the owner gave the authors, with its payload published.
  if (usecase === "genomics" && d1v2CardEnabled()) {
    tabs.push({ id: "d1v2", title: "3D divergence (D1 v2)", content: () => <D1v2Card /> });
  }

  return (
    <section className="card">
      <h3>Models</h3>
      {/* Scoped as `registry.py`'s opening note scopes it. The unscoped "what homomorphic
          evaluation can actually carry" is false in 2026: an edge-centric GNN (Bilgi et al.,
          arXiv:2610.18054, CKKS on one GPU), gradient-boosted forests (SilentWood, arXiv:2411.15494)
          and an 8B language model (Park et al., arXiv:2601.18511, CKKS on eight GPUs) run encrypted. */}
      <p className="muted small">
        {specs.some((s) => s.tier === "t2_industry" && s.runs_encrypted)
          ? <>The industry model here is a weighted sum, which this page&apos;s CKKS evaluation (node-seal, SEAL compiled to
            WebAssembly, single-threaded, in Web Workers in your tab) carries in full. A larger model would meet the limits of
            this operating point, not of homomorphic evaluation, which runs far larger models on servers and GPUs.</>
          : <>The industry model runs in plaintext; the encrypted model is what this page&apos;s CKKS evaluation
            (node-seal, SEAL compiled to WebAssembly, single-threaded, in Web Workers in your tab, several at once for a large batch)
            can evaluate. That is a limit of this operating point, not of homomorphic evaluation, which runs far larger models
            on servers and GPUs. Where a page has both models trained, the gap between them is measured here, not asserted.</>}
      </p>

      {/* Tabs since Round 86 (the owner's choice of 2026-11-13): five models stacked made the finance section about 2,300
          words before its first fold. Every panel stays mounted (`keepMounted`), so each model's block is still in the
          page and a Run button keeps its result when another tab is opened. */}
      <Tabs label="Models" keepMounted tabs={tabs} />

      {/* Once per use case, not once per model: this is the corpus, not any model's output. It
          answers the question a lone score cannot - whether the classes were separable at all. */}
      <RealDataScatter usecase={usecase} />
      {/* The telecom page's second corpus, the one telecom_ids.nidd is scored on: until Round 86 selecting that model still drew rows it never saw. */}
      {usecase === "telecom_ids" && <RealDataScatter usecase={usecase} overlay="telecom_nidd" />}
    </section>
  );
}
