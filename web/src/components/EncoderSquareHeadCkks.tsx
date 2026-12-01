// A client encoder with an encrypted head on the medical page (Round 86, batch 19; the owner's choice of 2026-11-30).
// R1b of references/medical-encoder-head-second-preregistration.md: the page's choice by that rule. The encoder, fitted
// to the teacher's pooled features, runs in the clear in this tab on the visitor's own image; only its 128 latents are
// encrypted, and the square head runs on the ciphertexts under CKKS (lib/clientFHESquareTabular.ts, in a Web Worker).
// The graph, the head's weights and the 156 official test images are the model's pinned Hub files, each checked against
// the SHA-256 recorded for its revision.
import { useState } from "react";
import { modelsFor } from "../lib/config";
import { runSquareTabularOffThread } from "../lib/clientFHESquareTabular";
import type { SquareTabWeights } from "../lib/squareTabularMath";
import { type ModelInputFile, openPinnedGraph, publishedSampleOf, publishedWeightsOf } from "../lib/onnxInference";
import StageBadge from "./StageBadge";
import { EncryptedAgreementChart, type EncryptedAgreementPlot } from "./VerificationChart";

const KEY = "medical_fl.encoder_square_head";
/** The pre-registered limit on a decrypted logit's distance from the plaintext one. */
const LIMIT = 1e-3;
const MALIGNANT = 0;
const SIZE = 28;

type HeadWeights = SquareTabWeights & {
  encoder: { file: string; output: string; latent: number; input: { shape: number[]; preprocessing: string[] } };
  n_parameters: { encoder: number; head: number };
};
type Sample = ModelInputFile & { judging_set?: number[]; split?: string; licence?: string; licence_url?: string;
                                 attribution?: string; modifications?: string };
type Scope = "judging" | "eight" | "all";
interface Outcome {
  set: string; rows: number[]; encoderMs: number; graphBytes: number; latentWidth: number;
  logits: Float64Array; plain: Float64Array; maxAbsError: number; decisionsDiffer: number;
  totalMs: number; keyMs: number; ranIn: string;
}

/** AUROC by midranks, the normal-or-benign class (1) as the positive one, as the record scores it. */
export function aurocMidrank(labels: number[], scores: number[]): number {
  const idx = scores.map((s, i) => [s, i] as const).sort((a, b) => a[0] - b[0]);
  const ranks = new Array<number>(scores.length);
  for (let i = 0; i < idx.length;) {
    let j = i;
    while (j < idx.length && idx[j][0] === idx[i][0]) j++;
    for (let k = i; k < j; k++) ranks[idx[k][1]] = (i + j - 1) / 2 + 1;
    i = j;
  }
  const pos = labels.map((l, i) => (l === 1 ? i : -1)).filter((i) => i >= 0);
  const m = pos.length, n = labels.length - m;
  if (!m || !n) return NaN;
  const sum = pos.reduce((s, i) => s + ranks[i], 0);
  return (sum - (m * (m + 1)) / 2) / (m * n);
}

function rowsFor(scope: Scope, labels: number[], judging: number[]): number[] {
  if (scope === "all") return labels.map((_, i) => i);
  if (scope === "judging") return [...judging];
  const pick = (cls: number) => judging.filter((i) => labels[i] === cls).slice(0, 4);
  return [...pick(MALIGNANT), ...pick(1 - MALIGNANT)].sort((a, b) => a - b);
}

function setLabel(name: string, p: { N: number; coeff_mod_bits: number[]; scale_bits: number }): string {
  const total = p.coeff_mod_bits.reduce((a, b) => a + b, 0);
  return `${name}: N = ${p.N.toLocaleString("en-US")}, ${p.coeff_mod_bits.join("+")} bits (${total}), scale 2^${p.scale_bits}`;
}

export default function EncoderSquareHeadCkks() {
  const spec = modelsFor("medical_fl").find((m) => m.key === KEY);
  const [file, setFile] = useState<Sample | null>(null);
  const [weights, setWeights] = useState<HeadWeights | null>(null);
  const [set, setSet] = useState("A2");
  const [scope, setScope] = useState<Scope>("judging");
  const [busy, setBusy] = useState<string | null>(null);
  const [failed, setFailed] = useState<string | null>(null);
  const [outcome, setOutcome] = useState<Outcome | null>(null);
  if (!spec?.hf_revision) return null;
  const labels = (file?.labels ?? []) as number[];
  const judging = file?.judging_set ?? [];

  const load = async () => {
    setBusy("Fetching the 156 test images and the head's weights..."); setFailed(null);
    try {
      const [got, bytes] = await Promise.all([publishedSampleOf(spec), publishedWeightsOf(spec)]);
      if (got.kind !== "ok") throw new Error(got.kind === "absent" ? "the model's repository has no evaluation sample at its pinned revision" : got.reason);
      const w = JSON.parse(new TextDecoder().decode(bytes)) as HeadWeights;
      if (!w.ckks || !Object.keys(w.ckks).length) throw new Error("the published head lists no CKKS parameter set");
      if (!w.encoder?.file) throw new Error("the published head names no encoder graph");
      const f = got.file as Sample;
      if (!f.judging_set?.length) throw new Error("the published sample names no judging set");
      setFile(f); setWeights(w); setSet(Object.keys(w.ckks).sort()[0]);
    } catch (e) { setFailed((e as Error)?.message ?? String(e)); }
    finally { setBusy(null); }
  };

  const run = async () => {
    if (!file || !weights) return;
    setFailed(null); setOutcome(null);
    const rows = rowsFor(scope, labels, judging);
    try {
      setBusy(`Opening the encoder graph (${weights.encoder.file}) from the Hub...`);
      const graph = await openPinnedGraph(spec, weights.encoder.file);
      const input = new Float32Array(rows.length * SIZE * SIZE);
      rows.forEach((r, k) => input.set(file.samples[r] as number[], k * SIZE * SIZE));
      setBusy(`Encoding ${rows.length} images in the clear in this tab...`);
      const { Tensor } = await import("onnxruntime-web/wasm");
      const t0 = performance.now();
      const out = await graph.session.run({ [graph.session.inputNames[0]]: new Tensor("float32", input, [rows.length, 1, SIZE, SIZE]) });
      const lat = out[graph.session.outputNames[0]].data as Float32Array;
      const encoderMs = performance.now() - t0;
      const width = lat.length / rows.length;
      if (width !== weights.n_in) throw new Error(`the encoder gives ${width} values an image, the head reads ${weights.n_in}`);
      const latentRows = rows.map((_, k) => Array.from(lat.subarray(k * width, (k + 1) * width)));
      setBusy(`Building the keys for ${set}, then the head on ${rows.length} encrypted latents...`);
      const b = await runSquareTabularOffThread(weights, latentRows, set,
        (done, total) => setBusy(`Block ${done} of ${total} under CKKS...`));
      setOutcome({ set, rows, encoderMs, graphBytes: graph.bytes, latentWidth: width, logits: b.logits, plain: b.plain,
                   maxAbsError: b.maxAbsError, decisionsDiffer: b.decisionsDiffer, totalMs: b.totalMs, keyMs: b.keyMs,
                   ranIn: b.ranIn });
    } catch (e) { setFailed((e as Error)?.message ?? String(e)); }
    finally { setBusy(null); }
  };

  const o = outcome;
  const margin = (a: Float64Array, k: number) => a[2 * k + 1] - a[2 * k];
  const rowLabels = o ? o.rows.map((i) => labels[i]) : [];
  const encScores = o ? o.rows.map((_, k) => margin(o.logits, k)) : [];
  const plainScores = o ? o.rows.map((_, k) => margin(o.plain, k)) : [];
  const decided = (s: number) => (s > 0 ? 1 : 0);
  const acc = (scores: number[]) => (o ? scores.filter((s, k) => decided(s) === rowLabels[k]).length / scores.length : NaN);
  const meta = (file ?? {}) as Sample;
  const plot: EncryptedAgreementPlot | null = o && file ? {
    kind: "encrypted-agreement",
    points: o.rows.map((i, k) => ({
      enc: encScores[k], plain: plainScores[k], agree: decided(encScores[k]) === decided(plainScores[k]),
      label: labels[i], encCls: decided(encScores[k]), plainCls: decided(plainScores[k]),
    })),
    rows: o.rows.length, classes: 2, maxAbsError: o.maxAbsError,
    heldOut: true, split: meta.split, corpus: "MedMNIST v2 BreastMNIST",
    modelKey: KEY, modelLabel: spec.label,
    licence: { name: meta.licence ?? "", url: meta.licence_url ?? null,
               attribution: meta.attribution ?? "", modifications: meta.modifications ?? "" },
    fheMs: o.totalMs,
    workNote: `The encoder ran in the clear on ${o.rows.length} images in ${o.encoderMs.toFixed(0)} ms; the head ran on their `
      + `encrypted latents in ${(o.totalMs / 1000).toFixed(1)} s with the keys, in ${o.ranIn}.`,
    arithmeticNote: "Only the head is encrypted: a dense layer, a square and a dense layer on the 128 latents, three "
      + "levels of rescaling and one ciphertext multiplication with relinearisation; the encoder's six convolutions run "
      + "in the clear on the visitor's own image.",
    scoreKind: "logit", classNames: weights?.classes,
    accuracy: { encrypted: acc(encScores), plaintext: acc(plainScores),
                majority: o.rows.length ? Math.max(rowLabels.filter((l) => l === 0).length, rowLabels.filter((l) => l === 1).length) / o.rows.length : NaN },
  } : null;
  const bothClasses = o ? new Set(rowLabels).size === 2 : false;

  return (
    <div className="card" id="encoder-square-head" style={{ marginTop: 14 }}>
      <h3>A client encoder with an encrypted head: teacher-guided <StageBadge kind="notional" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        This model ({KEY}) splits the work. A small CNN encoder (1.2 M parameters) runs in the clear in this tab on the
        visitor&apos;s own image, the way a client would on its device; only its 128 latents are encrypted, and the square
        head (dense, square, dense) runs on the ciphertexts under CKKS, so the evaluator never sees the image or its
        latents. The encoder is teacher-guided: it was fitted to the pooled features of this page&apos;s ResNet-18 on
        unlabelled breast ultrasound, and the head was trained on the teacher&apos;s soft labels, so it carries the
        teacher&apos;s representation in a smaller network rather than an independent method. Its weights are public, so a
        client can also reach the same decision in the clear. Both parties run in this tab, so the separation is notional.
      </p>
      <p className="small">
        Pre-registered and judged on the 104 test images without a near-duplicate among the training and validation
        images: test AUC 0.9091 over five seeds, against 0.8393 for the refitted fully encrypted square student above and
        0.9134 for the teacher; the exported seed scores 0.9171 there and 0.9229 on all 156.
      </p>
      <p className="small">
        On two other sites, pre-registered and judged on whole images: on 935 images of BUS-BRA&apos;s patients outside
        the unlabelled pool (the encoder had seen other patients&apos; images from that site, without labels), AUC 0.633
        against 0.578 for the square student above, a one-sided paired DeLong test surviving Holm&apos;s correction over
        the two sites (p = 0.0024); on BrEaST-Lesions-USG&apos;s 256 images, a site it never saw, 0.514 against 0.629, not
        better. Its BreastMNIST accuracy does not carry to a site it never saw. Under CKKS the head stayed within 3.0e-6
        (A2) and 8.2e-8 (B) of the clear on both sites, with no decision changed.
      </p>
      {!file || !weights ? (
        <button className="btn" onClick={load} disabled={busy != null}>
          {busy ?? "Load the 156 test images and the head (1.4 MB from the model's Hub repository; the 4.7 MB encoder on Run)"}
        </button>
      ) : (
        <>
          <fieldset className="small" style={{ border: 0, padding: 0, margin: "4px 0 8px" }}>
            <legend className="muted">Parameter set</legend>
            {Object.entries(weights.ckks).sort(([a], [b]) => a.localeCompare(b)).map(([name, p]) => (
              <label key={name} style={{ display: "block", minHeight: 24 }}>
                <input type="radio" name="encoder-head-set" checked={set === name} disabled={busy != null}
                  onChange={() => { setSet(name); setOutcome(null); }} /> {setLabel(name, p)}
              </label>
            ))}
          </fieldset>
          <fieldset className="small" style={{ border: 0, padding: 0, margin: "0 0 8px" }}>
            <legend className="muted">Images</legend>
            {([["judging", `the ${judging.length} without a near-duplicate (the judging set)`],
               ["eight", "8 of them, four of each class"],
               ["all", `all ${labels.length}`]] as [Scope, string][]).map(([s, text]) => (
              <label key={s} style={{ display: "inline-block", minHeight: 24, marginRight: 14 }}>
                <input type="radio" name="encoder-head-scope" checked={scope === s} disabled={busy != null}
                  onChange={() => { setScope(s); setOutcome(null); }} /> {text}
              </label>
            ))}
          </fieldset>
          <button className="btn" onClick={run} disabled={busy != null}>{busy ?? `Encode and run the head under ${set}`}</button>
          {failed ? <p className="small" style={{ color: "var(--danger)" }}>It did not run: {failed}</p> : null}
          {o ? (
            <>
              <table className="facts-table small" style={{ marginTop: 8 }}>
                <tbody>
                  <tr><th scope="row">Parameter set</th><td>{setLabel(o.set, weights.ckks[o.set])}</td></tr>
                  <tr><th scope="row">Images</th><td>{o.rows.length} of the official test split ({rowLabels.filter((l) => l === MALIGNANT).length} malignant, {rowLabels.filter((l) => l !== MALIGNANT).length} normal or benign)</td></tr>
                  <tr><th scope="row">Encoder, in the clear</th><td>{(o.graphBytes / 1e6).toFixed(1)} MB graph, {o.latentWidth} latents an image, {o.encoderMs.toFixed(0)} ms for the {o.rows.length} images</td></tr>
                  <tr><th scope="row">Largest |decrypted - plaintext| logit</th><td>{o.maxAbsError.toExponential(2)} against the pre-registered {LIMIT.toExponential(0)}: <b>{o.maxAbsError <= LIMIT ? "within" : "OVER"}</b></td></tr>
                  <tr><th scope="row">Decisions unchanged by encryption</th><td>{o.rows.length - o.decisionsDiffer} of {o.rows.length}</td></tr>
                  <tr><th scope="row">AUC on these images</th><td>{bothClasses ? `${aurocMidrank(rowLabels, encScores).toFixed(4)} decrypted, ${aurocMidrank(rowLabels, plainScores).toFixed(4)} in the clear` : "needs both classes"}</td></tr>
                  <tr><th scope="row">Accuracy on these images</th><td>{acc(encScores).toFixed(4)} decrypted, {acc(plainScores).toFixed(4)} in the clear (the head&apos;s argmax)</td></tr>
                  <tr><th scope="row">Head under CKKS</th><td>{(o.totalMs / 1000).toFixed(1)} s from the keys to the last decryption ({(o.keyMs / 1000).toFixed(1)} s of key generation), in {o.ranIn}</td></tr>
                </tbody>
              </table>
              {plot ? <EncryptedAgreementChart plot={plot} /> : null}
            </>
          ) : null}
          <p className="muted small" style={{ marginTop: 8 }}>
            The pre-registration judged four encoders; the two label-free ones stayed near the square student (SimCLR
            0.8425, its distillation 0.8373), and the same encoder with the teacher&apos;s own classifier as a linear head
            also passed (0.9043) but has the lower validation AUC, so the page shows this one by the rule. Records:{" "}
            <code>docs/measurements/medical-encoder-head-second-2026-11-30.json</code>; pre-registration:{" "}
            <code>references/medical-encoder-head-second-preregistration.md</code>; the two other sites:{" "}
            <code>docs/measurements/medical-r1b-external-sites-2026-11-30.json</code> and{" "}
            <code>references/medical-r1b-external-sites-preregistration.md</code>. MedMNIST v2 BreastMNIST (Yang et al.,
            Scientific Data 2023); for research and demonstration only, not for clinical use.
          </p>
        </>
      )}
    </div>
  );
}
