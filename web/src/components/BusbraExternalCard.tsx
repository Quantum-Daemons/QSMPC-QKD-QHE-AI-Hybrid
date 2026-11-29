// The published BreastMNIST models on BUS-BRA, an external site (Round 86, batches 12 and 13; the owner's choice of
// 2026-11-28 to show it). Pre-registered in references/medical-busbra-external-test-preregistration.md and run offline by
// scripts/check_busbra_external.py; scripts/export_outside_data_cards.py writes the file this reads, and every figure
// below is read from it. Nothing renders until it loads.
import { useEffect, useState } from "react";
import CardExport from "./CardExport";
import StageBadge from "./StageBadge";

interface Model {
  key: string; label: string; breastmnist_auc: number; busbra_auc: number; busbra_auc_ci95: [number, number];
  breast_auc: number; breast_auc_ci95: [number, number];
  busbra_auprc: number; busbra_accuracy: number; malignant_detected: number; per_device_auc: Record<string, number>;
}
interface Busbra {
  preregistration: string; record: string; images: number; patients: number; malignant: number;
  devices: Record<string, number>; models: Model[];
  second_site: { name: string; images: number; patients: number; malignant: number; preregistration: string; record: string;
    ckks_largest_logit_error: number; ckks_decisions_changed: number; attribution: string };
  crop_retraining: { preregistration: string; record: string; students: Record<string, {
    busbra_crops_auc_mean: number; breast_crops_auc_mean: number; breastmnist_whole_frames_auc_mean: number;
    published_busbra_crops_auc: number; published_breast_crops_auc: number; criteria_held: boolean }> };
  ckks: { student_largest_logit_error: number; student_decisions_changed: number;
    square_student: Record<string, { largest_logit_error: number; decisions_changed: number }> };
  attribution: string;
}

const f2 = (v: number) => v.toFixed(2);
const f3 = (v: number) => v.toFixed(3);

export default function BusbraExternalCard() {
  const [d, setD] = useState<Busbra | null>(null);
  useEffect(() => {
    let live = true;
    fetch(`${import.meta.env.BASE_URL}data/medical/busbra_external.json`)
      .then((r) => (r.ok ? r.json() : null))
      .then((j: Busbra | null) => { if (live && j?.models) setD(j); })
      .catch(() => undefined);
    return () => { live = false; };
  }, []);
  if (!d) return null;
  const aucs = d.models.map((m) => m.busbra_auc), inside = d.models.map((m) => m.breastmnist_auc);
  const second = d.models.map((m) => m.breast_auc), s2 = d.second_site;
  const cr = d.crop_retraining, st = cr.students["medical_fl.student"], sq2 = cr.students["medical_fl.square_student"];
  const devices = Object.keys(d.devices).length;
  const sq = d.ckks.square_student;
  return (
    <div className="card" id="medical-busbra" style={{ marginTop: 14 }}>
      <h3>The BreastMNIST models on another site: BUS-BRA <StageBadge kind="offline" /></h3>
      <p className="small" style={{ marginTop: 4 }}>
        Every BreastMNIST figure on this page is measured on BreastMNIST&apos;s own test split, which comes from one site. The
        published models were scored, unchanged, on BUS-BRA: {d.images.toLocaleString("en-US")} breast ultrasound images of{" "}
        {d.patients.toLocaleString("en-US")} patients from Brazil, biopsy-proven, from {devices} devices, each image resized
        whole to 28 x 28 by cubic spline as MedMNIST v2 states its method. Their malignant-class AUC falls from{" "}
        {f2(Math.min(...inside))}-{f2(Math.max(...inside))} to {f2(Math.min(...aucs))}-{f2(Math.max(...aucs))}.
        BUS-BRA&apos;s images are framed differently from BUSI&apos;s, so the fall is not the site&apos;s alone. No model was retrained,
        recalibrated or thresholded on it. On a second site, {s2.name} ({s2.patients} patients from Poland, labels confirmed by
        biopsy or follow-up), they score {f2(Math.min(...second))}-{f2(Math.max(...second))}; cropping each image to its
        lesion, or adapting the inputs&apos; or the ResNets&apos; batch-normalisation statistics to the site without its labels,
        lifts none of them beyond its interval.
      </p>
      <div style={{ overflowX: "auto" }}>
        <table className="table small">
          <thead><tr><th>Model</th><th>AUC, BreastMNIST test</th><th>AUC, BUS-BRA (95% by patient)</th><th>Accuracy, BUS-BRA</th>
            <th>Malignant found</th><th>AUC, {s2.name} (95%)</th></tr></thead>
          <tbody>
            {d.models.map((m) => (
              <tr key={m.key}>
                <td>{m.label}</td><td>{f3(m.breastmnist_auc)}</td>
                <td><b>{f3(m.busbra_auc)}</b> ({f3(m.busbra_auc_ci95[0])}-{f3(m.busbra_auc_ci95[1])})</td>
                <td>{f3(m.busbra_accuracy)}</td><td>{m.malignant_detected} of {d.malignant}</td>
                <td>{f3(m.breast_auc)} ({f3(m.breast_auc_ci95[0])}-{f3(m.breast_auc_ci95[1])})</td>
              </tr>
            ))}
          </tbody>
        </table>
      </div>
      <p className="small" style={{ marginTop: 6 }}>
        Under CKKS the students still decide every BUS-BRA image as their plaintext networks do: the CKKS student&apos;s largest
        logit error is {d.ckks.student_largest_logit_error.toExponential(1)} with {d.ckks.student_decisions_changed} decisions
        changed, and the square student&apos;s is{" "}
        {Object.entries(sq).map(([s, v], i) => <span key={s}>{i ? " and " : ""}{v.largest_logit_error.toExponential(1)} under {s}</span>)}{" "}
        with no decision changed; on {s2.name} the largest is {s2.ckks_largest_logit_error.toExponential(1)}, with{" "}
        {s2.ckks_decisions_changed} decisions changed. Pre-registered (<code>{d.preregistration}</code>,{" "}
        <code>{s2.preregistration}</code>); records <code>{d.record}</code>, <code>{s2.record}</code>.
      </p>
      <p className="small" style={{ marginTop: 6 }}>
        Retrained on BUSI&apos;s lesion crops instead of BreastMNIST&apos;s whole frames (pre-registered,{" "}
        <code>{cr.preregistration}</code>; five seeds each), the CKKS student and the square student score{" "}
        {f2(st.busbra_crops_auc_mean)} and {f2(sq2.busbra_crops_auc_mean)} on BUS-BRA&apos;s lesion crops and{" "}
        {f2(st.breast_crops_auc_mean)} and {f2(sq2.breast_crops_auc_mean)} on {s2.name}&apos;s, where the published students
        score {f2(st.published_busbra_crops_auc)} and {f2(sq2.published_busbra_crops_auc)}, and{" "}
        {f2(st.published_breast_crops_auc)} and {f2(sq2.published_breast_crops_auc)}. On whole frames they fall to{" "}
        {f2(st.breastmnist_whole_frames_auc_mean)} and {f2(sq2.breastmnist_whole_frames_auc_mean)}, so this page keeps its
        whole-frame students. BUSI&apos;s authors publish no licence. Record <code>{cr.record}</code>.
      </p>
      <p className="muted small" style={{ marginTop: 6 }}>Data: {d.attribution}. {s2.attribution}.</p>
      <CardExport name="medical_fl-busbra-external" label="the BUS-BRA figures" rows={d.models.map((m) => ({
        model: m.label, auc_breastmnist_test: m.breastmnist_auc, auc_busbra: m.busbra_auc,
        auc_busbra_low: m.busbra_auc_ci95[0], auc_busbra_high: m.busbra_auc_ci95[1], accuracy_busbra: m.busbra_accuracy,
        malignant_found: m.malignant_detected, auc_breast_lesions_usg: m.breast_auc,
        auc_breast_lesions_usg_low: m.breast_auc_ci95[0], auc_breast_lesions_usg_high: m.breast_auc_ci95[1],
      }))} json={d} />
    </div>
  );
}
