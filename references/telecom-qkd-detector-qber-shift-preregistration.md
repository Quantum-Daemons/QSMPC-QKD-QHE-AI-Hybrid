# Pre-registration: the shipped QKD-attack detector when only its QBER input moves to honest commercial levels

Written and committed on 2026-12-10 on the owner's choice of that day (batch 41, item P2: CPU only, pre-registered
and frozen). Frozen at its SHA-256 in `scripts/qkd_detector_qber_shift_check.py` before either shipped model scores a
row whose QBER has been moved. Nothing on the pages changes because of this check; a note for the telecom page and the
models' cards is proposed to the owner only after the result.

## What is known, said first

- The detector. The telecom page's QKD-attack detector is two shipped models over seven inputs (`qber_mean`,
  `qber_std`, `sift_ratio`, `multiphoton_rate`, `timing_jitter`, `dark_count_rate`, `click_asymmetry`) and eight
  classes (normal and seven attacks):
  - `telecom_ids.qml`: a 200-tree random forest, published as ONNX. The graph used here is the local copy whose
    SHA-256 matches the pin in `models/hub_file_hashes.json` (`505c91b8...`).
  - `telecom_ids.student`: a multinomial logistic regression distilled from it, which the page runs under CKKS. Its
    ONNX graph matches its pin (`416fb842...`).
- Both were trained on this project's synthetic generator (`src/qsh/qml_ids/attacks.py`). Its signatures are this
  project's own design. The normal class draws `qber_mean` around 0.015 with spread 0.004; the attack classes draw it
  around 0.135 (intercept-resend), 0.030 (photon-number splitting), 0.022 (Trojan horse), 0.005 (detector blinding),
  0.028 (wavelength Trojan), 0.018 (RNG manipulation, spread 0.030) and 0.090 (combined).
- The honest levels. P1 of this batch (`telecom-qkd-honest-false-alarms-preregistration.md`, record
  `docs/measurements/irelandqci-honest-false-alarms.json`) holds per-setting medians of honest QBER for Toshiba LE
  research and Toshiba MU. A private research note of the same day quotes five pooled medians from the same record:
  ClavisXGR 0.0083, Toshiba LE production 0.0219, Toshiba LE research perturbation baseline 0.0211, Clavis3 0.0266,
  Toshiba MU at 50 km 0.0457. These had been read before this file was written.
- Not known before freezing: how either shipped model responds to any QBER level other than the generator's own. The
  script was run before freezing only at that level (0.015, no shift), to check that it reproduces the models' published
  behaviour on their own generator. There the forest read 399 and the student 400 of the 400 honest rows as normal,
  their macro F1 was 0.9847 and 0.9819, and the student's `weights.json` agreed with its graph on every row.
- This check cannot run the detector on real telemetry. The record holds QBER, the key rate and the attenuator setting,
  and none of the detector's other six inputs. So it keeps those six as the generator draws them for normal traffic
  and moves only `qber_mean`.

## The question

When only the detector's QBER input moves from the generator's normal level to the honest QBER that commercial QKD
systems show, do the shipped models still read honest operation as normal?

## Levels, fixed here

Decision levels: six honest operating levels, each the median QBER over the rows with a positive key rate of one file
of the IrelandQCI record (Zenodo 21792844, CC BY 4.0; each file's MD5 checked against the record), computed by the
script:

| Level | System and condition | File |
|---|---|---|
| L1 | Toshiba LE production, full attenuation sweep | `characterisation_toshiba_production_full_sweep.csv` |
| L2 | IDQ Clavis3 (COW protocol), full sweep | `characterisation_clavis3_full_sweep.csv` |
| L3 | IDQ ClavisXGR (COW protocol), full sweep | `characterisation_clavisxgr_full_sweep.csv` |
| L4 | Toshiba LE research, fixed attenuation baseline | `characterisation_perturbation_baseline.csv` |
| L5 | Toshiba MU, no added fibre, no classical light | `baseline_no_signal_no_added_fibre_full_sweep.csv` |
| L6 | Toshiba MU, 50 km of added fibre, no classical light | `baseline_no_signal_50km_added_fibre_full_sweep.csv` |

A pooled median over a sweep depends on which attenuations were swept, so it is a typical level, not a property of the
system. The record calls each system's error rate QBER, and the COW systems' figure is reported as given.

Descriptive levels, reported and deciding nothing:

- the per-setting medians of P1's three calibration conditions, read from P1's committed record;
- a grid from 0 to 0.06 in steps of 0.0025.

## Rows and models, fixed here

- Honest rows: `generate(n_per_class=400, seed=20261210)` from `src/qsh/qml_ids/attacks.py`, with the normal class's
  `qber_mean` centre set to the level $`L`$ and its spread left at 0.004. The generator draws the normal class first, so
  at every level the 400 honest rows keep the same six other inputs and the same draws, and only `qber_mean` moves:
  each value is the draw at 0.015 plus $`L - 0.015`$, clipped to the generator's range.
- All-class shift: the same call with every class's `qber_mean` centre moved by $`\Delta = L - 0.015`$, giving 3,200
  rows.
- Models: the two ONNX graphs above, through onnxruntime on the CPU. A row is read as normal when the predicted label
  is class 0. The student's `weights.json` is also applied directly, and its agreement with its ONNX graph is
  recorded.

## Measures and decisions, fixed here

- M1, honest rows read as normal. For each model and level: the fraction of the 400 honest rows predicted normal, with
  its two-sided 95% Clopper-Pearson interval, and the counts of each predicted class.
- M2, all-class shift. For each model and decision level: macro F1 over the eight classes on the 3,200 rows, beside
  the same model's macro F1 with no shift.
- M3, a monitor calibrated on the operator's own honest rows, as a control. At each decision level, a QBER monitor in
  P1's form (median and MAD of `qber_mean`, alarm above the 99th percentile of its calibration residuals) is calibrated
  on 200 of the honest rows and tested on the other 200. Its false-alarm rate is reported with its interval, and so is
  the fraction of each shifted attack class it flags. The split is the first 200 rows of a permutation by
  `numpy.random.default_rng(20261210)`.

Decision, per model and decision level: the model "reads honest operation at this level as an attack" when the fraction
of honest rows it predicts normal is below 0.5 and the upper bound of its 95% interval is below 0.5.

Claims, each reported as found:

- H1: at one or more of the six decision levels, the shipped random forest reads honest operation as an attack.
- H1s: the same for the student.

Both claims are reported whichever way they come out. M2 and M3 decide nothing.

## What is recorded

`docs/measurements/telecom-qkd-detector-qber-shift.json`: the six levels with their files and row counts, the
graphs' SHA-256, every M1, M2 and M3 figure for every level, the student's agreement with its graph, the generator
seed, and this file's SHA-256.

## What will not be claimed

- That the detector was tested on real QKD telemetry. Only its QBER input was moved to levels measured on real systems;
  its other six inputs are synthetic.
- That real attacks would be detected or missed. Every attack row is this project's own synthetic signature.
- That the control monitor detects attacks in practice. It sees only `qber_mean` on synthetic rows.
- That a system's pooled median is its operating QBER. It depends on the sweep.
