---
license: cdla-sharing-1.0
library_name: onnx
pipeline_tag: tabular-classification
tags:
  - quantum-safe
  - privacy-preserving
  - finance-aml
  - onnx
  - onnxruntime-web
---

# CKKS-linear fraud student

logistic regression distilled from the gradient-boosting teacher

Part of [QSMPC-QKD-QHE-AI-Hybrid](https://github.com/Quantum-Daemons/QSMPC-QKD-QHE-AI-Hybrid),
a quantum-safe orchestration demo.
This is an **encrypted-tier** model for the `finance_aml` use case: a
distilled student small enough to evaluate under CKKS. Whether the public demo
encrypts THIS model differs by use case; the notes below say what actually runs.
It is not the plaintext teacher, and its numbers should be read against that
teacher rather than against the published literature. Its agreement with the
teacher was measured offline, in plaintext.

## Measured performance

| metric | value |
|---|---|
| `agreement` | 0.996803 |
| `disagreement_on_positives` | 0.244722 |
| `metric_delta` | 0.307281 |
| `metric_delta_pp` | 30.7281 |
| `n_eval` | 1523504 |
| `student_metric` | 0.308775 |
| `student_params` | 115 |
| `teacher_metric` | 0.616056 |
| `teacher_params` | 123956 |

## Published baselines this is measured against

- **Target metric**: minority-class F1 (laundering)
- **Baseline to beat**: 0.6323 - GFP+XGBoost, IBM AMLworld HI-Small, NeurIPS 2023 D&B (63.23 +/- 0.17). Same metric and corpus, different protocol: that figure uses a 60/20/20 split by transaction order and IBM's Graph Feature Preprocessor updated over the test window in batches of 128 transactions, where the GFP paper reports 64.77 +/- 0.47 at the batches of 2,048 this project's features use (Blanusa et al., arXiv:2402.08593, Table 4); this project tests on the last 30 percent of transactions (fit 56, validation 14) with its own graph features, whose structural block is fitted on the training window.
- **Published ceiling**: 0.789 - ExSTraQt, Table 2 of 'Extracting Money Laundering Transactions from Quasi-Temporal Graph Representation' (Tariq and Hassani, ACM SAC '26, doi:10.1145/3748522.3779790), as read in arXiv:2604.02899v1 (2026-04-03): 78.90 +/- 0.23 on HI-Small under GFP's split (60/20/20 by transaction time) over five seeds, and 80.89 +/- 0.32 under FraudGT's, with its features generated in batch (offline) mode over the data. The ceiling since 2026-12-04. The previous ceiling, TCEE-PNA with Pair-PNA and Nbr-Attn (Table 2 of Savvidi, Bilgi, Atasu and van Deursen, 'Leveraging Time-Series Foundation Models for Financial Crime Detection', ACM ICAIF '26, arXiv:2610.29667v1), has 77.88 +/- 1.34 on its own 64/19/17 split with frozen Chronos-2 embeddings, where its Multi-GNN row scores 49.28; before it, MEGA's Table 16 (TMLR 08/2026, arXiv:2412.00241v3) has Multi-FraudGT at 75.81 +/- 0.75 on Small HI. A different protocol from this project's in each case.

## Calibration map

The demo page reads this model's score \\(q\\) as a risk through this map before it compares it with a threshold probability, as its decision curve does. Fitted on the validation split and scored on the held-out test split.

$$p = \frac{1}{1 + \exp\!\big(a\,\operatorname{logit}\big(\operatorname{clip}(q,\ \varepsilon,\ 1-\varepsilon)\big) + b\big)}$$

$$\operatorname{logit}(q) = \log\frac{q}{1-q},\qquad \varepsilon = 10^{-12}$$

Here \\(q\\) is the student's P(laundering), \\(q = \sigma(w^\top z + c)\\), where \\(w^\top z + c\\) is the decision logit the page's encrypted path decrypted until 2026-11-25, \\(z\\) the z-scored features and \\(c\\) the student's intercept (`b` in its weights file). The tuned threshold is folded into \\(c\\), so the operating point is \\(q = 0.5\\), a logit of 0.

| quantity | value |
|---|---|
| `a` | -0.8987138518434814 |
| `b` | 2.451842975513334 |
| fitted on | 710969 validation rows, 801 positive |
| scored on | 1523504 test rows, 2321 positive |
| Brier score, raw to calibrated | 0.00367774 to 0.00138016 |
| log-loss, raw to calibrated | 0.01594755 to 0.00620012 |
| CORP miscalibration (MCB), raw to calibrated | 0.0023748 to 0.00007722 |
| base-rate Brier score (CORP UNC) | 0.00152114 |

Brier skill against the base rate, \\(1 - \mathrm{BS}/\mathrm{UNC}\\), is 0.0927.

Raw is the student's own probability, sigmoid of the decision logit. The folded threshold puts 0.5 at the operating point, so it is not a risk.

Why Platt and not isotonic: Measured on this student's windows, not carried from the teacher. Isotonic's Brier 0.00134853 is below Platt's 0.00138016 and its log-loss 0.00654373 is above 0.00620012; lower is better on both. Platt is kept as a choice, not as the better score: it is strictly monotone, so the curve ranks rows as the student does (AUPRC 0.18400147 against the raw 0.18400147, with 8 test rows tied at the logit clip; isotonic's 0.15919617 comes from the test window's scores tied at 140 values, 1,217,115 of them exactly zero), and it is the teacher's method, so the page's decision curves differ by the model and not by the map. scripts/measure_decision_curve.py records the student's window curve under both maps.

## Training data

- **Dataset**: IBM AMLworld HI-Small
- **Licence**: CDLA-Sharing-1.0
- **Source**: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml (licence read 2026-08-03)
- **Attribution (CDLA-Sharing-1.0)**: Altman et al., 'Realistic Synthetic Financial Transactions for Anti-Money Laundering Models', NeurIPS 2023 Datasets and Benchmarks. Data: IBM Transactions for Anti-Money Laundering (AML), CDLA-Sharing-1.0.

5M transactions, 515K accounts, ~1 laundering transaction in 981. NeurIPS 2023 D&B. SYNTHETIC: IBM generates it with a multi-agent virtual-world model and states 'Everything is synthetic'; the paper is titled 'Realistic Synthetic Financial Transactions for AML Models'. Chosen for its calibration to real transaction statistics and its CDLA-Sharing terms, not because it is real data. No real laundering-labelled corpus under a permissive licence was found (2026-11-22): Elliptic and Elliptic2 are CC BY-NC-ND 4.0, and the one real bank set found is GPL-3.0 with differentially private PCA features (arXiv:2507.08835). THE TEST WINDOW RUNS PAST THE DATA: HI-Small holds ten days, September 1-10, 2022 (IBM's dataset card), and the last 30 percent of its transactions in time order run to September 18. The 1,108 rows dated September 11-18 are there, the dataset's creator explains, so that laundering patterns begun earlier can complete; 655 of them are laundering, 28.2% of the test window's 2,321 positives. Without them the window's rate is 0.109 percent rather than 0.152, the teacher's minority-class F1 0.5499 rather than 0.6161 and its AUPRC 0.5408 rather than 0.6428, and the CKKS student's F1 0.2083 rather than 0.3088. The published 60/20/20 split's test set carries the same 1,108 rows (docs/measurements/finance-test-window-tail-2026-11-11.json). A rule with no learning in it, flagging every transfer dated after September 10, has minority-class F1 0.382 on this window (655 of its 1,108 flags are laundering); Relvas and Bernardo (arXiv:2611.18914v1, 2026-11-13) report 0.482 for the same rule on Multi-GNN's day split, whose test starts on day 8.

## Notes and limitations

Encrypted on the public page until 2026-11-25: its private-inference figure scored this 115-parameter AMLworld student under CKKS on the 8,192 test-window rows of the gradient-boosting teacher's sample (256 ciphertexts, 32 rows each), against the same model in plaintext. Since then the two page paths that encrypted it run the AMLworld square network instead (references/finance-square-student-page-preregistration.md): the figure on those rows, and the one-row CKKS step, its MPC argmax, the reported class and the SHAP bars on one of them, where until then the four-feature linear model bundled with the PaySim sample ran (log amount, a TRANSFER or CASH_OUT flag, a night-hour flag and a first-seen-payee flag; no feature built from PaySim's balance columns). This student stays published, and the page re-scores it in plaintext with the other published models; the full deployment's finance pipeline encrypts its own PaySim-trained surrogate over those four. Its agreement with the teacher (`agreement`) is measured offline, at training time, in plaintext; each browser run measures `encrypted_agreement`, CKKS against plaintext for the model it encrypts.

## Honest scope

This model is published as part of a research proof of concept, not as a production system.
Numbers above are what this repository measured on the split described, with the code in
`scripts/train/`. Where a figure is carried from the literature rather than measured here,
it is labelled as such.
