---
license: cdla-sharing-1.0
pipeline_tag: tabular-classification
tags:
  - quantum-safe
  - privacy-preserving
  - finance-aml
---

# Compact transaction GNN, under CKKS and garbled circuits

Message passing on a fixed tree: 2 endpoints and 4 neighbour slots per direction at each, a shared per-slot map with no bias and a sum per direction, a second layer per endpoint, beside the 114-feature MLP channel; 608 ReLUs

Part of [QSMPC-QKD-QHE-AI-Hybrid](https://github.com/Quantum-Daemons/QSMPC-QKD-QHE-AI-Hybrid),
a quantum-safe orchestration demo.
This is the **graph model** the `finance_aml` page runs under encryption: message passing on a fixed, public tree of 16 neighbouring edges
per transaction, its linear maps under CKKS and its 608 ReLUs and argmax in garbled circuits, beside an MLP channel over the same 114 inputs as the
page's gradient-boosting teacher. Trained with class weights towards 0.7 times the label plus 0.3 times the probability IBM's
Multi-PNA+EU (seed 1, its BatchNorm statistics recomputed on the fit window) gives the transaction on the same
windows (generalised distillation, Lopez-Paz et al., ICLR 2016; the weight chosen on validation); PNA's neighbourhoods include later
transactions of the training window, which reach this model only through its training targets. Its neighbours and features see transactions up to
the end of their batch of 2,048. The endpoint scaling and seed were chosen on the validation window, and the project's models/metrics.json carries every seed's figure.
`weights.json` also carries 16 held-out rows with their neighbourhoods for checks, and `eval_sample.json` the same rows in the layout
of the other models' evaluation samples, with their split and the logits to reproduce, both under the data's licence.

## Measured performance

| metric | value |
|---|---|
| `accuracy` | 0.999014 |
| `auprc` | 0.668699 |
| `auprc_baseline` | 0.00152346 |
| `auroc` | 0.989631 |
| `batch_reach_minutes` | 17 |
| `batch_window` | 2048 |
| `max_of_seeds_minority_f1` | 0.658602 |
| `median_of_seeds_minority_f1` | 0.651029 |
| `min_of_seeds_minority_f1` | 0.64177 |
| `minority_class_f1` | 0.658481 |
| `n_features` | 114 |
| `n_parameters` | 34962 |
| `n_slots_per_direction` | 4 |
| `n_test` | 1523504 |
| `n_train` | 2843872 |
| `n_val` | 710969 |
| `precision` | 0.697159 |
| `recall` | 0.623869 |
| `relu_count` | 608 |
| `seed` | 0 |
| `threshold_on_validation` | 0.932849 |
| `wall_clock_s` | 262.9 |

## Published baselines this is measured against

- **Target metric**: minority-class F1 (laundering)
- **Baseline to beat**: 0.6816 - Multi-PNA+EU on AML Small HI: 68.16 +/- 2.65 minority-class F1, five runs (Egressy et al., 'Provably Powerful Graph Neural Networks for Directed Multigraphs', AAAI 2024, arXiv:2306.11586, Table 2), the architecture this model is distilled from, run here from IBM's code on this project's windows over five seeds (finance_aml.gnn, scripts/train/ibm_multignn/). Different setting: this model reads a capped neighbourhood of 16 edges per transaction, where Multi-PNA+EU reads a sample of the whole test-window graph. GFP+XGBoost's 63.23 is the gradient booster's baseline, not a graph model's.
- **Published ceiling**: 0.789 - ExSTraQt, Table 2 of 'Extracting Money Laundering Transactions from Quasi-Temporal Graph Representation' (Tariq and Hassani, ACM SAC '26, doi:10.1145/3748522.3779790), as read in arXiv:2604.02899v1 (2026-04-03): 78.90 +/- 0.23 on HI-Small under GFP's split (60/20/20 by transaction time) over five seeds, and 80.89 +/- 0.32 under FraudGT's, with its features generated in batch (offline) mode over the data. The ceiling since 2026-12-04. The previous ceiling, TCEE-PNA with Pair-PNA and Nbr-Attn (Table 2 of Savvidi, Bilgi, Atasu and van Deursen, 'Leveraging Time-Series Foundation Models for Financial Crime Detection', ACM ICAIF '26, arXiv:2610.29667v1), has 77.88 +/- 1.34 on its own 64/19/17 split with frozen Chronos-2 embeddings, where its Multi-GNN row scores 49.28; before it, MEGA's Table 16 (TMLR 08/2026, arXiv:2412.00241v3) has Multi-FraudGT at 75.81 +/- 0.75 on Small HI. A different protocol from this project's in each case.
- **Companion metric shown alongside**: `auprc` - reported together because the aggregate figure can look healthy while the class that matters is not.

## Calibration map

The demo page reads no score through this map: it shows this model's logits and its decision, and where it prints a probability, that is the logit's uncalibrated sigmoid against the operating threshold, not a risk. The map states what the score would mean as a risk, for a reader who needs one. Fitted on the validation split and scored on the held-out test split.

$$p = \frac{1}{1 + \exp\!\big(a\,\operatorname{logit}\big(\operatorname{clip}(q,\ \varepsilon,\ 1-\varepsilon)\big) + b\big)}$$

$$\operatorname{logit}(q) = \log\frac{q}{1-q},\qquad \varepsilon = 10^{-12}$$

Here \\(q\\) is the GNN's P(laundering), \\(q = \sigma(z_1 - z_0)\\), the softmax of its two logits \\(z_0, z_1\\). The tuned threshold is folded into the last layer's bias, so the operating point is \\(q = 0.5\\).

| quantity | value |
|---|---|
| `a` | -2.0734007532756435 |
| `b` | 0.7289620159205462 |
| fitted on | 710969 validation rows, 801 positive |
| scored on | 1523504 test rows, 2321 positive |
| Brier score, raw to calibrated | 0.00181364 to 0.00079092 |
| log-loss, raw to calibrated | 0.01270609 to 0.00392862 |
| CORP miscalibration (MCB), raw to calibrated | 0.00107541 to 0.00005269 |
| base-rate Brier score (CORP UNC) | 0.00152114 |

Brier skill against the base rate, \\(1 - \mathrm{BS}/\mathrm{UNC}\\), is 0.4800.

Raw is the GNN's own softmax probability. The folded threshold puts 0.5 at the operating point and the class weights of its training raise it, so it is not a risk.

Why Platt and not isotonic: Measured on this GNN's windows, not carried from the gradient-boosting teacher's record. Isotonic's Brier 0.00078309 is below Platt's 0.00079092 and its log-loss 0.00395845 is above 0.00392862; lower is better on both. Platt is kept as a choice, not as the better score: it is strictly monotone, so the curve ranks rows as the GNN does (AUPRC 0.66869868 against the raw 0.66869868, no row tied at the logit clip; isotonic's 0.64867001 comes from the test window's scores tied at 181 values, 1,300,859 of them exactly zero), and it is the method of the teacher's and the student's records, so the finance records that carry a Platt map differ by the model and not by the map.

## Training data

- **Dataset**: IBM AMLworld HI-Small
- **Licence**: CDLA-Sharing-1.0
- **Source**: https://www.kaggle.com/datasets/ealtman2019/ibm-transactions-for-anti-money-laundering-aml (licence read 2026-08-03)
- **Attribution (CDLA-Sharing-1.0)**: Altman et al., 'Realistic Synthetic Financial Transactions for Anti-Money Laundering Models', NeurIPS 2023 Datasets and Benchmarks. Data: IBM Transactions for Anti-Money Laundering (AML), CDLA-Sharing-1.0.

5M transactions, 515K accounts, ~1 laundering transaction in 981. NeurIPS 2023 D&B. SYNTHETIC: IBM generates it with a multi-agent virtual-world model and states 'Everything is synthetic'; the paper is titled 'Realistic Synthetic Financial Transactions for AML Models'. Chosen for its calibration to real transaction statistics and its CDLA-Sharing terms, not because it is real data. No real laundering-labelled corpus under a permissive licence was found (2026-11-22): Elliptic and Elliptic2 are CC BY-NC-ND 4.0, and the one real bank set found is GPL-3.0 with differentially private PCA features (arXiv:2507.08835). THE TEST WINDOW RUNS PAST THE DATA: HI-Small holds ten days, September 1-10, 2022 (IBM's dataset card), and the last 30 percent of its transactions in time order run to September 18. The 1,108 rows dated September 11-18 are there, the dataset's creator explains, so that laundering patterns begun earlier can complete; 655 of them are laundering, 28.2% of the test window's 2,321 positives. Without them the window's rate is 0.109 percent rather than 0.152, the teacher's minority-class F1 0.5499 rather than 0.6161 and its AUPRC 0.5408 rather than 0.6428, and the CKKS student's F1 0.2083 rather than 0.3088. The published 60/20/20 split's test set carries the same 1,108 rows (docs/measurements/finance-test-window-tail-2026-11-11.json). A rule with no learning in it, flagging every transfer dated after September 10, has minority-class F1 0.382 on this window (655 of its 1,108 flags are laundering); Relvas and Bernardo (arXiv:2611.18914v1, 2026-11-13) report 0.482 for the same rule on Multi-GNN's day split, whose test starts on day 8.

## Notes and limitations

The finance page's graph model under encryption. Trained on the same windows as the published MLP, with the shape, learning rate, endpoint scaling and seed chosen on validation, and distilled from IBM's Multi-PNA+EU run on those windows, seed 1 with its BatchNorm statistics recomputed on the fit window (the target 0.7 times the label plus 0.3 times its probability, the weight chosen on validation; `scripts/train/ibm_multignn/` reproduces the teacher). Its neighbours and features see transactions up to the end of their batch of 2,048. It reads 16 edges per transaction, where the official Multi-GNN models read a sample of the whole graph IBM's loader builds for testing, every edge of the corpus, so the two are different settings. Its teacher's family is IBM's Multi-PNA+EU (finance_aml.gnn), which the finance page's IBM Multi-GNN tab runs and draws this model against.

## Honest scope

This model is published as part of a research proof of concept, not as a production system.
Numbers above are what this repository measured on the split described, with the code in
`scripts/train/`. Where a figure is carried from the literature rather than measured here,
it is labelled as such.
