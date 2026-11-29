# Pre-registration: SAGE-5GC's own code on 5G-Attacks, as published and without the IP fields

Written and committed on 2026-11-29, on the owner's choices of that day (run SAGE-5GC's own code; its data files and
code at a pinned commit, in an isolated environment with its pinned packages), after the 5G-Attacks check
(`references/telecom-5g-attacks-pfcp-preregistration.md`, record `docs/measurements/telecom-5g-attacks-pfcp-2026-11-29.json`),
and frozen at its SHA-256 in the script before anything is downloaded or run.

## What is known, said first

SAGE-5GC (arXiv:2602.03596v3, accepted to ITASEC 2026; github.com/pralab/sage-5gc, MIT, commit
`792012807b56b1eb68df6b6e55a2aacfc51747f8`) reports, with RobustScaler, AUC 0.989 for HBOS, 0.952 for IForest and 0.717 for
kNN on 5G-Attacks at packet level. Its pipeline, read in its code at that commit: `reproducibility/create_datasets.py`
builds the train set from capture 1 and capture 2's unlabelled packets and the test pool from capture 2's attacks and all
of capture 3, removes TCP and ICMP, drops its listed columns and the columns constant in each set, encodes categorical
columns, and imputes missing values with an iterative imputer whose estimator is a random forest;
`reproducibility/train_models.py` splits the test pool 50/50 into validation and test (stratified, `random_state=42`),
scales with RobustScaler fitted on the train set, grid-searches each detector by validation AUC, refits it on the train
set and reports AUC, F1, precision and recall on the test half. Its column policy keeps the IP header's fields other
than addresses, and every flood, deletion, modification and PDN-fault packet carries a 28-byte IP header against 20 for
benign ones; this project's replication of its split, with its own simpler preprocessing, scored IForest 0.919, HBOS
0.832 and kNN 0.543. The iterative imputer reads every column, the IP ones included, to fill the others.

## The arms

Each with HBOS, IForest and kNN, their grids as `train_models.py` defines them (`PARAM_GRID_MODELS`), through that
script's own steps (its validation split, its `Preprocessor`, its `Detector` and `_evaluate_single_config`), imported
from its files, not copied:

- **P1, as published:** its released `data/datasets/train_dataset.csv` and `test_dataset.csv`.
- **P2, the IP fields dropped after imputation:** the same two files without any column whose name starts with `ip.`.
- **P3, the IP fields dropped before imputation:** `create_datasets.py`'s steps, run with its own functions on its
  released `data/raw_datasets/dataset_{1,2,3}_cleaned.csv`, every `ip.` column but its label `ip.opt.time_stamp` and
  `ip.proto` (which its TCP and ICMP filter reads) dropped before any step, and `ip.proto` dropped after that filter;
  then P1's steps.

The cached scaler is removed before each arm, so no arm reads another's.

## What is measured

Per arm and detector: the selected parameters, and on the test half the AUC, F1, precision and recall its script
reports, and per attack class (the label column's value) the AUC against the test half's benign packets. P1's figures
are compared with SAGE-5GC's reported ones.

## Environment

A separate virtual environment, outside the repository and this project's own environment: scikit-learn 1.7.2 (its
pin), PyOD at the latest 2.0 release available on the run's date, and pandas, NumPy, joblib, matplotlib and seaborn
(which `train_models.py` imports though its requirements omit it); Python 3.12 where its README asks for 3.11, a stated
difference. Every installed version and each downloaded file's size and SHA-256 are recorded.

## Stated before any figure

- No criterion decides anything; the page does not change.
- Expected, the size not predicted: P1 near SAGE-5GC's reported figures; P2 and P3 lower; P3 at most P2 if the
  imputer carried IP information into other columns.

## Not done here

No ensemble, no adversarial attack, no other detector, no change to SAGE-5GC's code, and none of its code is copied into
this repository.

## Compute

CPU. Script `scripts/check_sage5gc_own_code.py`; record `docs/measurements/telecom-sage5gc-own-code-<the run's date>.json`.
