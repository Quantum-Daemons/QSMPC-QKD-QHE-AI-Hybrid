# Pre-registration: do the 5G-NIDD test flows repeat training flows, and do the figures hold without them?

Written on 2026-12-06 for the owner's reading (candidate C9 of the owner's choices of 2026-12-03: every model
improvement pre-registered first, and if a criterion is not met the page does not change). On the owner's choice of
2026-12-06 (freeze it as drafted), it is committed, and then frozen at its SHA-256 in the script that runs it,
`scripts/train/telecom_nidd_copies.py`, before any count below is computed. Nothing in this file has been computed: no
copy count, no score on any subset.

One correction was made between the draft the owner chose and this commit, before anything was computed: the draft tied
the page's square-network file to the record by its SHA-256, but the record's digest is of the training run's weights
file, which is not shipped, so the file is tied to the record by its scores instead, a check the draft already required.

## Why

*Prior Shift in Disguise* (Li and Liu, arXiv:2612.00810 v1, 2026-12-01) finds that, unless duplicates are removed,
34, 44 and 13 percent of the test flows of CSE-CIC-IDS2018, NF-UNSW-NB15-v3 and CIC-IDS2017 have an exact copy with the
same label in the training set (its section 5.1 and Table 4; a copy there is an exact match of seven raw flow features
and the label). It does not study 5G-NIDD. This project's 5G-NIDD loader removes the 281,529 contradictory Benign copies
(the same inputs under two labels) but keeps same-label copies, and the split the page's figures use (P2: in each
(capture file, class) group in file order, the first 70 percent to fit, the next 15 to validation, the last 15 to test)
can put a flow and its copy on both sides of a boundary. Flood traffic repeats itself, so copies are expected; how many,
and whether the page's figures depend on them, is not known.

## The question

1. What share of the P2 test flows has an exact copy, with the same label, among the fit flows (and among the fit or
   validation flows), on the inputs each model sees?
2. Do the shipped models' test figures hold on the test flows without such a copy?

This is a measurement of the shipped models, not a new model: nothing is trained, refitted or re-selected.

## The data and the inputs

As the shipped models: 5G-NIDD (CC BY 4.0), the loader's rows (contradictory Benign copies removed), protocol P2 as the
re-run's record gives it (the part sizes checked against `docs/measurements/telecom-nidd-clean-protocols-2026-11-27.json`
before anything is counted; if they differ, nothing runs).

A copy is defined on **F30**, the 30 raw (unscaled) inputs the square network and the linear student read under P2,
compared exactly as the loader's float32 values. The teacher is left out: the shipped teacher was fitted on the random
split P0, so some P2 test flows were among its own training rows and no subset of the P2 test part is unseen by it.

A test flow "has a copy" if some fit flow (definition A) or some fit or validation flow (definition B) has the same
input vector and the same label. A test flow whose input vector occurs in the fit part only under another label is
counted separately (it cannot exist after the loader's removal unless the conflict spans parts; it is reported, not
removed).

## The models, unchanged

- the square network the page runs (the exported seed of `docs/measurements/telecom-nidd-square-student-2026-11-28.json`,
  read from the page's own file, `web/public/data/telecom_nidd/square_network.json`; the record's digest is of the
  training run's weights file, which is not shipped, so the file is tied to the record by its scores: on all P2 test
  flows it must reproduce the record's float64 figures for the exported seed (the page's arithmetic) to six decimals,
  as item 3 below requires);
- the control of the square network's pre-registration: the linear student the batch 9 re-run fitted under P2 on
  F30 (deterministic; refitted under the re-run's default BLAS threading and checked against its record to six
  decimals before it is used, as the square student's script does).

## What is reported, whatever the outcome

For each definition (A, B):

1. the number and share of test flows with a copy, overall, per class and per station;
2. the number of distinct input vectors among the test flows, and among those with a copy;
3. for each model, on all test flows (which must reproduce its record to six decimals, or nothing further is reported)
   and on the copy-free test flows: FLamby's metric (each station's macro-F1 over the classes present, then the mean),
   macro-F1, and each class's F1 and support;
4. the difference copy-free minus all, with a 95 percent bootstrap interval for the square network's FLamby metric over
   the copy-free flows (2,000 resamples, seed 0, as the square student's record);
5. any class whose copy-free support is below 30, named, and its F1 marked as not interpretable.

## The criteria

1. **Holds:** the square network's FLamby metric on the copy-free test flows (definition A, F30) is at least its
   all-test figure minus 0.01, and its copy-free macro-F1 is at least 0.90.
2. **Same reading for the comparison:** on the copy-free flows (definition A, F30), the square network's FLamby metric is
   still at least the linear student's plus 0.010.

These margins are chosen before any count: 0.01 is the gap the square student's criterion 1 used for each seed, and 0.90
its floor.

## What follows

- If both criteria hold, the page's figures stand; the record and a dated sentence in the telecom data notes give the
  share of copies and the copy-free figures (the sentence is shown to the owner first).
- If criterion 1 fails, the telecom page's 5G-NIDD card adds the copy-free figure beside the all-test figure, with the
  share of copies, on the owner's approval; the model is not changed here.
- If criterion 2 fails, the card's sentence on the square network against the linear student is narrowed to what the
  copy-free flows support, on the owner's approval.
- In every case nothing is retrained in this check. Whether to re-split after removing copies (the paper's protocol) and
  retrain is a separate question for the owner, with its own pre-registration.

## Limits, said first

- An exact copy on the model's inputs is the narrowest reading of a repeat; near-copies (flows differing only in a
  timing field) are not counted, so the copy-free subset still holds near-repeats.
- P2 is a time split within each capture file and class; a copy in the fit part of the same file is the case that
  matters for the page's split, and copies across stations are reported but are not the page's question.
- The share of copies is a property of this capture and of the inputs chosen; it says nothing about another 5G
  network's traffic (the NetsLab result of 2026-11-27 already shows that the models do not transfer).
