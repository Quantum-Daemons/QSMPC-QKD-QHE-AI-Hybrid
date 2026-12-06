# Pre-registration: do the Hub's 5G-NIDD models' test rows repeat their training rows, and do their figures hold?

Written on 2026-12-06 for the owner's reading (the owner's choice of 2026-12-06 after C9: "count copies for the Hub models"). On
the owner's choice of 2026-12-06 (freeze both as drafted), it is committed, and then frozen at its SHA-256 in the
script that runs it, `scripts/train/telecom_nidd_hub_copies.py`, before anything below is computed.

## What is already known, said first

- C9 (`docs/measurements/telecom-nidd-copies-2026-12-06.json`): on the page's time split P2 and the 30 inputs F30, 68.4
  percent of the test flows have an exact same-label copy among the fit flows, and the square network's FLamby metric
  falls from 0.9909 to 0.9330 without them.
- The gradient-boosted classifier's own training script (`scripts/train/telecom_nidd.py`, since 2026-11-09) already
  records, in `models/metrics.json` under `telecom_ids.nidd.test_rows_unseen_in_training`, that 64.4 percent of its test
  rows have an input vector also present in its training rows (vector only, any label), and that its macro-F1 on the
  rest is 0.9812 against 0.9972 on all. That figure is not on the model's card.

So the margins below were chosen with these numbers known.

## The question

For each 5G-NIDD model published on the Hub, both fitted on the random split P0 (75/25 stratified at seed 42, then a
stratified 10 percent of the training part at seed 0, `scripts/train/nidd_protocols.py`):

1. What share of its test rows has an exact copy, with the same label, among the rows it was fitted on (definition A),
   and among its fit or validation rows (definition B), on the inputs that model reads?
2. Do its published figures hold on the test rows without such a copy?

Nothing is trained, refitted or re-selected; each model is read at its Hub pin as `models/metrics.json` records it.

## The models and their inputs

- `telecom_ids.nidd`, the gradient-boosted classifier: its 46 inputs; its figure is macro-F1 over the test split.
- `telecom_ids.nidd_federated`, the detector federated across the two base stations: its 36 inputs; its figure is
  FLamby's metric (each station's macro-F1 over its classes present, then the mean) over the union of the stations'
  test rows, which is P0's test split.

Each model's all-test figure, recomputed here from its pinned weights on its test split, must equal its record in
`models/metrics.json` to six decimals, or nothing further is reported for it. A copy is defined on the model's raw
inputs as the loader gives them (float32, -0.0 taken as +0.0) and its label.

## What is reported, whatever the outcome

For each model and each definition: the number and share of test rows with a copy, overall and per class (and per
station for the federated model); the number of distinct input vectors among the test rows and among those with a
copy; the model's figure, macro-F1 and each class's F1 and support on all test rows and on the copy-free rows; the
difference, with a 95 percent bootstrap interval for the copy-free figure (2,000 resamples, seed 0); and any class whose
copy-free support is below 30, named, its F1 marked as not interpretable. For the gradient-boosted classifier, the
vector-only count of 2026-11-09 is recomputed beside the same-label one, so the two definitions can be compared.

## The criterion

For each model separately: its figure on the copy-free test rows (definition A) is at least its all-test figure minus
0.01, and its copy-free macro-F1 is at least 0.90.

## What follows

- Holds: the figure stands; the record and a dated sentence on the model's Hub card give the share of copies and the
  copy-free figure, the card's text shown to the owner first and published on the owner's approval (README only).
- Fails: the model's Hub card (README only) and, if the page states the figure, the page add the copy-free figure beside
  the all-test one with the share of copies, on the owner's approval. The model is not changed here.

## Limits, said first

- An exact copy is the narrowest reading of a repeat; near-copies are not counted.
- A random split puts copies on both sides by construction when traffic repeats; the question is how much the published
  figures depend on them, not whether the split was wrong.
- The figures say nothing about another network's traffic (the NetsLab result of 2026-11-27).
