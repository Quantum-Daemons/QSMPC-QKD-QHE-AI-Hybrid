# Pre-registration: a square network federated over 5G-NIDD's two base stations

Written on 2026-11-28 as a draft for the owner's reading, on the owner's choice of that day ("Pre-register square
networks", the 5G-NIDD federation among them), and committed unchanged but for this paragraph and the criteria's
heading on 2026-11-29, on the owner's choice of that day ("Freeze the four square-net drafts"), which confirms the
criteria as written. It is frozen at its SHA-256 in its script before any model below is fitted; the GPU job is asked
for separately.

## What is already known, said first

- The page's federation card runs a linear model (333 parameters) averaged over the two stations by pairwise-masked
  FedAvg (`references/telecom-nidd-federated-preregistration.md`, record
  `docs/measurements/telecom-nidd-federated-2026-11-26.json`): FLamby metric 0.9708 against the pooled linear student's
  0.9739 and station 1's own 0.9847, on the random split with 36 inputs, which shares capture sessions between each
  station's training and test rows (that pre-registration's own note).
- The leakage-aware re-run (`references/telecom-nidd-clean-protocols-preregistration.md`, arm 3) federated the same
  linear model under its time split P2: 0.9698 on the 30 inputs F30.
- On P2 and F30 the page's 5G-NIDD path now runs a square network trained on the pooled rows
  (`references/telecom-nidd-square-student-preregistration.md`): seeds 5 to 9 scored a test FLamby metric of 0.9905
  to 0.9919 (mean 0.9911). The repository's only federated non-linear model, the eight-client 1D-CNN, ran FedAvg in the
  clear, not masked (`references/telecom-nidd-dirichlet-preregistration.md`).
- The masked sum's ring holds magnitudes up to 1,024 at $`2^{-20}`$ resolution; a share outside it stops a run.

## The question

Does the square network, federated over the two stations by the page's pairwise-masked FedAvg on P2 and F30, come
within reach of the pooled square network and above each station's own, so that the federation card can show a
federated model of the kind the page encrypts?

## The data

As the square network's pre-registration: 5G-NIDD (CC BY 4.0), the shipped rows with the contradictory Benign copies
removed, the 30 inputs F30, protocol P2 (in each capture file and class, in file order, the first 70 percent to fit,
the next 15 to validation, the last 15 to test). A station's rows are its capture file, as the linear federation's.
Standardisation for the federated arm: the pooled mean and population deviation of the fit rows, combined from each
station's count and moments by the parallel formula, as the linear federation does; clipped at 20.

## The arms

- **Federated:** the square network's architecture unchanged (30 inputs, a dense layer to 64 units, $`x^2`$, a dense
  layer to nine outputs). 30 rounds; in each, each station runs one epoch of Adam ($`10^{-3}`$, batch 512, unweighted
  cross-entropy) on its own fit rows from the round's global weights, keeping its own Adam state from round to round;
  the aggregator averages the two stations' weights, each weighted by its share of the fit rows, from their pairwise
  masked sums (the update quantised to $`2^{-20}`$, masked under seeds agreed by X25519, summed modulo $`2^{32}`$, as
  the linear federation's). The round kept is the one with the best pooled validation macro-F1, which the aggregator
  learns from the stations' per-class true-positive, false-positive and false-negative counts summed as integers under
  the same masks. Seeds 5 to 9; the exported seed is the one with the best pooled validation FLamby metric.
- **Each station alone:** the same network and recipe on that station's own fit rows, standardised by its own, 30
  epochs, the epoch kept by its own validation macro-F1, seeds 5 to 9.
- **Pooled:** the page's square network and its record's seeds 5 to 9, not refitted.

## The criteria

1. **Close to pooling.** The federated arm's mean test FLamby metric over seeds 5 to 9 is at least the pooled arm's
   mean minus 0.005.
2. **Better than either station alone.** It is above each station-alone arm's mean test FLamby metric.
3. **The masks hold.** In every round of every seed the masked sums equal the plain sums (to $`2^{-20}`$ for the weights,
   exactly for the counts), and no share leaves the ring's range.
4. **Fidelity under CKKS, from run to run.** The exported seed on the 2,048 flows the page ships, by the page's square
   module, under each parameter set, in each of 30 runs with fresh keys: the largest logit error at most $`10^{-3}`$,
   and no decision changed on a flow whose two largest plaintext logits differ by more than twice it.
5. **Fit for the page.** The page's replay of the last round (fresh X25519 keys, the masked sum recomputed and compared
   bit for bit) passes in node; in a Web Worker in headless Chrome the 2,048 flows take at most 30 s in each of three
   runs under the page's set.

If 1, 2 or 3 fails, the card keeps the linear federation and the record says why; if 4 or 5 fails under one set
only, that set is not offered.

## Not done here

No hyperparameter is tuned; no input is added; the random split is not used for export; the rounds and epochs are
fixed above, not chosen on validation beyond the round kept.

## Compute

The GPU for the 15 trainings, on the owner's approval of that job; the masking on the CPU. Record
`docs/measurements/telecom-nidd-federated-square-<the run's date>.json`.
