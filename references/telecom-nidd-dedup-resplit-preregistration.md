# Pre-registration: the 5G-NIDD square network and its linear control, retrained after removing copies before the split

Written on 2026-12-06 for the owner's reading (the owner's choice of 2026-12-06 after C9: "re-split after removing copies", the GPU included). On
the owner's choice of 2026-12-06 (freeze both as drafted), it is committed, and then frozen at its SHA-256 in the
script that runs it, `scripts/train/telecom_nidd_dedup_resplit.py`, before anything below is computed.

## What is already known, said first

C9 (`docs/measurements/telecom-nidd-copies-2026-12-06.json`): on P2 and F30, 68.4 percent of the test flows have an
exact same-label copy among the fit flows, in 45,221 distinct test vectors, nearly all in the three scan classes,
UDPFlood and Benign; without them the square network's FLamby metric is 0.9330 (0.9909 on all) and the linear
student's 0.8427 (0.9632). The margins below were chosen with these numbers known. C9 scored the shipped models on a
subset; this asks what the same recipes reach when no flow can be both learnt and tested, as *Prior Shift in Disguise*
(arXiv:2612.00810, section 4.1) does for three other datasets: duplicates removed before the split.

## The data

5G-NIDD (CC BY 4.0) as the loader gives it, on F30. Before any split, in the loader's row order:

1. keep the first row of each (F30 vector, label) pair and drop its later copies;
2. then drop every row whose F30 vector occurs under more than one label.

The counts removed at each step, per class, are reported. Then P2 on what remains: in each (capture file, class) group
in file order, the first 70 percent to fit, the next 15 to validation, the last 15 to test. Before anything is
trained, the script checks that no (vector, label) pair of the test part occurs in the fit or validation part.

## The arms

- **Square:** the recipe of `references/telecom-nidd-square-student-preregistration.md`, unchanged (30 inputs, a dense
  layer to 64 units, the square, a dense layer to nine outputs; Adam at $`10^{-3}`$, batch 512, unweighted
  cross-entropy, 30 epochs, the epoch kept by validation macro-F1), standardised and clipped as there, on seeds 5 to 9,
  on the GPU.
- **Control:** the linear student's procedure (`student_arm` in `scripts/train/telecom_nidd_clean_protocols.py`), on the
  same parts, under the default BLAS threading, with the thread count recorded.

## What is reported, whatever the outcome

Rows removed by each step, overall and per class; the parts' sizes and class counts; per seed, the test and validation
FLamby metric, macro-F1 and each class's F1 and support; the control's the same; any class whose test support is below
30, named, its F1 marked as not interpretable; and, for comparison only, C9's copy-free figures beside them.

## The criteria

1. **Same reading:** the square arm's mean test FLamby metric over seeds 5 to 9 is at least the control's plus 0.010.
2. **No collapse:** every seed's test macro-F1 is at least 0.80, and no class present in the test part with a support of
   30 or more has an F1 of 0.

## What follows

- The page's model is not replaced by this check: the shipped network stays, and whether a network trained on the
  deduplicated split should replace it is a separate question (its CKKS fidelity and browser time would need their own
  pre-registration).
- Whatever the outcome, on the owner's approval the caption under the 5G-NIDD figure adds the deduplicated split's
  figures beside C9's sentence, with the share of rows removed.
- If criterion 1 fails, the caption's comparison of the square network with the linear student is narrowed to what the
  figures support, on the owner's approval.

## Limits, said first

- Exact copies only; near-copies remain and can still cross the split.
- Removing copies changes the class balance sharply (most UDPFlood and scan flows are copies), so the deduplicated
  figures describe a different mixture of traffic; per-class F1 and supports are reported for that reason.
- One capture of one test network; the NetsLab result of 2026-11-27 already shows the models do not transfer.
