# Pre-registration: a square network for the telecom page's QKD-layer student

Written on 2026-11-28 as a draft for the owner's reading, on the owner's choice of that day ("Pre-register square
networks", the QKD student among them, which the panel did not recommend), and committed unchanged but for this
paragraph and the criteria's heading on 2026-11-29, on the owner's choice of that day ("Freeze the four square-net
drafts"), which confirms the criteria as written. It is frozen at its SHA-256 in its script before any model below is
fitted.

## What is already known, said first

- `telecom_ids.student` is a multinomial logistic regression (64 parameters) on 7 synthetic QKD-layer features
  (`src/qsh/qml_ids/attacks.py`, `generate(n_per_class=300, seed=42)`: 2,400 rows, Apache-2.0), distilled from the
  probabilities of a 200-tree random forest (`telecom_ids.qml`) on the 1,800 training rows, with C = 10 set without a
  recorded choice and no validation part (`scripts/train/telecom_ids.py`).
- On the 600 test rows it scores macro-F1 0.9883 (7 errors), above its teacher's 0.9866 (8 errors); all 8 classes are
  predicted. At most 7 errors are left to gain, on synthetic data.
- The page's one-row step runs it through `hybridMlpInferenceOffThread` (`web/src/lib/clientHybridMlp.ts`), CKKS dot
  products then a garbled-circuit argmax on masked scores. That path accepts only ReLU or no hidden activation, so a
  square network needs it extended (its own CKKS context for depth three, the masked scores into the same argmax).

## The question

Does a square network distilled from the same forest decide the test rows better than the linear student, and can the
page's one-row path run it?

## The data

The student's: the 7 features standardised by the training rows' moments; the same 1,800 training and 600 test rows. A
validation part is carved before any fit, for both arms: a stratified 15 percent of the training rows
(`random_state=0`); the arms fit on the rest, choose on it, and are refitted on all 1,800 at their choices.

## The arms

- **Control:** the linear student's distillation (the forest's probabilities as targets), its C chosen from
  {0.1, 1, 10, 100} by validation log loss against the forest's probabilities (ties to the larger penalty).
- **Square:** 7 inputs, a dense layer to 16 units, $`x^2`$, a dense layer to 8 outputs; soft cross-entropy against the
  forest's probabilities, Adam at $`10^{-2}`$, at most 500 epochs, the epoch kept by validation log loss; seeds 1 to 5.

## The criteria

1. **Decisions.** The square arm's mean test macro-F1 over seeds 1 to 5 is at least the control's, and every seed
   predicts all 8 classes.
2. **Fidelity under CKKS, from run to run.** The exported seed on the 600 test rows, by the page's square module under
   each parameter set, in each of 30 runs with fresh keys: the largest logit error at most $`10^{-3}`$, and no decision
   changed where the two largest plaintext logits differ by more than twice it.
3. **The one-row path.** The extended `hybridMlpInferenceOffThread` decides each of the 600 test rows as the clear
   network does, in node with the real node-seal and Polytune.

If 1 fails, the page keeps the linear student and the record says why, and the one-row path is not extended.

## Not done here

No feature added; no new synthetic data; the forest unchanged.

## Compute

CPU, minutes. Record `docs/measurements/telecom-qkd-square-student-<the run's date>.json`.
