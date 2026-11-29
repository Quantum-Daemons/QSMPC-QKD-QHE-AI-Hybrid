# Pre-registration: a square network for the medical page's WDBC model

Written on 2026-11-28 as a draft for the owner's reading, on the owner's choice of that day ("Pre-register square
networks", the medical WDBC model among them), and committed unchanged but for this paragraph and the criteria's
heading on 2026-11-29, on the owner's choice of that day ("Freeze the four square-net drafts"), which confirms the
criteria as written. It is frozen at its SHA-256 in its script before any model below is fitted.

## What is already known, said first

- The medical page encrypts a logistic regression bundled with its sample (`web/public/data/medical/breast_cancer_sample.json`,
  built by `build_medical` in `scripts/data/build_federated_samples.py`): 8 of WDBC's 30 columns (UCI 17, CC BY 4.0),
  z-scored on rows 0 to 397 in scikit-learn's order, `LogisticRegression(class_weight="balanced")` with scikit-learn's
  defaults, fitted on the true labels with no validation part and no choice of its penalty.
- On held-out rows 398 to 568 (171 rows, 39 malignant) it scores accuracy 0.9532, 8 errors; the majority rate is
  0.7719. One row is 0.0058 of accuracy, and at most 8 errors are left to gain. No record or pre-registration exists
  for it.
- The page's one-row step already carries the square hook finance uses, and its explanation bars would move from
  exact linear SHAP to `quadraticShap`. The medical QCNN reads the same rows but is trained on another split, so its
  figures do not transfer.

## The question

Does a square network make fewer held-out errors than the logistic regression on the same eight inputs?

## The data

The page's: the 8 columns, standardised by rows 0 to 397's moments. A validation part is carved before any fit, for
both arms: rows 318 to 397, the last 20 percent of the fitting rows in their order; the arms are fitted on rows 0 to
317, choose on the validation part, and are then refitted on rows 0 to 397 at their choices. Rows 398 to 568 are used
only for the figures below.

## The arms

- **Control:** the logistic regression with `class_weight="balanced"`, its inverse penalty C chosen from
  {0.01, 0.1, 1, 10, 100} by validation log loss (ties to the larger penalty).
- **Square:** 8 inputs, a dense layer to h units, $`x^2`$, a dense layer to 2 outputs, h from {4, 8} by validation log
  loss; Adam at $`10^{-2}`$ on all fitting rows at once, class-weighted cross-entropy (balanced, as the control), at most
  500 epochs, the epoch kept by validation log loss; seeds 1 to 5, refitted on rows 0 to 397 for the kept epoch count.

## The criteria

1. **Errors.** The square arm's median held-out errors over seeds 1 to 5 are fewer than the control's.
2. **Ranking.** Its mean held-out AUC is at least the control's.
3. **Fidelity under CKKS, from run to run.** The exported seed (the lowest validation log loss) on all 171 held-out
   rows, by the page's square module under each parameter set, in each of 30 runs with fresh keys: the largest logit
   error at most $`10^{-3}`$, and no decision changed where the plaintext margin exceeds twice it.

With 8 errors to gain on 171 rows, criterion 1 is expected to be hard to meet, and is said so here before any figure.
If 1 or 2 fails, the page keeps the logistic regression and the record says why; the control's refit is recorded
either way, since the shipped model has no record.

## Not done here

No input beyond the 8; no other split; no threshold moved.

## Compute

CPU, seconds. Record `docs/measurements/medical-wdbc-square-network-<the run's date>.json`.
