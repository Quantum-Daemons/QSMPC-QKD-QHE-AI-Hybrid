# Pre-registration: a square network for the satellite page's encrypted forecaster

Written on 2026-11-28 as a draft for the owner's reading, on the owner's choice of that day ("Pre-register square
networks", the forecaster student among them), and committed unchanged but for this paragraph and the criteria's
heading on 2026-11-29, on the owner's choice of that day ("Freeze the four square-net drafts"), which confirms the
criteria as written. It is frozen at its SHA-256 in its script before any model below is fitted; the GPU job is asked
for separately.

## What is already known, said first

- The page encrypts `satellite_comms.student`, a ridge map from the last 8 rows of 6 channels (48 inputs) to the 6
  next values (294 parameters), fitted in closed form to the Telemanom LSTM teacher's step-1 forecasts on the
  teacher's own unlabelled training windows, its penalty chosen by MSE against the teacher on the validation months
  (`scripts/train/satellite_student_forecaster.py`; `models/metrics.json`).
- On ESA-ADB Mission1 channels 41 to 46 (CC BY 3.0 IGO), test half from 2007-01-01: event F0.5 on anomalies 0.93977
  for the student and 0.94994 for the teacher (22 against 23 of 29 events), forecast MAE 0.2761 against the teacher's
  0.3045 and persistence's 0.3514. The student already forecasts better than its teacher; one event separates them.
- Under CKKS on the page it takes about 21 s for the page's 8,640 rows (135 ciphertexts). That stretch was chosen as
  the one where this student detects the most anomalies and holds one event, so it favours the incumbent.

## The question

Does a square network close the one-event gap to the teacher without losing the student's forecast error, at a cost
the page can carry?

## The data

The ridge's: the same channels, zero-order hold, windows, standardisation, the teacher's step-1 forecasts as targets on
the teacher's unlabelled training windows, the validation months for selection, and the test half for every figure.

## The arms

- **Square:** 48 inputs, a dense layer to 16 units, $`x^2`$, a dense layer to 6 outputs; Adam at $`10^{-3}`$, batch
  4,096, mean squared error against the teacher's forecasts, at most 10 epochs over the training windows, the epoch kept
  by validation MSE against the teacher (the ridge's selection rule); seeds 1 to 5. The exported seed is the one with
  the lowest validation MSE.
- **Control:** the ridge refitted by its own recipe, which must equal the published student's weights to $`10^{-9}`$
  or the run stops.
- Thresholding unchanged for both: Telemanom's, at the teacher's floor of 0.0105 in raw units.

## The criteria

1. **Events.** The square arm's mean event F0.5 on anomalies over seeds 1 to 5, on the whole test half, is at least the
   control's.
2. **Forecast.** Its mean MAE on the test half's unlabelled windows is at most the control's plus 0.01.
3. **Fidelity under CKKS, from run to run.** The exported seed on the page's stretch (8,640 rows, unchanged), by the
   page's square module under each parameter set, in each of 30 runs with fresh keys: the largest forecast error at
   most $`10^{-3}`$ in standardised units, and no row's flag changed where the plaintext residual lies farther from the
   threshold than twice that error.
4. **Fit for the page.** In a Web Worker in headless Chrome, under the page's set, the stretch takes at most three times
   the ridge's time on the same machine in each of three runs, and the worker's memory stays at most 1.5 GB.

The page's stretch is not re-chosen: both models are shown on it, and the figures that decide are the whole test
half's. If 1 or 2 fails, the page keeps the ridge and the record says why.

## Not done here

No other window length, channel or teacher; no threshold moved; the stretch not re-selected.

## Compute

The teacher's forecasts and the square arm's training on the GPU, on the owner's approval of that job. Record
`docs/measurements/satellite-forecaster-square-student-<the run's date>.json`.
