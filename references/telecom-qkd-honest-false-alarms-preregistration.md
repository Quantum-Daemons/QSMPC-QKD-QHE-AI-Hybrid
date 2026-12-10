# Pre-registration: false alarms of a QBER monitor on honest commercial QKD measurements when the operating condition shifts

Written and committed on 2026-12-10 on the owner's choice of that day (batch 41, item P1: CPU only, pre-registered
and frozen). Frozen at its SHA-256 in `scripts/qkd_honest_false_alarm_check.py` before any QBER or key-rate value of
the record below is read by this project. Nothing on the pages changes because of this check; a card for the telecom
page is proposed to the owner only after the result.

## What is known, said first

- The record: *QKD Network Characterisation and Coexistence Datasets with Standardised Performance Metrics and
  Experimental Methods*, IrelandQCI project, CONNECT Centre, Trinity College Dublin. Zenodo 21792844, published
  2026-08-04, CC BY 4.0. Fetched on 2026-11-25 with every file's MD5 checked against the record (the provenance file
  sits beside the data and is not committed).
- Every row is an honest measurement. The record's README and methodology describe attenuation sweeps, injected
  classical light and attenuation transients, and no attack. So every alarm of a monitor on these rows is a false
  alarm, and this check can say nothing about detecting attacks.
- Read before this was written:
  - the record's README, data dictionary and methodology;
  - each CSV's header, its row count, its set of attenuator (VOA) settings and the number of rows at each setting
    (the structure listed below);
  - five pooled medians of QBER that a private research note of the same day quotes from this record (rows with a
    positive key rate, whole sweeps): ClavisXGR 0.0083, Toshiba LE production 0.0219, Toshiba LE research
    perturbation baseline 0.0211, Clavis3 0.0266, Toshiba MU at 50 km 0.0457.
- Not read: any other QBER or key-rate value, any value at a single setting, any spread, and the record's own
  statistics files (`*_stats.json`, `csv_summary_stats.json`, `characterisation_summary_stats.json`).
- The telecom page's QKD attack detector (a random forest and its students over seven synthetic inputs,
  `src/qsh/qml_ids/attacks.py`) cannot be run on these rows. The record holds QBER, the secure key rate and the VOA
  setting, and none of the detector's other six inputs; filling them in would make its verdict meaningless. So this
  check tests a monitor built from the record's own rows. A separate check (P2, with its own pre-registration) moves
  only the detector's QBER input.
- The idea under test is Q-TRACE's, as a private research note reads it: on a decoy BB84 count model and on circuits
  run on superconducting hardware (not optics), a baseline taken under other conditions alarmed on honest runs, and
  matching the baseline's conditions removed the alarms.

## The question

Does a monitor of QBER, calibrated on honest rows of one operating condition, raise false alarms beyond its nominal
rate on honest rows of another condition of the same system? Where it does, does recalibrating on the other
condition's own rows bring the rate back to nominal?

## Data, fixed here

Family A, perturbation (Toshiba LE research, no added fibre), settings 9, 12 and 15 dB:

- calibration condition: `characterisation_perturbation_baseline.csv`, 315 rows, 105 at each setting;
- seven shifted conditions, 312 rows each and 104 at each setting: `1s_settling`, `2s_settling`, `5s_settling`,
  `20s_settling`, `continuous`, `continuous_noisy` and `random`. The methodology says perturbations of random
  amplitude (0.1 to 5.5 dB) were applied through the VOA with these settling times; each file records the three
  nominal settings.

Family B0, coexistence (Toshiba MU, no added fibre), settings 10, 15, 20, 25, 27, 28, 29 and 30 dB:

- calibration condition: `baseline_no_signal_no_added_fibre_full_sweep.csv`, 471 rows;
- four shifted conditions, classical light injected at 3, 7, 9 and 12 dBm
  (`roadm_<p>dbm_injected_signal_no_added_fibre_full_sweep.csv`: 400, 354, 319 and 566 rows).

Family B50, coexistence (Toshiba MU, 50 km of added fibre), settings 0, 2, 4, 6, 8, 9, 10 and 12 dB:

- calibration condition: `baseline_no_signal_50km_added_fibre_full_sweep.csv`, 372 rows;
- four shifted conditions as above at 50 km (354, 348, 357 and 352 rows).

Not used:

- `characterisation_toshiba_research_3runs.csv`, which has one row per setting in each run, so no per-setting
  reference can be formed;
- the other characterisation sweeps, each a single condition of another system.

The script checks each file's MD5 against the record's checksums before reading it, and stops on a mismatch.

## The monitor, fixed here

For a calibration set $`C`$, a setting $`v`$ and a row's QBER $`q`$:

- the reference is $`m_v`$, the median of $`q`$ over the rows of $`C`$ at $`v`$;
- the scale is $`s_v = 1.4826\,\mathrm{MAD}_v`$, where $`\mathrm{MAD}_v`$ is the median of $`|q - m_v|`$ over the
  same rows;
- a setting with fewer than 10 rows of $`C`$ has no reference: rows at it are not tested and are counted as "no
  reference";
- if $`s_v = 0`$, it is replaced by $`1.4826`$ times the median of $`|q - m_{v(r)}|`$ over all rows $`r`$ of $`C`$ at
  settings with a reference; if that is also zero, by the smallest positive difference between two distinct QBER
  values in $`C`$. The record states how often each replacement was used;
- a row's residual is $`z = (q - m_v)/s_v`$;
- the threshold $`\tau`$ is the $`\lceil 0.99\,n \rceil`$-th smallest residual of the $`n`$ rows of $`C`$ at settings
  with a reference, so that at most 1% of those rows lie above it;
- a row raises an alarm when $`z > \tau`$. Only a rise of QBER alarms.

The record does not say that its rows are in time order, so no sequential test (CUSUM and the like) is run.

## Splits and the key filter, fixed here

- Each file is split once. A generator `numpy.random.default_rng(20261210)` is made for the file; its settings are
  taken in ascending order, and for each the generator permutes that setting's rows (in file order). The first
  $`\lfloor n_v/2 \rfloor`$ of the permutation, for $`n_v`$ rows at the setting, form the calibration half; the rest
  form the held-out half.
- Primary analysis: only rows with a positive secure key rate, both in calibration and in test. These are the rows
  where the system itself reports a key, where an alarm would stop a working link. The split is made before this
  filter, so the primary and secondary analyses use the same halves.
- Secondary analysis: all rows.
- Every test also reports its zero-key rows and how many of them alarm.

## Tests and decisions, fixed here

The nominal false-alarm rate is $`\alpha = 0.01`$ per row: the threshold puts at most 1% of the calibration rows above
it. A threshold read from a few hundred calibration rows is itself uncertain, so a monitor's rate on fresh rows of its
own condition can differ from 1% with no shift at all. That was found before this file was frozen, by running the
script on synthetic rows. A condition drawn from the calibration distribution itself (11 alarms in 312 rows, against
1 in 159 on the held-out half) was judged "beyond nominal" by a first draft that compared each rate with 1% directly.
So each shifted condition is judged against the same monitor's rate on the held-out rows of its own condition, with
exact tests.

Each test reports $`k/n`$, $`k`$ alarms among $`n`$ tested rows, with its two-sided 95% Clopper-Pearson interval.
Decisions are made at level $`0.05/15`$ per test, for the 15 shifted conditions.

For each family (A, B0, B50):

- T0: the held-out half of the calibration condition, tested with the monitor calibrated on its calibration half.
  It is the reference rate and is reported with its interval.
- T1: each shifted condition, all its rows, tested with the same monitor. The condition "raises false alarms beyond
  the monitor's own rate" when Fisher's exact test, one-sided, finds its rate above T0's: $`p < 0.05/15`$.
- T2: each shifted condition's held-out half, tested with two monitors: the calibration condition's, and one
  recalibrated on the shifted condition's own calibration half. Only rows at settings with a reference in both
  monitors are tested. The condition is "restored" when both of these hold:
  - the recalibrated monitor alarms on fewer of these rows than the calibration condition's monitor, by the exact
    one-sided McNemar test (a binomial test on the rows where exactly one of the two alarms): $`p < 0.05/15`$;
  - Fisher's exact test, one-sided, does not find the recalibrated monitor's rate above T0's: $`p \ge 0.05/15`$.

A test with no tested rows is "not testable".

Claims, each reported as found:

- H1: in at least one family, at least one shifted condition raises false alarms beyond the monitor's own rate (T1).
- H2: every condition that does so in T1 is restored in T2. If such a condition is not testable in T2, H2 is "not
  decided".

If H1 fails, the finding is that these shifts do not move this monitor beyond its own rate. That is reported and not
tuned around. Only the primary analysis decides H1 and H2; the secondary analysis is reported beside it. The test
reports, beside each decision, whether each rate's 95% interval contains $`\alpha`$; this decides nothing.

## What is recorded

`docs/measurements/irelandqci-honest-false-alarms.json`, with:

- for each family and test: the condition, the rows per setting, $`n`$, $`k`$, the rate, its interval, the p-values,
  the zero-key rows and their alarms, the threshold $`\tau`$, the per-setting references and scales, and the
  replacements used;
- the record's DOI and licence, and this file's SHA-256.

## What will not be claimed

- That any attack was detected, or that this monitor detects attacks. The record has no attack data.
- That the shipped telecom detector was tested on real data. It cannot be (see above).
- That these false-alarm rates hold for other systems, other fibre, or rows taken in time order.
- That anything was "validated on real hardware". This is a re-analysis of another group's published honest
  measurements.
- Any false-alarm rate below 1% per row. A few hundred rows per test cannot resolve one.
