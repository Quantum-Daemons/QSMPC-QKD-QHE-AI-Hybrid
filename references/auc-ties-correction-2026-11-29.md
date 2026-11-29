# Correction: five PFCP checks counted an AUC tie against the positive

Written on 2026-11-29, after the results it corrects: post hoc throughout. It edits none of the five pre-registrations
below. It records an implementation error in the AUC they all name, the fix, the re-runs and what moved.

## The error

The AUC each of these pre-registrations names is the Mann-Whitney statistic over the $`n_+`$ positive and $`n_-`$
negative scores, in which a tie counts one half, as scikit-learn's `roc_auc_score` computes it:

```math
\mathrm{AUC} = \frac{1}{n_+ n_-} \sum_{i \in P} \sum_{j \in N} \left( \mathbf{1}[s_i > s_j] + \tfrac{1}{2}\,\mathbf{1}[s_i = s_j] \right)
```

The helper the five checks share, `auc` in `scripts/check_pfcp_held_out_day.py`, ranked the scores with ordinal ranks
from a stable sort of the positives followed by the negatives. A positive tied with a negative therefore always ranked
below it, and each tied pair counted 0 instead of one half. The error is exactly

```math
\mathrm{AUC}_{\text{midrank}} - \mathrm{AUC}_{\text{ordinal}} = \frac{1}{2} \cdot \frac{\left|\{(i, j) \in P \times N : s_i = s_j\}\right|}{n_+ n_-}
```

so it lowered every AUC whose positives and negatives tie: a kNN distance of zero, a histogram's levels, a tree's
leaves. Scores that almost never tie, such as an IForest score or a logit, were barely touched. Detection rates,
false-positive rates and thresholds compare each score with the threshold directly, so the error did not reach them.
The error was found on 2026-11-29, while the CTD5G structure check's ablation was being read: there, a kNN distance of
zero ties most packets.

## The fix and the re-runs

From commit `86c86f0`, `auc` takes midranks (`scipy.stats.rankdata` with method `average`). From commit `3dfbd0b`, it
widens the scores to float64 before ranking them: SciPy 1.18's `rankdata` returns float32 ranks for float32 scores, such
as a booster's probabilities, and their sum then rounds by up to a thousandth of a pair. A first re-run under
`86c86f0` showed this, when one AUC came out $`3 \times 10^{-8}`$ below its original, which midranks cannot do.
`tests/test_r86_auc_ties_count_half.py` does three things. It holds the helper to scikit-learn on tied, continuous and
float32 scores. It holds the AUC of float32 scores to a whole or half count of pairs. It keeps ordinal ranks out of every
function in `scripts/` and `src/` that is named for an AUC or builds one from rank sums. The five checks were then re-run
one at a time on the same machine, data and environment, with nothing else changed.

`scripts/record_auc_ties_correction.py` compares each record, as committed in the tree of `86c86f0` before any re-run, with its re-run, one
figure at a time. Every figure other than an AUC or an AUC's interval is identical. Every AUC figure that moved is
listed with both values in `docs/measurements/auc-ties-correction-2026-11-29.json`.

| Check (pre-registration) | Record as re-run | AUC figures | Moved | Largest move |
|---|---|---|---|---|
| PFCP held-out day (`telecom-pfcp-held-out-day-preregistration.md`) | `telecom-pfcp-held-out-day-2026-11-29.json` (first written as `-2026-11-28`; byte for byte the same) | 84 | 0 | 0 |
| PFCP audit (`telecom-pfcp-audit-app-layer-normal-only-preregistration.md`) | `telecom-pfcp-audit-app-layer-normal-only-2026-11-29.json` (first `-2026-11-28`) | 276 | 74 | +0.022 |
| 5G-Attacks (`telecom-5g-attacks-pfcp-preregistration.md`) | `telecom-5g-attacks-pfcp-2026-11-29.json`, in place | 354 | 110 | +0.0085 |
| CTD5G (`telecom-ctd5g-pfcp-preregistration.md`) | `telecom-ctd5g-pfcp-2026-11-29.json`, in place | 472 | 369 | +0.0045 |
| CTD5G structure (`telecom-ctd5g-pfcp-structure-preregistration.md`) | `telecom-ctd5g-pfcp-structure-2026-11-29.json`, in place | 72 | 64 | +0.25 |

The two records first written on 2026-11-28 stay as committed, and the corrected records written on 2026-11-29
supersede them. The three records first written on 2026-11-29 were re-written in place; their originals are in the
tree of commit `86c86f0`, and every value that moved is in the correction record.

## What moved that the documents quote

- **PFCP held-out day:** nothing. None of its positive scores ties a negative one, and its re-run is byte for byte its
  first record. The telecom page's card shows the same figures; it now names the re-run record.
- **PFCP audit:** HBOS on the establishment day's messages rose from 0.992 to 0.995, so the normal-only range there
  reads 0.96 to 1.00, not 0.96 to 0.99. HBOS on the deletion day's messages rose from 0.012 to 0.029. The other quoted
  figures are unchanged at the precision quoted.
- **5G-Attacks:** without the IP fields on SAGE-5GC's split, IForest rose from 0.899 to 0.900 and HBOS from 0.721 to
  0.723. With them the figures are unchanged (0.919, 0.832 and 0.543). The figures the SAGE-5GC pre-registration
  quotes (`telecom-sage5gc-own-code-preregistration.md`) therefore stand.
- **CTD5G:** kNN on message structure rose from 0.995 to 0.998 to 0.996 to 0.999 on the four mixed captures, at the
  same false-positive rates.
- **CTD5G structure:** kNN on message type and flags alone (its set A) rose from 0.50 to 0.75 for every attack type.
  Its detection rate of 0.50 at a false-positive rate of 0 is unchanged. The attack packets it does not flag tie with
  benign packets, while those it flags rank above every benign packet, which a tie counted against the positive had
  hidden. Set B, which adds the message length, rose from 0.50 to 0.75 for the modification and SEID-fuzzing attacks.
  The reading of that check changes, and its findings follow the corrected figures.

## The single-feature leak screen

`_warn_single_feature_leak` in `scripts/prep_model_inputs.py` computes a one-vs-rest AUC per feature, and it ranked with
ordinal ranks too. Its ties went by the rows' order, so its error was noise rather than a bias against the positive. It
now takes midranks. Its one recorded use is telecom_ids.nidd's `single_feature_leak_check` in `models/metrics.json`,
which counts 22 of 46 features at or above 0.90 over 100,000 held-out rows drawn at random.
`scripts/check_leak_screen_ties.py` re-draws those rows and holds the ordinal ranks to the recorded list exactly. Under
midranks the same 22 features are flagged (`docs/measurements/telecom-nidd-leak-screen-ties-2026-11-29.json`). The
largest move is 0.027, on features near 0.5, which the screen's $`\max(\mathrm{AUC}, 1 - \mathrm{AUC})`$ had lifted
above 0.5. Near the threshold, nothing moved by more than 0.0003. The recorded list and its count stand.

## The 5G-Attacks check's window ranks

Its flow-level arm records each malicious window's rank among its capture's windows under each detector. The rank is
ordinal and breaks a tie by the windows' order. Many windows tie: windows with the same few packets get the same score.
A re-run on 2026-11-29 adds `rank_range_of_windows` beside `rank_of_windows`. For each window it records the best and
the worst rank its score can take among the windows that tie with it: one plus the number scored strictly higher, and
the number scored at least as high. Nothing else in the record moved. 623 of the 780 pairs of detector and malicious
window tie with at least one other window; the teacher's rank of 43 for one window in capture 2, for example, is any rank
from 43 to 50. No document quotes these ranks, and the record no longer implies a precision they do not have.

## What does not change

No pre-registration is edited. No pre-registered criterion depended on an AUC: each of the five states that none
decides anything. No figure on a page moves at the precision it is shown.
