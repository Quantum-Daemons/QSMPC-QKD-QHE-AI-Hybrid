# Addendum to the 5G-NIDD CKKS student's pre-registration: a citation read again

Written on 2026-11-30, after the student was trained and its record written. The pre-registration
(`references/telecom-nidd-ckks-student-preregistration.md`) is unchanged and stays pinned at its committed SHA-256; this
file corrects how one of its motivating sentences describes a paper, and changes nothing the pre-registration fixed.

## The sentence

Its motivation says: "A 2026 pre-registered study found a distilled student no better calibrated than a
temperature-scaled student trained directly (arXiv:2609.31141), so both are trained and compared."

## What the paper says

Abbasi, "Unknown-Traffic Detection, Calibration and Shortcut Reliance in Distilled Encrypted-Traffic Classifiers over
One Year" (arXiv:2609.31141 v1, 2026-09-25; read again at arXiv on 2026-11-30). It is pre-registered (OSF), and its
finding is about detecting unknown traffic: distillation beat neither a temperature-scaled student trained directly nor
plain label smoothing at it. It does not state, in the parts read, that the distilled student was no better calibrated.

## What changes

Nothing in the design: the pre-registration already trained a directly trained, temperature-scaled student, and its
Addendum 2 (2026-11-26) dropped the distilled arm. Read the sentence as "found that distillation gave no gain in
detecting unknown traffic over a temperature-scaled student trained directly". `references/telecom-real-data-2026-11.md`,
which cited the paper the same way, is corrected in place.
