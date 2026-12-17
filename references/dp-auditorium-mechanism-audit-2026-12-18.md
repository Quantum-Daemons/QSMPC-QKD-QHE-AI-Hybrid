# The distributed discrete Gaussian under DP-Auditorium

Read on 2026-12-18 (Round 86, batch 46, plan item P26, second half). It changes no published figure. Companion to
`dp-accounting-crosscheck-2026-12-17.md`, which checked the *conversion*; this checks the *mechanism*, which is what
that record listed as still unchecked.

## What was audited

The release is a scalar sum of $`n`$ parties' discrete Gaussian noise, as `qsh.ai.dp.discrete_gaussian` draws it. The
parameters are one release, $`n = 5`$ parties, per-party variance $`V = 30`$, $`L_2`$ sensitivity $`D_2 = 1`$, one
dimension, $`\delta = 10^{-6}`$, for which this project computes

$$
\rho = 3.3\overline{3} \times 10^{-3}, \qquad \varepsilon = 0.34661359833744165
$$

DP-Auditorium (Google, Apache 2.0, commit of `google/differential-privacy` `python/dp_auditorium`, version 0.0.1,
installed 2026-12-18) tests this as a black box: its `HockeyStickPropertyTester` trains a discriminator to separate
samples of the mechanism on two neighbouring datasets, and returns a lower bound on the hockey-stick divergence at
the claimed $`\varepsilon`$, which it compares against the claimed $`\delta`$.

The tester was configured with $`\varepsilon = 0.346614126`$, which differs from that figure by
$`1.5 \times 10^{-6}`$ relative -- a transcription of the published value to seven digits rather than the
accounting's own. It is left recorded rather than smoothed over, and it changes nothing here: the resolution
measured below is a 3.5-fold overclaim, some eleven thousand times coarser than that gap.

400,000 samples per dataset, drawn from the real sampler. One neighbouring pair, differing in the true sum by exactly
$`D_2 = 1`$: for additive noise of fixed scale the worst case *is* the pair that differs by the full sensitivity, so
there is nothing here for DP-Auditorium's Vizier dataset search to find, and a fixed pair loses nothing.

## The result

| samples from | lower bound | rejects $`(0.346614, 10^{-6})`$-DP |
|---|---|---|
| the mechanism as published, $`V = 30`$ | $`-6.60 \times 10^{-3}`$ | **no** |
| negative control, $`V = 1`$, same $`\varepsilon`$ claimed | $`+5.70 \times 10^{-2}`$ | **yes** |

The control is the same mechanism with a thirtieth of the noise, still claiming $`\varepsilon = 0.346614`$ when its
own honest figure is $`2.14476`$ -- a 6.2-fold overclaim. It is there because "the auditor found no violation" means
nothing from an auditor that cannot find one; this one can.

## How large an error this would have caught

Measured, on the published mechanism's own samples, by holding the samples fixed and shrinking the claimed
$`\varepsilon`$ until the tester objects:

| claimed $`\varepsilon`$ | lower bound | rejects |
|---|---|---|
| 0.346614 (the published figure) | $`-6.86 \times 10^{-3}`$ | no |
| 0.20 | $`-6.30 \times 10^{-3}`$ | no |
| 0.10 | $`-1.49 \times 10^{-3}`$ | no |
| 0.05 | $`+4.26 \times 10^{-3}`$ | yes |
| 0.02 | $`+1.54 \times 10^{-2}`$ | yes |
| 0.01 | $`+1.84 \times 10^{-2}`$ | yes |

Rejection begins between a claimed 0.10 and 0.05 against a true 0.346614. So at 400,000 samples this audit catches an
overclaim of roughly **3.5-fold or worse, and nothing finer**. It is evidence that the published $`\varepsilon`$ is
not wildly overstated. It is not evidence that it is tight, and a 10% or 1% error would pass it unnoticed.

## Limits

A failure to reject is not a proof. The bound is estimated from a finite sample with a trained discriminator and a
0.05 failure probability, on one pair of neighbouring datasets and one scalar release; the browser's TypeScript
sampler was not audited, only the Python one it is byte-identical to. None of this makes the accounting audited or
certified in any formal sense, and the say-not list's "certified DP" still stands.

DP-Auditorium's dependencies (TensorFlow 2.21, JAX, Keras, google-vizier, 2.7 GB) are not in `requirements.lock` and
cannot be; it was installed in a venv of its own, the samples were generated in the project venv and written to disk,
and this script only read them. CI does not re-run any of it. `tests/test_r86_dp_accounting_crosscheck.py` pins the
$`\varepsilon`$ this audit was run against, so a change to the accounting that moved it would fail there and this
record would be re-read rather than quietly outgrown.
