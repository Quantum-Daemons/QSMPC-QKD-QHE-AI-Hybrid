# Addendum, written after the results: a better-channel series that starts where the scheme can run

This addendum to `satellite-qsdc-qmf-frames-preregistration.md` was written on 2026-12-10, after that pre-registration's
checks had run. It changes none of them and decides nothing.

## Why it exists

- The pre-registered "better" series starts at 18 dB. There, with the error rates held at Table 1's 15.8 dB row,
  $`I(A{:}B) \le I(A{:}E)`$. So the closed form stops the series at frame 0 and it sends nothing.
- As a result, check 4 ("frame 0 of every series is a preparing frame") does not pass, and it stays reported as not
  passing.
- The direction the pre-registration meant to show was never exercised: a channel that gets better, where the
  previous frame's $`I(A{:}E)`$ falls short of the frame's own.

## What is added

- One more series, $`L_i = 15.8 - 9.8\,i/39`$ dB for $`i = 0, \ldots, 39`$. It starts at Table 1's 15.8 dB row, where
  the scheme can run, and ends at 6 dB.
- Everything else is the pre-registration's: the frame rules, the stop, the error rates, the pilot and the ideal code.
- It is reported beside the pre-registered series, labelled post hoc, with the same summary. One more figure is
  reported: the total by which each communication frame's leakage exceeds its budget.
- It is not shown on the page.
