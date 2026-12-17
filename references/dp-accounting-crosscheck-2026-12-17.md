# The zCDP-to-DP conversion against Google's dp-accounting

Read on 2026-12-17 (Round 86, batch 46, plan item P26). It changes no published figure: it checks the ones already
published against another team's implementation of the same conversion, and they agree.

## What was compared

`qsh.ai.dp.cdp_to_dp` turns $`\rho`$-zCDP into $`(\varepsilon, \delta)`$-DP by Canonne, Kamath and Steinke's
conversion (NeurIPS 2020, Proposition 12) applied to the Renyi curve $`\alpha \rho`$:

$$
\varepsilon(\rho, \delta) = \min_{\alpha > 1} \left[ \alpha \rho + \log\!\left(1 - \tfrac{1}{\alpha}\right)
  - \frac{\log \delta + \log \alpha}{\alpha - 1} \right]
$$

minimised over $`u = \log(\alpha - 1) \in [-12, 16]`$ by golden-section search, and capped by the simpler
$`\rho + 2\sqrt{\rho \log(1/\delta)}`$ of Bun and Steinke (TCC 2016).

Two things can be wrong with that, and they need different checks:

- **the optimiser** -- the search lands somewhere other than the minimum. `tests/test_r86_dp_conversion.py` holds
  this against a 40,001-point grid and, since 2026-12-17, two-sided against SciPy's Brent.
- **the formula** -- the expression itself misreads the proposition. A grid and a second optimiser both minimise the
  *same* expression, so neither can see this. Before today it was confirmed at exactly one point (the 7.28 figure).

This record covers the formula, across the range, against `dp-accounting` 0.7.0 (Apache 2.0, Google's
implementation): `dp_accounting.ZCDpEvent(rho)` composed into an `RdpAccountant`, then `get_epsilon(delta)`.

## The result

33 pairs: 30 drawn with $`\rho \in [10^{-7}, 10^{3}]`$ and $`\delta \in [10^{-14}, 10^{-2}]`$ (seed 11), plus the three
figures the pages publish. Both columns are in `dp-accounting-crosscheck-2026-12-17.json`.

| $`\rho`$ | $`\delta`$ | `qsh.ai.dp` | `dp-accounting` 0.7.0 | relative |
|---|---|---|---|---|
| 1.0491 | $`10^{-5}`$ | 7.280411866 | 7.280412307 | $`-6.1 \times 10^{-8}`$ |
| 0.5 | $`10^{-6}`$ | 5.221534445 | 5.221538944 | $`-8.6 \times 10^{-7}`$ |
| 0.05 | $`10^{-8}`$ | 1.755278102 | 1.755278137 | $`-2.0 \times 10^{-8}`$ |

Over all 33: this project is **never above** Google's figure (never the looser of the two, worst
$`-5.8 \times 10^{-11}`$) and at most $`1.34 \times 10^{-5}`$ below it.

Below is the expected direction, and is not a disagreement about the formula. `cdp_to_dp` minimises over $`\alpha`$
continuously; `RdpAccountant` evaluates a fixed list of orders and takes the best, so its figure is the minimum over
that list and cannot fall between two of them. The same effect, at the same size, appears against the dense grid in
`tests/test_r86_dp_conversion.py`.

## A trap worth recording

The first run of this comparison reported this project's $`\varepsilon`$ as **94.8% below** Google's at
$`\rho = 1.01 \times 10^{-7}`$, $`\delta = 3.29 \times 10^{-12}`$ -- 0.00254 against 0.0487, which read as this
project claiming about nineteen times more privacy than the mechanism delivers.

That was the comparison's fault, not the conversion's. The orders handed to the accountant ran to
$`\alpha \le 400`$, but the optimal order is near

$$
\alpha^{*} \approx 1 + \sqrt{\frac{\log(1/\delta)}{\rho}}
$$

which at that $`\rho`$ is about $`1.6 \times 10^{4}`$. The accountant was being held away from its own optimum while
`cdp_to_dp`, whose range reaches $`\alpha - 1 \approx 8.9 \times 10^{6}`$, was not. Matching the orders to that range
(3001 log-spaced points over the same $`u`$) turned $`-9.5 \times 10^{-1}`$ into $`-1.3 \times 10^{-5}`$.

Anyone repeating this must give the accountant orders reaching $`1 + \sqrt{\log(1/\delta)/\rho}`$ for the smallest
$`\rho`$ tested; a default or short list silently reports a difference that is entirely the grid's.

## Why this is not in the test suite

`dp-accounting` 0.7.0 requires `attrs<24` and `typing-extensions~=4.9.0`; this project pins `attrs==26.1.0` and
`typing-extensions==4.16.0`, which torch and others need. Installing it alongside would downgrade both, so it went
into a venv of its own and nothing entered `requirements.lock`. The numbers above are therefore a dated external
observation, not something CI re-runs. `tests/test_r86_dp_accounting_crosscheck.py` pins this project's column of
the table, so a change to `cdp_to_dp` that moved away from Google's figures would fail there.

## Limits

This says two implementations of one conversion agree. It does not make the accounting audited or certified, it does
not check the distributed discrete Gaussian's $`\rho`$ (Kairouz et al., Theorem 1, which `dp-accounting` does not
implement), and agreement on a formula is not evidence that the formula is the right one for the mechanism.

DP-Auditorium, the black-box auditor named alongside `dp-accounting` in the plan, was not run; see the plan entry for
what it would need.
