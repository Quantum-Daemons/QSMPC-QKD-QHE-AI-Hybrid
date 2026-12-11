# Pre-registration: squeezed-light direct communication (Zaunders et al. 2026), its closed forms only

QSDC extension A of three. Written and committed on 2026-12-10, on the owner's choice of that day: A, B and C in
order, each pre-registered and frozen, computation only, in Python and TypeScript, shown in a table that shares no
axis with the page's figures, and not counted as revenue. It is frozen at its SHA-256 in
`scripts/qsdc_zaunders_check.py` before this project's code computes any value below.

## What is known, said first

- The source is Zaunders et al., arXiv:2612.07575, read in its HTML (v2, 2026-12-08) on 2026-12-10. It is CC BY 4.0.
  Version 1 (2026-12-04) was titled "Low-latency Gaussian QSDC"; the text of the two versions is the same.
- Its model:
  - The eavesdropper is passive only: a pure-loss channel, an entangling cloner with $`W = 1`$.
  - The loss is made with a half-wave plate and a polarising beam splitter, a variable attenuator, not a fibre or
    free space.
  - The paper states no symbol rate and no bit rate, and it does not measure latency.
- Its equations, as numbered in the paper:
  - (4) $`I(B{:}A) = -\tfrac{1}{2}\log_2\left[1 - \eta\left(1 - e^{-4r}\right)\right]`$.
  - (5) $`e_C = \tfrac{1}{\pi}\arccos\sqrt{\eta\left(1 - e^{-4r}\right)}`$.
  - (6) $`C_{\mathcal{B}} = 1 - H(e_C)`$, with $`H`$ the binary entropy.
  - (32) $`n_c`$ is the smallest odd integer with
    $`\sum_{j=\lceil n_c/2\rceil}^{n_c} \binom{n_c}{j} (1-e_C)^{n_c-j} e_C^{\,j} \le \epsilon_{\mathrm{BER}}`$.
  - (33) $`n`$ is chosen so that $`P_{\mathrm{Bin}[n,1/2]}(x < n_c) + P_{\mathrm{Bin}[n,1/2]}(x > n - n_c) \le \epsilon`$.
  - The main text sets $`\epsilon_{\mathrm{BER}} = \epsilon = 10^{-9}`$, and $`R_{\mathrm{eff}} = 1/n`$.
  - For $`N`$ independent samples, the apparent Alice-Eve capacity is about $`1/(2N\ln 2)`$.
  - The paper defines $`V_{\mathrm{sqz}} = e^{-4r}`$.
- Its stated values:
  - At the highest loss, $`27.14 \pm 0.11`$ dB, it gives $`\eta = 0.001934 \pm 0.000050`$ and
    $`C_{\mathcal{B}}(B{:}A) = (4.25 \pm 0.12) \times 10^{-4}`$ bits per channel use (block bootstrap, one standard
    deviation).
  - The squeezing is 6.2 dB in the experiment (the text of Fig. 5) and 6 dB in Fig. 3's theory lines.
  - The code lengths are $`n_c = 65{,}519`$ and $`n = 133{,}268`$.
  - With a Raptor code at 10.0 dB, $`10^{7}`$ bits went over $`1.92 \times 10^{8}`$ symbols, 0.052 bits per use, against
    an estimated Gaussian capacity of 0.0569.
  - $`N = 4 \times 10^{7}`$ samples per set. The Alice-Eve apparent capacity had a mean of $`1.9 \times 10^{-8}`$ and a
    maximum of $`7.7 \times 10^{-8}`$, against $`1/(2N\ln 2) \approx 1.8 \times 10^{-8}`$.
- Computed before this was written, in a private survey of the same day, so the outcomes of checks 1 to 4 below are
  known:
  - $`C_{\mathcal{B}}`$ at $`\eta = 0.001934`$ is $`4.236 \times 10^{-4}`$ at 6.0 dB and $`4.300 \times 10^{-4}`$ at
    6.2 dB.
  - $`I(B{:}A)`$ at $`\eta = 0.1`$ is 0.05614 at 6.0 dB and 0.05703 at 6.2 dB.
  - Equation (33) gives $`n = 133{,}268`$ from $`n_c = 65{,}519`$ exactly.
  - Equation (32), with $`e_C`$ solved from $`C_{\mathcal{B}} = 4.25 \times 10^{-4}`$, gives $`n_c = 61{,}047`$, 6.8%
    below the stated 65,519. 65,519 would need $`e_C \approx 0.48829`$, which is $`C_{\mathcal{B}} \approx 3.96 \times
    10^{-4}`$, about 2.4 standard deviations below the stated value.
- Not known when this was written: whether this project's two implementations agree, and checks 5 and 6.

## The question

Do this project's Python and TypeScript implementations of the paper's closed forms reproduce the paper's own numbers
where the paper gives their inputs? And does a gate built on the authors' partial check, the shot-noise level of
Alice's record, refuse the records it exists to refuse? Nothing about security beyond the passive model is tested.

## Fixed here

- Constants: $`\epsilon_{\mathrm{BER}} = \epsilon = 10^{-9}`$; $`\eta = 0.001934`$; squeezing 6.0 dB and 6.2 dB,
  each read as $`e^{-4r} = 10^{-s/10}`$ for $`s`$ dB.
- $`n_c`$: the smallest odd integer satisfying (32). For $`e_C < 1/2`$ the majority-vote error falls as the odd length
  grows, so a search over odd lengths may bisect; the answer is accepted only if it satisfies (32) and the odd
  length two below it does not.
- $`n`$: the smallest integer satisfying (33). For a fixed $`n_c`$ the left side only falls as $`n`$ grows, so a
  bisection may be used, under the same two-sided acceptance.
- $`e_C`$ from a capacity: the root of (6) on $`[0, 1/2]`$, found by bisection to $`10^{-15}`$.

## The checks

1. $`C_{\mathcal{B}}`$ at $`\eta = 0.001934`$, at 6.0 dB and at 6.2 dB, each lies within the stated
   $`(4.25 \pm 0.12) \times 10^{-4}`$.
2. The stated 0.0569 lies between $`I(B{:}A)`$ at $`\eta = 0.1`$ at 6.0 dB and at 6.2 dB.
3. Equation (33) with $`n_c = 65{,}519`$ gives $`n = 133{,}268`$ exactly, and $`R_{\mathrm{eff}} = 1/133{,}268`$.
4. Equation (32), with $`e_C`$ solved from $`C_{\mathcal{B}} = 4.25 \times 10^{-4}`$, gives whatever odd length it gives.
   It is recorded beside the stated 65,519 as a known difference, with its relative size, and nothing is adjusted to
   close it. This check passes when the length is recorded, as computed. Also recorded, deciding nothing: $`n_c`$ and
   $`n`$ at the $`e_C`$ of equation (5) for $`\eta = 0.001934`$ at 6.0 dB and at 6.2 dB.
5. The apparent capacity. For $`N = 10^{5}`$, Alice's and Eve's sign bits are drawn as independent fair bits, with
   `numpy.random.default_rng(seed)` for seeds 0 to 199. The mean of $`C_{\mathcal{B}}(A{:}E)`$ over the 200 seeds lies
   within $`1/(2N\ln 2) \pm 5\,\mathrm{SE}`$, where SE is the sample standard deviation over the seeds divided by
   $`\sqrt{200}`$. The seeds and the width are fixed here and are not chosen after the run. This check is Python
   only: it tests the formula, not a twin.
6. The gate. A record of $`N`$ samples, in shot-noise units, passes only if its sample variance $`s^2`$ satisfies
   $`|s^2 - 1| \le 5\sqrt{2/(N-1)}`$, the large-$`N`$ band of $`(N-1)s^2 \sim \chi^2_{N-1}`$. A record that does not
   pass gets no number: no $`e_C`$, no capacity and no code length. With $`N = 10^{5}`$ Gaussian samples drawn with
   `numpy.random.default_rng(1)`:
   - variance 1 passes;
   - variance $`1 + \xi`$ with $`\xi = 0.05`$ is refused;
   - $`\xi = 0.01`$ is recorded as passed or refused, deciding nothing. It shows how much excess noise the band
     can miss.
   The gate is the authors' partial check, not a security proof, and the record says so.
7. The two implementations agree: every value of checks 1 to 4 is equal in Python and TypeScript to a relative
   $`10^{-9}`$, and every integer is equal exactly.

A check that does not pass is reported as not passing; nothing above is tuned after the run.

## Refusals, by closed form only

- $`\eta`$ outside $`(0, 1]`$, a squeezing of 0 dB or less, or $`\epsilon`$ outside $`(0, 1)`$: no value.
- $`e_C \ge 1/2`$: no code.
- A loss above the paper's highest measured loss, 27.14 dB: no value. So there is no extrapolation to a satellite's
  loss, and there is no link row, since the paper states no detector efficiency or other hardware figure.
- No surrogate model is used, and none decides anything.

## What is not claimed

- Any latency, or any rate in bits per second.
- Security against an active eavesdropper.
- That the 27.14 dB is a channel, that this works over a satellite, or that it beats a record set under another
  security model (Zhang et al. 2022's 15.8 dB was under collective attacks).
- That $`n_c = 65{,}519`$ is reproduced.

## On the page

At most one row in a table without axes ("QSDC models not on this figure") on the satellite page. It is labelled:
passive eavesdropper; pure loss; the loss made with a variable attenuator; computed here from the paper's formulas,
not measured; not tried on a satellite. Its figures come from this check's record. The page's QSDC figure gains no
line and no point.
