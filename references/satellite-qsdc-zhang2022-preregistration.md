# Pre-registration: Zhang et al. 2022's two-way QSDC secrecy capacity (their Eq. 10 and Tables 1 and 2)

QSDC extension B of three. Written and committed on 2026-12-10, on the owner's choice of that day: A, B and C in
order, each pre-registered and frozen, computation only, in Python and TypeScript, shown in a table that shares no
axis with the page's figures, and not counted as revenue. It is frozen at its SHA-256 in
`scripts/qsdc_zhang2022_check.py` before this project's code computes any value below.

## What is known, said first

- The source is Zhang, Sun, Qi, Yin, Long and Lu, Light Sci. Appl. 11, 83 (2022), read on nature.com on 2026-12-10,
  with its two tables on their own pages. It is CC BY 4.0. The paper describes no data deposit.
- Its model:
  - Two-way, plug-and-play, with time-bin and phase states.
  - Collective attacks on single photons: by the Gram-matrix method, $`I(A{:}E) = Q^{Eve} h(e_z)`$ (its Eq. 9).
  - Infinite-length codes (asymptotic), weak coherent pulses with a mean photon number of 0.1, and no decoy states.
    The paper does not say how multi-photon pulses are treated.
- Its equations:
  - (2) $`R_s = R - I(A{:}E) \le C_s`$.
  - (3) $`I(A{:}B) \le Q_{Bob}\left[1 - h(e_x)\right]`$.
  - (10) $`C_s = Q^{Bob}\left[1 - h(e_x) - g\,h(e_z)\right]`$, where $`g`$ is "the gap between $`Q^{Eve}`$ and
    $`Q^{Bob}`$".
- The paper does not give $`Q^{Bob}`$ or $`g`$ as functions of loss.
- Its stated values:
  - Table 1, at 50 MHz:
    - 6 dB (25.2 km of fibre and an attenuator, standing for 30 km): $`\mu = 0.1`$, $`\eta^{Alice} = 0.398`$,
      $`\eta^{Bob} = 0.275`$, $`e_x = 0.001`$, $`e_z = 0.0003`$, $`R_s = 22.4`$ kbps.
    - 15.8 dB (100 km of ultra-low-loss fibre): the same $`\mu`$ and efficiencies, $`e_x = 0.025`$, $`e_z = 0.0004`$,
      $`R_s = 0.54`$ bps.
  - Table 2, "This work", secrecy capacity at 0, 2.0, 5.1, 10, 14 and 18 dB:
    $`1.1 \times 10^{-2}`$, $`4.2 \times 10^{-3}`$, $`9.9 \times 10^{-4}`$, $`9.3 \times 10^{-5}`$, $`1.1 \times 10^{-5}`$ and
    $`2.3 \times 10^{-7}`$.
  - The text gives 18.4 dB as the largest tolerable loss.
  - The text says the red curve of its Fig. 3 uses the 30 km parameters and the blue curve the 100 km ones.
  - Table 2's other row ("Works 20, 24") cites references that differ from the "previous works 21, 25" of the text.
    So which values it was computed from is not known, and it is not used here.
- Inferred, not stated, in a private survey of 2026-12-10 that reproduced Table 2 before this was written:
  - $`Q^{Bob} = \mu\,\eta^{Alice}\,\eta^{Bob}\,T^2`$ and $`g = 1/(T\,\eta^{Bob})`$, with $`T = 10^{-L/10}`$ for a channel
    loss of $`L`$ dB, crossed twice.
  - Table 2 is read as using Table 1's 6 dB error rates.
- Computed in that survey, so the outcomes of checks 1 to 4 below are known:
  - The six Table 2 points come out at 0.969 to 1.002 times the printed values. Five lie within the printed rounding;
    at 5.1 dB, $`9.848 \times 10^{-4}`$ falls just short of $`9.85 \times 10^{-4}`$.
  - $`C_s`$ reaches zero at 18.38 dB.
  - $`C_s \times 50`$ MHz is 32.2 kbps at 6 dB and 48.2 bps at 15.8 dB.
  - At 15.8 dB, $`h(0.0254) = 0.171`$, so the page's Eq. 8 form is negative for every $`g \ge 10^{1.58} \approx 38`$.
- Not known when this was written: whether this project's two implementations agree.

## The question

With the inferred gain and gap, do this project's Python and TypeScript implementations of Eq. 10 reproduce Zhang et
al.'s Table 2, their 18.4 dB tolerance and their Table 1 rates? And at the same 15.8 dB point, is the page's two-way
formula (Qi et al. 2019, Eq. 8, with Eve's term $`g\,h(e_x + e_z)`$) negative while Eq. 10 is not? If so, the two
formulas must not be mixed on one figure.

## Fixed here

- $`\mu = 0.1`$, $`\eta^{Alice} = 0.398`$, $`\eta^{Bob} = 0.275`$, a clock of 50 MHz, and the inferred
  $`Q^{Bob}`$ and $`g`$ above.
- Table 2 uses $`e_x = 0.001`$ and $`e_z = 0.0003`$. Each row of Table 1 uses its own error rates.
- The printed rounding of a value printed as $`a.b \times 10^{k}`$ is $`\pm 0.05 \times 10^{k}`$.
- The zero of $`C_s`$ is found by bisection in loss on $`[0, 60]`$ dB to $`10^{-9}`$ dB. $`C_s`$ falls as the loss grows,
  since $`Q^{Bob}`$ falls and $`g`$ grows.
- The page's Eq. 8 form, for check 4 only: the bracket $`1 - h(e_x) - g\,h(e_x + e_z)`$ with $`g = 10^{L/10}`$, the
  page's own gap. The bracket falls as $`g`$ grows, so a negative value at $`g = 10^{L/10}`$ holds for every larger
  $`g`$.

## The checks

1. Each of Table 2's six points lies within its printed rounding. Known before registration: this fails at 5.1 dB,
   and it is reported as failing. The six ratios to the printed values are recorded beside it.
2. The loss at which Eq. 10's $`C_s`$ reaches zero lies within $`[18.35, 18.45]`$ dB, the rounding of the stated 18.4.
3. For both rows of Table 1, the stated $`R_s`$ is at most $`C_s \times 50`$ MHz at that row's loss, with that row's
   error rates.
4. At 15.8 dB, with that row's error rates:
   - the page's Eq. 8 bracket is negative at $`g = 10^{1.58}`$;
   - Eq. 10 gives $`C_s \times 50`$ MHz of at least the stated 0.54 bps.
5. The two implementations agree: every value of checks 1 to 4 is equal in Python and TypeScript to a relative
   $`10^{-9}`$.

A check that does not pass is reported as not passing; nothing above is tuned after the run.

## Refusals, by closed form only

- $`C_s \le 0`$: no rate. At these error rates that is any loss above about 18.4 dB, so nothing is extrapolated to a
  satellite's loss.
- A mean photon number, an efficiency or an error rate outside its range ($`\mu > 0`$; efficiencies in $`(0, 1]`$;
  error rates in $`[0, 1/2]`$): no value.
- No surrogate model is used, and none decides anything.

## What is not claimed

- That the gain formula is Zhang et al.'s. It is inferred from their table and is labelled so wherever it is shown.
- Any statement about a satellite: the model is fibre and the loss stops near 18.4 dB.
- That collective attacks on single photons cover weak coherent pulses without decoy states.
- That "QMF" means proven security without quantum memory unconditionally.

## On the page

At most one row in a table without axes ("QSDC models not on this figure") on the satellite page. It is labelled:
two-way; collective attacks on single photons (Gram matrix); asymptotic; no decoy states; the gain formula inferred;
fibre, not tried on a satellite. Its figures come from this check's record. The page's QSDC figure gains no line and
no point, and Eq. 10 is never drawn on Eq. 8's axes.
