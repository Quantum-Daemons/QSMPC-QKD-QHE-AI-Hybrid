# Pre-registration: published QSDC and quasi-QSDC points against this project's two formulas, placed only from what each paper states

Written and committed on 2026-12-10 on the owner's choice of that day (batch 41: a QSDC layer, calculation only, CPU
only), and frozen at its SHA-256 in `scripts/qsdc_published_points_check.py` before any point below is computed.
Nothing on the pages changes because of this check.

## What is known, said first

- The satellite page plots two-way QSDC's secrecy capacity (Qi et al., Light Sci. Appl. 8, 22 (2019), Eq. 8) and
  one-way quasi-QSDC (STIKE: Pan et al., Sci. Adv. 11, eadt4627 (2025), Eqs. 3 and 4) against loss, with four
  published points. These are Pan et al. at 50.3, 81.1 and 104.8 km, and Sun et al., arXiv:2602.06624 (2026). Each
  point's loss is the channel plus 6.5 dB inside Bob plus 10 log10(1/0.2) for a 20% detector, all values those
  papers state. `tests/test_r86_stike.py` reproduces Sun et al.'s Table S1 gains and puts Eq. 3 inside their two
  days' key rates.
- Read before this was written, and nothing else:
  - this project's `references/REFERENCES.md` (the two-way and one-way sections);
  - a private survey of 2026-12-10 (not cited further), which summarises the sources below from their abstracts and
    result sections.
  - From that reading:
    - Chen, Pan and Guo (Entropy, 2026) report about 56 kbps of QSDC at a 1.25 GHz clock, over 50 km of fibre at
      0.2 dB/km in a laboratory, with a QBER of 1.55% (1.7% in the conclusion). The survey found no statement of
      the total loss, the receiver's internal loss or the detector efficiency.
    - Zhang et al. (Light Sci. Appl. 11, 83 (2022)) report 22.4 kbps at 6 dB and 0.54 bps at 15.8 dB, with
      e_x = 0.001 and e_z = 0.0003 at 6 dB. They give 18.4 dB of channel as their system's tolerance.
    - Yang et al. (Sci. Bull., 2025) report fidelity after 300 km and no secrecy quantity.
    - Zaunders et al. (arXiv:2612.07575, 2026) work under a passive-eavesdropper model.

## The question

For each published point: can it be placed on the page's loss axis from what its paper states? If it can, is it at
or below the page's bound for its protocol, computed from that paper's own stated parameters?

## The points, fixed here

- P1, P2, P3: Pan et al. 2025 at 50.3, 81.1 and 104.8 km (one-way, STIKE).
- P4: Sun et al. 2026, 1.4 km of air and 10 km of fibre (one-way, STIKE).
- P5: Chen, Pan and Guo 2026, 50 km (one-way, STIKE).
- P6, P7: Zhang et al. 2022 at 6 dB and at 15.8 dB (two-way, DL04 family).

Recorded as not comparable and not placed, each with its reason, and computing nothing:

- Yang et al. 2025: fidelity only.
- Zaunders et al. 2026: a passive eavesdropper, a different model.
- Keyless schemes that bound Eve's share of the light (QKPC): a different model.

## Rules, fixed here

1. **Reading.** Each value comes from the point's own paper (main text, tables, figures' stated values or its
   supplement), recorded with its location. Nothing comes from another paper of the same group, a press release, a
   review or this project's defaults.
2. **Rate per pulse.** The stated rate divided by the stated clock, or the paper's own per-pulse value. With neither
   stated, the point is not placed, and the missing value is named.
3. **Loss on the axis.**
   - (a) The paper's stated total loss from source to detection, including the detector efficiency.
   - Otherwise (b): the stated channel loss (in dB, or a stated length times a stated attenuation), plus the stated
     loss inside the receiver, plus 10 log10(1/stated detector efficiency).
   - If any term of (b) is not stated, the point is not placed, and each missing term is named.
   - No typical value, no value from another paper, and no value inferred from a figure's axis.
4. **The bound.**
   - One-way points: Eqs. 3 and 4 as `src/qsh/qkd/stike.py` and the tests compute them.
     - Where the paper states measured gains and error rates for its decoy intensities, the decoy estimates come
       from those, as `test_their_measured_rates_put_eq3_inside_their_key_rates` does for Sun et al.
     - Otherwise they come from the stated intensities, detector efficiency, dark counts or background yield, and
       error-correction efficiency.
   - Two-way points: Eq. 8 per received carrier, times the gain, with g from the loss definition the paper's own
     bound uses.
   - If any input the formula needs is not stated, the verdict is "placed, bound not computable", and each missing
     input is named. The check does not choose a value for it.
5. **Verdict per point.** Exactly one of:
   - placed, at or below its bound;
   - placed, above its bound;
   - placed, bound not computable (missing inputs named);
   - not placed (missing terms named).
6. **What counts as done.**
   - Every point has exactly one verdict.
   - No point is placed or bounded with a value its paper does not state.
   - A point above its bound is reported as found. Any reason for it (a formula, a definition, a units difference) is
     looked for afterwards, and labelled as found after the result.
7. **What the result changes.** Nothing on the pages in this batch. A new point is proposed for the page only if its
   verdict is "placed, at or below its bound", and only on the owner's choice in a later panel. A point placed above
   its bound is never plotted without its finding beside it.

## Outputs

- A script, `scripts/qsdc_published_points_check.py`, holding this file's SHA-256 and refusing to run if it differs.
- A record, `docs/measurements/satellite-qsdc-published-points.json`. For each point it holds every value
  read, with its location, plus the rate per pulse, the loss, the bound and the verdict.
- A test fixing each verdict and the "no assumed value" rule (a point whose input list holds a value with no
  location fails).
- CPU only; no data downloaded beyond the papers' own pages, which are open access or arXiv (ask before any PDF that
  starts a download in the owner's Chrome).
