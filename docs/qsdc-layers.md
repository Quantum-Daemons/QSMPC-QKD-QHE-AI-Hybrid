# QSDC in this project: seven layers, and the model behind each number

A design note (Round 86, batch 41). Nothing on the pages changes because of it. It sorts the QSDC code this project
already has into layers. It names the security model that stands behind each number the code produces, and lists what
is missing. The QSDC layer stays inside this repository, as a separable part, rather than moving into the PQC-QKD
testbed or a repository of its own.

QSDC here is always simulated from published formulas and parameters. Nothing in this repository has run on quantum
hardware, and no standards body has a QSDC work item (see `references/REFERENCES.md`, QSDC section).

## Model labels

Every QSDC number belongs to exactly one model. Numbers from different models answer different questions, so they are
never drawn as one curve or compared as if they were the same quantity.

| Label | What it bounds | Source | In the code |
|---|---|---|---|
| `two-way-wiretap` | Two-way (DL04 family) QSDC, keyless: the secrecy capacity of a wiretap channel in which every lost carrier may be Eve's, $`C_s = Q_{\mathrm{Bob}}\,[1 - h(e) - g\,h(e_x + e_z)]`$, asymptotic | Qi et al., Light Sci. Appl. 8, 22 (2019), Eq. 8 | `src/qsh/qkd/qsdc.py` |
| `one-way-pool` | One-way quasi-QSDC (STIKE) with a pre-shared key pool: the BB84 decoy key rate as secrecy capacity, $`C_s = q\,Q_\mu[-f H_2(E_\mu) + \Delta_1(1 - H_2(e_1))]`$, and the reliable rate $`C_r = q\,Q_\mu[1 - f H_2(E_\mu)]`$, asymptotic | Pan et al., Sci. Adv. 11, eadt4627 (2025), Eqs. 3 and 4 | `src/qsh/qkd/stike.py`, `web/src/lib/stike.ts` |
| `finite-check` | The upper confidence bound on the message carriers' error rate, from a check subset drawn without replacement (Serfling), at $`\varepsilon = 10^{-9}`$ | This project's own choice, imported from QKD; no QSDC paper specifies one | `serfling_upper` in `qsdc.py` |
| `two-way-zhang-eq10` | Two-way QSDC as Zhang et al. bound it, with Eve's information counted differently from Eq. 8: $`C_s = Q^{\mathrm{Bob}}\,[1 - h(e_x) - g\,h(e_z)]`$, with $`g`$ defined only as the gap between $`Q^{\mathrm{Eve}}`$ and $`Q^{\mathrm{Bob}}`$ | Zhang et al., Light Sci. Appl. 11, 83 (2022), Eq. 10 | Not modelled. Its points are not placed on the `two-way-wiretap` curve: the published-points check finds both "not placed" from what the paper states |
| `keyless-share` | Keyless private communication that bounds the share of the light Eve can collect (QKPC) | Vazquez-Castro et al. and later work | Not modelled |
| `passive` | Direct communication against a passive eavesdropper only | Zaunders et al., arXiv:2612.07575 (2026) | Not modelled |

## The seven layers

| Layer | What belongs there | What this project has | Label | What is missing |
|---|---|---|---|---|
| L0 Physical | Source (single photons, weak coherent pulses with decoys), encoding, detectors (efficiency, dark counts, afterpulsing, dead time, jitter), the two-way encoder's loss | `ChannelParams` (detector efficiency, dark counts, misalignment, source clock, dead time) and `dead_time_factor` in `channel.py`; `decoy_reference.py` | inputs to every label | A list of the device-side attacks the models assume away, named rather than modelled; afterpulsing and jitter |
| L1 Channel | Fibre loss and coexistence noise; free space (diffraction, atmosphere, turbulence, pointing, background light); a satellite pass | `FreeSpaceParams`, `atmospheric_loss_db`, `turbulence_coupling_db` in `channel.py`; `satellite_pass.py`; the Jinan-1 and SatQKD data the satellite page reads | inputs to every label | Daytime background light; turbulence averaged over its distribution rather than taken at its mean |
| L2 Code | The wiretap code, LDPC, repetition and spreading | Plain spreading with a majority vote in `stike_send`, where Pan et al. use an LDPC code (the module says so) | `one-way-pool` | An offline LDPC frame-error table; the abort never reads it |
| L3 Security estimate | The closed forms that decide whether a link can carry a message | `quantum_secure_direct_comm` (Eq. 8 and the Serfling bound), `stike_rates` (Eqs. 3 and 4) | `two-way-wiretap`, `finite-check`, `one-way-pool` | A registry of labels the page reads; QKPC (`keyless-share`) |
| L4 Authentication | The classical channel's authentication, and the key it spends | `KeyManagementEntity.authentication_note()` in `kme.py` states that authentication is out of scope | none | The key spent on authenticating the classical channel, charged to the pool's book |
| L5 Key and message interface | send(message) returns delivered or aborted with a reason; the pool reserved, returned and refilled | `stike_send` and its `StikeResult` (steps 2, 11 and 12 of Pan et al.); the abort reasons of `QSDCResult` | `one-way-pool`, `two-way-wiretap` | A small QSDC interface of its own. ETSI GS QKD 014 and 020 are key-delivery interfaces and are not used for messages |
| L6 Record | Each run's parameters, versions, seed, sources and label | The project's run records (the AI panel's record is signed with ML-DSA-65) | all | A QSDC run record that carries its label |

## Three rules

1. **The abort is decided by a closed form.** $`C_s \le 0`$ is decided by Eq. 8 or by Eqs. 3 and 4, never by a fitted
   surrogate. $`C_s`$ is steep near the entropy's sharp region, so a surrogate's small error could flip the decision.
   A surrogate is acceptable only for a heavy step that does not decide the abort: a finite-length optimisation, an
   average over turbulence, or an LDPC Monte Carlo. Such a step is pre-registered first and stored as a table.
2. **Different labels never share an axis unmarked.** A `two-way-wiretap` curve, a `one-way-pool` curve and any
   `keyless-share` or `passive` number answer different questions. A chart may show two of them side by side only
   with each series named by its label.
3. **A published point is placed only from what its paper states.** No typical loss, no value from another paper. A
   point that needs one is listed as not placed, and the missing value is named
   (`references/satellite-qsdc-published-points-preregistration.md`).

## The published points, as checked (Round 86, batches 41 and 42)

`scripts/qsdc_published_points_check.py` applies the pre-registration's rules to seven published points and writes
`docs/measurements/satellite-qsdc-published-points.json`; `tests/test_r86_qsdc_published_points.py` fixes each verdict.

- Four points are placed, each at or below its bound. These are the four the satellite page already plots.
  - Pan et al. 2025, at 50.3, 81.1 and 104.8 km of fibre: each measured rate is 6.0 to 8.8 percent of its bound.
    - The bound is the paper's own model of the secrecy capacity, at the point's loss.
    - The supplement's Table S1 states that model's inputs: an intrinsic detector error of 1.3 percent, a background
      yield of $`2 p_d`$, and the vacuum as the second decoy.
    - It states no measured gain for each intensity, so the pre-registration's second branch applies (decoy
      estimates from the stated model inputs). The average QBER each run reports, 2.94 to 3.60 percent, is not an
      input of that model.
    - The supplement was read on 2026-12-10, after the freeze, from PubMed Central's copy (CC BY-NC 4.0). It is not
      stored in this repository.
  - Sun et al. 2026, day 1: 23.5 percent of the bound computed from its Table S1's measured gains and error rates.
- Three points are not placed, each because its paper does not state a value:
  - Chen, Pan and Guo 2026: the loss inside the receiver and the detector efficiency.
  - Zhang et al. 2022 at 6 and 15.8 dB of channel: the detector efficiency, stated only as "over 85%".

The check adds nothing to the page. It confirms that the page's four points are placed from what their papers state.

## Three models kept off the figure (Round 86, batch 42)

On the owner's choice of 2026-12-10, three more QSDC models were computed, each pre-registered and frozen before it
ran, in Python and TypeScript twins. Their security models differ from the figure's two formulas, so they are shown on
the satellite page as a table without axes (`SatQsdcModelsCard`, reading `web/public/data/satellite/qsdc_models.json`).
The figure itself gains no line and no point.

| Extension | Pre-registration | Record | Code | Outcome |
|---|---|---|---|---|
| A: squeezed-light direct communication (Zaunders et al. 2026) | [`satellite-qsdc-zaunders-preregistration.md`](../references/satellite-qsdc-zaunders-preregistration.md) | `docs/measurements/satellite-qsdc-zaunders.json` | `src/qsh/qkd/cv_squeezed.py`, `web/src/lib/cvSqueezed.ts` | all 7 checks pass |
| B: two-way Eq. 10 (Zhang et al. 2022) | [`satellite-qsdc-zhang2022-preregistration.md`](../references/satellite-qsdc-zhang2022-preregistration.md) | `docs/measurements/satellite-qsdc-zhang2022.json` | `src/qsh/qkd/qmf_qsdc.py`, `web/src/lib/qmfQsdc.ts` | 4 of 5 pass |
| C: QMF frames and key pool (Zhang et al. 2022) | [`satellite-qsdc-qmf-frames-preregistration.md`](../references/satellite-qsdc-qmf-frames-preregistration.md) | `docs/measurements/satellite-qsdc-qmf-frames.json` | `src/qsh/qkd/qmf_frames.py`, `web/src/lib/qmfFrames.ts` | 5 of 6 pass |

- A:
  - Equations (4), (5), (6), (32) and (33) reproduce the paper's capacity at 27.14 dB within its stated standard
    deviation.
  - They give its block of 133,268 from its repetition of 65,519 exactly.
  - From the stated capacity they give a repetition of 61,047. That is 6.8% below the stated 65,519, and it is kept
    as a known difference, not fitted.
  - The shot-noise gate refuses 5% excess noise and misses 1%. It is the authors' partial check, not a proof.
  - Nothing is given above the paper's highest measured loss of 27.14 dB.
- B:
  - With the inferred gain and gap, Table 2 comes out at 0.969 to 1.002 times the printed values. One of the six
    points (5.1 dB) falls just outside its printed rounding. That was known before registration, and the check is
    reported as failing.
  - $`C_s`$ reaches zero at 18.38 dB.
  - At 15.8 dB the figure's Eq. 8 bracket is $`-5.66`$ while Eq. 10 allows 48.2 bps. So the two are never drawn
    together.
- C:
  - On three synthetic series, Eqs. 11 and 12 hold, the pool is conserved and the series stop only by the closed form.
  - The pre-registered "better" series starts at 18 dB, where the scheme cannot run. So it stops at frame 0, and
    the check that frame 0 prepares fails.
  - A series added after the results (`references/satellite-qsdc-qmf-frames-addendum.md`, deciding nothing, not on
    the page) starts at 15.8 dB. In all 35 of its communication frames, Eq. 11 fails at the frame's own value: the
    lag of an estimate taken from the frame before.

## A gate, proposed

A test reads the satellite page's QSDC panel configuration and the plotted series, and fails when:

- a series has no label from the table above;
- two series with different labels share a legend entry or a colour;
- a published point has no source and location record from the published-points check.

The gate is a proposal. It is built only on the owner's choice.

## What is not claimed

- That anything here is hardware-validated, or a digital twin of a real link.
- That a QSDC link is "secure" without its label (and so its model) beside the word.
- That a QSDC standard exists or is being written.
- That satellite QSDC, MDI-QSDC or DI-QSDC has been demonstrated in the field. None was found in the sources read.
- That STIKE is keyless or needs no authentication. It needs a pre-shared pool and an authenticated classical channel.
- That QSDC outperforms QKD in general.
