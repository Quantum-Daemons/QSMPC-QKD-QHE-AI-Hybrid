"""BB84 quantum key distribution (decoy-state) — simulation.

A prepare-and-measure BB84 simulation: Alice encodes random bits in random bases,
the :mod:`~qsh.qkd.channel` transports them with loss/noise/eavesdropping, Bob
measures in random bases, the parties sift, estimate QBER, and an ASYMPTOTIC secret
key rate (SKR) is computed - by the ONE-decoy bound of Ma, Qi, Zhao & Lo (2005),
section 3.5, Eq. (41), which is what a signal + one weak decoy protocol can actually
use (see `_decoy_secure_fraction`; until Round 75 it was their Vacuum+Weak estimator
fed a vacuum yield the protocol never measures), when ``qkd_params`` is supplied, and
by the legacy non-decoy GLLP form when it is not.

Round 45 corrected the word "finite-key" here. Neither branch applies a finite-key
correction: both are asymptotic bounds, paying no statistical penalty at all.

ROUND 46 CORRECTED THE NUMBER IN THIS PARAGRAPH AND THEN THE PARAMETER IT DESCRIBED.
It read "roughly 1,900 sifted bits" - a figure that matched no computed quantity
anywhere in the repository. The 200,000-pulse run gave ``nSift = N * Q_mu * 0.5``
= **1,244** in the browser and 1,188 in this Monte Carlo. Round 45 wrote a caveat
about a block size it had not measured.

ROUND 47 CORRECTED THE THRESHOLD THAT PARAGRAPH WAS MEASURED AGAINST, AND THE
PAPER IT WAS CREDITED TO. This docstring stated that "the positive-key threshold
for these device parameters at 50 km is ~5e3 to 1.1e4 sifted bits (Rusca, Boaron,
Grunenfelder, Martin & Zbinden, *Appl. Phys. Lett.* **112**, 171104 (2018))".
That paper states no positivity threshold at all - it compares the 1-decoy against
the 2-decoy protocol for privacy-amplification blocks from 1e5 to 1e11 and
concludes that 1-decoy wins "unless a really big (> 10^11) or really small
(< 10^5) PA block size is applied". The band was attributed to a paper that does
not contain it.

The threshold is now COMPUTED here instead of cited: :mod:`~qsh.qkd.finite_key`
implements that paper's equations, and on this project's own 50 km channel, at the
intensities shipped until Round 47, it puts the positive-key threshold at **~1e5
sifted bits, about 4e7 pulses** - an order of magnitude above the band that was
quoted. Lucamarini et al., *Opt. Express* **21**, 24550 (2013) put "1.4x10^5
counts" as "the smallest sample size providing a positive rate" at 50 km, within an
order of magnitude of the computed figure at either pair of intensities.

Quoted as an order of magnitude on purpose. Checked against Rusca et al.'s
published Table I it reproduces the 26 dB row under the paper's dead-time convention
and the 46 dB row within 5 percent (Round 80; the "2-3x conservative" recorded until
then was a test channel that applied the detector twice). What no accuracy question
touches: at Round 46's 2,000,000 pulses (12,442 sifted bits) the single-photon lower
bound ``s^l_{Z,1}`` is NEGATIVE, so no composable key existed there at any parameter
setting, and no factor can rescue a negative count. The raise from 200,000 to 2,000,000 therefore rested on a threshold
that did not survive checking. ``QKDConfig.finite_key_block`` names the block a fibre key is computed on
(since Round 80); what THIS module reports either way is the
asymptotic decoy bound, a different quantity, labelled as one.

This is the physical substrate for WS1 (AI-QKD): the optimizer
(:mod:`~qsh.qkd.optimize`) tunes parameters here to maximise SKR / minimise QBER.
A small Qiskit circuit demo is provided in :func:`bb84_circuit_demo` to show the
quantum mechanics explicitly; the Monte-Carlo path scales to long keys.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .channel import ChannelParams, compose_independent_errors, dead_time_factor, intrinsic_qber


def e_det_for_bound(params: ChannelParams) -> float:
    """`e_det` as Ma et al. define it: the error rate on DETECTED SIGNAL photons.

    Misalignment plus the eavesdropper's disturbance, and deliberately NOT the dark-count term -
    `_decoy_secure_fraction` adds the background back as `e0 * y0`, so including it here charges it
    twice. `intrinsic_qber` is the right quantity for the OBSERVED QBER a panel displays and the
    wrong one for this bound; the two differ by that background term (scaled by 1 - 0.5 f when an
    eavesdropper is present, since both compose her disturbance the same way).

    Intercept-resend on a fraction f of pulses disturbs a detected signal photon at 0.25 * f, the
    textbook BB84 figure, independently of misalignment - so the two are COMPOSED, exactly as
    `intrinsic_qber` composes them (they were added until 2026-10-24).
    """
    return min(0.5, compose_independent_errors(params.misalignment, 0.25 * params.eve_intercept_fraction))


def _h2(x: float) -> float:
    """Binary entropy H2(x)."""
    if x <= 0 or x >= 1:
        return 0.0
    return float(-x * np.log2(x) - (1 - x) * np.log2(1 - x))


def signal_qber(params: ChannelParams, mu: float) -> float:
    """The OBSERVED QBER of the signal states, ``E_mu`` (Ma, Qi, Zhao & Lo 2005, Eq. 11).

    ``E_mu = (e0 Y0 + e_det (1 - exp(-eta mu))) / Q_mu`` with ``Q_mu = Y0 + 1 - exp(-eta mu)``,
    ``Y0 = 2 p_dark`` (two detectors) and ``e0 = 1/2``. It is exactly the ``E_mu`` that
    `_decoy_secure_fraction` puts into the rate, so the QBER a run reports, the abort test and the
    bound now share one number. Until Round 75 the decoy path reported `intrinsic_qber`, whose
    background term is ``0.5 p_dark / eta`` - one detector, and a whole photon per pulse where the
    source sends mu - which read 6 percent low at 50 km, 1.5x low at 100 km and 2.8x low at 140 km.
    `quantumSim.ts::signalQber` is the browser twin.
    """
    eta = params.transmittance()
    y0 = 2.0 * params.dark_count_prob
    q_mu = y0 + 1.0 - float(np.exp(-eta * mu))
    if q_mu <= 0.0:
        return 0.5
    return float(min(0.5, (0.5 * y0 + e_det_for_bound(params) * (1.0 - float(np.exp(-eta * mu))))
                     / q_mu))


def _decoy_secure_fraction(eta: float, mu: float, nu: float, e_det: float, y0: float,
                           f_ec: float, sift_ratio: float, vacuum: bool = False
                           ) -> tuple[float, float, float]:
    """Decoy-state secret-key rate per pulse: Ma, Qi, Zhao & Lo 2005, one decoy (section 3.5, Eq. 41)
    or, with ``vacuum``, a vacuum state as well (section 3.4, Eqs. 34 and 37).

    ``vacuum=True`` IS FOR A SOURCE THAT SENDS THE VACUUM (Round 77). Micius did - "a high mu_s, a
    moderate mu_1 and a zero mu_2 (vacuum), sent with probabilities of 50%, 25%, and 25%" (Liao et
    al. 2017) - so its receiver measures the vacuum yield Y0, and section 3.4's Vacuum+Weak estimate
    may use it::

        Y1 >= mu / (mu nu - nu^2) * (Q_nu e^nu - Q_mu e^mu nu^2 / mu^2 - (mu^2 - nu^2) / mu^2 * Y0)
        e1 <= (E_nu Q_nu e^nu - e0 Y0) / (Y1 nu)

    It is the estimator this function ran until Round 75 for every link, when it was replaced on the
    grounds below; it is right exactly when the vacuum is sent, and the one-decoy form when it is not.

    WHICH PROTOCOL THIS IS. The protocol sends a signal and ONE weak decoy, so the vacuum yield Y0 is
    never measured. Section 3.5's "tighter bound" handles that by letting Eve choose Y0, and argues
    "it is advantageous for Eve to pick Y0 to be zero"; Eq. (41) is section 3.4's estimator with Y0 = 0:

        Y1 >= mu / (mu nu - nu^2) * (Q_nu e^nu - Q_mu e^mu nu^2 / mu^2)
        e1 <= E_nu Q_nu e^nu / (Y1 nu)

    The OBSERVED gains and error rates (Q_mu, Q_nu, E_mu, E_nu) still carry the channel's real
    background `y0`, because those are what a receiver measures; only the estimate stops assuming it.

    UNTIL ROUND 75 this used section 3.4's Vacuum+Weak estimator with `y0 = 2 * dark_count_prob`
    supplied from the model - a vacuum yield the protocol has no way to learn. Its own docstring
    said so and called the result "tighter than section 3.5" without saying by how much: measured at
    the shipped intensities, 1.3 percent at 50 km, 12.6 percent at 100 km, 40 percent at 120 km, and a
    maximum distance of 140.9 km against 134.7 km here.

    A signal (``mu``) + decoy (``nu``) intensity pair lower-bounds the single-photon yield ``Y1`` and
    upper-bounds the single-photon error ``e1``; the GLLP rate then keeps only the *secure* single-photon
    contribution: ``R = q [ Q1 (1 - H2(e1)) - f Q_mu H2(E_mu) ]``. The decoy intensity ``nu`` genuinely
    moves the rate through the tightness of the Y1/e1 bounds. Returns ``(skr_per_pulse, E_mu, e1_upper)``.
    """
    e0 = 0.5                                             # dark counts are unbiased (random) errors
    q_mu = y0 + 1.0 - float(np.exp(-eta * mu))           # overall signal gain
    q_nu = y0 + 1.0 - float(np.exp(-eta * nu))           # overall decoy gain
    if q_mu <= 0.0:
        return 0.0, 0.5, 0.5
    e_mu = (e0 * y0 + e_det * (1.0 - float(np.exp(-eta * mu)))) / q_mu
    if mu <= nu or q_nu <= 0.0:                          # decoy must be strictly weaker than the signal
        return 0.0, e_mu, 0.5
    e_nu = (e0 * y0 + e_det * (1.0 - float(np.exp(-eta * nu)))) / q_nu
    # single-photon yield lower bound + error upper bound: one decoy and Y0 left to Eve (Eq. 41), or
    # the measured vacuum yield (Eqs. 34, 37) when the vacuum state is sent
    y0_known = y0 if vacuum else 0.0
    y1 = max(0.0, (mu / (mu * nu - nu * nu)) * (
        q_nu * float(np.exp(nu)) - (nu * nu) / (mu * mu) * q_mu * float(np.exp(mu))
        - (mu * mu - nu * nu) / (mu * mu) * y0_known))
    q1 = y1 * mu * float(np.exp(-mu))                    # secure single-photon gain
    e1 = (min(0.5, max(0.0, (e_nu * q_nu * float(np.exp(nu)) - e0 * y0_known) / (y1 * nu)))
          if y1 > 0.0 else 0.5)
    r = q1 * (1.0 - _h2(e1)) - f_ec * q_mu * _h2(e_mu)   # GLLP single-photon rate per pulse
    return max(0.0, r) * sift_ratio, e_mu, e1


@dataclass
class QKDResult:
    """Outcome of a BB84 session."""

    sifted_bits: int
    qber: float
    secret_key_rate: float        # bits of secure key per channel use
    secure_key_bits: int          # finite key of the run's block (decoy path, Round 80; Rusca et al. 2018's formula)
    sifted_key: np.ndarray        # Bob's sifted key (pre error-correction), for demos
    params: ChannelParams
    block_pulses: float | None = None   # the block `secure_key_bits` is the finite key of (Round 80)
    chsh_s: float | None = None         # E91's CHSH S, which decides its key; None for BB84 (Round 80)


def _qkd_cfg():
    """The shipped QKD config, imported lazily so this module stays importable standalone."""
    from ..config import get_config

    return get_config().qkd


@dataclass
class QKDParams:
    """Tunable protocol parameters the optimizer (:mod:`~qsh.qkd.optimize`) searches over.

    ``basis_prob`` = P(Z basis): biased-basis (efficient) BB84 raises the sift ratio ``p^2+(1-p)^2``
    above 0.5 (Lo-Chau-Ardehali 2005). ``mu_signal`` = decoy-state signal mean photon number: higher mu
    means more detections but more PNS-leakable multi-photon pulses (a QBER penalty) -> a genuine optimum
    near ~0.5. ``pp_threshold`` = post-processing QBER abort threshold. When ``run_bb84`` is called with
    ``qkd_params=None`` these have no effect (the legacy uniform-basis path runs unchanged).

    THE DEFAULTS ARE READ FROM CONFIG, not spelled here. They were `mu_signal = 0.5` and
    `mu_decoy = 0.1` as literals, and every production surface constructs a bare ``QKDParams()`` -
    so when Round 47 moved the shipped intensities to the finite-key optimum in
    ``QKDConfig``, the browser picked them up from ``config.defaults.json`` and every Python caller
    went on using 0.5 / 0.1 from this dataclass. That is the fourth instance of one fix reaching one
    language, found by the cross-language rate identity in
    ``tests/test_the_browser_computes_the_bound_the_page_names.py`` rather than by reading."""

    mu_signal: float = field(default_factory=lambda: _qkd_cfg().mu_signal)
    mu_decoy: float = field(default_factory=lambda: _qkd_cfg().mu_decoy)
    basis_prob: float = field(default_factory=lambda: _qkd_cfg().basis_prob)
    pp_threshold: float = field(default_factory=lambda: _qkd_cfg().pp_threshold)
    #: Whether the source also sends the vacuum state, which lets the bound use the measured vacuum
    #: yield (`_decoy_secure_fraction`), and how often it sends signal and decoy (the vacuum takes the
    #: rest). The probabilities set the mix of clicks the dead time sees; the asymptotic rate is per
    #: pulse at the signal intensity, as before. Defaults: the fibre's one decoy, sent as often as the
    #: signal. `satellite_comms` passes the downlink profile's (Micius: 0.5 / 0.25, vacuum). Round 77.
    vacuum_decoy: bool = False
    p_signal: float = 0.5
    p_decoy: float = 0.5


#: The fibre's two intensity pairs (Round 84): "block_key" is `QKDConfig.mu_signal` / `mu_decoy`, more
#: key on the default block; "first_key" is `QKDConfig.first_key_mu_*`, the fewest pulses to any key.
#: Twin of `INTENSITY_PRESETS` in web/src/lib/quantumSim.ts.
INTENSITY_PRESETS = ("block_key", "first_key")


def fibre_source(preset: str | None = None) -> QKDParams:
    """The fibre's one-decoy source at the intensity pair `preset` names (None: the configured default).

    Everything but the two intensities is the bare `QKDParams()`, so "block_key" is exactly the source
    every fibre caller ran before Round 84. Twin of `fibreIntensities` in the browser.
    """
    q = _qkd_cfg()
    name = q.intensity_preset if preset is None else str(preset)
    if name == "block_key":
        return QKDParams(mu_signal=q.mu_signal, mu_decoy=q.mu_decoy)
    if name == "first_key":
        return QKDParams(mu_signal=q.first_key_mu_signal, mu_decoy=q.first_key_mu_decoy)
    raise ValueError(f"intensities {name!r}: one of {INTENSITY_PRESETS}")


def click_mix(qkd_params: QKDParams, q_mu: float, q_nu: float, y0: float) -> float:
    """Bob's detection probability per pulse, averaged over what Alice sends: signal, decoy and (the
    remaining share) vacuum. `quantumSim.ts::clickMix` is the twin."""
    p_s, p_d = float(qkd_params.p_signal), float(qkd_params.p_decoy)
    return p_s * q_mu + p_d * q_nu + max(0.0, 1.0 - p_s - p_d) * y0


def run_bb84(
    n_pulses: int = 100_000,
    params: ChannelParams | None = None,
    *,
    error_correction_eff: float = 1.16,   # f_EC, real Cascade/LDPC overhead (>1)
    seed: int | None = None,
    qkd_params: QKDParams | None = None,
    entropy: str | None = None,           # "qrng" -> seed the basis/bit choices from the quantum RNG
    block_pulses: float | None = None,    # the block the finite key is computed on; None -> n_pulses
    eps_sec: float | None = None,         # its security parameter; None -> QKDConfig.finite_key_eps_sec
    deviation: str | None = None,         # its statistics; None -> QKDConfig.finite_key_deviation
) -> QKDResult:
    """Simulate a decoy-state BB84 session over ``n_pulses`` channel uses.

    ``qkd_params`` (a :class:`QKDParams`) turns on the decoy-state + efficient-BB84 model the optimizer
    tunes; ``None`` keeps the original uniform-basis behaviour byte-for-byte. ``entropy="qrng"`` derives the
    RNG seed from the (simulated) quantum RNG so the basis/bit choices have a genuine quantum entropy root.

    On the decoy path ``secure_key_bits`` is the COMPOSABLE FINITE KEY of a block of ``block_pulses``
    channel uses on this channel (Round 80): the bound the source supports, Rusca et al. 2018's for one
    decoy and Lim et al. 2014's for a source that sends the vacuum, on the block's expected counts.
    ``secret_key_rate`` stays the asymptotic bound per pulse sent.
    """
    params = params or ChannelParams()
    if entropy == "qrng":
        from ..qrng import quantum_seed
        seed = quantum_seed(seed=seed)
    rng = np.random.default_rng(seed)
    eta = params.transmittance()

    if qkd_params is None:
        # --- legacy path (unchanged: uniform bases, detection == transmittance, no explicit abort) ---
        alice_bits = rng.integers(0, 2, n_pulses)
        alice_bases = rng.integers(0, 2, n_pulses)
        bob_bases = rng.integers(0, 2, n_pulses)
        detected = rng.random(n_pulses) < eta
        sift = detected & (alice_bases == bob_bases)
        qber_phys = intrinsic_qber(params)
        pp_threshold = 1.0
    else:
        # --- decoy-state + efficient (biased-basis) BB84: the optimizable model ---
        p = float(np.clip(qkd_params.basis_prob, 0.01, 0.99))
        alice_bits = rng.integers(0, 2, n_pulses)
        alice_bases = (rng.random(n_pulses) >= p).astype(int)   # P(basis 0) = p
        bob_bases = (rng.random(n_pulses) >= p).astype(int)
        mu = max(1e-3, float(qkd_params.mu_signal))
        nu = min(max(1e-4, float(qkd_params.mu_decoy)), mu * 0.9)      # decoy strictly weaker than the signal
        # The GAIN, background included: Q_mu = Y0 + 1 - exp(-eta mu), as `quantumSim.ts::bb84` counts
        # it. This omitted Y0 until Round 75, which matters where eta mu approaches 2 p_dark.
        q_mu = 2.0 * params.dark_count_prob + 1.0 - np.exp(-mu * eta)
        q_nu = 2.0 * params.dark_count_prob + 1.0 - np.exp(-nu * eta)
        # THE DEAD TIME, Rusca et al. 2018 Eq. (B3): a click finds its detector dead with a probability
        # set by the clock and by how often the detectors click, averaged over the states Alice sends
        # (signal and decoy equally often on fibre; Round 77 added the vacuum's share). Every gain and so
        # the rate below scale by it; the QBER does not move. Round 76.
        c_dt = dead_time_factor(params, click_mix(qkd_params, q_mu, q_nu,
                                                  2.0 * params.dark_count_prob))
        # SIGNAL PULSES ONLY carry key (Round 78): a pulse is a signal with probability p_signal and
        # then detected with c_dt Q_mu, so the sifted bits are the signal states' - the way Liao et al.
        # count theirs. Until Round 78 every pulse was drawn at the signal intensity.
        p_signal = float(qkd_params.p_signal)
        detected = rng.random(n_pulses) < p_signal * c_dt * q_mu
        sift = detected & (alice_bases == bob_bases)
        # the multiphoton (PNS) insecurity is accounted for analytically by the decoy-state single-photon
        # bound (see the secure-rate tail), NOT by inflating the physical QBER. The observed QBER is the
        # model's own signal QBER E_mu - the same number the bound uses (Round 75; `signal_qber`).
        qber_phys = signal_qber(params, mu)
        pp_threshold = float(qkd_params.pp_threshold)

    bob_bits = alice_bits.copy()
    flips = rng.random(n_pulses) < qber_phys
    bob_bits = np.where(flips, 1 - bob_bits, bob_bits)

    sifted_idx = np.flatnonzero(sift)
    n_sift = sifted_idx.size
    if n_sift == 0:
        return QKDResult(0, qber_phys, 0.0, 0, np.array([], dtype=int), params)

    measured_qber = float(np.mean(alice_bits[sifted_idx] != bob_bits[sifted_idx]))
    if measured_qber > pp_threshold:
        # QBER above the post-processing threshold -> abort, no secure key
        return QKDResult(n_sift, measured_qber, 0.0, 0, bob_bits[sifted_idx], params)

    if qkd_params is None:
        # legacy GLLP secure fraction on the overall QBER: 1 - H2(e) [phase] - f*H2(e) [EC leakage]
        secure_fraction = max(
            0.0, 1.0 - _h2(measured_qber) - error_correction_eff * _h2(measured_qber)
        )
        skr = secure_fraction * (n_sift / n_pulses)
        secure_bits = int(secure_fraction * n_sift)
        block_used = None                 # no decoy bound, so no finite-key block: the legacy count
    else:
        # two-intensity decoy-state single-photon secure rate - mu_decoy genuinely tightens Y1/e1.
        # Ma et al. 2005 section 3.5, Eq. 41 (one decoy, Y0 unknown). `y0` below enters only the
        # observed gains, as the receiver would measure them; the estimate no longer assumes it.
        y0 = 2.0 * params.dark_count_prob                             # background yield (two detectors)
        sift_ratio = p * p + (1.0 - p) * (1.0 - p)                    # biased-basis reconciliation ratio
        # `params.misalignment + 0.25 * eve_intercept_fraction`, NOT `intrinsic_qber(params)` and
        # NOT the misalignment alone. In Ma et al. `e_det` is the probability a detected SIGNAL
        # photon lands in the wrong detector; the dark-count contribution is the separate `e0 * y0`
        # term inside the function.
        #
        # `intrinsic_qber` is `misalignment + 0.5 * p_dark / eta + 0.25 * eve`, so passing it charged
        # the background TWICE. THE COST DEPENDS ON THE INTENSITIES, and an earlier revision of this
        # comment gave "0.57% low on fibre, 18.9% low on the 800 km downlink" without saying which:
        # 18.9% is not a "low by" figure at any intensity pair - it is the same gap with the WRONG
        # bound as denominator, i.e. how much the fix RAISES the number, which is the convention
        # docs/verification-log.md uses. Measured both ways, at both pairs:
        #
        #   mu = 0.5   / nu = 0.1     (in force while the double charge shipped):
        #       fibre 50 km      0.5673% low   (0.5705% raise)
        #       800 km downlink 15.9152% low  (18.9276% raise)
        #   mu = 0.3416 / nu = 0.1417 (shipped; these figures are on the channel of Round 75):
        #       fibre 50 km      0.4984% low   (0.5009% raise)
        #       800 km downlink 13.6638% low  (15.8262% raise)
        #
        # So at the intensities this file ships, the double charge was 0.50% low on fibre and 13.66%
        # low on the 800 km downlink - the pair web/src/lib/clientOptiQKD.ts already records. Round 47
        # replaced it with the bare misalignment, which fixed the double charge and silently
        # unhooked the EAVESDROPPER: `intrinsic_qber` was the only path by which
        # `eve_intercept_fraction` reached the bound, since `transmittance` does not depend on it
        # and `E_mu` is modelled here rather than measured. Measured consequence in the browser,
        # which has no abort to fall back on: a full intercept-resend attack still published
        # 0.001976547 bit/pulse and 395 secure bits at QBER 0.2598, unchanged from eve = 0.
        #
        # Intercept-resend disturbs a detected signal photon at the textbook rate of 0.25, which is
        # exactly what `e_det` denotes, so Eve belongs here and the background does not.
        skr, _e_mu, _e1 = _decoy_secure_fraction(
            eta, mu, nu, e_det_for_bound(params), y0, error_correction_eff, sift_ratio,
            vacuum=bool(qkd_params.vacuum_decoy))
        # PER PULSE SENT (Round 78, the user's choice): the bound is per SIGNAL pulse, and only the
        # p_signal share of the pulses are signals - decoys and the vacuum carry no key. Until Round 78
        # the rate counted every pulse at the signal intensity, the asymptotic convention, which read
        # twice what a source sending signals on half its pulses can make. The gains it rests on are
        # dead-time corrected.
        skr *= c_dt * p_signal
        # THE KEY IS A COMPOSABLE FINITE KEY (Round 80, the user's choice, every fibre site). It was
        # the asymptotic bound times the pulses - 28,534 bits for the 2e7-pulse block at 50 km - which
        # no finite block distils: the same block's composable key, by the bound the source supports,
        # is 9,811. The rate above stays asymptotic and says so; this count is the key.
        secure_bits, block_used = _block_key_bits(params, qkd_params, error_correction_eff, n_pulses,
                                                  block_pulses, eps_sec, deviation)

    return QKDResult(
        sifted_bits=n_sift,
        qber=measured_qber,
        secret_key_rate=skr,
        secure_key_bits=secure_bits,
        sifted_key=bob_bits[sifted_idx],
        params=params,
        block_pulses=block_used,
    )


def _block_key_bits(channel: ChannelParams, source: QKDParams, f_ec: float, n_pulses: int,
                    block_pulses: float | None, eps_sec: float | None,
                    deviation: str | None = None) -> tuple[int, float]:
    """The composable finite key, in whole bits, of a block on `channel`, and the block's pulses.

    The block is `block_pulses` when the caller names one. Otherwise a FIBRE channel takes the
    configured fibre block (`QKDConfig.finite_key_block*`) and a downlink the run's own pulses - its
    stage computes the key of a pass itself.
    """
    import math

    from .finite_key import fibre_block_pulses, finite_key_over, params_for_source

    q = _qkd_cfg()
    fk = params_for_source(source, eps_sec=q.finite_key_eps_sec if eps_sec is None else float(eps_sec),
                           f_ec=f_ec, deviation=deviation)
    if block_pulses is None:
        block_pulses = (float(n_pulses) if channel.free_space is not None else
                        fibre_block_pulses(channel, fk, kind=q.finite_key_block, run_pulses=n_pulses,
                                           seconds=q.finite_key_block_seconds,
                                           pa_bits=q.finite_key_block_pa_bits))
    r = finite_key_over([(float(block_pulses), channel)], fk)
    bits = int(r.key_bits) if math.isfinite(r.key_bits) and r.key_bits > 0.0 else 0
    return bits, float(block_pulses)


def derive_shared_key(result: QKDResult, n_bytes: int = 32, *, seed: int | None = None) -> bytes:
    """Derive an n-byte symmetric key from the secure BB84 material.

    Privacy amplification is modelled by hashing the secure portion of the sifted
    key to a fixed-length output (real systems use a 2-universal hash family).
    """
    import hashlib

    if result.secure_key_bits < n_bytes * 8:
        raise ValueError(
            f"insufficient secure key: {result.secure_key_bits} bits < {n_bytes * 8} requested"
        )
    bits = result.sifted_key[: result.secure_key_bits]
    packed = np.packbits(bits).tobytes()
    return hashlib.shake_256(packed).digest(n_bytes)


def derive_block_key(result: QKDResult, key_bits: int, n_bytes: int = 32) -> bytes:
    """An n-byte key from a block whose composable length `key_bits` a finite-key bound set.

    Round 79: the satellite's key is the finite-key length of a block of link time - a pass - which
    no run simulates pulse by pulse. The run's sifted bits are the part of that block's raw key it
    did sample, hashed as `derive_shared_key` hashes; the LENGTH the check holds them to is the
    block's, because the bound, not the sample, says how much secret key the block carries.
    """
    import hashlib

    if key_bits < n_bytes * 8:
        raise ValueError(f"insufficient secure key: {key_bits} bits < {n_bytes * 8} requested")
    if result.sifted_key.size == 0:
        raise ValueError("the run sampled no sifted bits to stand in for the block's raw key")
    return hashlib.shake_256(np.packbits(result.sifted_key).tobytes()).digest(n_bytes)


def bb84_circuit_demo(n: int = 8, *, seed: int | None = None) -> dict:
    """Tiny Qiskit BB84 demo (no channel noise) showing sift + key agreement.

    Returns a dict with Alice/Bob bits, bases, and the sifted key. Only `tests/test_qkd.py` calls it.
    """
    from qiskit import QuantumCircuit
    from qiskit_aer import AerSimulator

    rng = np.random.default_rng(seed)
    a_bits = rng.integers(0, 2, n)
    a_bases = rng.integers(0, 2, n)
    b_bases = rng.integers(0, 2, n)
    sim = AerSimulator()
    b_bits = []
    for i in range(n):
        qc = QuantumCircuit(1, 1)
        if a_bits[i]:
            qc.x(0)
        if a_bases[i]:
            qc.h(0)          # prepare in X basis
        if b_bases[i]:
            qc.h(0)          # measure in X basis
        qc.measure(0, 0)
        counts = sim.run(qc, shots=1, seed_simulator=int(rng.integers(1 << 30))).result().get_counts()
        b_bits.append(int(next(iter(counts))))
    match = a_bases == b_bases
    return {
        "alice_bits": a_bits.tolist(),
        "alice_bases": a_bases.tolist(),
        "bob_bases": b_bases.tolist(),
        "bob_bits": b_bits,
        "sifted_key": [int(a_bits[i]) for i in range(n) if match[i]],
    }
