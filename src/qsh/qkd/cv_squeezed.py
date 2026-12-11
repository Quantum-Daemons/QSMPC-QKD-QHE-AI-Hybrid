"""Squeezed-light direct communication under a passive eavesdropper: Zaunders et al.'s closed forms (QSDC extension A).

Zaunders et al., arXiv:2612.07575 (2026; CC BY 4.0). Bob sends squeezed light with a Gaussian displacement on the squeezed
quadrature, Alice measures it by homodyne detection, and over a pure-loss channel (an entangling cloner with W = 1) Alice's
record is uncorrelated with Eve's. This module computes the paper's equations (4), (5), (6), (32) and (33), the apparent
capacity of uncorrelated finite records, and a gate on the shot-noise level of Alice's record, the authors' partial check.
Nothing else: the model is passive only, the paper's loss came from a variable attenuator, and a loss above its highest
measured 27.14 dB is refused, so there is no extrapolation to a satellite's loss.

Pre-registered in `references/satellite-qsdc-zaunders-preregistration.md`; the TypeScript twin is `web/src/lib/cvSqueezed.ts`,
which follows the same steps in the same order, so the two agree to rounding.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

#: The paper's epsilon_BER and epsilon (its main text sets both to 1e-9).
EPSILON = 1e-9
#: The paper's highest measured loss, in dB; above it this module gives no value.
HIGHEST_MEASURED_LOSS_DB = 27.14
#: The gate's half-width, in standard deviations of the sample variance (the pre-registration's 5).
GATE_SIGMAS = 5.0

_HALF_LOG_TWO_PI = 0.5 * math.log(2.0 * math.pi)


class Refused(ValueError):
    """An input outside the model: the closed forms give no value for it."""


def log_gamma(x: float) -> float:
    """ln Gamma(x) for x > 0: Stirling's series from 15 up, the recurrence below it (the TypeScript twin is the same)."""
    if not x > 0.0 or not math.isfinite(x):
        raise Refused(f"log_gamma needs a finite positive argument, not {x}")
    shift = 0.0
    while x < 15.0:
        shift += math.log(x)
        x += 1.0
    inv = 1.0 / x
    inv2 = inv * inv
    series = inv * (1.0 / 12.0 - inv2 * (1.0 / 360.0 - inv2 * (1.0 / 1260.0 - inv2 / 1680.0)))
    return (x - 0.5) * math.log(x) - x + _HALF_LOG_TWO_PI + series - shift


def _log_choose(n: int, k: int) -> float:
    return log_gamma(n + 1.0) - log_gamma(k + 1.0) - log_gamma(n - k + 1.0)


def _check_eta(eta: float) -> None:
    if not (math.isfinite(eta) and 0.0 < eta <= 1.0):
        raise Refused(f"the transmission must lie in (0, 1], not {eta}")


def _check_eps(eps: float) -> None:
    if not (math.isfinite(eps) and 0.0 < eps < 1.0):
        raise Refused(f"epsilon must lie in (0, 1), not {eps}")


def v_sqz(squeezing_db: float) -> float:
    """e^{-4r} for a squeezing of `squeezing_db` dB (the paper defines V_sqz = e^{-4r})."""
    if not (math.isfinite(squeezing_db) and squeezing_db > 0.0):
        raise Refused(f"the squeezing must be above 0 dB, not {squeezing_db}")
    return 10.0 ** (-squeezing_db / 10.0)


def mutual_information(eta: float, squeezing_db: float) -> float:
    """Equation (4): I(B:A) = -1/2 log2[1 - eta (1 - e^{-4r})], in bits per channel use."""
    _check_eta(eta)
    return -0.5 * math.log2(1.0 - eta * (1.0 - v_sqz(squeezing_db)))


def bit_error(eta: float, squeezing_db: float) -> float:
    """Equation (5): e_C = (1/pi) arccos sqrt(eta (1 - e^{-4r})), the sign-binned bit-error rate."""
    _check_eta(eta)
    return math.acos(math.sqrt(eta * (1.0 - v_sqz(squeezing_db)))) / math.pi


def binary_entropy(p: float) -> float:
    if not 0.0 <= p <= 1.0:
        raise Refused(f"a probability must lie in [0, 1], not {p}")
    if p in (0.0, 1.0):
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def capacity(e_c: float) -> float:
    """Equation (6): C_B = 1 - H(e_C), in bits per channel use."""
    return 1.0 - binary_entropy(e_c)


def bit_error_from_capacity(c: float) -> float:
    """The e_C in [0, 1/2] at which equation (6) gives capacity `c`, by bisection to 1e-15."""
    if not (math.isfinite(c) and 0.0 <= c <= 1.0):
        raise Refused(f"a capacity must lie in [0, 1], not {c}")
    lo, hi = 0.0, 0.5  # capacity falls from 1 at 0 to 0 at 1/2
    while hi - lo > 1e-15:
        mid = 0.5 * (lo + hi)
        if capacity(mid) > c:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def majority_error(n_c: int, e_c: float) -> float:
    """The left side of equation (32): a majority vote over an odd repetition of length n_c errs with this probability."""
    if n_c < 1 or n_c % 2 == 0:
        raise Refused(f"the repetition length must be odd and positive, not {n_c}")
    if not 0.0 <= e_c < 0.5:
        raise Refused(f"no repetition code reaches a bit-error rate of {e_c}")
    if e_c == 0.0:
        return 0.0
    j0 = (n_c + 1) // 2  # ceil(n_c / 2) for odd n_c
    log_first = _log_choose(n_c, j0) + j0 * math.log(e_c) + (n_c - j0) * math.log1p(-e_c)
    odds = e_c / (1.0 - e_c)
    total, term, j = 1.0, 1.0, j0
    while j < n_c:
        term *= (n_c - j) / (j + 1.0) * odds
        total += term
        j += 1
        if term < 1e-17 * total:
            break
    return math.exp(log_first) * total


def smallest_odd_repetition(e_c: float, eps: float = EPSILON) -> int:
    """Equation (32): the smallest odd n_c whose majority vote errs with probability at most `eps`."""
    _check_eps(eps)
    if not 0.0 <= e_c < 0.5:
        raise Refused(f"no repetition code reaches a bit-error rate of {e_c}")
    if majority_error(1, e_c) <= eps:
        return 1
    lo, hi = 0, 1  # lengths 2k + 1; lo fails, hi is searched upward until it passes
    while majority_error(2 * hi + 1, e_c) > eps:
        lo, hi = hi, 2 * hi
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if majority_error(2 * mid + 1, e_c) <= eps:
            hi = mid
        else:
            lo = mid
    n_c = 2 * hi + 1
    if not (majority_error(n_c, e_c) <= eps < majority_error(n_c - 2, e_c)):
        raise ArithmeticError(f"the odd-length search did not settle at {n_c}")
    return n_c


def block_failure(n: int, n_c: int) -> float:
    """The left side of equation (33): P(x < n_c) + P(x > n - n_c) for x ~ Bin(n, 1/2), equal to 2 P(x <= n_c - 1)."""
    if n_c < 1 or n < 2 * n_c:
        raise Refused(f"a block of {n} bits cannot hold {n_c} of each value")
    k = n_c - 1
    log_first = _log_choose(n, k) - n * math.log(2.0)
    total, term, j = 1.0, 1.0, k
    while j > 0:
        term *= j / (n - j + 1.0)
        total += term
        j -= 1
        if term < 1e-17 * total:
            break
    return 2.0 * math.exp(log_first) * total


def block_size(n_c: int, eps: float = EPSILON) -> int:
    """Equation (33): the smallest block n for which every value appears at least n_c times, except with probability eps."""
    _check_eps(eps)
    lo, step = 2 * n_c - 1, 1  # lo fails (a block below 2 n_c always fails)
    hi = 2 * n_c
    while block_failure(hi, n_c) > eps:
        lo, hi, step = hi, hi + step, 2 * step
    while hi - lo > 1:
        mid = (lo + hi) // 2
        if block_failure(mid, n_c) <= eps:
            hi = mid
        else:
            lo = mid
    if not (block_failure(hi, n_c) <= eps and (hi == 2 * n_c or block_failure(hi - 1, n_c) > eps)):
        raise ArithmeticError(f"the block search did not settle at {hi}")
    return hi


def apparent_capacity(n_samples: int) -> float:
    """The expected capacity measured between two uncorrelated records of N samples: about 1/(2 N ln 2)."""
    if n_samples < 2:
        raise Refused("an apparent capacity needs at least two samples")
    return 1.0 / (2.0 * n_samples * math.log(2.0))


@dataclass(frozen=True)
class GateResult:
    passed: bool
    samples: int
    variance: float
    half_width: float


def shot_noise_gate(record: Sequence[float]) -> GateResult:
    """The authors' partial check: Alice's record, in shot-noise units, must sit at the shot-noise level.

    Passes only if the unbiased sample variance s^2 satisfies |s^2 - 1| <= 5 sqrt(2/(N - 1)), the large-N band of
    (N - 1) s^2 ~ chi^2_{N-1}. It is not a security proof: excess noise below the band passes.
    """
    n = len(record)
    if n < 2:
        raise Refused("the gate needs at least two samples")
    total = 0.0
    for x in record:  # plain sums in the TypeScript twin's order
        total += float(x)
    mean = total / n
    ss = 0.0
    for x in record:
        ss += (float(x) - mean) * (float(x) - mean)
    variance = ss / (n - 1)
    half = GATE_SIGMAS * math.sqrt(2.0 / (n - 1))
    return GateResult(passed=abs(variance - 1.0) <= half, samples=n, variance=variance, half_width=half)


@dataclass(frozen=True)
class Point:
    loss_db: float
    squeezing_db: float
    eta: float
    mutual_information: float
    bit_error: float
    capacity: float
    repetition_length: int
    block_size: int
    effective_rate: float


def point(loss_db: float, squeezing_db: float, eps: float = EPSILON) -> Point:
    """Every closed form at one loss, refused above the paper's highest measured loss."""
    if not (math.isfinite(loss_db) and 0.0 <= loss_db <= HIGHEST_MEASURED_LOSS_DB):
        raise Refused(f"{loss_db} dB lies outside the paper's measured losses (up to {HIGHEST_MEASURED_LOSS_DB} dB)")
    eta = 10.0 ** (-loss_db / 10.0)
    e_c = bit_error(eta, squeezing_db)
    n_c = smallest_odd_repetition(e_c, eps)
    n = block_size(n_c, eps)
    return Point(loss_db=loss_db, squeezing_db=squeezing_db, eta=eta, mutual_information=mutual_information(eta, squeezing_db),
                 bit_error=e_c, capacity=capacity(e_c), repetition_length=n_c, block_size=n, effective_rate=1.0 / n)
