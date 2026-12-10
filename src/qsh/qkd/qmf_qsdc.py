"""Two-way QSDC's secrecy capacity as Zhang et al. 2022 compute it (QSDC extension B).

Zhang, Sun, Qi, Yin, Long and Lu, Light Sci. Appl. 11, 83 (2022; CC BY 4.0), Eq. 10:

    C_s = Q_Bob [1 - h(e_x) - g h(e_z)],

under collective attacks on single photons (the Gram-matrix bound I(A:E) = Q_Eve h(e_z)), with infinite-length codes
and no decoy states. The paper does not give Q_Bob or g as functions of loss. This module uses the forms that reproduce its
Table 2, INFERRED and labelled so: Q_Bob = mu eta_Alice eta_Bob T^2 and g = 1 / (T eta_Bob), with T = 10^(-L/10) crossed
twice. A capacity at or below zero gives no rate; at the paper's error rates that is any loss above about 18.4 dB, so this
is never extrapolated to a satellite. The page's two-way formula (Qi et al. 2019, Eq. 8) has Eve's term g h(e_x + e_z),
not g h(e_z): the two are never drawn on one figure. `page_eq8_bracket` exists only to show that difference.

Pre-registered in `references/satellite-qsdc-zhang2022-preregistration.md`; the TypeScript twin is `web/src/lib/qmfQsdc.ts`.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

#: Table 1's source and receiver: mean photon number per pulse, Alice's transmittance, Bob's demodulation efficiency.
MU, ETA_ALICE, ETA_BOB = 0.1, 0.398, 0.275
#: The system's clock, in Hz.
CLOCK_HZ = 50e6


class Refused(ValueError):
    """An input outside the model: Eq. 10 gives no value for it."""


@dataclass(frozen=True)
class Device:
    mu: float = MU
    eta_alice: float = ETA_ALICE
    eta_bob: float = ETA_BOB

    def __post_init__(self) -> None:
        if not (math.isfinite(self.mu) and self.mu > 0.0):
            raise Refused(f"the mean photon number must be positive, not {self.mu}")
        for name in ("eta_alice", "eta_bob"):
            v = getattr(self, name)
            if not (math.isfinite(v) and 0.0 < v <= 1.0):
                raise Refused(f"{name} must lie in (0, 1], not {v}")


#: Table 1's device, the default everywhere below.
DEVICE = Device()


def binary_entropy(p: float) -> float:
    if not 0.0 <= p <= 1.0:
        raise Refused(f"a probability must lie in [0, 1], not {p}")
    if p in (0.0, 1.0):
        return 0.0
    return -p * math.log2(p) - (1.0 - p) * math.log2(1.0 - p)


def _transmittance(loss_db: float) -> float:
    if not (math.isfinite(loss_db) and loss_db >= 0.0):
        raise Refused(f"a channel loss must be finite and not negative, not {loss_db}")
    return 10.0 ** (-loss_db / 10.0)


def _check_errors(e_x: float, e_z: float) -> None:
    for name, e in (("e_x", e_x), ("e_z", e_z)):
        if not (math.isfinite(e) and 0.0 <= e <= 0.5):
            raise Refused(f"{name} must lie in [0, 1/2], not {e}")


def gain_bob(loss_db: float, device: Device = DEVICE) -> float:
    """INFERRED: Q_Bob = mu eta_Alice eta_Bob T^2 (the channel crossed twice)."""
    t = _transmittance(loss_db)
    return device.mu * device.eta_alice * device.eta_bob * t * t


def gap(loss_db: float, device: Device = DEVICE) -> float:
    """INFERRED: g = 1 / (T eta_Bob), the gap between Q_Eve and Q_Bob."""
    return 1.0 / (_transmittance(loss_db) * device.eta_bob)


def secrecy_capacity(loss_db: float, e_x: float, e_z: float, device: Device = DEVICE) -> float:
    """Eq. 10, signed: C_s = Q_Bob [1 - h(e_x) - g h(e_z)], in bits per pulse."""
    _check_errors(e_x, e_z)
    return gain_bob(loss_db, device) * (1.0 - binary_entropy(e_x) - gap(loss_db, device) * binary_entropy(e_z))


def secure_rate_bound(loss_db: float, e_x: float, e_z: float, device: Device = DEVICE, clock_hz: float = CLOCK_HZ) -> float | None:
    """C_s times the clock, in bits per second; None where C_s <= 0 (no rate, by the closed form)."""
    c = secrecy_capacity(loss_db, e_x, e_z, device)
    return c * clock_hz if c > 0.0 else None


def zero_capacity_loss(e_x: float, e_z: float, device: Device = DEVICE, lo: float = 0.0, hi: float = 60.0) -> float:
    """The loss in dB at which Eq. 10's C_s reaches zero, by bisection to 1e-9 dB (C_s falls as the loss grows)."""
    if not (secrecy_capacity(lo, e_x, e_z, device) > 0.0 >= secrecy_capacity(hi, e_x, e_z, device)):
        raise Refused(f"C_s does not cross zero between {lo} and {hi} dB at e_x = {e_x}, e_z = {e_z}")
    while hi - lo > 1e-9:
        mid = 0.5 * (lo + hi)
        if secrecy_capacity(mid, e_x, e_z, device) > 0.0:
            lo = mid
        else:
            hi = mid
    return 0.5 * (lo + hi)


def page_eq8_bracket(loss_db: float, e_x: float, e_z: float, g: float | None = None) -> float:
    """The page's two-way form for comparison only (Qi et al. 2019, Eq. 8): 1 - h(e_x) - g h(e_x + e_z), g = 10^(L/10)."""
    _check_errors(e_x, e_z)
    g = 10.0 ** (loss_db / 10.0) if g is None else g
    return 1.0 - binary_entropy(e_x) - g * binary_entropy(min(0.5, e_x + e_z))
