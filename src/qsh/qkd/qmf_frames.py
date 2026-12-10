"""Quantum-memory-free QSDC's frames and key pool, as bookkeeping on synthetic loss series (QSDC extension C).

Zhang et al., Light Sci. Appl. 11, 83 (2022; CC BY 4.0), Materials and methods. Frame i fixes its information length k_i
and code length n_i from the PREVIOUS frame's values, before it is sent:

    (11)  k_i / n_i <= l / n_i - I_{i-1}(A:E)        (12)  l / n_i <= I_{i-1}(A:B)

A preparing frame (the pool holds less than k_i) sends a random string and, if it decodes, adds a key of
n_i [R_i - I_i(A:E)] bits, R_i = l / n_i. A communication frame spends k_i pool bits on a one-time pad, delivers the
message if it decodes and distils a key as well; a frame that fails is resent with new key. The series stops, by the
closed form only, where I_{i-1}(A:B) <= I_{i-1}(A:E).

Inferred or assumed, and labelled so wherever shown: extension B's gain and gap (`qsh.qkd.qmf_qsdc`), the communication
state's key length (the preparing state's), frame 0's previous values (its own, a pilot), error rates linear in loss
between Table 1's two rows, and an ideal code (a frame decodes iff l / n_i <= its own I(A:B)). No frame is measured.
Pre-registered in `references/satellite-qsdc-qmf-frames-preregistration.md`; the TypeScript twin is
`web/src/lib/qmfFrames.ts`.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

from qsh.qkd.qmf_qsdc import binary_entropy, gain_bob, gap

#: Bits per frame (l) and frames per series.
FRAME_BITS = 10_000
FRAMES = 40
#: Table 1's rows as (loss dB, e_x, e_z); error rates are linear in loss between them and held outside.
ROW_LOW = (6.0, 0.001, 0.0003)
ROW_HIGH = (15.8, 0.025, 0.0004)


def error_rates(loss_db: float) -> tuple[float, float]:
    """ASSUMED: e_x and e_z linear in loss between Table 1's rows, held at the nearer row outside them."""
    (l0, x0, z0), (l1, x1, z1) = ROW_LOW, ROW_HIGH
    t = min(1.0, max(0.0, (loss_db - l0) / (l1 - l0)))
    return x0 + t * (x1 - x0), z0 + t * (z1 - z0)


def informations(loss_db: float) -> tuple[float, float]:
    """Per pulse: I(A:B) = Q_Bob [1 - h(e_x)] (an ideal code) and I(A:E) = g Q_Bob h(e_z) (Eq. 9, Q_Eve = g Q_Bob)."""
    e_x, e_z = error_rates(loss_db)
    q_bob = gain_bob(loss_db)
    return q_bob * (1.0 - binary_entropy(e_x)), gap(loss_db) * q_bob * binary_entropy(e_z)


def series(name: str, frames: int = FRAMES) -> list[float]:
    """The three pre-registered loss series, in dB: flat at 6, worse from 6 to 18, better from 18 to 6."""
    last = frames - 1
    if name == "flat":
        return [6.0 for _ in range(frames)]
    if name == "worse":
        return [6.0 + 12.0 * i / last for i in range(frames)]
    if name == "better":
        return [18.0 - 12.0 * i / last for i in range(frames)]
    raise ValueError(f"no series named {name!r}")


@dataclass(frozen=True)
class Frame:
    index: int
    loss_db: float
    state: str  # preparing, communication or stopped
    n: int
    k: int
    decoded: bool
    delivered_bits: int
    key_used_bits: int
    key_added_bits: int
    pool_before_bits: int
    pool_after_bits: int
    i_ab: float
    i_ae: float
    i_ab_previous: float
    i_ae_previous: float
    leakage_bits: float
    budget_bits: int
    eq11_fails_at_own_value: bool
    eq12_fails_at_own_value: bool


def run(losses: list[float], frame_bits: int = FRAME_BITS) -> list[Frame]:
    """Every frame of one series, in order."""
    pool = 0
    previous = informations(losses[0])  # frame 0's pilot: its own values
    stopped = False
    out: list[Frame] = []
    for i, loss in enumerate(losses):
        current = informations(loss)
        if stopped or previous[0] <= previous[1]:
            stopped = True
            out.append(Frame(i, loss, "stopped", 0, 0, False, 0, 0, 0, pool, pool, current[0], current[1],
                             previous[0], previous[1], 0.0, 0, False, False))
            continue
        n = math.ceil(frame_bits / previous[0])
        k = max(0, math.floor(frame_bits - n * previous[1]))
        communication = k > 0 and pool >= k
        decoded = frame_bits / n <= current[0]
        used = k if communication else 0
        delivered = k if communication and decoded else 0
        added = max(0, math.floor(frame_bits - n * current[1])) if decoded else 0
        before = pool
        pool = pool - used + added
        leakage = n * current[1]
        budget = frame_bits - k
        out.append(Frame(i, loss, "communication" if communication else "preparing", n, k, decoded, delivered, used, added,
                         before, pool, current[0], current[1], previous[0], previous[1], leakage, budget,
                         communication and leakage > budget, not decoded))
        previous = current
    return out


def summary(frames: list[Frame]) -> dict:
    sent = [f for f in frames if f.state != "stopped"]
    stopped_at = next((f.index for f in frames if f.state == "stopped"), None)
    return {
        "frames": len(frames), "sent": len(sent), "stopped_at": stopped_at,
        "decoded": sum(f.decoded for f in sent), "not_decoded": sum(not f.decoded for f in sent),
        "communication": sum(f.state == "communication" for f in sent),
        "eq11_fails_at_own_value": sum(f.eq11_fails_at_own_value for f in sent),
        "delivered_bits": sum(f.delivered_bits for f in sent), "key_added_bits": sum(f.key_added_bits for f in sent),
        "key_used_bits": sum(f.key_used_bits for f in sent), "pool_end_bits": frames[-1].pool_after_bits,
    }


def as_dicts(frames: list[Frame]) -> list[dict]:
    return [asdict(f) for f in frames]
