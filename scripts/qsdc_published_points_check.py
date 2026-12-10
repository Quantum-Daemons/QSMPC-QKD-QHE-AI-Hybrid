"""Published QSDC and quasi-QSDC points against this project's two formulas, placed only from what each paper states.

Round 86, batch 41. Pre-registered in ``references/satellite-qsdc-published-points-preregistration.md`` and frozen at
the SHA-256 below before any point was computed. The rules are that file's; this script only applies them:

* a value is used only if its paper states it, and every value carries the place it was read (``Stated.where``);
* the rate per pulse is the stated rate over the stated clock, or the paper's own per-pulse value;
* the loss is the stated total, or the stated channel plus the stated loss inside the receiver plus
  10 log10(1/stated detector efficiency); a missing term means the point is not placed, and the term is named;
* the bound is Eqs. 3 and 4 of Pan et al. (2025) for one-way points and Eq. 8 of Qi et al. (2019) for two-way points,
  from the paper's own stated inputs; a missing input means "bound not computable", and the input is named.

Nothing on the pages changes because of this check. CPU only, no network.

    python scripts/qsdc_published_points_check.py            # write docs/measurements/satellite-qsdc-published-points.json
    python scripts/qsdc_published_points_check.py --verify   # only check the pre-registration's hash
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import sys
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PREREG = ROOT / "references" / "satellite-qsdc-published-points-preregistration.md"
PREREG_SHA256 = "13250dd81271884e529a7efffae9d9e7168b23b7ff3d2956ed5ed23466a82151"
RECORD = ROOT / "docs" / "measurements" / "satellite-qsdc-published-points.json"

#: The points the pre-registration fixes, in its order. A record is written only when every one has a verdict.
FIXED_POINTS = ("P1", "P2", "P3", "P4", "P5", "P6", "P7")
#: Recorded as not comparable and never computed (the pre-registration's list, with its reasons).
NOT_COMPARABLE = {
    "Yang et al. 2025": "fidelity only, no secrecy quantity",
    "Zaunders et al. 2026": "a passive eavesdropper, a different model",
    "keyless schemes bounding Eve's share of the light (QKPC)": "a different model",
}

VERDICTS = (
    "placed, at or below its bound",
    "placed, above its bound",
    "placed, bound not computable",
    "not placed",
)


@dataclass(frozen=True)
class Stated:
    """A value its paper states, and where in the paper it was read. A value with no place is refused."""

    value: float
    where: str

    def __post_init__(self) -> None:
        if not self.where.strip():
            raise ValueError("a value with no place in its paper is an assumed value; the pre-registration refuses it")


@dataclass
class Point:
    key: str
    label: str
    source: str
    protocol: str  # "one-way" (STIKE, Eqs. 3 and 4) or "two-way" (Eq. 8)
    stated: dict[str, Stated] = field(default_factory=dict)
    note: str = ""

    def has(self, name: str) -> bool:
        return name in self.stated

    def v(self, name: str) -> float:
        return self.stated[name].value


def check_prereg() -> None:
    digest = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if digest != PREREG_SHA256:
        sys.exit(f"the pre-registration changed after it was frozen: {digest} != {PREREG_SHA256}")


def h2(x: float) -> float:
    if x <= 0.0 or x >= 1.0:
        return 0.0
    return -x * math.log2(x) - (1.0 - x) * math.log2(1.0 - x)


def rate_per_pulse(p: Point) -> tuple[float | None, list[str]]:
    if p.has("bit_per_pulse"):
        return p.v("bit_per_pulse"), []
    missing = [n for n in ("rate_bps", "clock_hz") if not p.has(n)]
    if missing:
        return None, missing
    return p.v("rate_bps") / p.v("clock_hz"), []


def loss_db(p: Point) -> tuple[float | None, list[str]]:
    """Rule 3: the stated total, or channel + receiver + 10 log10(1/detector efficiency), each stated."""
    if p.has("total_loss_db"):
        return p.v("total_loss_db"), []
    missing: list[str] = []
    if p.has("channel_loss_db"):
        channel = p.v("channel_loss_db")
    elif p.has("length_km") and p.has("attenuation_db_per_km"):
        channel = p.v("length_km") * p.v("attenuation_db_per_km")
    else:
        channel = None
        missing.append("channel loss (in dB, or a length and an attenuation)")
    if not p.has("receiver_loss_db"):
        missing.append("loss inside the receiver")
    if not p.has("detector_efficiency"):
        missing.append("detector efficiency")
    if missing or channel is None:
        return None, missing
    return channel + p.v("receiver_loss_db") + 10.0 * math.log10(1.0 / p.v("detector_efficiency")), []


def one_way_bound(p: Point) -> tuple[float | None, list[str]]:
    """Eq. 3 of Pan et al. (2025), per pulse, with vacuum + weak decoy estimates from the stated measured gains and
    error rates (the computation ``tests/test_r86_stike.py`` applies to Sun et al.'s Table S1)."""
    need = ("mu", "nu", "q_mu", "q_nu", "e_mu", "e_nu", "y0", "f_ec", "basis_factor")
    missing = [n for n in need if not p.has(n)]
    if missing:
        return None, missing
    mu, nu = p.v("mu"), p.v("nu")
    q_mu, q_nu, e_mu, e_nu = p.v("q_mu"), p.v("q_nu"), p.v("e_mu"), p.v("e_nu")
    y0, f, q = p.v("y0"), p.v("f_ec"), p.v("basis_factor")
    e0 = 0.5
    q1 = (mu * mu * math.exp(-mu) / (mu * nu - nu * nu)
          * (q_nu * math.exp(nu) - q_mu * math.exp(mu) * nu * nu / (mu * mu) - (mu * mu - nu * nu) / (mu * mu) * y0))
    if q1 <= 0.0:
        return 0.0, []
    e1 = mu * math.exp(-mu) * (e_nu * q_nu * math.exp(nu) - e0 * y0) / (nu * q1)
    e1 = min(max(e1, 0.0), 0.5)
    return max(0.0, q * q_mu * (-f * h2(e_mu) + q1 / q_mu * (1.0 - h2(e1)))), []


def two_way_bound(p: Point) -> tuple[float | None, list[str]]:
    """Eq. 8 of Qi et al. (2019) per received carrier, times the gain: Q_Bob [1 - h(e) - g h(e_x + e_z)], with g as
    the paper's own bound defines it (stated as ``g`` or as the loss ``g_loss_db`` it is computed from)."""
    need = ["gain", "e", "e_x", "e_z"]
    missing = [n for n in need if not p.has(n)]
    if not (p.has("g") or p.has("g_loss_db")):
        missing.append("g (or the loss the paper's bound computes it from)")
    if missing:
        return None, missing
    g = p.v("g") if p.has("g") else 10.0 ** (p.v("g_loss_db") / 10.0)
    return max(0.0, p.v("gain") * (1.0 - h2(p.v("e")) - g * h2(min(0.5, p.v("e_x") + p.v("e_z"))))), []


def verdict(p: Point) -> dict:
    rpp, miss_rate = rate_per_pulse(p)
    loss, miss_loss = loss_db(p)
    out: dict = {
        "key": p.key, "label": p.label, "source": p.source, "protocol": p.protocol, "note": p.note,
        "stated": {k: {"value": s.value, "where": s.where} for k, s in sorted(p.stated.items())},
        "bit_per_pulse": rpp, "loss_db": loss,
    }
    if rpp is None or loss is None:
        out["verdict"] = "not placed"
        out["missing"] = miss_rate + miss_loss
        return out
    bound, miss_bound = one_way_bound(p) if p.protocol == "one-way" else two_way_bound(p)
    out["bound_bit_per_pulse"] = bound
    if bound is None:
        out["verdict"] = "placed, bound not computable"
        out["missing"] = miss_bound
    else:
        out["verdict"] = "placed, at or below its bound" if rpp <= bound else "placed, above its bound"
        out["missing"] = []
    return out


#: Filled from each paper after the pre-registration was frozen, one ``Stated`` per value with its place.
POINTS: list[Point] = []


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify", action="store_true", help="only check the pre-registration's hash")
    args = ap.parse_args()
    check_prereg()
    if args.verify:
        print("pre-registration hash ok")
        return 0
    keys = [p.key for p in POINTS]
    if tuple(keys) != FIXED_POINTS:
        sys.exit(f"every fixed point needs exactly one entry, in order: have {keys}, want {list(FIXED_POINTS)}")
    rows = [verdict(p) for p in POINTS]
    assert all(r["verdict"] in VERDICTS for r in rows)
    record = {
        "check": "published QSDC and quasi-QSDC points against the page's two formulas",
        "preregistration": str(PREREG.relative_to(ROOT)),
        "preregistration_sha256": PREREG_SHA256,
        "points": rows,
        "not_comparable": NOT_COMPARABLE,
    }
    RECORD.write_text(json.dumps(record, indent=2, ensure_ascii=True) + "\n", encoding="ascii")
    for r in rows:
        print(f"{r['key']}  {r['verdict']:<32} {r['label']}  missing={r.get('missing')}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
