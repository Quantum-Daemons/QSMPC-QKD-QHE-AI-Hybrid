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
    #: Other pairings of a rate and a channel loss the same paper states for the same experiment, each placed with the
    #: point's own receiver and detector terms and set against the same bound (recorded, never a separate verdict).
    alternatives: list[tuple[str, Stated, Stated]] = field(default_factory=list)
    #: Inputs the formula needs that sit in a part of the paper not yet read (a supplement behind a download).
    unread: list[str] = field(default_factory=list)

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
    if p.has("receiver_loss_db"):
        receiver = p.v("receiver_loss_db")
    elif p.has("receiver_transmittance"):
        receiver = 10.0 * math.log10(1.0 / p.v("receiver_transmittance"))
    else:
        receiver = None
        missing.append("loss inside the receiver")
    if not p.has("detector_efficiency"):
        missing.append("detector efficiency")
    if missing or channel is None or receiver is None:
        return None, missing
    return channel + receiver + 10.0 * math.log10(1.0 / p.v("detector_efficiency")), []


#: Rule 4, first branch: the paper states measured gains and error rates for its decoy intensities.
MEASURED_INPUTS = ("mu", "nu", "q_mu", "q_nu", "e_mu", "e_nu", "y0", "f_ec", "basis_factor")
#: Rule 4, second branch: the decoy estimates come from the stated intensities (the second decoy's says whether the
#: vacuum is sent), the stated background yield, detector error and error-correction efficiency, on the transmittance
#: of rule 3's loss (which holds the detector efficiency). The model is the one ``qsh.qkd.bb84._decoy_secure_fraction``
#: evaluates for ``src/qsh/qkd/stike.py``: Q = Y0 + 1 - exp(-eta x), E = [Y0/2 + e_det (1 - exp(-eta x))] / Q.
MODEL_INPUTS = ("mu", "nu", "nu2", "y0", "e_det", "f_ec", "basis_factor")


def _eq3(mu: float, nu: float, q_mu: float, q_nu: float, e_mu: float, e_nu: float, y0_known: float, f: float,
         q: float) -> float:
    """Eq. 3 of Pan et al. per pulse, with the vacuum + weak decoy estimates (their Eqs. S1 to S3, Ma et al. 2005,
    section 3.4) when the vacuum yield is known, and Y0 left to Eve (section 3.5) when it is not (``y0_known = 0``)."""
    e0 = 0.5
    q1 = (mu * mu * math.exp(-mu) / (mu * nu - nu * nu)
          * (q_nu * math.exp(nu) - q_mu * math.exp(mu) * nu * nu / (mu * mu) - (mu * mu - nu * nu) / (mu * mu) * y0_known))
    if q1 <= 0.0:
        return 0.0
    e1 = mu * math.exp(-mu) * (e_nu * q_nu * math.exp(nu) - e0 * y0_known) / (nu * q1)
    e1 = min(max(e1, 0.0), 0.5)
    return max(0.0, q * q_mu * (-f * h2(e_mu) + q1 / q_mu * (1.0 - h2(e1))))


def model_gains(eta: float, x: float, y0: float, e_det: float) -> tuple[float, float]:
    """The gain and error rate the model gives an intensity ``x`` on a transmittance ``eta`` (the supplement of Pan
    et al., text above Eq. S1)."""
    gain = y0 + 1.0 - math.exp(-eta * x)
    return gain, (0.5 * y0 + e_det * (1.0 - math.exp(-eta * x))) / gain


def one_way_bound(p: Point, loss: float | None = None) -> tuple[float | None, list[str], str | None]:
    """Eq. 3 of Pan et al. (2025), per pulse. Rule 4: from the stated measured gains and error rates where the paper
    states them (the computation ``tests/test_r86_stike.py`` applies to Sun et al.'s Table S1), otherwise from the
    stated model inputs on rule 3's loss. Returns the bound, the inputs missing, and the branch used."""
    if all(p.has(n) for n in MEASURED_INPUTS):
        return _eq3(p.v("mu"), p.v("nu"), p.v("q_mu"), p.v("q_nu"), p.v("e_mu"), p.v("e_nu"), p.v("y0"), p.v("f_ec"),
                    p.v("basis_factor")), [], "the stated measured gains and error rates"
    missing = [n for n in MODEL_INPUTS if not p.has(n)]
    if loss is None:
        missing.append("the loss of rule 3")
    if missing:
        return None, missing, None
    eta = 10.0 ** (-loss / 10.0)
    mu, nu, y0, e_det = p.v("mu"), p.v("nu"), p.v("y0"), p.v("e_det")
    q_mu, e_mu = model_gains(eta, mu, y0, e_det)
    q_nu, e_nu = model_gains(eta, nu, y0, e_det)
    y0_known = y0 if p.v("nu2") == 0.0 else 0.0
    return (_eq3(mu, nu, q_mu, q_nu, e_mu, e_nu, y0_known, p.v("f_ec"), p.v("basis_factor")), [],
            "the stated model inputs (rule 4, second branch)")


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
    if p.protocol == "one-way":
        bound, miss_bound, branch = one_way_bound(p, loss)
        if branch is not None:
            out["decoy_estimates_from"] = branch
    else:
        bound, miss_bound = two_way_bound(p)
    out["bound_bit_per_pulse"] = bound
    if p.alternatives:
        out["alternatives"] = []
        for label, rate, channel in p.alternatives:
            alt = Point(p.key, label, p.source, p.protocol, {**p.stated, "rate_bps": rate, "channel_loss_db": channel})
            out["alternatives"].append({"label": label, "rate_bps": {"value": rate.value, "where": rate.where},
                                        "channel_loss_db": {"value": channel.value, "where": channel.where},
                                        "bit_per_pulse": rate_per_pulse(alt)[0], "loss_db": loss_db(alt)[0],
                                        "at_or_below_bound": None if bound is None else rate_per_pulse(alt)[0] <= bound})
    if bound is None and p.unread:
        out["verdict"] = "pending"
        out["missing"] = miss_bound
        out["unread"] = p.unread
        return out
    if bound is None:
        out["verdict"] = "placed, bound not computable"
        out["missing"] = miss_bound
    else:
        out["verdict"] = "placed, at or below its bound" if rpp <= bound else "placed, above its bound"
        out["missing"] = []
    return out


#: Filled from each paper after the pre-registration was frozen (commit e35157e6), one ``Stated`` per value with its
#: place. Read on 2026-12-10: Pan et al. at PMC11844744 (the article page), Sun et al. at arXiv:2602.06624v1 (HTML,
#: with its supplement), Chen, Pan and Guo at the MDPI article page, Zhang et al. at the Nature article page and its
#: Tables 1 and 2.
S = Stated
_PAN = "Pan et al., Sci. Adv. 11, eadt4627 (2025)"
_PAN_COMMON = {
    "clock_hz": S(1.25e9, "Methods, para. 1: 'a repetition rate of 1.25 GHz'"),
    "attenuation_db_per_km": S(0.2, "Methods, para. 1: 'a standard telecommunication fiber that exhibited a loss of "
                                    "0.2 dB/km' (stated with the 104.8 km run; the same fibre type throughout)"),
    "receiver_loss_db": S(6.5, "Methods, para. 1: 'an optical loss of 6.5 dB at Bob's end'"),
    "detector_efficiency": S(0.20, "Methods, para. 1: 'a detection efficiency of 20%'"),
    "mu": S(0.6, "Methods, para. 1: signal state mu = 0.6"),
    "nu": S(0.2, "Methods, para. 1: decoy state nu1 = 0.2 (nu2 = 0, the vacuum)"),
    "f_ec": S(1.05, "Methods, last para.: 'The error correction efficiency f was 1.05'"),
    "basis_factor": S(0.5, "Results, after Eq. 3: q = 1/2"),
    "dark_count": S(1.2e-6, "Methods, para. 1: two InGaAs/InP detectors, 'a dark count rate of 1.2 x 10^-6'"),
}
#: Read from the supplement (sciadv.adt4627_sm.pdf, PMC11844744's copy, CC BY-NC 4.0) on 2026-12-10, after the
#: pre-registration was frozen and before any bound of P1 to P3 was computed. Its Table S1 lists the inputs of the
#: paper's modelled secrecy capacity, not measured gains per intensity, so rule 4's second branch applies.
_PAN_SUPPLEMENT = {
    "e_det": S(0.013, "Supplement, Table S1: 'The intrinsic detector error rate' e_det = 1.3%"),
    "y0": S(2.4e-6, "Supplement, text above Eq. S1: 'Y0 = 2p_d is the yield in the absence of signal photons', with "
                    "p_d = 1.2 x 10^-6 (Table S1; Methods, para. 1)"),
    "nu2": S(0.0, "Supplement, text above Eq. S1: two decoy intensities 'such that nu1 = nu and nu2 = 0'"),
}
_PAN_NOTE = ("Rule 4's second branch: the supplement's Table S1 states the inputs of the paper's modelled curve, not "
             "measured gains per intensity, so the bound is that model's value at the point's loss. The average QBER "
             "the Results state at each distance is recorded and is not an input of the model, whose intrinsic "
             "detector error is 1.3%.")
_SUN = "Sun et al., arXiv:2602.06624v1 (2026)"
_ZHANG = "Zhang et al., Light Sci. Appl. 11, 83 (2022)"
_ZHANG_COMMON = {
    "clock_hz": S(50e6, "Introduction and Fig. 2 caption: a clock rate of 50 MHz"),
    "receiver_transmittance": S(0.275, "Table 1: eta^Bob = 0.275, 'the efficiency of demodulation at Bob's end'"),
    "mu_photon_number": S(0.1, "Table 1: mean photon number 0.1/pulse"),
    "eta_alice": S(0.398, "Table 1: eta^Alice = 0.398, the transmittance at Alice's end"),
}
_ZHANG_NOTE = ("Two-way: the carriers cross the channel twice and pass Alice's station (eta^Alice), which rule 3 does not "
               "count. The detector efficiency is stated only as 'over 85%' (Fig. 2 caption), so it is not a value. "
               "Eq. 10 of this paper puts h(e_z), not h(e_x + e_z), on Eve's side, and defines g as 'the gap between Q^Eve "
               "and Q^Bob' without a value; the gain Q^Bob is not stated.")

POINTS: list[Point] = [
    Point("P1", "Pan et al. 2025, 50.3 km fibre", _PAN, "one-way", {
        **_PAN_COMMON,
        "rate_bps": S(34.08e3, "Results, 'Experimental results': '34.08 kbp ... at 50.3 km' (1-hour average)"),
        "length_km": S(50.3, "Results, 'Experimental results'"),
        "qber": S(0.0294, "Results, 'Experimental results': average QBER 2.94%"),
        **_PAN_SUPPLEMENT,
    }, note=_PAN_NOTE),
    Point("P2", "Pan et al. 2025, 81.1 km fibre", _PAN, "one-way", {
        **_PAN_COMMON,
        "rate_bps": S(11.36e3, "Results, 'Experimental results': '11.36 kbp ... at 81.1 km' (1-hour average)"),
        "length_km": S(81.1, "Results, 'Experimental results'"),
        "qber": S(0.0320, "Results, 'Experimental results': average QBER 3.20%"),
        **_PAN_SUPPLEMENT,
    }, note=_PAN_NOTE),
    Point("P3", "Pan et al. 2025, 104.8 km fibre", _PAN, "one-way", {
        **_PAN_COMMON,
        "rate_bps": S(2.38e3, "Abstract and Results: 2.38 kbps over 104.8 km (168-hour average)"),
        "length_km": S(104.8, "Abstract and Methods, para. 1"),
        "qber": S(0.0360, "Results, 'Experimental results': average QBER 3.60%"),
        **_PAN_SUPPLEMENT,
    }, note=_PAN_NOTE),
    Point("P4", "Sun et al. 2026, 1.4 km air and 10 km fibre (day 1)", _SUN, "one-way", {
        "clock_hz": S(1.25e9, "Methods, 'System details': 'a 1.25 GHz laser'"),
        "rate_bps": S(4.22e3, "Results, text on Fig. 3: 'communication rates of 4.22 kbps and 3.90 kbps' (day 1, day 2)"),
        "channel_loss_db": S(18.48, "Supplement, section 1: 'The average total channel loss over the two-day experiment "
                                    "was 18.48 dB and 17.51 dB, respectively' (day 1)"),
        "receiver_loss_db": S(6.5, "Methods, 'System details': 'The inherent optical loss at Bob's receiving end is 6.5 dB'"),
        "detector_efficiency": S(0.20, "Methods and Table S1: eta_D = 20%"),
        "mu": S(0.71, "Table S1"), "nu": S(0.28, "Table S1 (and a vacuum decoy, Methods)"),
        "q_mu": S(5.31e-4, "Table S1: signal-state gain"), "q_nu": S(2.09e-4, "Table S1: decoy-state gain"),
        "e_mu": S(0.0287, "Table S1: QBER of signal state"), "e_nu": S(0.0401, "Table S1: QBER of decoy state"),
        "y0": S(2e-6, "Supplement, after Eq. S6: Y0 = 2 p_d, with p_d = 1 x 10^-6 (Table S1)"),
        "f_ec": S(1.22, "Table S1: error correction efficiency"),
        "basis_factor": S(0.5, "Supplement, Eq. S5: q = 1/2"),
    }, note=("The paper states three channel losses: 17.83 dB (Table S1, the condition its gains belong to), and day "
             "averages of 18.48 and 17.51 dB. The point pairs each day's rate with that day's loss; the page today "
             "pairs day 1's rate with Table S1's loss. The bound comes from Table S1's gains in every pairing. Its "
             "abstract's mean QBER of 2.38% is day 2's (day 1: 3.61%)."),
        alternatives=[
            ("day 2", S(3.90e3, "Results, text on Fig. 3 (day 2)"), S(17.51, "Supplement, section 1 (day 2)")),
            ("day 1's rate at Table S1's loss (the page's pairing today)", S(4.22e3, "Results, text on Fig. 3 (day 1)"),
             S(17.83, "Table S1: total channel loss L_t")),
        ]),
    Point("P5", "Chen, Pan and Guo 2026, 50 km fibre (laboratory)", "Chen, Pan and Guo, Entropy 28(6), 707 (2026)",
          "one-way", {
        "clock_hz": S(1.25e9, "Section 3, para. 1: repetition frequency of the transmitting pulse is 1.25 GHz"),
        "rate_bps": S(56e3, "Section 3: 'approximately 56 kbps' (average one-way QSDC rate)"),
        "length_km": S(50.0, "Section 3, para. 1: transmission distance of 50 km"),
        "attenuation_db_per_km": S(0.2, "Section 3, para. 1: attenuation index 0.2 dB/km"),
        "pulse_intensity": S(0.6, "Section 3, para. 1: 'the pulse intensity is 0.6 photons per pulse' (not labelled "
                                  "signal or decoy)"),
        "qber": S(0.0155, "Section 3: average QBER approximately 1.55% (1.7% in the Conclusions)"),
    }, note="No receiver loss, detector efficiency, dark counts, decoy intensities, gains or f are stated."),
    Point("P6", "Zhang et al. 2022, 6 dB of channel", _ZHANG, "two-way", {
        **_ZHANG_COMMON,
        "rate_bps": S(22.4e3, "Table 1: Rs = 22.4 kbps (30 km row)"),
        "channel_loss_db": S(6.0, "Table 1: channel loss 6 dB (25.2 km of fibre and an attenuator)"),
        "e_x": S(0.001, "Table 1: e_x"), "e_z": S(0.0003, "Table 1: e_z"),
        "e": S(0.001, "Table 1: e_x, the error of the message carriers (X basis), as Eq. 8's e"),
    }, note=_ZHANG_NOTE),
    Point("P7", "Zhang et al. 2022, 15.8 dB of channel", _ZHANG, "two-way", {
        **_ZHANG_COMMON,
        "rate_bps": S(0.54, "Table 1: Rs = 0.54 bps (100 km row, ultra-low-loss fibre)"),
        "channel_loss_db": S(15.8, "Table 1: channel loss 15.8 dB"),
        "e_x": S(0.025, "Table 1: e_x"), "e_z": S(0.0004, "Table 1: e_z"),
        "e": S(0.025, "Table 1: e_x, the error of the message carriers (X basis), as Eq. 8's e"),
    }, note=_ZHANG_NOTE),
]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify", action="store_true", help="only check the pre-registration's hash")
    ap.add_argument("--partial", action="store_true", help="print each point's state; write no record")
    args = ap.parse_args()
    check_prereg()
    if args.verify:
        print("pre-registration hash ok")
        return 0
    if args.partial:
        for p in POINTS:
            r = verdict(p)
            print(f"{r['key']}  {r['verdict']:<32} bpp={r['bit_per_pulse']} loss={r['loss_db']} "
                  f"bound={r.get('bound_bit_per_pulse')} missing={r.get('missing')} unread={r.get('unread')}")
            for a in r.get("alternatives", []):
                print(f"      alt {a['label']}: bpp={a['bit_per_pulse']:.4g} loss={a['loss_db']:.2f} under={a['at_or_below_bound']}")
        return 0
    keys = [p.key for p in POINTS]
    if tuple(keys) != FIXED_POINTS:
        sys.exit(f"every fixed point needs exactly one entry, in order: have {keys}, want {list(FIXED_POINTS)}")
    rows = [verdict(p) for p in POINTS]
    pending = [r["key"] for r in rows if r["verdict"] not in VERDICTS]
    if pending:
        sys.exit(f"no record while a point waits for an unread part of its paper: {pending}")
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
