"""False alarms of a QBER monitor on honest commercial QKD measurements when the operating condition shifts.

Runs the check that ``references/telecom-qkd-honest-false-alarms-preregistration.md`` fixes, on the IrelandQCI record
(Zenodo 21792844, CC BY 4.0). Every row of that record is an honest measurement, so every alarm counted here is a false
alarm; nothing here detects, or claims to detect, an attack.

The monitor, the splits, the key filter, the tests and the decisions are the pre-registration's, and this file was
committed with it before any QBER or key-rate value of the record was read. It stops if the pre-registration's bytes
differ from the SHA-256 pinned below, or if a data file's MD5 differs from the record's checksum.

    QSH_DATA_ROOT=<data-full> python scripts/qkd_honest_false_alarm_check.py           # run, write the record
    python scripts/qkd_honest_false_alarm_check.py --verify                             # the hash only
    QSH_DATA_ROOT=<data-full> python scripts/qkd_honest_false_alarm_check.py --check    # recompute, compare
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.stats import beta, binomtest, fisher_exact

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qsh.models.datasets import raw  # noqa: E402

PREREG = ROOT / "references" / "telecom-qkd-honest-false-alarms-preregistration.md"
PREREG_SHA256 = "415d61297d5f2df8bd37300720e8720f69798a13b8a7d3acce5fb97b8afd8cb6"
RECORD = ROOT / "docs" / "measurements" / "irelandqci-honest-false-alarms.json"
DOI = "10.5281/zenodo.21792844"
LICENCE = "CC BY 4.0"
ATTRIBUTION = "IrelandQCI Project / CONNECT Centre, Trinity College Dublin"

SEED = 20261210
ALPHA = 0.01
N_SHIFTED = 15
LEVEL = 0.05 / N_SHIFTED
REPORT_CONFIDENCE = 0.95
MIN_REFERENCE_ROWS = 10
MAD_TO_SIGMA = 1.4826
QUANTILE = 0.99

#: The three families and their files, as the pre-registration fixes them. The first file of each is the calibration
#: condition; the rest are the shifted conditions.
FAMILIES: dict[str, list[tuple[str, str]]] = {
    "A": [("baseline", "characterisation_perturbation_baseline.csv")]
    + [(c, f"characterisation_perturbation_{c}.csv")
       for c in ("1s_settling", "2s_settling", "5s_settling", "20s_settling", "continuous", "continuous_noisy",
                 "random")],
    "B0": [("no_signal", "baseline_no_signal_no_added_fibre_full_sweep.csv")]
    + [(f"injected_{p}dbm", f"roadm_{p}dbm_injected_signal_no_added_fibre_full_sweep.csv") for p in (3, 7, 9, 12)],
    "B50": [("no_signal", "baseline_no_signal_50km_added_fibre_full_sweep.csv")]
    + [(f"injected_{p}dbm", f"roadm_{p}dbm_injected_signal_50km_added_fibre_full_sweep.csv") for p in (3, 7, 9, 12)],
}
FAMILY_LABELS = {
    "A": "perturbation, Toshiba LE research, no added fibre",
    "B0": "coexistence, Toshiba MU, no added fibre",
    "B50": "coexistence, Toshiba MU, 50 km of added fibre",
}


@dataclass(frozen=True)
class Row:
    position: int  # in file order
    setting: float
    qber: float
    key_rate: float


def check_prereg() -> str:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        sys.exit(f"the pre-registration changed: {got} != {PREREG_SHA256}")
    return got


def data_dir() -> Path:
    return raw("irelandqci-qkd")


def record_checksums() -> dict[str, str]:
    prov = json.loads((data_dir() / "PROVENANCE.json").read_text())
    if prov.get("record") != "21792844":
        sys.exit("the provenance file is not the IrelandQCI record's")
    return {f["name"]: f["checksum"].removeprefix("md5:") for f in prov["files"]}


def load(name: str, checksums: dict[str, str]) -> list[Row]:
    path = data_dir() / name
    got = hashlib.md5(path.read_bytes()).hexdigest()  # noqa: S324 - the record publishes MD5
    if got != checksums.get(name):
        sys.exit(f"{name}: MD5 {got} differs from the record's {checksums.get(name)}")
    with path.open(newline="") as fh:
        return [Row(i, float(r["VOA_dB"]), float(r["QBER"]), float(r["SecureKeyRate_bps"]))
                for i, r in enumerate(csv.DictReader(fh))]


def split(rows: list[Row]) -> tuple[list[Row], list[Row]]:
    """The pre-registration's split: one generator per file, settings ascending, each setting's rows permuted."""
    rng = np.random.default_rng(SEED)
    calib: list[Row] = []
    held: list[Row] = []
    for v in sorted({r.setting for r in rows}):
        positions = np.asarray([r.position for r in rows if r.setting == v])
        perm = rng.permutation(positions)
        cut = len(perm) // 2
        calib.extend(rows[int(p)] for p in perm[:cut])
        held.extend(rows[int(p)] for p in perm[cut:])
    return calib, held


def positive_key(rows: list[Row]) -> list[Row]:
    return [r for r in rows if r.key_rate > 0]


@dataclass
class Monitor:
    medians: dict[float, float]
    scales: dict[float, float]
    tau: float
    n_calibration: int
    replacements: dict[str, list[float]]
    rows_per_setting: dict[float, int]

    def residual(self, r: Row) -> float | None:
        if r.setting not in self.medians:
            return None
        return (r.qber - self.medians[r.setting]) / self.scales[r.setting]


def calibrate(rows: list[Row]) -> Monitor:
    by_setting: dict[float, list[float]] = {}
    for r in rows:
        by_setting.setdefault(r.setting, []).append(r.qber)
    counts = {v: len(q) for v, q in sorted(by_setting.items())}
    medians: dict[float, float] = {}
    scales: dict[float, float] = {}
    for v, q in sorted(by_setting.items()):
        if len(q) < MIN_REFERENCE_ROWS:
            continue
        arr = np.asarray(q)
        medians[v] = float(np.median(arr))
        scales[v] = MAD_TO_SIGMA * float(np.median(np.abs(arr - medians[v])))
    replacements: dict[str, list[float]] = {"pooled": [], "resolution": []}
    zero = [v for v, s in scales.items() if s == 0.0]
    if zero:
        referenced = [r for r in rows if r.setting in medians]
        pooled = MAD_TO_SIGMA * float(np.median([abs(r.qber - medians[r.setting]) for r in referenced]))
        if pooled > 0.0:
            for v in zero:
                scales[v] = pooled
            replacements["pooled"] = sorted(zero)
        else:
            distinct = np.unique(np.asarray([r.qber for r in rows]))
            gaps = np.diff(distinct)
            resolution = float(gaps[gaps > 0].min()) if gaps.size and (gaps > 0).any() else float("nan")
            for v in zero:
                scales[v] = resolution
            replacements["resolution"] = sorted(zero)
    z = sorted((r.qber - medians[r.setting]) / scales[r.setting] for r in rows if r.setting in medians)
    if not z:
        return Monitor(medians, scales, float("nan"), 0, replacements, counts)
    rank = math.ceil(QUANTILE * len(z))  # the rank-th smallest, counted from 1
    return Monitor(medians, scales, float(z[rank - 1]), len(z), replacements, counts)


def clopper_pearson(k: int, n: int, confidence: float) -> tuple[float, float]:
    a = 1.0 - confidence
    lo = 0.0 if k == 0 else float(beta.ppf(a / 2, k, n - k + 1))
    hi = 1.0 if k == n else float(beta.ppf(1 - a / 2, k + 1, n - k))
    return lo, hi


def _counts(monitor: Monitor, rows: list[Row]) -> tuple[list[tuple[Row, bool]], int]:
    """Each row with a reference and its alarm, and the number of rows without a reference."""
    out = []
    missing = 0
    for r in rows:
        z = monitor.residual(r)
        if z is None:
            missing += 1
        else:
            out.append((r, z > monitor.tau))
    return out, missing


def describe(alarms: list[tuple[Row, bool]], missing: int, zero_key: list[tuple[Row, bool]]) -> dict:
    n = len(alarms)
    k = sum(a for _, a in alarms)
    per_setting: dict[str, dict[str, int]] = {}
    for r, a in alarms:
        cell = per_setting.setdefault(f"{r.setting:g}", {"n": 0, "k": 0})
        cell["n"] += 1
        cell["k"] += int(a)
    out: dict = {"n": n, "k": k, "no_reference": missing, "per_setting": per_setting,
                 "zero_key_rows": len(zero_key), "zero_key_alarms": sum(a for _, a in zero_key), "testable": n > 0}
    if n:
        lo, hi = clopper_pearson(k, n, REPORT_CONFIDENCE)
        out.update(rate=k / n, interval_95=[lo, hi], interval_95_contains_alpha=lo <= ALPHA <= hi)
    return out


def fisher_greater(k1: int, n1: int, k0: int, n0: int) -> float:
    """One-sided Fisher's exact test that the first rate is above the second."""
    return float(fisher_exact([[k1, n1 - k1], [k0, n0 - k0]], alternative="greater")[1])


def count_alarms(monitor: Monitor, rows: list[Row], zero_key: list[Row]) -> dict:
    alarms, missing = _counts(monitor, rows)
    zk, _ = _counts(monitor, zero_key)
    return describe(alarms, missing, zk)


def _finite(x: float) -> float | None:
    return None if math.isnan(x) else x


def monitor_record(m: Monitor) -> dict:
    return {"tau": _finite(m.tau), "n_calibration": m.n_calibration,
            "rows_per_setting": {f"{v:g}": c for v, c in m.rows_per_setting.items()},
            "median": {f"{v:g}": x for v, x in m.medians.items()},
            "scale": {f"{v:g}": _finite(x) for v, x in m.scales.items()},
            "replacements": {k: [f"{v:g}" for v in vs] for k, vs in m.replacements.items()}}


def analyse(files: dict[str, list[Row]], family: str, primary: bool) -> dict:
    """T0, T1 and T2 for one family, in the primary (positive key) or the secondary (all rows) analysis."""
    keep = positive_key if primary else (lambda rows: rows)
    zero = (lambda rows: [r for r in rows if r.key_rate <= 0]) if primary else (lambda rows: [])
    (calib_name, _), *shifted = FAMILIES[family]
    calib_half, held_half = split(files[calib_name])
    monitor = calibrate(keep(calib_half))
    t0 = count_alarms(monitor, keep(held_half), zero(held_half))
    out = {"calibration_condition": calib_name, "monitor": monitor_record(monitor), "T0": t0, "shifted": {}}
    for cond, _ in shifted:
        rows = files[cond]
        t1 = count_alarms(monitor, keep(rows), zero(rows))
        if t1["testable"] and t0["testable"]:
            t1["p_above_T0"] = fisher_greater(t1["k"], t1["n"], t0["k"], t0["n"])
            t1["raises"] = t1["p_above_T0"] < LEVEL
        else:
            t1["raises"] = False
        c_half, h_half = split(rows)
        own = calibrate(keep(c_half))
        both = [r for r in keep(h_half) if monitor.residual(r) is not None and own.residual(r) is not None]
        base_alarm = [monitor.residual(r) > monitor.tau for r in both]
        own_alarm = [own.residual(r) > own.tau for r in both]
        zk = [r for r in zero(h_half) if monitor.residual(r) is not None and own.residual(r) is not None]
        t2 = describe(list(zip(both, own_alarm, strict=True)), len(keep(h_half)) - len(both),
                      [(r, own.residual(r) > own.tau) for r in zk])
        t2["k_with_calibration_monitor"] = sum(base_alarm)
        b = sum(1 for x, y in zip(base_alarm, own_alarm, strict=True) if x and not y)
        c = sum(1 for x, y in zip(base_alarm, own_alarm, strict=True) if y and not x)
        t2["discordant"] = {"calibration_monitor_only": b, "recalibrated_only": c}
        if t2["testable"] and t0["testable"]:
            t2["p_mcnemar_fewer"] = float(binomtest(b, b + c, 0.5, alternative="greater").pvalue) if b + c else 1.0
            t2["p_above_T0"] = fisher_greater(t2["k"], t2["n"], t0["k"], t0["n"])
            t2["restored"] = t2["p_mcnemar_fewer"] < LEVEL and t2["p_above_T0"] >= LEVEL
        else:
            t2["restored"] = False
        out["shifted"][cond] = {"T1": t1, "T2": t2, "T2_monitor": monitor_record(own)}
    return out


def decide(families: dict[str, dict]) -> dict:
    raising: list[str] = []
    not_restored: list[str] = []
    not_testable: list[str] = []
    for fam, res in families.items():
        for cond, t in res["shifted"].items():
            if t["T1"]["raises"]:
                raising.append(f"{fam}/{cond}")
                if not t["T2"]["testable"]:
                    not_testable.append(f"{fam}/{cond}")
                elif not t["T2"]["restored"]:
                    not_restored.append(f"{fam}/{cond}")
    if not raising:
        h2 = "not applicable"
    elif not_testable:
        h2 = "not decided"
    else:
        h2 = "holds" if not not_restored else "fails"
    return {"H1": "holds" if raising else "fails", "raising": raising, "H2": h2, "not_restored": not_restored,
            "not_testable_in_T2": not_testable}


def compute() -> dict:
    sha = check_prereg()
    checksums = record_checksums()
    primary: dict[str, dict] = {}
    secondary: dict[str, dict] = {}
    files_seen: dict[str, str] = {}
    for fam, members in FAMILIES.items():
        files = {}
        for cond, name in members:
            files[cond] = load(name, checksums)
            files_seen[name] = checksums[name]
        primary[fam] = analyse(files, fam, primary=True)
        secondary[fam] = analyse(files, fam, primary=False)
    return {
        "what": "False alarms of a QBER monitor on honest commercial QKD measurements (no attack data; every alarm "
                "is a false alarm)",
        "preregistration": {"path": str(PREREG.relative_to(ROOT)), "sha256": sha},
        "record": {"doi": DOI, "licence": LICENCE, "attribution": ATTRIBUTION, "files_md5": files_seen},
        "rules": {"alpha": ALPHA, "level_per_test": LEVEL, "report_confidence": REPORT_CONFIDENCE,
                  "seed": SEED, "min_reference_rows": MIN_REFERENCE_ROWS, "quantile": QUANTILE},
        "families": {f: FAMILY_LABELS[f] for f in FAMILIES},
        "primary": primary,
        "decision": decide(primary),
        "secondary": secondary,
        "decision_secondary_reported_only": decide(secondary),
    }


def dump(obj: dict) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=True, allow_nan=False) + "\n"


def summary(res: dict) -> None:
    for fam, r in res["primary"].items():
        t0 = r["T0"]
        print(f"{fam} ({res['families'][fam]}): tau={r['monitor']['tau']} T0 {t0['k']}/{t0['n']}")
        for cond, t in r["shifted"].items():
            t1, t2 = t["T1"], t["T2"]
            r1 = f"{t1['k']}/{t1['n']}" if t1["testable"] else "not testable"
            r2 = f"{t2['k_with_calibration_monitor']}->{t2['k']}/{t2['n']}" if t2["testable"] else "not testable"
            print(f"   {cond:18s} T1 {r1:>9s} raises={t1['raises']!s:5s}  T2 {r2:>13s} restored={t2['restored']}")
    print("decision:", res["decision"])


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify", action="store_true", help="only check the pre-registration's hash")
    ap.add_argument("--check", action="store_true", help="recompute and compare with the committed record")
    args = ap.parse_args()
    if args.verify:
        check_prereg()
        print("pre-registration hash ok")
        return 0
    res = compute()
    if args.check:
        if dump(res) != RECORD.read_text():
            sys.exit("the recomputed result differs from the committed record")
        print("record reproduced")
        return 0
    RECORD.parent.mkdir(parents=True, exist_ok=True)
    RECORD.write_text(dump(res))
    summary(res)
    print(f"wrote {RECORD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
