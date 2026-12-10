"""The shipped QKD-attack detector when only its QBER input moves to the levels honest commercial systems show (P2).

Runs the check that ``references/telecom-qkd-detector-qber-shift-preregistration.md`` fixes. The detector's other six
inputs stay as the synthetic generator draws them for normal traffic; only ``qber_mean`` moves, to medians of honest
rows of the IrelandQCI record (Zenodo 21792844, CC BY 4.0). Nothing here is real telemetry for the detector, and no
attack is real.

    QSH_DATA_ROOT=<data-full> python scripts/qkd_detector_qber_shift_check.py            # run, write the record
    QSH_DATA_ROOT=<data-full> python scripts/qkd_detector_qber_shift_check.py --sanity   # the generator's own level only
    python scripts/qkd_detector_qber_shift_check.py --verify                             # the hash only
    QSH_DATA_ROOT=<data-full> python scripts/qkd_detector_qber_shift_check.py --check    # recompute, compare

The graphs are read from ``$QSH_PUBLISHED_GRAPHS/models/...`` (default: this checkout) and must match their pins in
``models/hub_file_hashes.json``.
"""

from __future__ import annotations

import argparse
import contextlib
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
from sklearn.metrics import f1_score

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qsh.qml_ids import attacks  # noqa: E402

PREREG = ROOT / "references" / "telecom-qkd-detector-qber-shift-preregistration.md"
PREREG_SHA256 = "d3f78d8f5ddc5d0392e1c4e564e041f17a248c4ac52def995f4d936588bff06a"
RECORD = ROOT / "docs" / "measurements" / "telecom-qkd-detector-qber-shift.json"
P1_RECORD = ROOT / "docs" / "measurements" / "irelandqci-honest-false-alarms.json"
SEED = 20261210
N_PER_CLASS = 400
NORMAL_LEVEL = 0.015
GRID = [round(0.0025 * i, 4) for i in range(25)]
DECISION_LEVELS = {
    "L1": ("Toshiba LE production, full attenuation sweep", "characterisation_toshiba_production_full_sweep.csv"),
    "L2": ("IDQ Clavis3 (COW protocol), full sweep", "characterisation_clavis3_full_sweep.csv"),
    "L3": ("IDQ ClavisXGR (COW protocol), full sweep", "characterisation_clavisxgr_full_sweep.csv"),
    "L4": ("Toshiba LE research, fixed attenuation baseline", "characterisation_perturbation_baseline.csv"),
    "L5": ("Toshiba MU, no added fibre, no classical light", "baseline_no_signal_no_added_fibre_full_sweep.csv"),
    "L6": ("Toshiba MU, 50 km of added fibre, no classical light", "baseline_no_signal_50km_added_fibre_full_sweep.csv"),
}
MODELS = {"telecom_ids.qml": "telecom_qml_ids", "telecom_ids.student": "telecom_ids_student"}

_spec = importlib.util.spec_from_file_location("p1check", ROOT / "scripts" / "qkd_honest_false_alarm_check.py")
p1 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = p1
_spec.loader.exec_module(p1)


def check_prereg() -> str:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        sys.exit(f"the pre-registration changed: {got} != {PREREG_SHA256}")
    return got


def graphs() -> dict[str, tuple[ort.InferenceSession, str]]:
    pins = json.loads((ROOT / "models" / "hub_file_hashes.json").read_text())
    base = Path(os.environ.get("QSH_PUBLISHED_GRAPHS", ROOT))
    out = {}
    for key, folder in MODELS.items():
        path = base / "models" / folder / "onnx" / "model.onnx"
        got = hashlib.sha256(path.read_bytes()).hexdigest()
        if got != pins[key]["files"]["onnx/model.onnx"]:
            sys.exit(f"{path}: SHA-256 {got} is not the pinned graph")
        out[key] = (ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]), got)
    return out


@contextlib.contextmanager
def centres(shift: dict[str, float]):
    """Move the qber_mean centre of the named classes by the given amounts, inside the block only."""
    saved = dict(attacks._SIGNATURES)
    try:
        for name, delta in shift.items():
            qm, *rest = attacks._SIGNATURES[name]
            attacks._SIGNATURES[name] = (qm + delta, *rest)
        yield
    finally:
        attacks._SIGNATURES.clear()
        attacks._SIGNATURES.update(saved)


def rows(shift: dict[str, float]) -> tuple[np.ndarray, np.ndarray]:
    with centres(shift):
        x, y, _ = attacks.generate(n_per_class=N_PER_CLASS, seed=SEED)
    return x, y


def predict(session: ort.InferenceSession, x: np.ndarray) -> np.ndarray:
    """The forest's graph outputs a label; the student's outputs eight logits, whose argmax is its label."""
    names = [o.name for o in session.get_outputs()]
    if "label" in names:
        return session.run(["label"], {"input": x.astype(np.float32)})[0].astype(np.int64)
    return np.argmax(session.run(["logits"], {"input": x.astype(np.float32)})[0], axis=1).astype(np.int64)


def student_direct(x: np.ndarray) -> np.ndarray:
    w = json.loads((ROOT / "models" / "telecom_ids_student" / "weights.json").read_text())
    z = (x - np.asarray(w["input"]["mean"])) / np.asarray(w["input"]["scale"])
    return np.argmax(z @ np.asarray(w["W"]).T + np.asarray(w["b"]), axis=1)


def m1(models: dict, level: float) -> dict:
    x, y = rows({"normal": level - NORMAL_LEVEL})
    honest = x[y == 0]
    out = {}
    for key, (session, _) in models.items():
        pred = predict(session, honest)
        k = int((pred == 0).sum())
        lo, hi = p1.clopper_pearson(k, len(pred), 0.95)
        counts = {attacks.ATTACKS[c]: int((pred == c).sum()) for c in range(len(attacks.ATTACKS)) if (pred == c).any()}
        out[key] = {"n": len(pred), "read_as_normal": k, "fraction": k / len(pred), "interval_95": [lo, hi],
                    "predicted": counts, "reads_honest_as_attack": k / len(pred) < 0.5 and hi < 0.5}
    return out


def m2(models: dict, level: float) -> dict:
    delta = level - NORMAL_LEVEL
    x, y = rows({name: delta for name in attacks.ATTACKS})
    x0, y0 = rows({})
    return {key: {"macro_f1": float(f1_score(y, predict(s, x), average="macro")),
                  "macro_f1_no_shift": float(f1_score(y0, predict(s, x0), average="macro"))}
            for key, (s, _) in models.items()}


def m3(level: float) -> dict:
    delta = level - NORMAL_LEVEL
    x, y = rows({name: delta for name in attacks.ATTACKS})
    q = x[:, 0]
    honest = np.flatnonzero(y == 0)
    perm = np.random.default_rng(SEED).permutation(honest)
    calib = [p1.Row(int(i), 0.0, float(q[i]), 1.0) for i in perm[:200]]
    monitor = p1.calibrate(calib)
    test = [p1.Row(int(i), 0.0, float(q[i]), 1.0) for i in perm[200:]]
    k = sum(1 for r in test if monitor.residual(r) > monitor.tau)
    lo, hi = p1.clopper_pearson(k, len(test), 0.95)
    flagged = {}
    for c, name in enumerate(attacks.ATTACKS[1:], start=1):
        idx = np.flatnonzero(y == c)
        flagged[name] = float(np.mean([monitor.residual(p1.Row(int(i), 0.0, float(q[i]), 1.0)) > monitor.tau
                                       for i in idx]))
    return {"tau": monitor.tau, "false_alarms": k, "n": len(test), "interval_95": [lo, hi],
            "flagged_fraction_by_attack": flagged}


def decision_levels() -> dict[str, dict]:
    checksums = p1.record_checksums()
    out = {}
    for key, (label, name) in DECISION_LEVELS.items():
        data = p1.positive_key(p1.load(name, checksums))
        out[key] = {"label": label, "file": name, "md5": checksums[name], "rows_positive_key": len(data),
                    "level": float(np.median([r.qber for r in data]))}
    return out


def p1_levels() -> dict[str, float]:
    rec = json.loads(P1_RECORD.read_text())
    return {f"{fam}@{v}dB": m for fam, res in rec["primary"].items() for v, m in res["monitor"]["median"].items()}


def compute() -> dict:
    sha = check_prereg()
    models = graphs()
    x0, y0 = rows({})
    agreement = float(np.mean(student_direct(x0) == predict(models["telecom_ids.student"][0], x0)))
    levels = decision_levels()
    decisions = {key: {**lv, "M1": m1(models, lv["level"]), "M2": m2(models, lv["level"]), "M3": m3(lv["level"])}
                 for key, lv in levels.items()}
    h1 = {key: [k for k, d in decisions.items() if d["M1"][key]["reads_honest_as_attack"]] for key in MODELS}
    return {
        "what": "The shipped QKD-attack detector with only its QBER input moved to honest commercial levels (the other "
                "six inputs synthetic; no real telemetry for the detector, no real attack)",
        "preregistration": {"path": str(PREREG.relative_to(ROOT)), "sha256": sha},
        "graphs_sha256": {key: models[key][1] for key in MODELS},
        "student_weights_agree_with_graph": agreement,
        "seed": SEED, "n_per_class": N_PER_CLASS, "normal_level": NORMAL_LEVEL,
        "record": {"doi": p1.DOI, "licence": p1.LICENCE, "attribution": p1.ATTRIBUTION},
        "decision_levels": decisions,
        "decision": {"H1_random_forest": "holds" if h1["telecom_ids.qml"] else "fails",
                     "H1s_student": "holds" if h1["telecom_ids.student"] else "fails",
                     "levels_read_as_attack": h1},
        "descriptive": {
            "grid": {f"{lv:.4f}": m1(models, lv) for lv in GRID},
            "p1_per_setting_medians": {name: {"level": lv, "M1": m1(models, lv)} for name, lv in p1_levels().items()},
        },
    }


def dump(obj: dict) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=True, allow_nan=False) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify", action="store_true", help="only check the pre-registration's hash")
    ap.add_argument("--sanity", action="store_true", help="only the generator's own level, no shift")
    ap.add_argument("--check", action="store_true", help="recompute and compare with the committed record")
    args = ap.parse_args()
    if args.verify:
        check_prereg()
        print("pre-registration hash ok")
        return 0
    if args.sanity:
        models = graphs()
        x0, y0 = rows({})
        print("student weights.json agrees with its graph on", float(np.mean(student_direct(x0) ==
              predict(models["telecom_ids.student"][0], x0))))
        for key, row in m1(models, NORMAL_LEVEL).items():
            print(key, "honest rows read as normal at the generator's own level:", row["read_as_normal"], "/", row["n"])
        for key, row in m2(models, NORMAL_LEVEL).items():
            print(key, "macro F1 with no shift:", round(row["macro_f1_no_shift"], 4))
        return 0
    res = compute()
    if args.check:
        if dump(res) != RECORD.read_text():
            sys.exit("the recomputed result differs from the committed record")
        print("record reproduced")
        return 0
    RECORD.write_text(dump(res))
    for key, d in res["decision_levels"].items():
        line = "  ".join(f"{m.split('.')[-1]} {d['M1'][m]['read_as_normal']}/{d['M1'][m]['n']}"
                         f" F1 {d['M2'][m]['macro_f1']:.3f}" for m in MODELS)
        print(f"{key} {d['label'][:44]:44s} L={d['level']:.4f}  {line}  M3 FA {d['M3']['false_alarms']}/{d['M3']['n']}")
    print("decision:", res["decision"])
    print(f"wrote {RECORD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
