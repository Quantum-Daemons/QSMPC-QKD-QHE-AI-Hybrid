"""The shipped 5G-NIDD detectors on benign TLS 1.3 flows whose key exchange moves to a hybrid ML-KEM group (P4).

Runs the check that ``references/telecom-nidd-pq-tls-flows-preregistration.md`` fixes. The flows are loopback sessions
inside one local container (``docker/pq-tls-flows/``), read by Argus 5.0.4 and printed by ``ra``. They are benign and
not 5G traffic, so only the difference between the groups is the subject:

    A  the client offers X25519 only            (server port 4431)
    B  the client offers X25519MLKEM768 only    (server port 4432)
    C  key shares for both, hybrid first        (server port 4433)

    python scripts/nidd_pq_tls_flows_check.py             # score the committed flow tables, write the record
    python scripts/nidd_pq_tls_flows_check.py --verify    # the pre-registration's hash only
    python scripts/nidd_pq_tls_flows_check.py --sanity    # the input path on the corpus's own rows; no P4 flow is read
    python scripts/nidd_pq_tls_flows_check.py --check     # recompute, compare with the committed record

The two ONNX graphs are read from ``$QSH_PUBLISHED_GRAPHS/models/...`` (default: this checkout) and must match their
pins in ``models/hub_file_hashes.json``. The square network is the page's own file.
"""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pandas as pd
from scipy.stats import fisher_exact, ks_2samp

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from qsh.models.datasets import (  # noqa: E402
    NIDD_CATEGORICAL,
    NIDD_CLASSES,
    NIDD_FEATURES,
    NIDD_MISSING,
)

PREREG = ROOT / "references" / "telecom-nidd-pq-tls-flows-preregistration.md"
PREREG_SHA256 = "f997c6ffc04033f94a7ae45bfc603fcc77168aaa86a4ba1cbf5c3939fb12cc62"
MEASUREMENTS = ROOT / "docs" / "measurements"
FLOWS = {"decision": MEASUREMENTS / "nidd-pq-tls-flows.csv", "loopback": MEASUREMENTS / "nidd-pq-tls-flows-loopback.csv"}
RUNS = {"decision": MEASUREMENTS / "nidd-pq-tls-flows-run.txt", "loopback": MEASUREMENTS / "nidd-pq-tls-flows-loopback-run.txt"}
RECORD = MEASUREMENTS / "nidd-pq-tls-flows.json"
SQUARE = ROOT / "web" / "public" / "data" / "telecom_nidd" / "square_network.json"
FEDERATED_WEIGHTS = ROOT / "models" / "telecom_nidd_federated" / "weights.json"
GROUPS = {4431: "A", 4432: "B", 4433: "C"}
GROUP_LABELS = {"A": "X25519 only", "B": "X25519MLKEM768 only", "C": "key shares for both, hybrid first"}
SESSIONS = 200
MIN_FLOWS = 190
ALPHA = 0.05
COMPARISONS = (("B", "A"), ("C", "A"))
GRAPHS = {"telecom_ids.nidd": "telecom_nidd", "telecom_ids.nidd_federated": "telecom_nidd_federated"}
MODELS = ("telecom_ids.nidd", "telecom_ids.nidd_federated", "telecom_ids.square_network")
LEVEL = ALPHA / (len(MODELS) * len(COMPARISONS))
BENIGN = NIDD_CLASSES.index("Benign")

_spec = importlib.util.spec_from_file_location("p1check", ROOT / "scripts" / "qkd_honest_false_alarm_check.py")
p1 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = p1
_spec.loader.exec_module(p1)


def check_prereg() -> str:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        sys.exit(f"the pre-registration changed: {got} != {PREREG_SHA256}")
    return got


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_flows(path: Path, nrows: int | None = None) -> pd.DataFrame:
    """A CSV with ra's column labels (a flow table here, or the corpus's wide export), categories kept as printed."""
    return pd.read_csv(path, nrows=nrows, dtype={c: str for c in NIDD_CATEGORICAL}, keep_default_na=False,
                       na_values={c: [""] for c in NIDD_FEATURES if c not in NIDD_CATEGORICAL}, low_memory=False)


def _trimmed(vocab: list[str]) -> dict[str, float]:
    index = {v.strip(): float(i) for i, v in enumerate(vocab)}
    assert len(index) == len(vocab), "a vocabulary is no longer unique once trimmed"
    return index


def column(frame: pd.DataFrame, name: str) -> np.ndarray:
    """One input as load_5g_nidd encodes it: a category's index in its vocabulary (matched trimmed), else NaN."""
    if name in NIDD_CATEGORICAL:
        index = _trimmed(NIDD_CATEGORICAL[name])
        return frame[name].map(lambda v: index.get(v.strip(), np.nan) if isinstance(v, str) else np.nan
                               ).to_numpy(dtype=np.float64)
    return pd.to_numeric(frame[name], errors="coerce").to_numpy(dtype=np.float64)


def inputs(frame: pd.DataFrame, names: list[str]) -> np.ndarray:
    x = np.column_stack([column(frame, n) for n in names]).astype(np.float32)
    return np.nan_to_num(x, nan=NIDD_MISSING, posinf=np.finfo(np.float32).max, neginf=np.finfo(np.float32).min)


def graphs() -> dict[str, tuple[ort.InferenceSession, str]]:
    pins = json.loads((ROOT / "models" / "hub_file_hashes.json").read_text())
    base = Path(os.environ.get("QSH_PUBLISHED_GRAPHS", ROOT))
    out = {}
    for key, folder in GRAPHS.items():
        path = base / "models" / folder / "onnx" / "model.onnx"
        got = sha256(path)
        if got != pins[key]["files"]["onnx/model.onnx"]:
            sys.exit(f"{path}: SHA-256 {got} is not the pinned graph")
        out[key] = (ort.InferenceSession(str(path), providers=["CPUExecutionProvider"]), got)
    return out


def predict(models: dict, frame: pd.DataFrame) -> dict[str, np.ndarray]:
    teacher, _ = models["telecom_ids.nidd"]
    federated, _ = models["telecom_ids.nidd_federated"]
    fed_names = json.loads(FEDERATED_WEIGHTS.read_text())["features"]
    sq = json.loads(SQUARE.read_text())
    z = np.clip((inputs(frame, sq["inputs"]).astype(np.float64) - np.asarray(sq["centre"])) / np.asarray(sq["scale"]),
                -sq["clip"], sq["clip"])
    logits = ((z @ np.asarray(sq["w1"]).T + np.asarray(sq["b1"])) ** 2) @ np.asarray(sq["w2"]).T + np.asarray(sq["b2"])
    return {
        "telecom_ids.nidd": teacher.run(["label"], {"input": inputs(frame, list(NIDD_FEATURES))})[0].astype(np.int64),
        "telecom_ids.nidd_federated": np.argmax(federated.run(["logits"], {"input": inputs(frame, fed_names)})[0],
                                                axis=1).astype(np.int64),
        "telecom_ids.square_network": np.argmax(logits, axis=1).astype(np.int64),
    }


def m1(pred: np.ndarray) -> dict:
    k = int((pred == BENIGN).sum())
    lo, hi = p1.clopper_pearson(k, len(pred), 0.95)
    return {"n": len(pred), "read_as_benign": k, "fraction": k / len(pred) if len(pred) else None,
            "interval_95": [lo, hi],
            "predicted": {NIDD_CLASSES[c]: int((pred == c).sum()) for c in range(len(NIDD_CLASSES)) if (pred == c).any()}}


def numeric_inputs() -> list[str]:
    """The teacher's numeric inputs; the federated student's 36 and the square network's 30 are among them."""
    return [n for n in NIDD_FEATURES if n not in NIDD_CATEGORICAL]


def m3(frame: pd.DataFrame, groups: pd.Series) -> dict:
    out = {}
    for name in numeric_inputs():
        values = {g: column(frame[groups == g], name) for g in GROUPS.values()}
        row = {"median": {g: (float(np.nanmedian(v)) if np.isfinite(v).any() else None) for g, v in values.items()}}
        for a, b in COMPARISONS:
            va, vb = values[a][np.isfinite(values[a])], values[b][np.isfinite(values[b])]
            row[f"ks_{a}_vs_{b}"] = float(ks_2samp(va, vb).statistic) if len(va) and len(vb) else None
        out[name] = row
    return out


def run_info(path: Path) -> dict:
    lines = path.read_text().splitlines()
    info = {"lines": lines}
    for line in lines:
        if line.startswith("packets "):
            info["packets"] = int(line.split()[1])
        if line.endswith("/out/capture.pcap"):
            info["capture_sha256"] = line.split()[0]
    return info


def analyse(models: dict, path: str) -> dict:
    frame = read_flows(FLOWS[path])
    port = pd.to_numeric(frame["Dport"], errors="coerce")
    groups = port.map(GROUPS)
    kept = groups.notna() & (frame["Proto"].str.strip() == "tcp")
    frame, groups = frame[kept].reset_index(drop=True), groups[kept].reset_index(drop=True)
    preds = predict(models, frame)
    counts = {g: int((groups == g).sum()) for g in GROUPS.values()}
    testable = {g: counts[g] >= MIN_FLOWS for g in GROUPS.values()}
    res = {"flows": counts, "testable": testable, "flows_outside_the_groups": int((~kept).sum()),
           "M1": {m: {g: m1(preds[m][(groups == g).to_numpy()]) for g in GROUPS.values()} for m in MODELS},
           "M3": m3(frame, groups)}
    if path == "decision":
        res["M2"] = {}
        for m in MODELS:
            res["M2"][m] = {}
            for b, a in COMPARISONS:
                name = f"{b}_vs_{a}"
                if not (testable[a] and testable[b]):
                    res["M2"][m][name] = {"p": None, "decision": "not testable"}
                    continue
                ka, na = res["M1"][m][a]["read_as_benign"], res["M1"][m][a]["n"]
                kb, nb = res["M1"][m][b]["read_as_benign"], res["M1"][m][b]["n"]
                p = float(fisher_exact([[kb, nb - kb], [ka, na - ka]], alternative="two-sided")[1])
                res["M2"][m][name] = {"benign_b": [kb, nb], "benign_a": [ka, na], "p": p, "differs": p < LEVEL}
    return res


def decide(decision: dict) -> dict:
    tested = [(m, c, r) for m, rs in decision["M2"].items() for c, r in rs.items() if r["p"] is not None]
    differs = [f"{m} {c}" for m, c, r in tested if r["differs"]]
    verdict = "not decided" if not tested else ("holds" if differs else "fails")
    return {"H1": verdict, "level": LEVEL, "comparisons_that_differ": differs, "comparisons_tested": len(tested)}


def compute() -> dict:
    sha = check_prereg()
    models = graphs()
    paths = {path: analyse(models, path) for path in FLOWS}
    return {
        "what": "The shipped 5G-NIDD detectors on benign TLS 1.3 loopback flows in one local container, X25519 against "
                "the hybrid X25519MLKEM768 (not 5G traffic; only the difference between groups is the subject)",
        "preregistration": {"path": str(PREREG.relative_to(ROOT)), "sha256": sha},
        "graphs_sha256": {key: models[key][1] for key in GRAPHS},
        "square_network_sha256": sha256(SQUARE),
        "flow_tables_sha256": {path: sha256(f) for path, f in FLOWS.items()},
        "runs": {path: run_info(RUNS[path]) for path in RUNS},
        "groups": GROUP_LABELS, "sessions_per_group": SESSIONS, "min_flows": MIN_FLOWS,
        "paths": paths,
        "decision": decide(paths["decision"]),
    }


def sanity() -> None:
    """The input path on the corpus's own rows: the encoding must equal load_5g_nidd's, column for column."""
    from qsh.models.datasets import load_5g_nidd, nidd_fields_preserved_csv

    n = 2000
    x_loader, y, names, _ = load_5g_nidd(nrows=n)
    frame = read_flows(nidd_fields_preserved_csv(), nrows=n)
    x_here = inputs(frame, list(NIDD_FEATURES))
    assert names == list(NIDD_FEATURES)
    print("encoding equals load_5g_nidd on the corpus's first", n, "rows:", bool(np.array_equal(x_loader, x_here)))
    preds = predict(graphs(), frame)
    for m in MODELS:
        print(m, "accuracy on those rows:", round(float(np.mean(preds[m] == y)), 4))


def dump(obj: dict) -> str:
    return json.dumps(obj, indent=1, ensure_ascii=True, allow_nan=False) + "\n"


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--verify", action="store_true", help="only check the pre-registration's hash")
    ap.add_argument("--sanity", action="store_true", help="the input path on the corpus's rows; no P4 flow is read")
    ap.add_argument("--check", action="store_true", help="recompute and compare with the committed record")
    args = ap.parse_args()
    if args.verify:
        check_prereg()
        print("pre-registration hash ok")
        return 0
    if args.sanity:
        sanity()
        return 0
    res = compute()
    if args.check:
        if dump(res) != RECORD.read_text():
            sys.exit("the recomputed result differs from the committed record")
        print("record reproduced")
        return 0
    RECORD.write_text(dump(res))
    for path, r in res["paths"].items():
        print(path, "flows", r["flows"])
        for m in MODELS:
            print("  ", m, {g: f"{v['read_as_benign']}/{v['n']}" for g, v in r["M1"][m].items()})
    print("decision:", res["decision"])
    print(f"wrote {RECORD.relative_to(ROOT)}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
