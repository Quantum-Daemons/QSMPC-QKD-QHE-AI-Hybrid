#!/usr/bin/env python3
"""PFCP detection on 5G-Attacks, as pre-registered (Round 86, batch 14): references/telecom-5g-attacks-pfcp-preregistration.md.

Arm A audits the labels against the IP header, the address pairs and the message types (counts only); arm P fits
normal-only IForest, kNN and HBOS at packet level on SAGE-5GC's split and a capture-disjoint one, with SAGE-5GC's
feature policy and without any IP field; arm F scores 120-second flow windows with the K3Y-trained application-layer
detectors and reports ranks. Reads the tarball in place and writes docs/measurements/telecom-5g-attacks-pfcp-<date>.json.

    QSH_DATA_ROOT=... python scripts/check_5g_attacks_pfcp.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import io
import json
import math
import tarfile
from collections import Counter
from datetime import date
from pathlib import Path
from types import SimpleNamespace

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PREREG = REPO / "references" / "telecom-5g-attacks-pfcp-preregistration.md"
PREREG_SHA256 = "ec71570c42e7a4cdd58d6aedb0af800b5c70bc44d05b47d7d44bde86f01c09bf"
TARBALL_SHA256 = "9d41d94056a3b5e6a7ee71dc33e6c9dde82e0eea5a0eaf9e2d0aca9024ae63cd"
ROOT_DIR = "5G-Attacks-9d0dac9d012e8635c353a785ace2dc9ce40b8968"
CAPTURES = {1: "Datasets/Dataset_1/dataset_1.csv", 2: "Datasets/Dataset_2/dataset_2.csv", 3: "Datasets/Dataset_3/dataset_3.csv"}
LABEL = "ip.opt.time_stamp"
PFCP_CLASSES = {0: "flood", 1: "session deletion", 2: "session modification", 5: "UPF PDN-0 fault", 6: "Restoration-TEID"}
#: SAGE-5GC's dropped columns (github.com/pralab/sage-5gc, preprocessing/utils.py, drop_useless_columns; MIT).
SAGE_DROPPED = ["frame.number", "ip.src", "ip.dst", "ip.dst_host", "ip.host", "ip.addr", "ip.src_host", "udp.port",
                "udp.length", "udp.srcport", "udp.dstport", "udp.stream", "udp.time_delta", "udp.time_relative",
                "udp.payload", "pfcp.flow_desc", "pfcp.ie_len", "pfcp.length", "pfcp.network_instance",
                "pfcp.time_of_first_packet", "pfcp.time_of_last_packet", "pfcp.end_time", "pfcp.recovery_time_stamp"]
#: The K3Y application-layer detectors' ten inputs, and the PFCP message type each counter counts.
K3Y_INPUTS = ["duration", "fwd_packets", "bwd_packets", "PFCPHeartbeatRequest_counter", "PFCPHeartbeatResponse_counter",
              "PFCPSessionEstablishmentRequest_counter", "PFCPSessionEstablishmentResponse_counter",
              "PFCPSessionModificationRequest_counter", "PFCPSessionModificationResponse_counter",
              "PFCPSessionDeletionResponse_counter"]
COUNTER_TYPE = {"PFCPHeartbeatRequest_counter": 1, "PFCPHeartbeatResponse_counter": 2,
                "PFCPSessionEstablishmentRequest_counter": 50, "PFCPSessionEstablishmentResponse_counter": 51,
                "PFCPSessionModificationRequest_counter": 52, "PFCPSessionModificationResponse_counter": 53,
                "PFCPSessionDeletionResponse_counter": 55}
FIT_SHARE, KNN_MAX, WINDOW_S = 0.8, 20000, 120.0


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PA = _module("check_pfcp_audit_app_layer_normal_only", REPO / "scripts" / "check_pfcp_audit_app_layer_normal_only.py")
H = PA.H                                                    # the held-out-day check: auc, at_fpr, boot, CLIP, SEEDS
from qsh.models import datasets as D  # noqa: E402


def load(tar_path: Path) -> dict:
    import pandas as pd

    out = {}
    with tarfile.open(tar_path) as t:
        for k, member in CAPTURES.items():
            raw = t.extractfile(f"{ROOT_DIR}/{member}").read().decode("utf-8", "replace")
            df = pd.read_csv(io.StringIO(raw), sep=";", dtype=str, low_memory=False)
            df["_class"] = pd.to_numeric(df[LABEL], errors="coerce")
            out[k] = df
    return out


def msg_type(v) -> int | None:
    try:
        return int(float(v))
    except (TypeError, ValueError):
        return None


# -------------------------------------------------------------------------------------------------------- arm A
def audit(df) -> dict:
    cls = df["_class"].fillna(-1).astype(int)
    out = {"packets_per_class": {str(k): int(v) for k, v in Counter(cls).items()},
           "ip_header_length_per_class": {}, "ip_total_length_by_message_type": {}, "address_pairs": {},
           "message_types_per_attack_class": {}}
    for c in sorted(set(cls)):
        out["ip_header_length_per_class"][str(c)] = dict(Counter(df.loc[cls == c, "ip.hdr_len"].fillna("")))
    mt = df["pfcp.msg_type"].map(msg_type)
    for m in sorted({x for x in mt if x is not None}):
        sel = mt == m
        rows = {}
        for c in sorted(set(cls[sel])):
            rows["benign" if c == -1 else str(c)] = dict(Counter(df.loc[sel & (cls == c), "ip.len"].fillna("")).most_common(8))
        out["ip_total_length_by_message_type"][str(m)] = rows
    src, dst = df["ip.src"].astype(str).to_numpy(), df["ip.dst"].astype(str).to_numpy()
    import pandas as pd

    pairs = pd.Series(np.where(src < dst, np.char.add(np.char.add(src, "|"), dst), np.char.add(np.char.add(dst, "|"), src)),
                      index=df.index)
    per = {}
    for c in sorted(set(cls)):
        per[c] = set(pairs[cls == c])
    attack_pairs = set().union(*(per[c] for c in per if c in PFCP_CLASSES)) if any(c in PFCP_CLASSES for c in per) else set()
    out["address_pairs"] = {"per_class": {str(c): len(v) for c, v in per.items()},
                            "pairs_with_benign_and_pfcp_attack_packets": len(per.get(-1, set()) & attack_pairs)}
    for c in PFCP_CLASSES:
        if (cls == c).any():
            out["message_types_per_attack_class"][str(c)] = {str(k): int(v) for k, v in Counter(mt[cls == c]).items()}
    return out


# -------------------------------------------------------------------------------------------------------- arm P
def udp_only(df):
    proto = df["ip.proto"].map(msg_type)
    return df[~proto.isin([1, 6])].reset_index(drop=True)


def design(fit, columns: list[str]):
    """The fitting packets' encoding: numeric or category codes, the fill values, and the non-constant columns."""
    import pandas as pd

    enc = {}
    for c in columns:
        v = pd.to_numeric(fit[c], errors="coerce")
        present = fit[c].notna()
        if present.any() and v[present].notna().all():
            enc[c] = ("num", float(v.median()) if v.notna().any() else 0.0)
        else:
            cats = sorted(set(fit[c].dropna()))
            codes = {x: i for i, x in enumerate(cats)}
            mode = Counter(fit[c].dropna()).most_common(1)
            enc[c] = ("cat", codes, codes[mode[0][0]] if mode else -1)
    return enc


def encode(df, enc: dict) -> np.ndarray:
    import pandas as pd

    cols = []
    for c, e in enc.items():
        if e[0] == "num":
            v = pd.to_numeric(df[c], errors="coerce") if c in df else pd.Series(np.nan, index=df.index)
            cols.append(v.fillna(e[1]).to_numpy(dtype=np.float64))
        else:
            codes, fill = e[1], e[2]
            s = df[c] if c in df else pd.Series(np.nan, index=df.index)
            cols.append(np.array([fill if (isinstance(x, float) and math.isnan(x)) else codes.get(x, -1) for x in s], dtype=np.float64))
    return np.stack(cols, axis=1) if cols else np.zeros((len(df), 0))


def feature_columns(fit, kind: str) -> list[str]:
    cols = [c for c in fit.columns if c not in SAGE_DROPPED and not c.startswith("tcp.") and c not in (LABEL, "_class")]
    if kind == "F-noIP":
        cols = [c for c in cols if not c.startswith("ip.")]
    keep = []
    for c in cols:
        vals = set(fit[c].dropna())
        if len(vals) > 1 or (len(vals) == 1 and fit[c].isna().any()):
            keep.append(c)
    return keep


def detectors(zfit: np.ndarray, zcal: np.ndarray, ztest: np.ndarray) -> dict[str, list[tuple[np.ndarray, np.ndarray]]]:
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import NearestNeighbors

    out = {"iforest": []}
    for seed in PA.IFOREST_SEEDS:
        m = IsolationForest(n_estimators=100, max_samples="auto", random_state=seed).fit(zfit)
        out["iforest"].append((-m.score_samples(zcal), -m.score_samples(ztest)))
    nn = NearestNeighbors(n_neighbors=PA.KNN_K).fit(zfit[:KNN_MAX])
    out["knn"] = [(nn.kneighbors(zcal)[0].mean(1), nn.kneighbors(ztest)[0].mean(1))]
    out["hbos"] = [(PA.hbos(zfit, zcal), PA.hbos(zfit, ztest))]
    return out


def score_set(cal_scores, test_scores, test_class) -> dict:
    y = (test_class >= 0).astype(int)
    r = H.arm(cal_scores, np.zeros(len(cal_scores), dtype=int), test_scores, y)
    thr = r["threshold_from_validation"]
    per = {}
    benign = test_scores[test_class < 0]
    for c in sorted({int(x) for x in test_class if x >= 0}):
        s = test_scores[test_class == c]
        per[str(c)] = {"packets": int(len(s)), "auc_against_benign": H.auc(np.concatenate([s, benign]),
                                                                           np.r_[np.ones(len(s)), np.zeros(len(benign))].astype(int)),
                       "detection_rate": float(np.mean(s > thr))}
    return {**r, "per_class": per}


def arm_p(caps: dict) -> dict:
    import pandas as pd

    u = {k: udp_only(v) for k, v in caps.items()}
    splits = {
        "S-SAGE": (pd.concat([u[1], u[2][u[2]["_class"].isna()]], ignore_index=True),
                   {"test": pd.concat([u[2][u[2]["_class"].notna()], u[3]], ignore_index=True)}),
        "S-capture": (u[1], {"test_capture_2": u[2], "test_capture_3": u[3]}),
    }
    out = {}
    for split, (pool, tests) in splits.items():
        cut = int(math.floor(FIT_SHARE * len(pool)))
        fit, cal = pool.iloc[:cut], pool.iloc[cut:]
        out[split] = {"fit_packets": int(len(fit)), "calibration_packets": int(len(cal)), "feature_sets": {}}
        for kind in ("F-SAGE", "F-noIP"):
            cols = feature_columns(fit, kind)
            enc = design(fit, cols)
            Xf, Xc = encode(fit, enc), encode(cal, enc)
            mu, sd = Xf.mean(0), Xf.std(0)
            sd[sd == 0] = 1.0

            def z(a, mu=mu, sd=sd):
                return np.clip((a - mu) / sd, -H.CLIP, H.CLIP)

            res = {"inputs": len(cols), "ip_inputs": sum(c.startswith("ip.") for c in cols), "tests": {}}
            for tname, tdf in tests.items():
                Xt = encode(tdf, enc)
                tc = tdf["_class"].fillna(-1).to_numpy(dtype=int)
                d = detectors(z(Xf), z(Xc), z(Xt))
                entry = {"packets": int(len(tdf)), "attack_packets": int((tc >= 0).sum())}
                for name, runs in d.items():
                    sets = [score_set(c, t, tc) for c, t in runs]
                    if len(sets) == 1:
                        entry[name] = sets[0]
                    else:
                        entry[name] = {"per_seed": sets, **{k: {"mean": float(np.mean([s[k] for s in sets])),
                                                                "min": float(np.min([s[k] for s in sets])),
                                                                "max": float(np.max([s[k] for s in sets]))}
                                                            for k in ("auc", "detection_rate", "false_positive_rate")}}
                res["tests"][tname] = entry
                print(f"P {split} {kind} {tname}: iforest {entry['iforest']['auc']['mean']:.3f}, knn {entry['knn']['auc']:.3f}, "
                      f"hbos {entry['hbos']['auc']:.3f} ({res['inputs']} inputs, {res['ip_inputs']} IP)", flush=True)
            out[split]["feature_sets"][kind] = res
    return out


# -------------------------------------------------------------------------------------------------------- arm F
def windows(df) -> tuple[np.ndarray, list[set]]:
    rows = df[(df["udp.srcport"] == "8805") | (df["udp.dstport"] == "8805")]
    groups: dict = {}
    for src, dst, tr, stream, mt, cl in zip(rows["ip.src"].astype(str), rows["ip.dst"].astype(str), rows["udp.time_relative"],
                                           rows["udp.stream"].astype(str), rows["pfcp.msg_type"], rows["_class"], strict=True):
        pair = tuple(sorted([src, dst]))
        t = float(tr) if str(tr) not in ("", "nan") else 0.0
        groups.setdefault((pair, stream), []).append((t, src, msg_type(mt), cl))
    feats, classes = [], []
    for _key, pk in groups.items():
        pk.sort(key=lambda x: x[0])
        t0 = pk[0][0]
        win: dict[int, list] = {}
        for p in pk:
            win.setdefault(int((p[0] - t0) // WINDOW_S), []).append(p)
        for _w, ps in sorted(win.items()):
            first_src = ps[0][1]
            row = {"duration": (ps[-1][0] - ps[0][0]) * 1e6, "fwd_packets": sum(p[1] == first_src for p in ps),
                   "bwd_packets": sum(p[1] != first_src for p in ps)}
            for col, mt in COUNTER_TYPE.items():
                row[col] = sum(p[2] == mt for p in ps)
            feats.append([row[c] for c in K3Y_INPUTS])
            classes.append({int(p[3]) for p in ps if p[3] == p[3] and int(p[3]) in PFCP_CLASSES})
    return np.array(feats, dtype=np.float64), classes


def arm_f(caps: dict) -> dict:
    root = Path(D.data_root()) / "raw" / "5gc-pfcp"
    app = PA.app_runs(root)
    heads = [r["head"] for r in app.values()]
    shared = set.intersection(*(set(h) for h in heads))
    base = [c for c in heads[0] if c in shared and c not in PA.APP_IDENTIFIERS and c != "Label"]
    Xs, ys = zip(*(PA.app_matrix(app[n], base) for n in sorted(app)), strict=True)
    names = [c for j, c in enumerate(base) if np.ptp(np.concatenate([x[:, j] for x in Xs])) > 0]
    if names != K3Y_INPUTS:
        raise SystemExit(f"the four K3Y days give the inputs {names}, not the ten the pre-registration names: run nothing")
    cols = [base.index(c) for c in names]
    fx, fy, vx, vy = [], [], [], []
    for x, yy in zip(Xs, ys, strict=True):
        cut = int(round(0.8 * len(yy)))
        fx.append(x[:cut, cols])
        fy.append(yy[:cut])
        vx.append(x[cut:, cols])
        vy.append(yy[cut:])
    Xf, yf, Xv, yv = np.concatenate(fx), np.concatenate(fy), np.concatenate(vx), np.concatenate(vy)
    T = H._module("telecom_nidd", REPO / "scripts" / "train" / "telecom_nidd.py")
    S = H._module("telecom_nidd_student", REPO / "scripts" / "train" / "telecom_nidd_student.py")
    teachers = []
    for seed in H.SEEDS:
        m = T._booster(SimpleNamespace(n_estimators=300, max_depth=8, seed=seed))
        m.set_params(device="cpu")
        m.fit(Xf, yf)
        teachers.append(m)
    mu, sd = Xf.mean(0), Xf.std(0)
    sd[sd == 0] = 1.0

    def z(a):
        return np.clip((a - mu) / sd, -H.CLIP, H.CLIP)

    onehot = np.eye(2)
    fits = {l2: S.fit(z(Xf), onehot[yf], l2) for l2 in S.L2_GRID}
    loss = {l2: S.log_loss(S.softmax(z(Xv) @ W.T + b), onehot[yv]) for l2, (W, b) in fits.items()}
    W, b = fits[min(loss, key=lambda k: (loss[k], k))]
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import NearestNeighbors

    normal = Xf[yf == 0]
    nmu, nsd = normal.mean(0), normal.std(0)
    nsd[nsd == 0] = 1.0

    def zn(a):
        return np.clip((a - nmu) / nsd, -H.CLIP, H.CLIP)

    forests = [IsolationForest(n_estimators=100, max_samples="auto", random_state=s).fit(zn(normal)) for s in PA.IFOREST_SEEDS]
    nn = NearestNeighbors(n_neighbors=PA.KNN_K).fit(zn(normal))
    out = {"k3y_fit_flows": int(len(yf)), "k3y_validation_flows": int(len(yv)), "captures": {}}
    for k, df in caps.items():
        X, classes = windows(df)
        if not len(X):
            continue
        scores = {f"teacher_seed_{s}": t.predict_proba(X)[:, 1] for s, t in zip(H.SEEDS, teachers, strict=True)}
        lg = z(X) @ W.T + b
        scores["student"] = lg[:, 1] - lg[:, 0]
        for s, f in zip(PA.IFOREST_SEEDS, forests, strict=True):
            scores[f"iforest_seed_{s}"] = -f.score_samples(zn(X))
        scores["knn"] = nn.kneighbors(zn(X))[0].mean(1)
        scores["hbos"] = PA.hbos(zn(normal), zn(X))
        mal = [i for i, c in enumerate(classes) if c]
        ranks = {name: (np.argsort(np.argsort(-s, kind="stable"), kind="stable") + 1) for name, s in scores.items()}
        # Added 2026-11-29 after the AUC tie correction (references/auc-ties-correction-2026-11-29.md): the ordinal rank
        # above breaks a tie by the windows' order, so each window also carries the best and worst rank its score can
        # take among the windows that tie with it (1 + those scored strictly higher; those scored at least as high).
        def rank_range(s: np.ndarray, i: int) -> list[int]:
            return [int(np.sum(s > s[i])) + 1, int(np.sum(s >= s[i]))]

        out["captures"][str(k)] = {"windows": int(len(X)), "malicious_windows": len(mal),
                                   "malicious": [{"classes": sorted(classes[i]), "packets": int(X[i, 1] + X[i, 2]),
                                                  "rank_of_windows": {n: int(r[i]) for n, r in ranks.items()},
                                                  "rank_range_of_windows": {n: rank_range(s, i) for n, s in scores.items()}}
                                                 for i in mal]}
        print(f"F capture {k}: {len(X)} windows, {len(mal)} malicious", flush=True)
    return out


def main() -> int:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")
    tar_path = Path(D.data_root()) / "raw" / "5g-attacks" / f"{ROOT_DIR}.tar.gz"
    if hashlib.sha256(tar_path.read_bytes()).hexdigest() != TARBALL_SHA256:
        raise SystemExit(f"{tar_path.name} is not the tarball the pre-registration names: run nothing")
    caps = load(tar_path)
    record = {"preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
              "dataset": {"repository": "github.com/clem272001/5G-Attacks", "commit": ROOT_DIR.split("-")[-1],
                          "licence": "Apache-2.0", "tarball_sha256": TARBALL_SHA256},
              "arm_a_audit": {str(k): audit(v) for k, v in caps.items()}}
    print("A:", json.dumps({k: v["ip_header_length_per_class"] for k, v in record["arm_a_audit"].items()}), flush=True)
    record["arm_p_packet_level"] = arm_p(caps)
    record["arm_f_flow_level"] = arm_f(caps)
    import sklearn

    record["tools"] = {"scikit-learn": sklearn.__version__, "numpy": np.__version__}
    out = REPO / "docs" / "measurements" / f"telecom-5g-attacks-pfcp-{date.today().isoformat()}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
