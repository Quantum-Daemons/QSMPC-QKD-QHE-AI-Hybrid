#!/usr/bin/env python3
"""PFCP detection on CTD5G, as pre-registered (Round 86, batch 14): references/telecom-ctd5g-pfcp-preregistration.md.

Labels every PFCP packet of the thirteen original captures by the authors' published algorithm, re-implemented
(`post_process/trace_labelling.py` in github.com/thomas-hoger/CTD-5G: an attack is to or from 10.100.200.66, typed by the
open marker interval); builds message-structure features with no address or port, and a second set with recent message
rates; fits normal-only IForest, HBOS and kNN on benign captures 1 to 8, sets thresholds on capture 9, and scores the four
mixed captures per attack type. Reads the archive in place with scripts/pcap_lite.py and writes
docs/measurements/telecom-ctd5g-pfcp-<date>.json, aggregate figures only.

    QSH_DATA_ROOT=... python scripts/check_ctd5g_pfcp.py
"""

from __future__ import annotations

import bisect
import hashlib
import importlib.util
import json
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PREREG = REPO / "references" / "telecom-ctd5g-pfcp-preregistration.md"
PREREG_SHA256 = "cd016cfa7116a9fd1f8bac8fac768be21d453d339b80a530501695af1946156e"
ARCHIVE_SHA256 = "78bc3385ee9311e8f70e846478d62b3a2a1e7ee592107c4a550c378eb5be92f2"
EVIL = "10.100.200.66"
BENIGN = [f"CTD5G/benign/original/benign_original ({i}).pcap" for i in range(1, 10)]
MIXED = [f"CTD5G/both/original/both_original ({i}).pcap" for i in range(1, 5)]
TOP_IES, KNN_FIT = 40, 20000


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


PL = _module("pcap_lite", REPO / "scripts" / "pcap_lite.py")
PA = _module("check_pfcp_audit_app_layer_normal_only", REPO / "scripts" / "check_pfcp_audit_app_layer_normal_only.py")
H = PA.H
from qsh.models import datasets as D  # noqa: E402


def label_capture(z: zipfile.ZipFile, member: str) -> dict:
    """Every PFCP packet in file order, labelled as the authors' algorithm labels it."""
    attack_open = benign_open = None
    rows, counts = [], Counter()
    with z.open(member) as fh:
        for ts, link, data in PL.packets(fh):
            u = PL.udp(link, data)
            if u is None:
                continue
            m = PL.marker(u)
            if m is not None:
                counts["markers"] += 1
                if m.start:
                    if m.attack:
                        attack_open = m.name
                    else:
                        benign_open = m.name
                elif m.attack:
                    attack_open = None
                else:
                    benign_open = None
                continue
            p = PL.pfcp(u)
            if p is None:
                continue
            is_attack = 1 if EVIL in (u.src, u.dst) else 0
            if is_attack and attack_open is not None:
                kind = attack_open
            elif benign_open is not None:
                kind = benign_open
                if is_attack:
                    counts["attacker_packets_in_a_benign_interval"] += 1
            else:
                kind, is_attack = "unknown", -1
            counts["pfcp"] += 1
            counts[f"label_{is_attack}"] += 1
            rows.append((ts, is_attack, kind, p))
    return {"rows": rows, "counts": dict(counts)}


def features(rows: list, ie_vocab: list[int], type_vocab: list[int], with_rate: bool) -> np.ndarray:
    ts = np.array([r[0] for r in rows])
    order = np.argsort(ts, kind="stable")
    sorted_ts = ts[order]
    by_type: dict[int, list[float]] = {}
    for i in order:
        by_type.setdefault(rows[i][3].msg_type, []).append(ts[i])
    ie_index = {t: j for j, t in enumerate(ie_vocab)}
    type_index = {t: j for j, t in enumerate(type_vocab)}
    width = len(type_vocab) + 1 + 4 + 1 + len(ie_vocab) + 1 + (4 if with_rate else 0)
    X = np.zeros((len(rows), width))
    for i, (t, _a, _k, p) in enumerate(rows):
        X[i, type_index.get(p.msg_type, len(type_vocab))] = 1.0
        o = len(type_vocab) + 1
        X[i, o:o + 4] = (p.s, p.mp, p.fo, p.length)
        X[i, o + 4] = len(p.ie_types)
        for ie in p.ie_types:
            X[i, o + 5 + ie_index.get(ie, len(ie_vocab))] += 1.0
        if with_rate:
            r = o + 5 + len(ie_vocab) + 1
            X[i, r] = bisect.bisect_left(sorted_ts, t) - bisect.bisect_left(sorted_ts, t - 1.0)
            X[i, r + 1] = bisect.bisect_left(sorted_ts, t) - bisect.bisect_left(sorted_ts, t - 10.0)
            same = by_type[p.msg_type]
            X[i, r + 2] = bisect.bisect_left(same, t) - bisect.bisect_left(same, t - 1.0)
            X[i, r + 3] = bisect.bisect_left(same, t) - bisect.bisect_left(same, t - 10.0)
    return X


def per_type(test_scores: np.ndarray, rows: list, thr: float) -> dict:
    lab = np.array([r[1] for r in rows])
    benign = test_scores[lab == 0]
    out = {}
    for kind in sorted({r[2] for r in rows if r[1] == 1}):
        idx = np.array([i for i, r in enumerate(rows) if r[1] == 1 and r[2] == kind])
        s = test_scores[idx]
        out[kind] = {"packets": int(len(s)),
                     "auc_against_benign": H.auc(np.concatenate([s, benign]), np.r_[np.ones(len(s)), np.zeros(len(benign))].astype(int)),
                     "detection_rate": float(np.mean(s > thr))}
    return out


def main() -> int:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")
    path = Path(D.data_root()) / "raw" / "ctd5g" / "CTD5G.zip"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    if h.hexdigest() != ARCHIVE_SHA256:
        raise SystemExit("CTD5G.zip is not the archive the pre-registration names: run nothing")
    from sklearn.ensemble import IsolationForest
    from sklearn.neighbors import NearestNeighbors

    z = zipfile.ZipFile(path)
    caps = {}
    for member in BENIGN + MIXED:
        caps[member] = label_capture(z, member)
        print(member, json.dumps(caps[member]["counts"]), flush=True)
    fit_rows = [r for m in BENIGN[:8] for r in caps[m]["rows"] if r[1] == 0]
    cal_rows = [r for r in caps[BENIGN[8]]["rows"] if r[1] == 0]
    ie_counts = Counter(ie for r in fit_rows for ie in r[3].ie_types)
    ie_vocab = [t for t, _ in ie_counts.most_common(TOP_IES)]
    type_vocab = sorted({r[3].msg_type for r in fit_rows})
    record = {"preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
              "dataset": {"zenodo": "15853959", "doi": "10.5281/zenodo.15853959", "licence": "GPL-3.0-or-later",
                          "archive_sha256": ARCHIVE_SHA256},
              "labelling": {m.split("/")[-1]: caps[m]["counts"] for m in caps},
              "benign_captures_attack_packets_left_out": {m.split("/")[-1]: caps[m]["counts"].get("label_1", 0) for m in BENIGN},
              "fit_packets": len(fit_rows), "calibration_packets": len(cal_rows),
              "message_types_in_fitting": type_vocab, "ie_types_kept": len(ie_vocab), "feature_sets": {}}
    rng = np.random.default_rng(0)
    for kind, with_rate in (("F-msg", False), ("F-rate", True)):
        Xf = features(fit_rows, ie_vocab, type_vocab, with_rate)
        Xc = features(cal_rows, ie_vocab, type_vocab, with_rate)
        mu, sd = Xf.mean(0), Xf.std(0)
        sd[sd == 0] = 1.0

        def z_(a, mu=mu, sd=sd):
            return np.clip((a - mu) / sd, -H.CLIP, H.CLIP)

        zf, zc = z_(Xf), z_(Xc)
        forests = [IsolationForest(n_estimators=100, max_samples="auto", random_state=s).fit(zf) for s in PA.IFOREST_SEEDS]
        pick = rng.choice(len(zf), size=min(KNN_FIT, len(zf)), replace=False)
        nn = NearestNeighbors(n_neighbors=PA.KNN_K).fit(zf[pick])
        res = {"inputs": int(Xf.shape[1]), "captures": {}}
        for member in MIXED:
            rows = [r for r in caps[member]["rows"] if r[1] in (0, 1)]
            zt = z_(features(rows, ie_vocab, type_vocab, with_rate))
            y = np.array([r[1] for r in rows])
            entry = {"packets": int(len(rows)), "attack_packets": int(y.sum())}
            runs = {"iforest": [(-f.score_samples(zc), -f.score_samples(zt)) for f in forests],
                    "knn": [(nn.kneighbors(zc)[0].mean(1), nn.kneighbors(zt)[0].mean(1))],
                    "hbos": [(PA.hbos(zf, zc), PA.hbos(zf, zt))]}
            for name, pairs in runs.items():
                sets = []
                for sc, st in pairs:
                    a = H.arm(sc, np.zeros(len(sc), dtype=int), st, y)
                    a["per_type"] = per_type(st, rows, a["threshold_from_validation"])
                    sets.append(a)
                if len(sets) == 1:
                    entry[name] = sets[0]
                else:
                    entry[name] = {"per_seed": sets, **{k: {"mean": float(np.mean([s[k] for s in sets])),
                                                            "min": float(np.min([s[k] for s in sets])),
                                                            "max": float(np.max([s[k] for s in sets]))}
                                                        for k in ("auc", "detection_rate", "false_positive_rate")}}
            res["captures"][member.split("/")[-1]] = entry
            print(f"{kind} {member.split('/')[-1]}: iforest {entry['iforest']['auc']['mean']:.3f}, knn {entry['knn']['auc']:.3f}, "
                  f"hbos {entry['hbos']['auc']:.3f}", flush=True)
        record["feature_sets"][kind] = res
    import sklearn

    record["tools"] = {"scikit-learn": sklearn.__version__, "numpy": np.__version__, "reader": "scripts/pcap_lite.py"}
    out = REPO / "docs" / "measurements" / f"telecom-ctd5g-pfcp-{date.today().isoformat()}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
