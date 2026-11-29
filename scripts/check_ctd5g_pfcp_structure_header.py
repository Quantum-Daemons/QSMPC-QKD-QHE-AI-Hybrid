#!/usr/bin/env python3
"""The PFCP header of the packets the CTD5G structure check's set A finds, as its post-hoc addendum states
(references/telecom-ctd5g-pfcp-structure-preregistration-addendum-header.md, written after that check's results).

Labels the thirteen original captures with the structure check's functions, holds the labels to the CTD5G check's
record, counts each attack type's (message type, S, MP, FO) combinations by direction against the benign reference's
and the kNN's fitting sample's, and refits the three cuts as the structure check does, its capture AUCs held to that
check's record, to give each cut's detection rate by direction. Writes
docs/measurements/telecom-ctd5g-pfcp-structure-header-<date>.json, counts and aggregates only.

    QSH_DATA_ROOT=... python scripts/check_ctd5g_pfcp_structure_header.py
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import zipfile
from collections import Counter
from datetime import date
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
PREREG = REPO / "references" / "telecom-ctd5g-pfcp-structure-preregistration-addendum-header.md"
PREREG_SHA256 = "62904b4f8eaea381425d3d9b90e17f1f31931509f4820740d4ab46e0c877d175"
STRUCTURE_RECORD = REPO / "docs" / "measurements" / "telecom-ctd5g-pfcp-structure-2026-11-29.json"
CHECK_RECORD = REPO / "docs" / "measurements" / "telecom-ctd5g-pfcp-2026-11-29.json"


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


ST = _module("check_ctd5g_pfcp_structure", REPO / "scripts" / "check_ctd5g_pfcp_structure.py")
CT, PA, H, D = ST.CT, ST.PA, ST.H, ST.D


def header(p) -> tuple[int, int, int, int]:
    return (p.msg_type, p.s, p.mp, p.fo)


def flags(c: Counter) -> list:
    return [[{"s": k[1], "mp": k[2], "fo": k[3]}, n] for k, n in c.most_common()]


def main() -> int:
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest()
    if got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} hashes to {got[:12]}, not the committed {PREREG_SHA256[:12]}: run nothing")
    path = Path(D.data_root()) / "raw" / "ctd5g" / "CTD5G.zip"
    h = hashlib.sha256()
    with open(path, "rb") as fh:
        for chunk in iter(lambda: fh.read(1 << 22), b""):
            h.update(chunk)
    if h.hexdigest() != CT.ARCHIVE_SHA256:
        raise SystemExit("CTD5G.zip is not the archive the pre-registration names: run nothing")
    check, structure = json.loads(CHECK_RECORD.read_text()), json.loads(STRUCTURE_RECORD.read_text())
    z = zipfile.ZipFile(path)
    caps = {}
    for member in CT.BENIGN + CT.MIXED:
        rows, counts = ST.label_with_direction(z, member)
        want = {k: v for k, v in check["labelling"][member.split("/")[-1]].items() if k.startswith("label_")}
        if dict(counts) != want:
            raise SystemExit(f"{member}: labels {dict(counts)} are not the CTD5G check's {want}: run nothing")
        caps[member] = rows
        print(member, dict(counts), flush=True)

    # 1. Header combinations: the benign reference against each attack type's packets, by direction.
    benign = Counter(header(r[3]) for m in CT.BENIGN for r in caps[m] if r[1] == 0)
    attack = [r for m in CT.MIXED for r in caps[m] if r[1] == 1]
    # 2. The fitting sample, drawn as the structure check draws it.
    fit_rows = [r[:4] for m in CT.BENIGN[:8] for r in caps[m] if r[1] == 0]
    pick = np.random.default_rng(0).choice(len(fit_rows), size=min(CT.KNN_FIT, len(fit_rows)), replace=False)
    fit_sample = Counter(header(fit_rows[i][3]) for i in pick)
    combos = {}
    for kind in sorted({r[2] for r in attack}):
        combos[kind] = {}
        for side, from_attacker in (("from_attacker", True), ("to_attacker", False)):
            a = [r for r in attack if r[2] == kind and r[4] == from_attacker]
            out = {}
            for mt in sorted({r[3].msg_type for r in a}):
                rows = [r for r in a if r[3].msg_type == mt]
                hc = Counter(header(r[3]) for r in rows)
                out[str(mt)] = {
                    "packets": len(rows), "flags": flags(hc),
                    "share_header_never_benign": sum(n for k, n in hc.items() if benign[k] == 0) / len(rows),
                    "share_header_under_five_in_fitting_sample": sum(n for k, n in hc.items() if fit_sample[k] < 5) / len(rows),
                    "benign_flags_of_this_type": flags(Counter({k: n for k, n in benign.items() if k[0] == mt})),
                    "fitting_sample_packets_of_this_type": int(sum(n for k, n in fit_sample.items() if k[0] == mt))}
            combos[kind][side] = out

    # 3. Detection by direction: the structure check's three cuts, refitted exactly as it fits them.
    from sklearn.neighbors import NearestNeighbors

    cal_rows = [r[:4] for r in caps[CT.BENIGN[8]] if r[1] == 0]
    ie_vocab = [t for t, _ in Counter(ie for r in fit_rows for ie in r[3].ie_types).most_common(CT.TOP_IES)]
    type_vocab = sorted({r[3].msg_type for r in fit_rows})
    o = len(type_vocab) + 1
    cuts = {"A_type_and_flags": slice(0, o + 3), "B_and_length": slice(0, o + 4), "C_f_msg": slice(None)}
    Xf_all = CT.features(fit_rows, ie_vocab, type_vocab, False)
    Xc_all = CT.features(cal_rows, ie_vocab, type_vocab, False)
    tests = {m: [r for r in caps[m] if r[1] in (0, 1)] for m in CT.MIXED}
    Xt_all = {m: CT.features([r[:4] for r in rows], ie_vocab, type_vocab, False) for m, rows in tests.items()}
    detection = {}
    for name, cut in cuts.items():
        Xf, Xc = Xf_all[:, cut], Xc_all[:, cut]
        mu, sd = Xf.mean(0), Xf.std(0)
        sd[sd == 0] = 1.0

        def z_(a, mu=mu, sd=sd):
            return np.clip((a - mu) / sd, -H.CLIP, H.CLIP)

        zf = z_(Xf)
        sample = np.random.default_rng(0).choice(len(zf), size=min(CT.KNN_FIT, len(zf)), replace=False)
        nn = NearestNeighbors(n_neighbors=PA.KNN_K).fit(zf[sample])
        sc = nn.kneighbors(z_(Xc))[0].mean(1)
        detection[name] = {}
        for m, rows in tests.items():
            st = nn.kneighbors(z_(Xt_all[m][:, cut]))[0].mean(1)
            y = np.array([r[1] for r in rows])
            a = H.arm(sc, np.zeros(len(sc), dtype=int), st, y)
            cap = m.split("/")[-1]
            want = structure["ablation"][name]["captures"][cap]["auc"]
            if abs(a["auc"] - want) > 1e-9:
                raise SystemExit(f"{name} {cap}: scores {a['auc']}, the structure check recorded {want}: write nothing")
            thr = a["threshold_from_validation"]
            per = {}
            for kind in sorted({r[2] for r in rows if r[1] == 1}):
                per[kind] = {}
                for side, from_attacker in (("from_attacker", True), ("to_attacker", False)):
                    idx = [i for i, r in enumerate(rows) if r[1] == 1 and r[2] == kind and r[4] == from_attacker]
                    per[kind][side] = {"packets": len(idx),
                                       "detection_rate": float(np.mean(st[idx] > thr)) if idx else None}
            detection[name][cap] = {"threshold_from_validation": thr, "false_positive_rate": a["false_positive_rate"],
                                    "per_type": per}
        print(name, {c[-7:]: {k: v["from_attacker"]["detection_rate"] for k, v in d["per_type"].items()}
                     for c, d in detection[name].items()}, flush=True)

    record = {"preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256,
                                  "post_hoc": True},
              "structure_record": str(STRUCTURE_RECORD.relative_to(REPO)), "labelling_equals_the_check": True,
              "cuts_equal_the_structure_record": True, "benign_reference_packets": int(sum(benign.values())),
              "fitting_sample_packets": len(pick), "header_combinations": combos, "detection_by_direction": detection}
    out = REPO / "docs" / "measurements" / f"telecom-ctd5g-pfcp-structure-header-{date.today().isoformat()}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
