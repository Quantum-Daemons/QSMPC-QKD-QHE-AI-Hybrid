#!/usr/bin/env python3
"""Why CTD5G's PFCP floods separate by message structure, as pre-registered (Round 86, batch 15):
references/telecom-ctd5g-pfcp-structure-preregistration.md.

Labels the thirteen original captures as the CTD5G check does, keeping each attack packet's direction, and holds the
labelling to that check's record; then counts, per attack type and message type, the packets whose IE sequence, IE
multiset or length never occurs among benign packets of that type, by direction; and refits the check's kNN on three
cuts of its features, holding the full cut to the check's record. Writes
docs/measurements/telecom-ctd5g-pfcp-structure-<date>.json, counts and aggregates only.

    QSH_DATA_ROOT=... python scripts/check_ctd5g_pfcp_structure.py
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
PREREG = REPO / "references" / "telecom-ctd5g-pfcp-structure-preregistration.md"
PREREG_SHA256 = "377460bc449e9e95ff6a7c3de2234c7a51bb7a8bb833cf8030e2556fef16b3b9"
CHECK_RECORD = REPO / "docs" / "measurements" / "telecom-ctd5g-pfcp-2026-11-29.json"


def _module(name: str, path: Path):
    spec = importlib.util.spec_from_file_location(name, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


CT = _module("check_ctd5g_pfcp", REPO / "scripts" / "check_ctd5g_pfcp.py")
PL, PA, H = CT.PL, CT.PA, CT.H
from qsh.models import datasets as D  # noqa: E402


def label_with_direction(z: zipfile.ZipFile, member: str) -> tuple[list, Counter]:
    """The CTD5G check's labelling (its state machine, step for step), each row also carrying whether the packet comes
    from the attacker address."""
    attack_open = benign_open = None
    rows, counts = [], Counter()
    with z.open(member) as fh:
        for ts, link, data in PL.packets(fh):
            u = PL.udp(link, data)
            if u is None:
                continue
            m = PL.marker(u)
            if m is not None:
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
            is_attack = 1 if CT.EVIL in (u.src, u.dst) else 0
            if is_attack and attack_open is not None:
                kind = attack_open
            elif benign_open is not None:
                kind = benign_open
            else:
                kind, is_attack = "unknown", -1
            counts[f"label_{is_attack}"] += 1
            rows.append((ts, is_attack, kind, p, u.src == CT.EVIL))
    return rows, counts


def signatures(attack: list, benign_by_type: dict) -> dict:
    out = {}
    for mt in sorted({r[3].msg_type for r in attack}):
        a = [r for r in attack if r[3].msg_type == mt]
        b = benign_by_type.get(mt, {"seq": Counter(), "set": Counter(), "len": Counter()})
        seqs = Counter(r[3].ie_types for r in a)
        out[str(mt)] = {
            "packets": len(a),
            "share_ie_sequence_never_benign": sum(1 for r in a if r[3].ie_types not in b["seq"]) / len(a),
            "share_ie_multiset_never_benign": sum(1 for r in a if tuple(sorted(r[3].ie_types)) not in b["set"]) / len(a),
            "share_length_never_benign": sum(1 for r in a if r[3].length not in b["len"]) / len(a),
            "benign_packets_of_this_type": int(sum(b["seq"].values())),
            "top_attack_sequences": [[list(s), c] for s, c in seqs.most_common(3)],
            "top_benign_sequences": [[list(s), c] for s, c in b["seq"].most_common(3)]}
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
    if h.hexdigest() != CT.ARCHIVE_SHA256:
        raise SystemExit("CTD5G.zip is not the archive the pre-registration names: run nothing")
    check = json.loads(CHECK_RECORD.read_text())
    z = zipfile.ZipFile(path)
    caps = {}
    for member in CT.BENIGN + CT.MIXED:
        rows, counts = label_with_direction(z, member)
        want = {k: v for k, v in check["labelling"][member.split("/")[-1]].items() if k.startswith("label_")}
        if dict(counts) != want:
            raise SystemExit(f"{member}: labels {dict(counts)} are not the CTD5G check's {want}: run nothing")
        caps[member] = rows
        print(member, dict(counts), flush=True)

    benign_ref = [r for m in CT.BENIGN for r in caps[m] if r[1] == 0]
    by_type: dict = {}
    for r in benign_ref:
        d = by_type.setdefault(r[3].msg_type, {"seq": Counter(), "set": Counter(), "len": Counter()})
        d["seq"][r[3].ie_types] += 1
        d["set"][tuple(sorted(r[3].ie_types))] += 1
        d["len"][r[3].length] += 1
    attack_all = [r for m in CT.MIXED for r in caps[m] if r[1] == 1]
    comp = {}
    for kind in sorted({r[2] for r in attack_all}):
        a = [r for r in attack_all if r[2] == kind]
        comp[kind] = {"all": signatures(a, by_type),
                      "from_attacker": signatures([r for r in a if r[4]], by_type),
                      "to_attacker": signatures([r for r in a if not r[4]], by_type)}

    # Ablation: the check's F-msg cut three ways, kNN fitted exactly as the check fits it.
    from sklearn.neighbors import NearestNeighbors

    fit_rows = [r[:4] for m in CT.BENIGN[:8] for r in caps[m] if r[1] == 0]
    cal_rows = [r[:4] for r in caps[CT.BENIGN[8]] if r[1] == 0]
    ie_vocab = [t for t, _ in Counter(ie for r in fit_rows for ie in r[3].ie_types).most_common(CT.TOP_IES)]
    type_vocab = sorted({r[3].msg_type for r in fit_rows})
    o = len(type_vocab) + 1
    cuts = {"A_type_and_flags": slice(0, o + 3), "B_and_length": slice(0, o + 4), "C_f_msg": slice(None)}
    Xf_all = CT.features(fit_rows, ie_vocab, type_vocab, False)
    Xc_all = CT.features(cal_rows, ie_vocab, type_vocab, False)
    tests = {m: [r[:4] for r in caps[m] if r[1] in (0, 1)] for m in CT.MIXED}
    Xt_all = {m: CT.features(rows, ie_vocab, type_vocab, False) for m, rows in tests.items()}
    ablation = {}
    for name, cut in cuts.items():
        Xf, Xc = Xf_all[:, cut], Xc_all[:, cut]
        mu, sd = Xf.mean(0), Xf.std(0)
        sd[sd == 0] = 1.0

        def z_(a, mu=mu, sd=sd):
            return np.clip((a - mu) / sd, -H.CLIP, H.CLIP)

        zf = z_(Xf)
        pick = np.random.default_rng(0).choice(len(zf), size=min(CT.KNN_FIT, len(zf)), replace=False)
        nn = NearestNeighbors(n_neighbors=PA.KNN_K).fit(zf[pick])
        sc = nn.kneighbors(z_(Xc))[0].mean(1)
        res = {"inputs": int(Xf.shape[1]), "captures": {}}
        for m, rows in tests.items():
            st = nn.kneighbors(z_(Xt_all[m][:, cut]))[0].mean(1)
            y = np.array([r[1] for r in rows])
            a = H.arm(sc, np.zeros(len(sc), dtype=int), st, y)
            res["captures"][m.split("/")[-1]] = {"auc": a["auc"], "false_positive_rate": a["false_positive_rate"],
                                                 "per_type": CT.per_type(st, rows, a["threshold_from_validation"])}
        ablation[name] = res
        print(name, {k: round(v["auc"], 3) for k, v in res["captures"].items()}, flush=True)
    for cap, v in ablation["C_f_msg"]["captures"].items():
        want = check["feature_sets"]["F-msg"]["captures"][cap]["knn"]["auc"]
        if abs(v["auc"] - want) > 1e-9:
            raise SystemExit(f"{cap}: the full cut scores {v['auc']}, the CTD5G check recorded {want}: write nothing")
    record = {"preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
              "check_record": str(CHECK_RECORD.relative_to(REPO)), "labelling_equals_the_check": True,
              "full_cut_equals_the_check": True, "benign_reference_packets": len(benign_ref),
              "comparisons": comp, "ablation": ablation}
    out = REPO / "docs" / "measurements" / f"telecom-ctd5g-pfcp-structure-{date.today().isoformat()}.json"
    out.write_text(json.dumps(record, indent=1) + "\n")
    print("wrote", out.relative_to(REPO))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
