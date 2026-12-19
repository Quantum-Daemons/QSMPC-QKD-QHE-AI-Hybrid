#!/usr/bin/env python3
"""The genomics page's D1 v2 card payload, from the frozen run's outputs (Round 86, batch 45; the owner's choices of
2026-11-26 and 2026-12-13).

The owner's choice of 2026-12-12: nothing AkitaV2-derived is published before 2026-12-19, and the card ships only after
that day's check of the second author's view and the owner's panel. Until then this writes to a folder outside the
repository (the default); `--out web/public/data/genomics` is for that day, and the repository's test keeps any
`akita_v2` file out of `web/public` before it.

Reads (all outside the repository): `tools_external/akita_v2_d1v2/` - fit_record.first.json (the pre-registered fit),
fit_model.npz (its coefficients, saved by the re-run that reproduced every figure), labels_w*.npz (the maps of the 30
people the genomics payload ships, and every haplotype's label) and snv_w*.npz (the variants); and D1 v1's
`akita_d1_inputs.json` (the people, their super-populations and the split).

Writes `akita_v2_d1v2.json` and `akita_v2_d1v2_maps.bin`:
  - each window's figures as the record has them, and its model: the selected variants (GRCh38 position, alleles,
    coefficient) and the intercept;
  - the 30 shipped people (all in the test part): their alternate-allele counts at the selected variants, their label
    (the mean of the two haplotypes' 1 - Spearman against the reference) and the model's plaintext prediction;
  - maps pooled from 512 to 128 bins (4 x 4 means, the first two diagonals excluded as the model excludes them): each
    window's reference map in float16, and for three of the 30 (the lowest, median and highest mean label over the
    windows) each haplotype's difference from the reference in int8 with its own scale, so that differences far
    smaller than the map's range survive.

Run: .venv/bin/python -I scripts/data/build_d1v2_card.py [--out DIR]
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
WORK = REPO.parent / "tools_external" / "akita_v2_d1v2"
DEFAULT_OUT = WORK / "card"
N_BINS, OFFSET, POOL = 512, 2, 4
SEQ_LEN, PAD = 1_310_720, 131_072


def full_map(triu: np.ndarray, n: int = N_BINS, offset: int = OFFSET) -> np.ndarray:
    """The symmetric n x n map from its upper triangle (diagonal offset `offset`); the excluded band is NaN."""
    iu = np.triu_indices(n, offset)
    if len(iu[0]) != len(triu):
        raise ValueError(f"{len(triu)} values is not the upper triangle of {n} bins at offset {offset}")
    m = np.full((n, n), np.nan, dtype=np.float64)
    m[iu] = triu
    m[(iu[1], iu[0])] = triu
    return m


def pool(m: np.ndarray, k: int = POOL) -> np.ndarray:
    """k x k block means that skip missing entries; a block with none stays NaN."""
    n = m.shape[0] // k
    b = m[: n * k, : n * k].reshape(n, k, n, k)
    ok = np.isfinite(b)
    s = np.where(ok, b, 0.0).sum(axis=(1, 3))
    c = ok.sum(axis=(1, 3))
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.where(c > 0, s / np.maximum(c, 1), np.nan)


def upper(m: np.ndarray) -> np.ndarray:
    """The pooled map's upper triangle, diagonal included (the page rebuilds the symmetric matrix)."""
    return m[np.triu_indices(m.shape[0], 0)]


def int8_diff(d: np.ndarray) -> tuple[np.ndarray, float]:
    """A difference map as int8 with one scale: value = q * scale. NaN becomes -128."""
    finite = d[np.isfinite(d)]
    scale = float(np.max(np.abs(finite))) / 127 if finite.size and np.max(np.abs(finite)) > 0 else 1.0
    q = np.full(d.shape, -128, dtype=np.int8)
    ok = np.isfinite(d)
    q[ok] = np.clip(np.rint(d[ok] / scale), -127, 127).astype(np.int8)
    return q, scale


def showcase(labels: np.ndarray) -> list[int]:
    """Indices (into the shipped list) of the lowest, the median and the highest mean label."""
    order = np.argsort(labels, kind="stable")
    return [int(order[0]), int(order[len(order) // 2]), int(order[-1])]


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT)
    a = ap.parse_args()
    sys.path.insert(0, str(REPO / "src"))
    sys.path.insert(0, str(REPO / "scripts" / "train"))
    from akita_v2_d1v2 import PREREG, PREREG_SHA256, fold_plan  # noqa: E402

    from qsh.models import datasets  # noqa: E402

    record = json.loads((WORK / "fit_record.first.json").read_text())
    if record["preregistration"]["sha256"] != PREREG_SHA256:
        raise SystemExit("the record is not the frozen pre-registration's")
    model = np.load(WORK / "fit_model.npz")
    meta = json.loads(datasets.artifacts("akita_d1_inputs.json").read_text())
    part = np.load(datasets.artifacts("akita_d1_inputs.npz"))["part"]
    ids, shipped = meta["ids"], [meta["ids"].index(s) for s in meta["shipped"]]
    if any(part[i] != 2 for i in shipped):
        raise SystemExit("a shipped person is not in the test part")
    plan = {p["window"]: p for p in fold_plan()}

    windows, x_all, blocks, maps_bin, map_index = [], [], [], bytearray(), []
    person_labels = np.zeros((len(shipped), len(record["windows"])))
    for wrec in record["windows"]:
        w = wrec["window"]
        p = plan[w]
        lo = p["input"][0]
        snv = np.load(WORK / f"snv_w{w:02d}.npz")
        lab = np.load(WORK / f"labels_w{w:02d}.npz")
        sel = model[f"sel_w{w:02d}"].astype(int)
        coef, icpt = model[f"coef_w{w:02d}"].astype(float), float(model[f"icpt_w{w:02d}"])
        haps = np.unpackbits(snv["haps"], axis=2, count=int(snv["n_snv"]))
        counts = haps[shipped][:, :, sel].sum(axis=1).astype(int)          # (person, selected)
        D = lab["D"][shipped][:, :, 0]                                     # (person, haplotype), primary label
        person_labels[:, w] = D.mean(axis=1)
        x_all.append(counts)
        blocks.append((coef, icpt))
        # The record names the selected variants by their 0-based offsets in the input; the saved model must agree.
        if [int(snv["pos"][j]) for j in sel] != wrec["ref_selected_positions"]:
            raise SystemExit(f"window {w}: the saved model's variants are not the record's")
        positions = [int(lo + int(snv["pos"][j]) + 1) for j in sel]       # 1-based GRCh38, as the VCF writes it
        windows.append({
            "window": w, "chr": wrec["chr"], "start": wrec["start"], "end": wrec["start"] + 1_048_576,
            "input": [lo, lo + SEQ_LEN], "model_fold": p["model"], "test_fold": p["test_fold"],
            "candidates": wrec["candidates"], "qualifies": wrec["qualifies"],
            "figures": {k: wrec[k] for k in ("ref_alpha", "ref_test_r2", "ref_test_spearman", "ref_super_population_r2",
                                             "ref_best_single_r2", "anc_test_r2", "anc_super_population_r2",
                                             "anc_best_single_r2")},
            "variants": [{"pos": pos, "ref": str(snv["ref"][j]), "alt": str(snv["alt"][j]), "coef": round(float(c), 9)}
                         for pos, j, c in zip(positions, sel, coef, strict=True)],
            "intercept": round(icpt, 9),
        })
    show = showcase(person_labels.mean(axis=1))
    for wrec in record["windows"]:
        w = wrec["window"]
        lab = np.load(WORK / f"labels_w{w:02d}.npz")
        ref = pool(full_map(lab["m_ref"].astype(np.float64)))
        ref_u = upper(ref).astype(np.float16)
        map_index.append({"window": w, "kind": "reference", "offset": len(maps_bin), "length": ref_u.nbytes,
                          "dtype": "float16"})
        maps_bin += ref_u.tobytes()
        for s in show:
            for k in range(2):
                hap = pool(full_map(lab["ship_maps"][s, k].astype(np.float64)))
                q, scale = int8_diff(upper(hap) - upper(ref))
                map_index.append({"window": w, "kind": "haplotype-minus-reference", "person": meta["shipped"][s],
                                  "haplotype": k, "offset": len(maps_bin), "length": q.nbytes, "dtype": "int8",
                                  "scale": scale})
                maps_bin += q.tobytes()
    people = []
    for r, i in enumerate(shipped):
        xs = [x_all[w][r].tolist() for w in range(len(windows))]
        pred = [float(np.dot(blocks[w][0], x_all[w][r]) + blocks[w][1]) for w in range(len(windows))]
        people.append({"id": ids[i], "super_population": meta["super_population"][i], "counts": xs,
                       "label": [round(float(v), 9) for v in person_labels[r]],
                       "prediction": [round(v, 9) for v in pred], "showcase": r in show})
    out = a.out
    out.mkdir(parents=True, exist_ok=True)
    (out / "akita_v2_d1v2_maps.bin").write_bytes(bytes(maps_bin))
    payload = {
        "title": "D1 v2: per-person 3D-genome divergence predicted by AkitaV2, and a linear model of it",
        "preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
        "criteria": {"criterion_1_met": record["criterion_1_met"], "qualifying_windows": record["qualifying_windows"],
                     "ckks_python": record["ckks_python"], "card": record["card"]},
        "what_it_is": ("A prediction, not a measurement: AkitaV2's predicted contact map for each 1000 Genomes "
                       "haplotype against the GRCh38 reference's, and a ridge model of the divergence from at most ten "
                       "variants a window. Not a disease risk, a clinical figure or anyone's measured chromatin."),
        "model_credit": ("AkitaV2: Smaruj, Kamulegeya, Kelley and Fudenberg, PLoS Comput Biol 21(2), e1012824 (2025), "
                         "CC BY. Trained weights under the basenji repository's Apache-2.0, per the authors' answer of "
                         "2026-12-12; not redistributed."),
        "data_credit": ("1000 Genomes Project (20190312 phased GRCh38 release, IGSR; cite The 1000 Genomes Project "
                        "Consortium, Nature 526, 68-74, 2015) and the GRCh38 reference from Ensembl."),
        # What tests/test_r86_every_shipped_data_file_is_licensed.py asks of a file of rows (2026-12-19, the day it ships):
        # the licence, as genomics/pgs000783_breast_cancer.json states its two parts, its link, the changes and the credit.
        "licence": ("Apache-2.0 (the model whose predictions these are: AkitaV2's trained weights, calico/basenji#225); "
                    "none (the 1000 Genomes genotypes, IGSR's terms)"),
        "licence_url": "https://www.apache.org/licenses/LICENSE-2.0",
        "modifications": ("AkitaV2's predicted contact maps for each haplotype, compared with the reference's (1 - Spearman) "
                          "to give each window's label; a ridge model per window fitted as pre-registered; for the 30 people "
                          "shipped, the alternate-allele counts at the selected variants, the label and the prediction; maps "
                          "pooled from 512 to 128 bins, references in float16 and three people's differences in int8."),
        "attribution": ("Model: Smaruj, Kamulegeya, Kelley and Fudenberg, 'AkitaV2', PLoS Comput Biol 21(2), e1012824 (2025); "
                        "code and weights from the basenji repository (Apache-2.0). Data: The 1000 Genomes Project "
                        "Consortium, Nature 526, 68-74 (2015), through IGSR; GRCh38 from Ensembl."),
        "maps": {"bins": N_BINS // POOL, "pooled_from": N_BINS, "pool": POOL, "diagonal_offset": OFFSET,
                 "bin_bp": 1_048_576 // (N_BINS // POOL), "file": "akita_v2_d1v2_maps.bin",
                 "sha256": hashlib.sha256(bytes(maps_bin)).hexdigest(), "index": map_index,
                 "note": ("Pooled 4 x 4 for the page; the labels were computed on the full 512-bin maps "
                          "(130,305 values).")},
        "windows": windows,
        "people": people,
    }
    (out / "akita_v2_d1v2.json").write_text(json.dumps(payload, indent=1) + "\n")
    print(f"{len(windows)} windows, {len(people)} people, {len(map_index)} maps, {len(maps_bin):,} bytes -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
