#!/usr/bin/env python3
"""D1 v2: per-haplotype 3D-genome divergence from AkitaV2 (Round 86, batch 45; the owner's choices of 2026-11-26,
2026-11-27 and 2026-12-12).

The weights' licence: David Kelley (Calico) answered the owner's inquiry on 2026-12-12 - the trained Akita v1 and
AkitaV2 weights are under the basenji repository's Apache-2.0, commercial use and publishing derived predictions are
fine. The owner's choice of 2026-12-12: nothing AkitaV2-derived is published before 2026-12-19. The draft
pre-registration is frozen into `references/` only after the GPU check below passes, and before any label is computed.

Stages (WORK is outside the repository; nothing here writes into it):

    python -I scripts/train/akita_v2_d1v2.py inputs     # GRCh38 inputs (Ensembl REST) + 1000 Genomes 20190312 SNVs
    python -I scripts/train/akita_v2_d1v2.py ancestor   # the archaic-ancestor sequence of each input (Zenodo range reads)
    <TF venv>/python scripts/train/akita_v2_d1v2.py export     # each needed fold's weights + TF on one sequence
    python -I scripts/train/akita_v2_d1v2.py cpucheck   # the PyTorch port against TF, one sequence a fold, CPU
    python -I scripts/train/akita_v2_d1v2.py gpucheck   # the port on the GPU against the CPU, the port check's 8 inputs
    python -I scripts/train/akita_v2_d1v2.py labels     # after the freeze: every map, forward and reverse complement

Windows and folds: D1 v1's twelve windows (`docs/measurements/genomics-3d-divergence-2026-11-26.json`). Each window is
scored by the model whose held-out test fold holds it (AkitaV2's README: the model index is the test fold, index plus
one modulo eight the validation fold), found from the bucket's `sequences.bed`: every one of windows 1 to 11 overlaps
sequences of exactly one fold. Window 0 (chr19) overlaps no sequence of any fold, so no model trained on it; it is
scored by fold 0's model by this fixed rule.
"""
from __future__ import annotations

import argparse
import base64
import gzip
import hashlib
import io
import json
import os
import sys
import time
import urllib.request
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[2]
TOOLS = REPO.parent / "tools_external"
WORK = TOOLS / "akita_v2_d1v2"
PORT = TOOLS / "akita_v2_port_check"
D1_RECORD = REPO / "docs" / "measurements" / "genomics-3d-divergence-2026-11-26.json"
SEQ_LEN, WINDOW, PAD = 1_310_720, 1_048_576, 131_072
TOL = 1e-4
TARGET = 0                                            # HFF Micro-C (Krietenstein 2019), 3-2021/data/hg38/targets.txt
UA = {"User-Agent": "sequence-fetch"}
# The bucket's MD5 of each model (x-goog-hash, checked at download on 2026-11-27 and 2026-12-12).
MODEL_MD5 = {0: "2bQ1V9RK52LwnDS5CNtD+A==", 2: "/dsQ9bvhVL2Kwk+h3BO3yw==", 3: "oyXqVaO06ENbD3oJcUWC7g==",
             4: "xnexmPmmBcW5y4wcD3d1+Q==", 6: "ongPkWFnNOtm/nuwBesmDQ==", 7: "rTr1wsuoGsleSyIG2QZIMQ=="}
MODEL_BYTES = 12_854_344
PARAMS_MD5 = "fbJlvCKB1Y+5fWFphu/rtA=="
KG = ("http://ftp.1000genomes.ebi.ac.uk/vol1/ftp/data_collections/1000_genomes_project/release/"
      "20190312_biallelic_SNV_and_INDEL/ALL.chr{c}.shapeit2_integrated_snvindels_v2a_27022019.GRCh38.phased.vcf.gz")
ZENODO_GENOMES = "https://zenodo.org/records/13900918/files/genomes.zip"


def md5b64(path: Path) -> str:
    return base64.b64encode(hashlib.md5(path.read_bytes()).digest()).decode()


def windows() -> list[dict]:
    return json.loads(D1_RECORD.read_text())["windows"]


def fold_plan() -> list[dict]:
    """Each window's test fold from sequences.bed (input-interval overlap), and the model that scores it."""
    bed: dict[str, list[tuple[int, int, int]]] = {}
    for line in (TOOLS / "akita_v2" / "data_hg38" / "sequences.bed").read_text().splitlines():
        c, s, e, f = line.split()[:4]
        bed.setdefault(c, []).append((int(s), int(e), int(f.removeprefix("fold"))))
    plan = []
    for w, win in enumerate(windows()):
        lo = int(win["start"]) - PAD
        folds = sorted({f for s, e, f in bed.get(win["chr"], []) if min(lo + SEQ_LEN, e) - max(lo, s) > 0})
        if len(folds) > 1:
            raise SystemExit(f"window {w} overlaps folds {folds}: the pre-registration has no rule for it")
        plan.append({"window": w, "chr": win["chr"], "start": int(win["start"]), "input": [lo, lo + SEQ_LEN],
                     "test_fold": folds[0] if folds else None, "model": folds[0] if folds else 0})
    return plan


def fetch(url: str, timeout: int = 300, headers: dict | None = None) -> bytes:
    for attempt in range(6):
        try:
            req = urllib.request.Request(url, headers={**UA, **(headers or {})})
            with urllib.request.urlopen(req, timeout=timeout) as r:  # noqa: S310 - fixed public URLs
                return r.read()
        except Exception:  # noqa: BLE001 - retried, then raised
            if attempt == 5:
                raise
            time.sleep(2 ** attempt)
    raise AssertionError


# ---------------------------------------------------------------- inputs: GRCh38 and 1000 Genomes 20190312 SNVs
def stage_inputs() -> int:
    import pysam

    sys.path.insert(0, str(REPO / "src"))
    from qsh.models import datasets

    meta = json.loads(datasets.artifacts("akita_d1_inputs.json").read_text())
    ids = list(meta["ids"])
    part = np.load(datasets.artifacts("akita_d1_inputs.npz"))["part"]
    (WORK / "vcf_index").mkdir(parents=True, exist_ok=True)
    plan, info = fold_plan(), []
    for p in plan:
        w, chrom = p["window"], p["chr"].removeprefix("chr")
        lo = p["input"][0]
        cache = WORK / f"ref_w{w:02d}.txt"
        if not cache.exists():
            url = f"https://rest.ensembl.org/sequence/region/human/{chrom}:{lo + 1}..{lo + SEQ_LEN}:1?content-type=text/plain"
            cache.write_bytes(fetch(url, headers={"Content-Type": "text/plain"}).strip())
            time.sleep(0.5)
        ref = cache.read_text()
        if len(ref) != SEQ_LEN:
            raise SystemExit(f"window {w}: Ensembl returned {len(ref)} bases, not {SEQ_LEN}")
        tbi = WORK / "vcf_index" / f"chr{chrom}.tbi"
        if not tbi.exists():
            tbi.write_bytes(fetch(KG.format(c=chrom) + ".tbi"))
        tb = pysam.TabixFile(KG.format(c=chrom), index=str(tbi))   # range reads of the remote BGZF blocks only
        samples = [ln for ln in tb.header if ln.startswith("#CHROM")][0].split("\t")[9:]
        col = {s: i for i, s in enumerate(samples)}
        missing = [s for s in ids if s not in col]
        if missing:
            raise SystemExit(f"{len(missing)} of D1 v1's individuals are not in the 20190312 VCF: {missing[:5]}")
        order = np.asarray([col[s] for s in ids])
        n_s = len(samples)
        pos, alt, refb, haps = [], [], [], []
        skipped = {"indel": 0, "multi": 0, "ref_mismatch": 0, "not_gt_only": 0}
        for line in tb.fetch(chrom, lo, lo + SEQ_LEN):
            f = line.split("\t", 9)
            r, a = f[3].upper(), f[4].upper()
            if "," in a:
                skipped["multi"] += 1
                continue
            if len(r) != 1 or len(a) != 1:
                skipped["indel"] += 1
                continue
            k = int(f[1]) - 1 - lo                       # 0-based offset in the input
            if not 0 <= k < SEQ_LEN:
                continue
            if ref[k].upper() != r:
                skipped["ref_mismatch"] += 1
                continue
            g = f[9].rstrip("\n").encode()
            # The release's FORMAT is GT only and every call is phased and biallelic: "a|b" fields, tab-separated.
            if f[8] != "GT" or len(g) != 4 * n_s - 1:
                skipped["not_gt_only"] += 1
                continue
            arr = np.frombuffer(g + b"\t", dtype=np.uint8).reshape(n_s, 4)
            if not ((arr[:, 1] == ord("|")).all() and np.isin(arr[:, [0, 2]], (ord("0"), ord("1"))).all()):
                raise SystemExit(f"window {w} {chrom}:{f[1]}: an unphased, missing or multi-allelic call")
            h = (arr[order][:, [0, 2]] - ord("0")).astype(np.uint8)  # (individual, haplotype)
            pos.append(k)
            refb.append(r)
            alt.append(a)
            haps.append(h)
        H = np.stack(haps, axis=2) if haps else np.zeros((len(ids), 2, 0), np.uint8)   # (individual, hap, snv)
        np.savez_compressed(WORK / f"snv_w{w:02d}.npz", pos=np.asarray(pos, np.int32), ref=np.asarray(refb),
                            alt=np.asarray(alt), haps=np.packbits(H, axis=2), n_snv=np.int32(H.shape[2]))
        info.append({**p, "ensembl_sha256": hashlib.sha256(ref.encode()).hexdigest(),
                     "n_acgt": int(sum(b in "ACGTacgt" for b in ref)), "snvs": int(H.shape[2]), "skipped": skipped,
                     "alt_allele_carriers_median": float(np.median(H.sum(axis=(0, 1)))) if H.shape[2] else 0.0})
        print(json.dumps({k: info[-1][k] for k in ("window", "chr", "snvs", "skipped", "test_fold", "model")}), flush=True)
    (WORK / "inputs.json").write_text(json.dumps({"windows": info, "ids": len(ids), "split": np.bincount(part).tolist(),
                                                 "vcf": KG.format(c="N"), "reference": "Ensembl REST GRCh38"}, indent=1))
    return 0


# ---------------------------------------------------------------- ancestor: Zenodo 13900918 genomes.zip, range reads
class HttpRange(io.RawIOBase):
    """A read-only, seekable view of one HTTP resource that fetches only the byte ranges asked for."""

    def __init__(self, url: str):
        self.url = url
        head = urllib.request.Request(url, method="HEAD", headers=UA)
        with urllib.request.urlopen(head, timeout=120) as r:  # noqa: S310
            self.size = int(r.headers["Content-Length"])
        self.pos, self.fetched = 0, 0

    def seekable(self):
        return True

    def readable(self):
        return True

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def tell(self):
        return self.pos

    def readinto(self, b):
        if self.pos >= self.size:
            return 0
        end = min(self.size, self.pos + len(b)) - 1
        data = fetch(self.url, timeout=600, headers={"Range": f"bytes={self.pos}-{end}"})
        b[:len(data)] = data
        self.pos += len(data)
        self.fetched += len(data)
        return len(data)


def stage_ancestor() -> int:
    plan = fold_plan()
    raw = HttpRange(ZENODO_GENOMES)
    zf = zipfile.ZipFile(io.BufferedReader(raw, buffer_size=1 << 20))
    names = {Path(n).name: n for n in zf.namelist()}
    out, got = {}, {}
    for chrom in sorted({p["chr"] for p in plan}, key=lambda c: int(c[3:])):
        done = [q for q in plan if q["chr"] == chrom and (WORK / f"anc_w{q['window']:02d}.txt").exists()]
        if len(done) == sum(1 for q in plan if q["chr"] == chrom):   # resumable: Zenodo serves ~0.3 MB/s
            for q in done:
                s = (WORK / f"anc_w{q['window']:02d}.txt").read_text()
                out[q["window"]] = {"chr": chrom, "member": names.get(f"human_archaic_ancestor_in_hg38_{chrom}.fasta.gz"),
                                    "sha256": hashlib.sha256(s.encode()).hexdigest(),
                                    "n_acgt": int(sum(b in "ACGTacgt" for b in s)), "resumed": True}
            continue
        member = names.get(f"human_archaic_ancestor_in_hg38_{chrom}.fasta.gz")
        if member is None:
            raise SystemExit(f"genomes.zip has no ancestor FASTA for {chrom}")
        before = raw.fetched
        text = gzip.decompress(zf.read(member)).decode()
        got[chrom] = raw.fetched - before
        seq = "".join(line.strip() for line in text.splitlines() if not line.startswith(">"))
        for p in (q for q in plan if q["chr"] == chrom):
            lo = p["input"][0]
            s = seq[lo:lo + SEQ_LEN]
            if len(s) != SEQ_LEN:
                raise SystemExit(f"window {p['window']}: the ancestor gives {len(s)} bases")
            (WORK / f"anc_w{p['window']:02d}.txt").write_text(s)
            out[p["window"]] = {"chr": chrom, "member": member, "sha256": hashlib.sha256(s.encode()).hexdigest(),
                                "n_acgt": int(sum(b in "ACGTacgt" for b in s))}
        print(f"{chrom}: {got[chrom] / 1e6:.1f} MB read", flush=True)
    (WORK / "ancestor.json").write_text(json.dumps({"source": ZENODO_GENOMES, "licence": "CC BY 4.0",
                                                   "bytes_read": raw.fetched, "per_chromosome": got,
                                                   "windows": out}, indent=1))
    print(f"read {raw.fetched / 1e6:.1f} MB of {raw.size / 1e9:.2f} GB", flush=True)
    return 0


# ---------------------------------------------------------------- one-hot, the port, reverse complement
def one_hot_idx(seq: str) -> np.ndarray:
    lut = np.full(256, 4, dtype=np.uint8)                # 4 = N and other codes (all-zero row, as basenji's dna_1hot)
    for i, b in enumerate("ACGT"):
        lut[ord(b)] = i
        lut[ord(b.lower())] = i
    return lut[np.frombuffer(seq.encode(), dtype=np.uint8)]


def stage_export() -> int:
    """In the TF venv: each needed fold's weights (the graph is AkitaV2's, the same for every fold) and TF's output on
    the reference input of the window the fold scores."""
    os.environ.setdefault("TF_USE_LEGACY_KERAS", "1")
    os.environ.setdefault("TF_ENABLE_ONEDNN_OPTS", "0")
    os.environ["CUDA_VISIBLE_DEVICES"] = ""          # TF on the CPU, as the port check: the GPU may be another job's
    sys.path.insert(0, str(TOOLS / "basenji"))
    import tensorflow as tf
    from basenji import seqnn

    graph0 = json.loads((PORT / "graph.json").read_text())["layers"]
    plan = fold_plan()
    for fold in sorted({p["model"] for p in plan}):
        d = TOOLS / "akita_v2" / f"f{fold}c0"
        model_path, params = d / "model0_best.h5", d / "params.json"
        if model_path.stat().st_size != MODEL_BYTES or md5b64(model_path) != MODEL_MD5[fold] or md5b64(params) != PARAMS_MD5:
            raise SystemExit(f"fold {fold}: the model or its params is not the one the bucket lists")
        tf.keras.backend.clear_session()             # Keras numbers layers across the models of one process
        m = seqnn.SeqNN(json.loads(params.read_text())["model"])
        m.restore(str(model_path), head_i=0)
        model = m.model
        names = [layer.name for layer in model.layers]
        if names != [L["name"] for L in graph0]:
            raise SystemExit(f"fold {fold}: the layer list differs from the port check's graph")
        weights = {f"{layer.name}/{i}": wv for layer in model.layers for i, wv in enumerate(layer.get_weights())}
        np.savez(WORK / f"weights_f{fold}.npz", **weights)
        w = next(p["window"] for p in plan if p["model"] == fold)
        x = np.zeros((1, SEQ_LEN, 4), np.float32)
        idx = one_hot_idx((WORK / f"ref_w{w:02d}.txt").read_text())
        x[0, np.flatnonzero(idx < 4), idx[idx < 4]] = 1.0
        t0 = time.time()
        y = model(x, training=False).numpy()[0]
        np.save(WORK / f"tf_f{fold}_w{w:02d}.npy", y)
        print(f"fold {fold}: {len(weights)} arrays; TF on window {w} in {time.time() - t0:.1f} s", flush=True)
    return 0


def make_runner(weights_npz: Path, device: str):
    """AkitaV2 in PyTorch, layer by layer from the port check's graph (each layer by its TF definition), batched."""
    import torch
    import torch.nn.functional as F

    graph = json.loads((PORT / "graph.json").read_text())["layers"]
    W = np.load(weights_npz)
    cache: dict[str, torch.Tensor] = {}

    def w(name: str, i: int):
        key = f"{name}/{i}"
        if key not in cache:
            cache[key] = torch.from_numpy(np.ascontiguousarray(W[key])).to(device)
        return cache[key]

    def same_pad(k: int, d: int) -> tuple[int, int]:
        total = d * (k - 1)
        return total // 2, total - total // 2

    def run(x):                                      # x: (B, L, 4) float32 on device
        vals: dict[str, list] = {}
        for L in graph:
            name, cls, cfg = L["name"], L["class"], L["config"]
            ins = [vals[n][i] for n, i in L["inputs"]]
            if cls == "InputLayer":
                out = [x]
            elif cls == "StochasticReverseComplement":
                out = [ins[0], False]
            elif cls in ("StochasticShift", "Dropout"):
                out = [ins[0]]
            elif cls == "SwitchReverseTriu":
                if ins[1] is not False:
                    raise SystemExit("a reversed input reached SwitchReverseTriu")
                out = [ins[0]]
            elif cls == "ReLU":
                out = [F.relu(ins[0])]
            elif cls == "Conv1D":
                k, d = cfg["kernel_size"][0], cfg["dilation_rate"][0]
                h = F.pad(ins[0].permute(0, 2, 1), same_pad(k, d))
                y = F.conv1d(h, w(name, 0).permute(2, 1, 0), w(name, 1) if cfg.get("use_bias") else None, dilation=d)
                out = [y.permute(0, 2, 1)]
            elif cls == "Conv2D":
                k, d = cfg["kernel_size"][0], cfg["dilation_rate"][0]
                p = same_pad(k, d)
                h = F.pad(ins[0].permute(0, 3, 1, 2), (p[0], p[1], p[0], p[1]))
                y = F.conv2d(h, w(name, 0).permute(3, 2, 0, 1), w(name, 1) if cfg.get("use_bias") else None, dilation=d)
                out = [y.permute(0, 2, 3, 1)]
            elif cls == "BatchNormalization":
                g, b, mu, var = (w(name, i) for i in range(4))
                out = [(ins[0] - mu) / torch.sqrt(var + cfg["epsilon"]) * g + b]
            elif cls == "MaxPooling1D":
                pool = cfg["pool_size"][0]
                if ins[0].shape[1] % pool:
                    raise SystemExit(f"{name}: a length not divisible by the pool")
                out = [F.max_pool1d(ins[0].permute(0, 2, 1), pool).permute(0, 2, 1)]
            elif cls == "Add":
                out = [sum(ins[1:], ins[0])]
            elif cls == "OneToTwo":
                if cfg.get("operation", "mean") != "mean":
                    raise SystemExit(f"{name}: operation {cfg.get('operation')} is not ported")
                v = ins[0]
                out = [(v[:, None, :, :] + v[:, :, None, :]) / 2]
            elif cls == "Symmetrize2D":
                out = [(ins[0] + ins[0].transpose(1, 2)) / 2]
            elif cls == "SqueezeExcite":
                v = F.relu(ins[0])
                sq = v.mean(dim=(1, 2)) if cfg["two_d"] else v.mean(dim=1)
                ex = F.relu(sq @ w(name, 0) + w(name, 1))
                ex = ex @ w(name, 2) + w(name, 3)
                if cfg["norm"]:
                    g, b, mu, var = (w(name, i) for i in range(4, 8))
                    ex = (ex - mu) / torch.sqrt(var + cfg["epsilon"]) * g + b
                ex = ex[:, None, None, :] if cfg["two_d"] else ex[:, None, :]
                out = [v + ex if cfg["additive"] else v * torch.sigmoid(ex)]
            elif cls == "Cropping2D":
                (t, bt), (lf, rt) = cfg["cropping"]
                hgt, wid = ins[0].shape[1], ins[0].shape[2]
                out = [ins[0][:, t:hgt - bt, lf:wid - rt, :]]
            elif cls == "UpperTri":
                n, c = ins[0].shape[1], ins[0].shape[3]
                iu = np.triu_indices(n, cfg["diagonal_offset"])
                idx = torch.from_numpy((iu[0] + n * iu[1]).astype(np.int64)).to(ins[0].device)
                out = [ins[0].reshape(ins[0].shape[0], n * n, c)[:, idx, :]]
            elif cls == "Dense":
                y = ins[0] @ w(name, 0) + (w(name, 1) if cfg.get("use_bias", True) else 0)
                if cfg.get("activation") not in (None, "linear"):
                    raise SystemExit(f"{name}: activation {cfg.get('activation')} is not ported")
                out = [y]
            else:
                raise SystemExit(f"{name}: layer {cls} is not ported")
            vals[name] = out
        return vals[graph[-1]["name"]][0]             # (B, n_triu, targets)

    n_map = next(L for L in graph if L["class"] == "UpperTri")
    return run, n_map


def rc_index(n: int, offset: int) -> np.ndarray:
    """For a map predicted on the reverse complement: the index into its upper-triangle vector of each forward entry.
    The reversed input's bin a is the forward bin n-1-a, so forward (i, j) is the reversed map's (n-1-j, n-1-i)."""
    iu = np.triu_indices(n, offset)
    pos = -np.ones((n, n), np.int64)
    pos[iu] = np.arange(len(iu[0]))
    src = pos[n - 1 - iu[1], n - 1 - iu[0]]
    assert (src >= 0).all()
    return src


def full_fp32() -> dict:
    """TF32 off on the GPU. PyTorch's default runs cuDNN convolutions in TF32 (10 mantissa bits:
    `torch.backends.cudnn.conv.fp32_precision` is "tf32" in 2.15); the GPU check and the labels both run in IEEE fp32,
    so the check measures the setting the labels use. Returns the settings, for the stage's record."""
    import torch

    conv, mm = getattr(torch.backends.cudnn, "conv", None), torch.backends.cuda.matmul
    if conv is not None and hasattr(conv, "fp32_precision"):
        conv.fp32_precision = "ieee"                     # the new API only: PyTorch refuses to read the legacy
        mm.fp32_precision = "ieee"                       # allow_tf32 once the new one has been set
        return {"cudnn_conv": conv.fp32_precision, "cuda_matmul": mm.fp32_precision}
    torch.backends.cudnn.allow_tf32 = False            # the older switches, for a PyTorch without fp32_precision
    torch.backends.cuda.matmul.allow_tf32 = False
    return {"cudnn_allow_tf32": False, "matmul_allow_tf32": False}


def stage_cpucheck() -> int:
    import torch

    torch.set_num_threads(min(8, os.cpu_count() or 1))
    rows = []
    for p in fold_plan():
        f = p["model"]
        tf = WORK / f"tf_f{f}_w{p['window']:02d}.npy"
        if not tf.exists():
            continue
        run, _ = make_runner(WORK / f"weights_f{f}.npz", "cpu")
        idx = one_hot_idx((WORK / f"ref_w{p['window']:02d}.txt").read_text())
        x = np.zeros((1, SEQ_LEN, 4), np.float32)
        x[0, np.flatnonzero(idx < 4), idx[idx < 4]] = 1.0
        with torch.no_grad():
            y = run(torch.from_numpy(x))[0].numpy()
        d = float(np.max(np.abs(y - np.load(tf))))
        rows.append({"fold": f, "window": p["window"], "max_abs_difference": d})
        print(json.dumps(rows[-1]), flush=True)
    worst = max(r["max_abs_difference"] for r in rows)
    (WORK / "cpucheck.json").write_text(json.dumps({"tolerance": TOL, "worst": worst, "met": worst <= TOL,
                                                    "rows": rows, "torch": torch.__version__}, indent=1))
    print(f"worst {worst:.3e}: {'met' if worst <= TOL else 'NOT met'}")
    return 0 if worst <= TOL else 1


def stage_gpucheck() -> int:
    """The pre-registration's gate, its second half: the GPU port equals the CPU port within 1e-4 on the port check's
    eight sequences (fold 0), in IEEE fp32 with TF32 off, as the labels run."""
    import torch

    precision = full_fp32()
    x = np.load(PORT / "inputs.npy")
    run_c, _ = make_runner(PORT / "weights.npz", "cpu")
    run_g, _ = make_runner(PORT / "weights.npz", "cuda")
    rows = []
    with torch.no_grad():
        for i in range(len(x)):
            yc = run_c(torch.from_numpy(x[i:i + 1]))[0].numpy()
            yg = run_g(torch.from_numpy(x[i:i + 1]).cuda())[0].cpu().numpy()
            rows.append({"sequence": i, "max_abs_difference": float(np.max(np.abs(yg - yc)))})
            print(json.dumps(rows[-1]), flush=True)
    worst = max(r["max_abs_difference"] for r in rows)
    res = {"tolerance": TOL, "worst": worst, "met": worst <= TOL, "rows": rows, "torch": torch.__version__,
           "device": torch.cuda.get_device_name(0), "fp32_precision": precision}
    (WORK / "gpucheck.json").write_text(json.dumps(res, indent=1))
    print(f"worst {worst:.3e}: {'met' if worst <= TOL else 'NOT met'}")
    return 0 if worst <= TOL else 1


def frozen() -> None:
    """The labels and the fit run only under the committed pre-registration and after both port checks."""
    got = hashlib.sha256(PREREG.read_bytes()).hexdigest() if PREREG.exists() else None
    if PREREG_SHA256 is None or got != PREREG_SHA256:
        raise SystemExit(f"{PREREG.name} is not the frozen pre-registration ({got})")
    for gate in ("cpucheck.json", "gpucheck.json"):
        if not json.loads((WORK / gate).read_text())["met"]:
            raise SystemExit(f"{gate}: the gate has not passed")


def stage_labels() -> int:
    """Every map, forward and reverse complement: the reference, the ancestor and each haplotype of the 2,457."""
    import torch
    import torch.nn.functional as F
    from scipy.stats import rankdata

    frozen()
    precision = full_fp32()
    sys.path.insert(0, str(REPO / "src"))
    from qsh.models import datasets

    meta = json.loads(datasets.artifacts("akita_d1_inputs.json").read_text())
    ids, shipped = meta["ids"], [meta["ids"].index(s) for s in meta["shipped"]]
    batch = int(os.environ.get("D1V2_BATCH", "8"))
    graph = json.loads((PORT / "graph.json").read_text())["layers"]
    tri = next(L for L in graph if L["class"] == "UpperTri")["config"]["diagonal_offset"]
    crop = next(L for L in graph if L["class"] == "Cropping2D")["config"]["cropping"]
    started, summary = time.time(), []
    for p in fold_plan():
        w = p["window"]
        out = WORK / f"labels_w{w:02d}.npz"
        if out.exists():
            continue
        t0 = time.time()
        run, _ = make_runner(WORK / f"weights_f{p['model']}.npz", "cuda")
        ref_idx = torch.from_numpy(one_hot_idx((WORK / f"ref_w{w:02d}.txt").read_text())).cuda()
        anc_idx = torch.from_numpy(one_hot_idx((WORK / f"anc_w{w:02d}.txt").read_text())).cuda()
        snv = np.load(WORK / f"snv_w{w:02d}.npz")
        pos = torch.from_numpy(snv["pos"].astype(np.int64)).cuda()
        alt = torch.from_numpy(one_hot_idx("".join(snv["alt"].tolist()))).cuda()
        haps = np.unpackbits(snv["haps"], axis=2, count=int(snv["n_snv"])).astype(bool)   # (individual, hap, snv)
        src = None

        def maps(idx, run=run):                          # idx: (B, L) uint8 on the GPU -> (B, n) float32 numpy
            nonlocal src                                 # `run` bound per window (ruff B023; the same behaviour)
            x = F.one_hot(idx.long(), 5)[..., :4].float()
            y = run(x)[:, :, TARGET]
            yr = run(x.flip(1).flip(2))[:, :, TARGET]      # the reverse complement: positions and A<->T, C<->G
            if src is None:                              # (n - tri + 1)(n - tri) / 2 entries for n bins
                m = int(round((-1 + (1 + 8 * y.shape[1]) ** 0.5) / 2))
                if m * (m + 1) // 2 != y.shape[1]:
                    raise SystemExit(f"{y.shape[1]} entries is not an upper triangle")
                src = torch.from_numpy(rc_index(m + tri, tri)).cuda()
            return ((y + yr[:, src]) / 2).cpu().numpy()

        with torch.no_grad():
            m_ref, m_anc = maps(ref_idx[None])[0], maps(anc_idx[None])[0]
            r_ref, r_anc = rankdata(m_ref), rankdata(m_anc)
            r_ref, r_anc = r_ref - r_ref.mean(), r_anc - r_anc.mean()
            n_ref, n_anc = np.linalg.norm(r_ref), np.linalg.norm(r_anc)
            D = np.full((len(ids), 2, 2), np.nan)          # (individual, haplotype, [ref, anc])
            ship_maps = np.zeros((len(shipped), 2, len(m_ref)), np.float16)
            jobs = [(i, k) for i in range(len(ids)) for k in range(2)]
            for s in range(0, len(jobs), batch):
                chunk = jobs[s:s + batch]
                idx = ref_idx.repeat(len(chunk), 1)
                for b, (i, k) in enumerate(chunk):
                    on = torch.from_numpy(np.flatnonzero(haps[i, k])).cuda()
                    idx[b, pos[on]] = alt[on]
                for b, m in enumerate(maps(idx)):
                    i, k = chunk[b]
                    r = rankdata(m)
                    r = r - r.mean()
                    nr = np.linalg.norm(r)
                    D[i, k, 0] = 1 - float(r @ r_ref) / (nr * n_ref)
                    D[i, k, 1] = 1 - float(r @ r_anc) / (nr * n_anc)
                    if i in shipped:
                        ship_maps[shipped.index(i), k] = m.astype(np.float16)
        np.savez_compressed(out, D=D, m_ref=m_ref, m_anc=m_anc, ship_maps=ship_maps,
                            ref_vs_anc=1 - float(r_ref @ r_anc) / (n_ref * n_anc))
        summary.append({"window": w, "model": p["model"], "haplotypes": len(jobs), "seconds": round(time.time() - t0, 1),
                        "crop": crop})
        print(json.dumps(summary[-1]), flush=True)
    (WORK / "labels.json").write_text(json.dumps({"windows": summary, "batch": batch, "fp32_precision": precision,
                                                 "wall_clock_s": round(time.time() - started, 1)}, indent=1))
    return 0


def stage_fit() -> int:
    """The pre-registered model, comparators and criteria; CKKS on every test person. Writes the record to WORK only
    (nothing AkitaV2-derived is published before 2026-12-19)."""
    from scipy.stats import spearmanr
    from sklearn.linear_model import lars_path

    frozen()
    sys.path.insert(0, str(REPO / "src"))
    from qsh.fhe.backends import get_backend
    from qsh.fhe.ckks_inference import LinearModel, encrypted_linear_inference
    from qsh.models import datasets

    meta = json.loads(datasets.artifacts("akita_d1_inputs.json").read_text())
    part = np.load(datasets.artifacts("akita_d1_inputs.npz"))["part"]
    sup = np.asarray(meta["super_population"])
    fit, val, te = part == 0, part == 1, part == 2

    def ridge(X, y, alpha):
        mx, my = X.mean(0), y.mean()
        Xc = X - mx
        coef = np.linalg.solve(Xc.T @ Xc + alpha * np.eye(X.shape[1]), Xc.T @ (y - my))
        return coef, float(my - mx @ coef)

    def r2(y, p):
        return float(1.0 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2))

    def model_for(y, G):
        """Selection, ridge and both comparators for one label vector y and the candidates' counts G."""
        Xc = G[fit] - G[fit].mean(0)
        _, _, coefs = lars_path(Xc, y[fit] - y[fit].mean(), method="lasso", max_iter=100)
        nz = (coefs != 0).sum(0)
        knot = int(np.flatnonzero(nz == 10)[0]) if (nz == 10).any() else coefs.shape[1] - 1
        sel = np.flatnonzero(coefs[:, knot])
        scores = {a: r2(y[val], G[val][:, sel] @ c + i) for a in ALPHAS for c, i in [ridge(G[fit][:, sel], y[fit], a)]}
        alpha = max(ALPHAS, key=lambda a: (scores[a], -a))     # ties to the smaller penalty, as D1 v1
        coef, icpt = ridge(G[fit | val][:, sel], y[fit | val], alpha)
        pred = G[te][:, sel] @ coef + icpt
        means = {g: float(y[fit & (sup == g)].mean()) for g in sorted(set(sup))}
        base = np.asarray([means[g] for g in sup[te]])
        x, yy = G[fit], y[fit]                          # the best single variant: OLS per candidate on fit
        xm, ym = x.mean(0), yy.mean()
        var = ((x - xm) ** 2).sum(0)
        slope = ((x - xm) * (yy - ym)[:, None]).sum(0) / np.where(var > 0, var, np.inf)
        pv = ym + (G[val] - xm) * slope
        sv = 1 - ((y[val][:, None] - pv) ** 2).sum(0) / ((y[val] - y[val].mean()) ** 2).sum()
        j = int(np.argmax(sv))
        c1, i1 = ridge(G[fit | val][:, [j]], y[fit | val], 0.0)
        single = r2(y[te], G[te][:, [j]] @ c1 + i1)
        return {"selected": sel, "alpha": alpha, "coef": coef, "icpt": icpt, "validation_r2": scores,
                "test_r2": r2(y[te], pred), "test_spearman": float(spearmanr(y[te], pred).statistic),
                "super_population_r2": r2(y[te], base), "best_single_r2": single, "best_single_index": j}

    windows, blocks, model_out = [], [], {}
    for p in fold_plan():
        w = p["window"]
        L = np.load(WORK / f"labels_w{w:02d}.npz")
        snv = np.load(WORK / f"snv_w{w:02d}.npz")
        haps = np.unpackbits(snv["haps"], axis=2, count=int(snv["n_snv"]))
        G_all = haps.sum(axis=1).astype(np.float64)                     # (individual, snv): 0, 1 or 2
        alt_fit = G_all[fit].sum(0)
        cand = np.flatnonzero((alt_fit >= 10) & (2 * fit.sum() - alt_fit >= 10))
        G = G_all[:, cand]
        res = {lab: model_for(L["D"][:, :, k].mean(axis=1), G) for k, lab in enumerate(("ref", "anc"))}
        prim = res["ref"]
        qual = bool(prim["test_r2"] >= R2_FLOOR and prim["test_r2"] > prim["super_population_r2"]
                    and prim["test_r2"] > prim["best_single_r2"])
        windows.append({"window": w, "chr": p["chr"], "start": p["start"], "model_fold": p["model"],
                        "candidates": int(len(cand)), "qualifies": qual,
                        **{f"{lab}_{k}": (round(v, 6) if isinstance(v, float) else v) for lab, r in res.items()
                           for k, v in r.items() if k in ("alpha", "test_r2", "test_spearman", "super_population_r2",
                                                          "best_single_r2")},
                        "ref_selected_positions": [int(snv["pos"][cand[i]]) for i in prim["selected"]]})
        blocks.append((cand[prim["selected"]], prim["coef"], prim["icpt"], G_all))
        model_out.update({f"sel_w{w:02d}": cand[prim["selected"]], f"coef_w{w:02d}": prim["coef"],
                          f"icpt_w{w:02d}": np.float64(prim["icpt"])})
        print(json.dumps({k: windows[-1][k] for k in ("window", "candidates", "ref_test_r2", "ref_super_population_r2",
                                                      "ref_best_single_r2", "qualifies")}), flush=True)
    # The fitted primary model, for the page's card (added 2026-12-13, after the first fit: an output only, the method
    # and every figure unchanged): each window's selected SNV indices, ridge coefficients and intercept.
    np.savez(WORK / "fit_model.npz", **model_out)
    qualifying = [x["window"] for x in windows if x["qualifies"]]
    # One block-diagonal linear map from every window's selected counts to the twelve outputs, under CKKS.
    X = np.concatenate([g[:, s] for s, _, _, g in blocks], axis=1)
    Wm = np.zeros((len(blocks), X.shape[1]))
    bm = np.zeros(len(blocks))
    off = 0
    for r, (s, coef, icpt, _) in enumerate(blocks):
        Wm[r, off:off + len(s)], bm[r] = coef, icpt
        off += len(s)
    be, lm = get_backend("tenseal"), LinearModel(Wm, bm)
    worst, t0 = 0.0, time.time()
    for i in np.flatnonzero(te):
        worst = max(worst, encrypted_linear_inference(lm, X[i], backend=be)["max_abs_error"])
    ckks = {"backend": "tenseal", "individuals": int(te.sum()), "outputs": len(blocks), "max_abs_error": worst,
            "criterion_met": bool(worst <= CKKS_TOL), "seconds": round(time.time() - t0, 1)}
    record = {"preregistration": {"file": str(PREREG.relative_to(REPO)), "sha256": PREREG_SHA256},
              "windows": windows, "qualifying_windows": qualifying,
              "criterion_1_met": len(qualifying) >= MIN_WINDOWS, "ckks_python": ckks,
              "card": bool(len(qualifying) >= MIN_WINDOWS and ckks["criterion_met"]),
              "publication": "not before 2026-12-19 (the owner's choice of 2026-12-12)"}
    (WORK / "fit_record.json").write_text(json.dumps(record, indent=1) + "\n")
    print(f"{len(qualifying)} of {len(windows)} windows qualify; CKKS {worst:.3g}; card {record['card']}", flush=True)
    return 0


PREREG = REPO / "references" / "genomics-3d-divergence-v2-preregistration.md"
PREREG_SHA256: str | None = "2473d93906859be9a9ce612e70325c40b91048736efb2d5548ede2e6aa355719"  # frozen 2026-12-13, before any label
ALPHAS = (1e-3, 1e-2, 1e-1, 1.0, 10.0)
R2_FLOOR, MIN_WINDOWS, CKKS_TOL = 0.5, 6, 1e-4

if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("stage", choices=("inputs", "ancestor", "export", "cpucheck", "gpucheck", "labels", "fit"))
    a = ap.parse_args()
    WORK.mkdir(parents=True, exist_ok=True)
    raise SystemExit({"inputs": stage_inputs, "ancestor": stage_ancestor, "export": stage_export,
                      "cpucheck": stage_cpucheck, "gpucheck": stage_gpucheck, "labels": stage_labels,
                      "fit": stage_fit}[a.stage]())
