#!/usr/bin/env python3
"""The unlabelled ultrasound pools of the medical encoder-head second pre-registration, and their EDA record (Round 86,
batch 19).

No label of any pool image is read. Every image is converted to grey levels and resized whole to 28 x 28 and 64 x 64
by the recipe of the BUS-BRA external test (PIL "L", then scikit-image's cubic resize with anti-aliasing, rounded to 8
bits). Any pool image at Pearson r of 0.98 or more (28 x 28) to a BreastMNIST validation or test image is removed, so
no pool image can stand in for an image the arms are judged on.

The breast pool: BreastMNIST's 546 training images, BUS-UCLM v3 without its Doppler images, BUSI_WHU v3, Rodrigues
2017, and the BUS-BRA patients at even positions of the sorted patient numbers (the odd positions and BrEaST stay
unseen). The general pool (the reported arm R2g): FETAL_PLANES_DB, HC18, PSFHS, the African fetal planes set, TN5000
and FASS, their masks and annotations left out. Archives are read member by member and decoded from bytes; nothing is
extracted to disk.

    QSH_DATA_ROOT=<data-full> python scripts/build_breast_ultrasound_pool.py [--general]

Writes the caches under <data-full>/artifacts/breast_us_pool/ and docs/measurements/breast-ultrasound-pool-2026-11-30.json.
"""

from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import re
import sys
import tarfile
import zipfile
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
RECORD = REPO / "docs" / "measurements" / "breast-ultrasound-pool-2026-11-30.json"
THRESHOLD = 0.98
SIZES = (28, 64)
IMAGE = re.compile(r"\.(png|jpe?g|bmp|tiff?|mha)$", re.I)
#: Members that are masks, annotations or overlays rather than B-mode images.
NOT_AN_IMAGE = re.compile(r"(^|/)(gt|masks?|labels?|annotations?|label_?mha|seg\w*)(/|$)|_anno\b|annotation|_mask\b|mask_",
                          re.I)


def small(img) -> dict[int, np.ndarray]:
    from skimage.transform import resize

    a = np.asarray(img.convert("L"), dtype=np.float64)
    return {s: np.clip(np.rint(resize(a, (s, s), order=3, anti_aliasing=True, preserve_range=True)), 0, 255).astype(np.uint8)
            for s in SIZES}


def _mha(data: bytes):
    """A MetaImage (PSFHS) as a grey PIL image: uncompressed 8-bit data only, its channel-like third axis averaged."""
    from PIL import Image

    head, sep, body = data.partition(b"ElementDataFile = LOCAL\n")
    if not sep:
        raise ValueError("not a MetaImage with local data")
    h = dict(line.split(" = ", 1) for line in head.decode("ascii").splitlines() if " = " in line)
    if h.get("ElementType") != "MET_UCHAR" or h.get("CompressedData", "False") != "False":
        raise ValueError(f"unsupported MetaImage {h.get('ElementType')}, compressed {h.get('CompressedData')}")
    dims = [int(v) for v in h["DimSize"].split()]
    n = int(np.prod(dims))
    a = np.frombuffer(body[:n], dtype=np.uint8).reshape(dims[::-1])        # x fastest: (z, y, x) or (y, x)
    if a.ndim == 3:
        a = a.mean(axis=0)
    return Image.fromarray(np.clip(np.rint(a), 0, 255).astype(np.uint8), mode="L")


def _open(data: bytes, member: str = ""):
    from PIL import Image

    if member.lower().endswith(".mha"):
        return _mha(data)
    im = Image.open(io.BytesIO(data))
    im.load()
    return im


def read_members(path: Path):
    """(member name, bytes) for every image member of a zip or tar archive, or every image file under a folder."""
    if path.is_dir():
        for p in sorted(path.rglob("*")):
            if p.is_file() and IMAGE.search(p.name):
                yield str(p.relative_to(path)), p.read_bytes()
    elif zipfile.is_zipfile(path):
        with zipfile.ZipFile(path) as z:
            for n in sorted(z.namelist()):
                if not n.endswith("/") and IMAGE.search(n):
                    yield n, z.read(n)
    elif tarfile.is_tarfile(path):
        with tarfile.open(path) as t:
            for m in sorted(t.getmembers(), key=lambda m: m.name):
                if m.isfile() and IMAGE.search(m.name):
                    yield m.name, t.extractfile(m).read()


def _unit(a: np.ndarray) -> np.ndarray:
    a = a.reshape(len(a), -1).astype(np.float64)
    a = a - a.mean(1, keepdims=True)
    n = np.linalg.norm(a, axis=1, keepdims=True)
    n[n == 0] = 1.0
    return a / n


def _sizes(ims: list) -> dict:
    w = np.array([i[0] for i in ims]) if ims else np.zeros(1)
    h = np.array([i[1] for i in ims]) if ims else np.zeros(1)
    return {"median_width": int(np.median(w)), "median_height": int(np.median(h)),
            "min_side": int(min(w.min(), h.min())), "max_side": int(max(w.max(), h.max()))}


def source(name: str, items) -> dict:
    """Decode the items (member name, bytes); returns the arrays and the EDA row."""
    arrays = {s: [] for s in SIZES}
    members, dims, failed = [], [], []
    for member, data in items:
        try:
            im = _open(data, member)
        except Exception as e:                                       # recorded, never silent
            failed.append({"member": member, "error": type(e).__name__})
            continue
        dims.append(im.size)
        for s, a in small(im).items():
            arrays[s].append(a)
        members.append(member)
    return {"name": name, "members": members, "arrays": {s: np.stack(v) if v else np.zeros((0, s, s), np.uint8)
                                                         for s, v in arrays.items()},
            "eda": {"images": len(members), "undecodable": failed, "source_sizes": _sizes(dims)}}


def breast_sources(raw: Path) -> list[dict]:
    out = []
    info = list(csv.DictReader(open(raw / "bus-uclm" / "info" / "INFO.csv", encoding="utf-8-sig"), delimiter=";"))
    doppler = {r["Image"] for r in info if r["Doppler"].strip().lower() in ("yes", "y")}
    files = sorted((raw / "bus-uclm" / "images").glob("*.png"))
    s = source("bus-uclm", ((f.name, f.read_bytes()) for f in files if f.name not in doppler))
    s["eda"].update({"excluded_doppler": len(doppler), "patients": len({f.name.split("_")[0] for f in files
                                                                         if f.name not in doppler})})
    out.append(s)
    with zipfile.ZipFile(raw / "busi-whu" / "BUSI-WHU.zip") as z:
        names = sorted(n for n in z.namelist() if n.startswith("img/") and IMAGE.search(n))
        out.append(source("busi-whu", ((n, z.read(n)) for n in names)))
    with zipfile.ZipFile(raw / "breast-us-rodrigues2017" / "us-dataset.zip") as z:
        names = sorted(n for n in z.namelist() if n.startswith("originals/") and IMAGE.search(n))
        out.append(source("rodrigues2017", ((n, z.read(n)) for n in names)))
    with zipfile.ZipFile(raw / "bus-bra" / "BUSBRA.zip") as z:
        rows = list(csv.DictReader(io.TextIOWrapper(z.open("BUSBRA/bus_data.csv"), encoding="utf-8")))
        cases = sorted({int(r["Case"]) for r in rows})
        pool_cases = set(cases[0::2])
        ids = [r["ID"] for r in rows if int(r["Case"]) in pool_cases]
        s = source("bus-bra-even", ((f"BUSBRA/Images/{i}.png", z.read(f"BUSBRA/Images/{i}.png")) for i in ids))
        s["eda"].update({"patients": len(pool_cases), "patients_held_out": len(cases) - len(pool_cases),
                         "images_held_out": sum(int(r["Case"]) not in pool_cases for r in rows),
                         "rule": "patients at even 0-based positions of the sorted case numbers"})
        out.append(s)
    return out


GENERAL = {  # folder under raw/ -> the archives to read (None: all of them)
    "fetal-planes-db": None, "hc18": None, "psfhs": None, "african-fetal-planes": None,
    "tn5000": re.compile(r"^TN5000_forReview\.zip$"),   # its other archive is the benchmark's code, with logos and test images
    "fass": None,
}


def general_sources(raw: Path) -> list[dict]:
    out = []
    for folder in GENERAL:
        items, skipped = [], 0
        for f in sorted((raw / folder).iterdir()):
            if f.name.startswith("MANIFEST") or f.name.endswith(".part"):
                continue
            if GENERAL[folder] is not None and not GENERAL[folder].search(f.name):
                continue
            for member, data in read_members(f):
                if NOT_AN_IMAGE.search(member):
                    skipped += 1
                    continue
                items.append((f"{f.name}:{member}", data))
        s = source(folder, items)
        s["eda"]["masks_or_annotations_left_out"] = skipped
        out.append(s)
    return out


def dedupe(sources: list[dict], val28: np.ndarray, test28: np.ndarray) -> None:
    ref = _unit(np.concatenate([val28, test28]))
    for s in sources:
        a = s["arrays"][28]
        if len(a) == 0:
            s["eda"]["removed_near_duplicates_of_breastmnist_val_or_test"] = 0
            continue
        r = np.concatenate([(_unit(a[i:i + 2048]) @ ref.T).max(1) for i in range(0, len(a), 2048)])
        keep = r < THRESHOLD
        s["eda"]["removed_near_duplicates_of_breastmnist_val_or_test"] = int((~keep).sum())
        s["eda"]["largest_r_to_breastmnist_val_or_test"] = round(float(r.max()), 6)
        s["arrays"] = {k: v[keep] for k, v in s["arrays"].items()}
        s["members"] = [m for m, k in zip(s["members"], keep) if k]
        s["eda"]["kept"] = int(keep.sum())


def write_cache(out_dir: Path, name: str, sources: list[dict]) -> dict:
    out_dir.mkdir(parents=True, exist_ok=True)
    files = {}
    for size in SIZES:
        images = np.concatenate([s["arrays"][size] for s in sources])
        src = np.concatenate([np.full(len(s["arrays"][size]), k, dtype=np.int16) for k, s in enumerate(sources)])
        path = out_dir / f"{name}_{size}.npz"
        np.savez_compressed(path, images=images, source=src, source_names=np.array([s["name"] for s in sources]))
        files[f"{size}"] = {"file": f"artifacts/breast_us_pool/{path.name}", "images": int(len(images)),
                            "sha256_of_arrays": hashlib.sha256(images.tobytes() + src.tobytes()).hexdigest()}
    return files


def main() -> int:
    from qsh.models.datasets import artifacts, raw

    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--general", action="store_true", help="also build the general-ultrasound pool")
    args = ap.parse_args()
    d = np.load(raw("medmnist", "breastmnist.npz"))
    d64 = np.load(raw("medmnist", "breastmnist_64.npz"))
    for split in ("train", "val", "test"):
        if not np.array_equal(d[f"{split}_labels"], d64[f"{split}_labels"]):
            raise SystemExit(f"the 64 px BreastMNIST's {split} labels differ from the 28 px ones: not the same split")
    bm = {"name": "breastmnist-train", "members": [f"train[{i}]" for i in range(len(d["train_images"]))],
          "arrays": {28: d["train_images"], 64: d64["train_images"]},
          "eda": {"images": int(len(d["train_images"])), "note": "the official training split, its labels not read"}}
    breast = [bm] + breast_sources(Path(raw()))
    dedupe(breast[1:], d["val_images"], d["test_images"])
    bm["eda"]["kept"] = bm["eda"]["images"]
    record = {"threshold": THRESHOLD, "recipe": "PIL convert('L'), skimage resize order 3 with anti-aliasing, rint to uint8",
              "breast_pool": {"sources": {s["name"]: s["eda"] for s in breast},
                              "total": int(sum(len(s["arrays"][28]) for s in breast)),
                              "cache": write_cache(artifacts("breast_us_pool"), "pool_breast", breast)}}
    if args.general:
        general = general_sources(Path(raw()))
        dedupe(general, d["val_images"], d["test_images"])
        record["general_pool"] = {"sources": {s["name"]: s["eda"] for s in general},
                                  "total": int(sum(len(s["arrays"][28]) for s in general)),
                                  "cache": write_cache(artifacts("breast_us_pool"), "pool_general", general)}
    RECORD.write_text(json.dumps(record, indent=1) + "\n")
    print(json.dumps({k: (v["total"] if isinstance(v, dict) and "total" in v else v) for k, v in record.items()}))
    for pool in ("breast_pool", "general_pool"):
        for name, e in record.get(pool, {}).get("sources", {}).items():
            print(pool, name, {k: v for k, v in e.items() if k not in ("undecodable",)}, "undecodable", len(e.get("undecodable", [])))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
