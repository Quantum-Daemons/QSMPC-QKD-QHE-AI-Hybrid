"""The unlabelled ultrasound pools' EDA record holds together (Round 86).

`docs/measurements/breast-ultrasound-pool-2026-11-30.json` (`scripts/build_breast_ultrasound_pool.py`) fixes, before
the medical encoder-head second pre-registration is frozen, which images its label-free and distillation arms may
see. Every source's kept count must be its images less the near-duplicates of BreastMNIST's validation and test images
it removed, the totals and the caches must agree, BUS-BRA's split must be by patient, and no source the pre-registration
excludes may appear.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "docs" / "measurements" / "breast-ultrasound-pool-2026-11-30.json"
BREAST = ["breastmnist-train", "bus-uclm", "busi-whu", "rodrigues2017", "bus-bra-even"]
GENERAL = ["fetal-planes-db", "hc18", "psfhs", "african-fetal-planes", "tn5000", "fass"]


def _record() -> dict:
    return json.loads(RECORD.read_text())


def test_each_source_keeps_its_images_less_what_it_removed() -> None:
    r = _record()
    assert r["threshold"] == 0.98
    for pool, names in (("breast_pool", BREAST), ("general_pool", GENERAL)):
        sources = r[pool]["sources"]
        assert list(sources) == names, pool
        for name, e in sources.items():
            removed = e.get("removed_near_duplicates_of_breastmnist_val_or_test", 0)
            assert e["kept"] == e["images"] - removed, name
            assert e.get("largest_r_to_breastmnist_val_or_test", 0) < r["threshold"] or removed > 0, name
            assert not e.get("undecodable"), name
        assert r[pool]["total"] == sum(e["kept"] for e in sources.values()), pool
        for size in ("28", "64"):
            cache = r[pool]["cache"][size]
            assert cache["images"] == r[pool]["total"] and re.fullmatch(r"[0-9a-f]{64}", cache["sha256_of_arrays"])


def test_the_breast_pool_is_the_preregistered_one() -> None:
    s = _record()["breast_pool"]["sources"]
    assert s["breastmnist-train"]["kept"] == 546
    assert s["bus-uclm"]["excluded_doppler"] == 37 and s["bus-uclm"]["patients"] == 38
    bra = s["bus-bra-even"]
    assert bra["patients"] == bra["patients_held_out"] == 532
    assert bra["images"] + bra["images_held_out"] == 1875
    assert bra["rule"].startswith("patients at even 0-based positions")


def test_no_excluded_source_is_in_either_pool() -> None:
    text = RECORD.read_text().lower()
    # BUSI itself (BreastMNIST's source; BUSI_WHU is another hospital's set), the non-commercial and scraped sets, and
    # BrEaST, which stays unseen.
    for name in ('"busi"', "breast-ultrasound-images-dataset", "aryashah2k", "udiat", "oasbud", "qamebi", "busv",
                 "bus-cot", "bus_uc", "breast-lesions"):
        assert name not in text, name
