"""D1 v2's pieces hold to their pre-registration before any label exists (Round 86, batch 45).

WHY THIS EXISTS (the owner's choices of 2026-11-26, 2026-11-27 and 2026-12-12; references/genomics-3d-divergence-v2-
preregistration.md)

D1 v2 runs AkitaV2 on each 1000 Genomes haplotype. Its maps are the mean of the forward and the reverse-complement
predictions, so the index that turns a reverse-complement map back to the forward orientation must be exact. The
labels and the fit must refuse to run until the pre-registration is frozen, and nothing AkitaV2-derived may enter the
repository before 2026-12-19 (the owner's choice of 2026-12-12, a week for the second author's view of the weights'
licence).
"""

from __future__ import annotations

import datetime as dt
import hashlib
import importlib.util
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
SCRIPT = REPO / "scripts" / "train" / "akita_v2_d1v2.py"


def _module():
    spec = importlib.util.spec_from_file_location("akita_v2_d1v2", SCRIPT)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


@pytest.mark.parametrize("n,offset", [(12, 2), (40, 2), (17, 1), (512, 2)])
def test_the_reverse_complement_map_is_turned_back_exactly(n: int, offset: int) -> None:
    m = _module()
    rng = np.random.default_rng(n)
    a = rng.normal(size=(n, n))
    a = a + a.T                                       # a contact map is symmetric
    iu = np.triu_indices(n, offset)
    reversed_map = a[::-1, ::-1][iu]                  # what the model sees on the reversed input, as its upper triangle
    assert np.array_equal(reversed_map[m.rc_index(n, offset)], a[iu])


def test_one_hot_leaves_n_and_other_codes_empty() -> None:
    m = _module()
    assert m.one_hot_idx("ACGTacgtNRY").tolist() == [0, 1, 2, 3, 0, 1, 2, 3, 4, 4, 4]


def test_the_gpu_stages_turn_tf32_off() -> None:
    """PyTorch runs cuDNN convolutions in TF32 by default; the GPU check and the labels must run in IEEE fp32."""
    torch = pytest.importorskip("torch")
    m = _module()
    conv = getattr(torch.backends.cudnn, "conv", None)
    if conv is None or not hasattr(conv, "fp32_precision"):
        pytest.skip("this PyTorch has no fp32_precision; the helper sets the legacy switches")
    before = (conv.fp32_precision, torch.backends.cuda.matmul.fp32_precision)
    try:
        assert m.full_fp32() == {"cudnn_conv": "ieee", "cuda_matmul": "ieee"}
        assert (conv.fp32_precision, torch.backends.cuda.matmul.fp32_precision) == ("ieee", "ieee")
    finally:
        conv.fp32_precision, torch.backends.cuda.matmul.fp32_precision = before
    source = SCRIPT.read_text()
    for stage in ("def stage_gpucheck", "def stage_labels"):
        body = source.split(stage, 1)[1].split("\ndef ", 1)[0]
        assert "full_fp32()" in body, stage


def test_the_labels_and_the_fit_refuse_to_run_unfrozen() -> None:
    m = _module()
    if m.PREREG_SHA256 is None:
        with pytest.raises(SystemExit):
            m.frozen()
    else:
        assert hashlib.sha256(m.PREREG.read_bytes()).hexdigest() == m.PREREG_SHA256


def test_the_criteria_are_the_preregistered_ones() -> None:
    m = _module()
    assert (m.R2_FLOOR, m.MIN_WINDOWS, m.CKKS_TOL, m.TOL) == (0.5, 6, 1e-4, 1e-4)
    assert m.ALPHAS == (1e-3, 1e-2, 1e-1, 1.0, 10.0)
    text = m.PREREG.read_text()
    for phrase in ("at least six of the twelve windows", "within $`10^{-4}`$ of the plaintext",
                   "Nothing AkitaV2-derived is published before 2026-12-19"):
        assert phrase in text, phrase


def test_nothing_akitav2_derived_is_in_the_repository_before_2026_12_19() -> None:
    if dt.date.today() >= dt.date(2026, 12, 19):
        pytest.skip("the hold of 2026-12-12 has ended; publication is the owner's choice on a panel")
    forbidden = [p for p in (REPO / "web" / "public").rglob("*") if p.is_file() and "akita_v2" in p.name.lower()]
    forbidden += [p for p in (REPO / "docs" / "measurements").glob("*divergence-v2*")]
    assert forbidden == [], forbidden
