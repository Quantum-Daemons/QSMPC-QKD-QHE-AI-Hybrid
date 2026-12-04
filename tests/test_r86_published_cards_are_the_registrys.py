"""Every card this project publishes on the Hub is the registry's card (Round 86, batch 27).

WHY THIS EXISTS. A dry run of a README-only republish on 2026-12-04 found ten of the twenty-one published cards not
equal to what `scripts/publish_hf.py`'s `model_card` writes from the registry: six finance cards without a sentence that
batch 26 had added to the dataset's notes, a medical card edited by hand in other words than the registry's, and three
telecom cards that still described the page as it was before 2026-11-23 and 2026-11-28 (the argmax in the clear, the
linear student). Nothing checked that the committed README, which is what a README-only republish sends, is the card
the registry writes. They were regenerated, and this test keeps them so: change the registry, run
`scripts/publish_hf.py`'s card writer (or the publish itself), and commit the README with it.

Every published card that has a private variant is public, so the public variant is the one compared (2026-12-04).
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
sys.path.insert(0, str(ROOT / "src"))
import publish_hf  # noqa: E402

from qsh.models import registry  # noqa: E402

PUBLISHED = [s for s in registry.specs() if s.hf_repo]


def test_there_are_published_cards() -> None:
    assert len(PUBLISHED) >= 21


@pytest.mark.parametrize("spec", PUBLISHED, ids=[s.key for s in PUBLISHED])
def test_the_committed_card_is_the_registrys(spec) -> None:
    path = ROOT / publish_hf.ARTIFACT_DIRS[spec.key] / "README.md"
    card = publish_hf.model_card(spec, registry.achieved(spec.key), private=False)
    assert path.read_text() == card, (
        f"{path.relative_to(ROOT)} is not the registry's card: regenerate it from the registry and commit it")
