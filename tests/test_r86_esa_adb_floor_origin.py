"""Where ESA-ADB's 0.007 error floor came from, as the benchmark's DMLR version states it (read 2026-12-04).

Until batch 26 of Round 86 the registry, the trainer's note and both satellite cards said the paper did not show
the floor was chosen without the test half. The DMLR version (2026) says it was set by hand: a manual analysis it
calls highly subjective, placed on the training data's smoothed errors on its page 51 and on the validation set's
reconstruction errors on its page 55. Neither is the test half, and the two pages name different data. A choice by
hand is not a rule this project can run again, so the floor here is still chosen on the validation months by a
stated rule, and the paper's floor stays the replication arm.
"""

from __future__ import annotations

from pathlib import Path

from qsh.models import registry

ROOT = Path(__file__).resolve().parents[1]

#: The wording the DMLR version disproves, in the two forms it took.
OLD = ("not shown to have been chosen without the test half", "does not show was chosen without the test half")


def _surfaces() -> dict[str, str]:
    return {
        "registry baseline_source": registry.get("satellite_comms.telemanom").metric.baseline_source,
        "the trainer's note in the record": registry.achieved("satellite_comms.telemanom")["baseline_gap_note"],
        "the forecaster's card": (ROOT / "models/satellite_telemanom/README.md").read_text(encoding="utf-8"),
        "the student's card": (ROOT / "models/satellite_telemanom_student/README.md").read_text(encoding="utf-8"),
        "the trainer": (ROOT / "scripts/train/satellite_telemanom.py").read_text(encoding="utf-8"),
    }


def test_no_surface_says_the_paper_does_not_show_where_the_floor_came_from() -> None:
    for name, text in _surfaces().items():
        flat = " ".join(text.split())
        for old in OLD:
            assert old not in flat, f"{name} still says the paper does not show the floor's origin"


def test_every_surface_says_the_floor_was_set_by_hand_and_where() -> None:
    for name, text in _surfaces().items():
        flat = " ".join(text.split())
        assert "set by hand" in flat, name
        assert "page 51" in flat and "page 55" in flat, name


def test_the_floor_here_is_still_chosen_on_the_validation_months() -> None:
    src = " ".join(registry.get("satellite_comms.telemanom").metric.baseline_source.split())
    assert "so the floor here is chosen on the validation months by a stated rule" in src
    note = registry.achieved("satellite_comms.telemanom")["baseline_gap_note"]
    assert "chosen on the validation months" in note
