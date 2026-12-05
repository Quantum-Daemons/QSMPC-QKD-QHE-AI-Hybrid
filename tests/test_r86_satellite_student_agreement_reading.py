"""The forecaster student's agreement reading quotes its teacher's flag count (the satellite content review of 2026-12-05).

The student's fidelity record carries no flag counts, so the Models tab printed "agreement 0.9996" with no reading, where a
student that never flags would agree 0.9989. The reading's figures come from the teacher's record on the same test half and
floor; this holds them to it, so a retrain that moves either is caught here.
"""
from __future__ import annotations

import json
import re
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]


def test_the_reading_matches_the_teacher_and_the_student_records() -> None:
    m = json.loads((REPO / "models" / "metrics.json").read_text())
    teacher, student = m["satellite_comms.telemanom"], m["satellite_comms.student"]
    flagged, steps = re.search(r"([\d,]+) of ([\d,]+) points flagged", teacher["baseline_gap_note"]).groups()
    flagged, steps = int(flagged.replace(",", "")), int(steps.replace(",", ""))
    assert steps == student["n_eval"], "the teacher's flagged count is not over the student's evaluation steps"
    assert f"error floor of {student['floor']} raw units" in teacher["baseline_gap_note"], "not the same floor"
    panel = (REPO / "web" / "src" / "components" / "ModelPanel.tsx").read_text()
    line = next(ln for ln in panel.splitlines() if '"satellite_comms.student:agreement"' in ln)
    assert f"{flagged:,} of these {steps:,} steps" in line
    assert f"would agree {1 - flagged / steps:.4f}" in line
