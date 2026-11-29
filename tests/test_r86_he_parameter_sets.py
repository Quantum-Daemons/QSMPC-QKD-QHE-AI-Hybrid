"""Every SEAL parameter set the page ships stays within the Homomorphic Encryption Standard's 128-bit post-quantum
bound for a ternary secret, carries the levels its networks need, and is the set the record names
(scripts/check_he_parameter_sets.py; docs/measurements/he-parameter-sets-2026-11-29.json)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "docs" / "measurements" / "he-parameter-sets-2026-11-29.json"


def _check():
    spec = importlib.util.spec_from_file_location("check_he_parameter_sets", REPO / "scripts" / "check_he_parameter_sets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_set_is_within_the_post_quantum_bound_and_covers_its_depth():
    sets = _check().collect()
    assert len({(s["scheme"], s["N"], tuple(s["coeff_mod_bits"])) for s in sets}) >= 6
    for s in sets:
        assert s["within_classical"] and s["within_post_quantum"], s["where"]
        assert s["levels_cover_depth"] is not False, s["where"]
    assert any(s["where"].endswith("TREE_CKKS") for s in sets)
    assert any(s["scheme"] == "BFV" for s in sets)


def test_the_record_is_the_sets_the_page_ships():
    rec = json.loads(RECORD.read_text())
    assert rec["sets"] == _check().collect(), "a parameter set changed: rerun scripts/check_he_parameter_sets.py"
    assert rec["all_within_post_quantum"] and rec["all_levels_cover_depth"]
