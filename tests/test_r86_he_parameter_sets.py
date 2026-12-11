"""Every SEAL parameter set the page ships stays within the Homomorphic Encryption Standard's 128-bit post-quantum
bound for a ternary secret and within the 2025 security guidelines' classical table (Bossuat et al., Table 5.2), carries
the levels its networks need, and is the set the record names (scripts/check_he_parameter_sets.py;
docs/measurements/he-parameter-sets-2026-12-12.json, the 2026-12-01 record's sets with the Lattigo labels no longer
naming a release, which wasm/qsh-fedthresh/go.mod pins; the 2026-11-29 record is the same sets before the guidelines'
column was added, and both it and the 2026-11-30 record also list the two sets of the BUSI-crop square student, private
on the Hub, whose weights file the public repository no longer holds)."""

from __future__ import annotations

import importlib.util
import json
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
RECORD = REPO / "docs" / "measurements" / "he-parameter-sets-2026-12-12.json"


def _check():
    spec = importlib.util.spec_from_file_location("check_he_parameter_sets", REPO / "scripts" / "check_he_parameter_sets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_every_set_is_within_the_post_quantum_bound_and_covers_its_depth():
    sets = _check().collect()
    assert len({(s["scheme"], s["N"], tuple(s["coeff_mod_bits"])) for s in sets}) >= 6
    for s in sets:
        assert s["within_classical"] and s["within_post_quantum"] and s["within_guidelines_2025"], s["where"]
        assert s["levels_cover_depth"] is not False, s["where"]
    assert any(s["where"].endswith("TREE_CKKS") for s in sets)
    assert any(s["scheme"] == "BFV" for s in sets)


def test_the_record_is_the_sets_the_page_ships():
    rec = json.loads(RECORD.read_text())
    assert rec["sets"] == _check().collect(), "a parameter set changed: rerun scripts/check_he_parameter_sets.py"
    assert rec["all_within_post_quantum"] and rec["all_within_guidelines_2025"] and rec["all_levels_cover_depth"]
    assert rec["guidelines"]["doi"] == "10.62056/anxra69p1"
    # The tightest set is 12 bits under the guidelines' 214 at N = 8192 (the 202-bit sets), the number the docs state.
    assert rec["smallest_margin_guidelines_2025_bits"] == 12


def _cbom_test():
    spec = importlib.util.spec_from_file_location("test_r86_cbom_he_parameters", REPO / "tests" / "test_r86_cbom_he_parameters.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_the_cbom_names_exactly_the_sets_the_code_uses():
    """The CBOM's HE entries (tests/test_r86_cbom_he_parameters.py reads them) and the code's sets are the same pairs of
    ring dimension and modulus size, and both read the Standard's tables alike."""
    check, cbom_test = _check(), _cbom_test()
    assert check.LOGQ_128_CLASSICAL == cbom_test.CLASSICAL_128
    assert check.LOGQ_128_POST_QUANTUM == cbom_test.POST_QUANTUM_128
    assert check.LOGQ_128_GUIDELINES_2025 == cbom_test.GUIDELINES_128
    cbom = json.loads(cbom_test.CBOM.read_text(encoding="utf-8"))
    named = {(n, q) for ident in cbom_test._he_entries(cbom).values() for n, q, _ in cbom_test.parameter_sets(ident)}
    used = {(s["N"], s["total_bits"]) for s in check.collect()}
    assert used == named, {"used, not in the CBOM": sorted(used - named), "in the CBOM, not used": sorted(named - used)}
