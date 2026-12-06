"""`main` keeps what the FHE.org 2027 poster states until its notification (the owner's rule of 2026-11-05).

The poster, submitted with a link to this repository, states the demo's CKKS parameters and cites eleven files for them. Its notification is due 2026-12-18. Until
then a change that moves one of these numbers makes the submitted poster wrong about the repository it links to. The register's `BLOCKED UNTIL 2026-12-19` line makes
lifting this gate an obligation with a date.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pytest

from qsh.config import get_config

REPO = Path(__file__).resolve().parents[1]

CITED = ["references/he-scheme-selection.md", "references/model-strategy-decision.md", "tests/test_fhe_parameters_single_source.py",
         "tests/test_node_seal_version_drift.py", "tests/test_scorecard_bfv_exact.py", "tests/test_r84_medtel_ckks_decrypts_only_outputs.py",
         "docs/deliverable-verification.md", "web/src/lib/clientFHE.ts", "config.yaml", "models/finance_aml_scorecard/README.md", "DATA_LICENSES.md"]


@pytest.mark.parametrize("path", CITED)
def test_every_cited_file_is_still_there(path: str) -> None:
    assert (REPO / path).exists(), path


def test_the_parameters_the_poster_states() -> None:
    fhe = get_config().fhe
    assert fhe.poly_modulus_degree == 8192
    assert tuple(fhe.coeff_mod_bit_sizes) == (60, 40, 40, 60)
    assert fhe.global_scale_bits == 40
    assert re.search(r"export const CKKS_FLOOD_BITS = 16;", (REPO / "web" / "src" / "lib" / "clientFHE.ts").read_text())


#: The poster names node-seal 7.0.0 (SEAL 4.1.2). On 2026-12-06 the owner chose to move to 7.1.0 (SEAL 4.7.3) before the
#: notice, with keeping 7.0.0 until 2026-12-19 offered beside it; the lock moved in Round 86's batch 36. So this checks the
#: move happened as chosen and that the development guide tells a reader who follows the poster's link what it named.
def test_the_node_seal_release_the_poster_names_and_its_move() -> None:
    lock = json.loads((REPO / "web" / "package-lock.json").read_text())
    assert lock["packages"]["node_modules/node-seal"]["version"] == "7.1.0"
    dev = (REPO / "docs" / "development.md").read_text()
    assert "The FHE.org 2027 poster, submitted with a link to this repository, names node-seal 7.0.0" in dev


#: web/src/lib/clientFHE.ts as `main` has had it since 82d326a (2026-11-06), pinned on the owner's choice of 2026-11-26.
#: The checks above read only the numbers the poster states, so an edit that leaves them alone passed every gate: Round
#: 86's batch 6 changed this file once (a per-row bias) and restored it. Lifted with the rest of this gate after the notice.
CLIENT_FHE_SHA256 = "b60c6e86dc2065ea1ea69ce3c4e4ea92eec511b85529332a9148408161f104f8"


def test_client_fhe_is_unchanged_until_the_notice() -> None:
    import hashlib

    got = hashlib.sha256((REPO / "web" / "src" / "lib" / "clientFHE.ts").read_bytes()).hexdigest()
    assert got == CLIENT_FHE_SHA256, (
        "web/src/lib/clientFHE.ts changed during the FHE.org poster freeze (notification due 2026-12-18; the register's "
        "BLOCKED UNTIL 2026-12-19 line lifts this gate). Keep the change out of main until then, or ask the owner.")
