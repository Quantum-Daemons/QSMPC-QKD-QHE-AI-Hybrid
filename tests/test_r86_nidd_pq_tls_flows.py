"""P4 of batch 41: the shipped 5G-NIDD detectors on benign TLS 1.3 flows, X25519 against X25519MLKEM768.

The record `docs/measurements/nidd-pq-tls-flows.json` is re-derived from its own counts: every interval and every
decision is recomputed, and the files it names must be the committed ones. The flow tables are committed, so where the
published graphs are on this machine the whole check is rerun and must give the same bytes. Where the corpus is on this
machine, the script's input path must equal the training loader's on the corpus's own rows.
"""

from __future__ import annotations

import csv
import hashlib
import importlib.util
import json
import os
import sys
from pathlib import Path

import numpy as np
import pytest

REPO = Path(__file__).resolve().parents[1]
_spec = importlib.util.spec_from_file_location("p4check", REPO / "scripts" / "nidd_pq_tls_flows_check.py")
p4 = importlib.util.module_from_spec(_spec)
sys.modules[_spec.name] = p4  # its helpers come from P1's script, whose dataclasses look the module up
_spec.loader.exec_module(p4)

RECORD = json.loads(p4.RECORD.read_text())


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def test_the_record_names_the_frozen_preregistration_and_the_committed_files() -> None:
    assert _sha(p4.PREREG) == p4.PREREG_SHA256 == RECORD["preregistration"]["sha256"]
    pins = json.loads((REPO / "models" / "hub_file_hashes.json").read_text())
    for key, sha in RECORD["graphs_sha256"].items():
        assert sha == pins[key]["files"]["onnx/model.onnx"], key
    assert RECORD["square_network_sha256"] == _sha(p4.SQUARE)
    for path, table in p4.FLOWS.items():
        assert RECORD["flow_tables_sha256"][path] == _sha(table)
        # The run notes name the same table, as the container hashed it.
        assert any(line.startswith(_sha(table)) for line in RECORD["runs"][path]["lines"])


def test_the_flow_tables_hold_no_address_and_no_source_port() -> None:
    for table in p4.FLOWS.values():
        with table.open(newline="") as f:
            header = next(csv.reader(f))
        assert header[-1] == "Dport" and header[:-1] == list(p4.NIDD_FEATURES)
        assert not {"SrcAddr", "DstAddr", "Sport", "saddr", "daddr", "sport"} & set(header)


def test_every_interval_and_count_follows_the_frozen_rule() -> None:
    for path, res in RECORD["paths"].items():
        assert set(res["flows"]) == {"A", "B", "C"}
        for model, groups in res["M1"].items():
            for g, row in groups.items():
                assert row["n"] == res["flows"][g] and sum(row["predicted"].values()) == row["n"], (path, model, g)
                assert row["read_as_benign"] == row["predicted"].get("Benign", 0)
                lo, hi = p4.p1.clopper_pearson(row["read_as_benign"], row["n"], 0.95)
                assert row["interval_95"] == pytest.approx([lo, hi], abs=1e-12)
        assert res["testable"] == {g: n >= p4.MIN_FLOWS for g, n in res["flows"].items()}


def test_the_decision_follows_the_fisher_tests() -> None:
    from scipy.stats import fisher_exact

    m2 = RECORD["paths"]["decision"]["M2"]
    differs = []
    for model, comps in m2.items():
        for name, r in comps.items():
            (kb, nb), (ka, na) = r["benign_b"], r["benign_a"]
            p = fisher_exact([[kb, nb - kb], [ka, na - ka]], alternative="two-sided")[1]
            assert r["p"] == pytest.approx(p, abs=1e-12) and r["differs"] == (p < p4.LEVEL)
            if r["differs"]:
                differs.append(f"{model} {name}")
    assert RECORD["decision"]["comparisons_that_differ"] == differs
    assert RECORD["decision"]["H1"] == ("holds" if differs else "fails")
    assert p4.LEVEL == pytest.approx(0.05 / 6)


def test_what_the_record_says() -> None:
    # Every model read every flow as Benign, in every group, on both paths; the inputs still differ completely.
    assert RECORD["decision"]["H1"] == "fails" and RECORD["decision"]["comparisons_tested"] == 6
    for res in RECORD["paths"].values():
        assert res["flows"] == {"A": 200, "B": 200, "C": 200}
        assert all(row["read_as_benign"] == 200 for groups in res["M1"].values() for row in groups.values())
    m3 = RECORD["paths"]["decision"]["M3"]
    assert m3["SrcBytes"]["ks_B_vs_A"] == 1.0 and m3["SrcBytes"]["median"]["B"] > 2 * m3["SrcBytes"]["median"]["A"]
    assert "not 5G traffic" in RECORD["what"]


def _graphs_present() -> bool:
    base = Path(os.environ.get("QSH_PUBLISHED_GRAPHS", REPO))
    return all((base / "models" / f / "onnx" / "model.onnx").exists() for f in p4.GRAPHS.values())


@pytest.mark.skipif(not _graphs_present(), reason="the published graphs are not on this machine")
def test_the_check_reproduces_the_record_byte_for_byte() -> None:
    assert p4.dump(p4.compute()) == p4.RECORD.read_text()


def _corpus_present() -> bool:
    from qsh.models.datasets import nidd_fields_preserved_csv

    try:
        return nidd_fields_preserved_csv().exists()
    except Exception:  # the path cannot even be formed without a data root
        return False


@pytest.mark.skipif(not _corpus_present(), reason="the 5G-NIDD corpus is not on this machine")
def test_the_input_path_equals_the_training_loader_on_the_corpus_rows() -> None:
    from qsh.models.datasets import load_5g_nidd, nidd_fields_preserved_csv

    x_loader, _, names, _ = load_5g_nidd(nrows=500)
    x_here = p4.inputs(p4.read_flows(nidd_fields_preserved_csv(), nrows=500), names)
    assert np.array_equal(x_loader, x_here)
