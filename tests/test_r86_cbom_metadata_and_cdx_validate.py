"""The CBOM's metadata states only the repository's public facts, and cdx-validate's CISA scorecard is the expected one
(Round 86, batch 21; the owner's choices of 2026-11-30).

The owner chose the CycloneDX 1.7 lifecycle phase "pre-build" (a BOM from source files, before any build) and a
security contact, then the facts the repository already publishes: its organisation, its licence, its package URL and
the generator. Each is held here to its source. Two OIDs were added where an RFC assigns one: RFC 8103 section 3 names
id-alg-AEADChaCha20Poly1305 { 1 2 840 113549 1 9 16 3 18 }, the CMS identifier of AEAD_CHACHA20_POLY1305, and RFC 7693
section 4 names id-blake2s256 { 1 3 6 1 4 1 1722 12 2 2 8 } (both read at rfc-editor.org on 2026-11-30).

`schemas/cdx-validate/cisa-2026-expected.json` pins what cdx-validate finds, control by control, and both the gate
(`scripts/ci_local.sh`) and CI read it; `scripts/check_cdx_validate.py` fails on any difference.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import qsh
from qsh.crypto_inventory import ASSETS

REPO = Path(__file__).resolve().parents[1]
CBOM = REPO / "web" / "public" / "cbom" / "qsh.cdx.json"
EXPECTED = REPO / "schemas" / "cdx-validate" / "cisa-2026-expected.json"
ORGANISATION = {"name": "Quantum-Daemons", "url": ["https://github.com/Quantum-Daemons"]}
RFC_OIDS = {"chacha20-poly1305": "1.2.840.113549.1.9.16.3.18", "blake2s-256": "1.3.6.1.4.1.1722.12.2.2.8"}


def _cbom() -> dict:
    return json.loads(CBOM.read_text())


def _checker():
    spec = importlib.util.spec_from_file_location("check_cdx_validate", REPO / "scripts" / "check_cdx_validate.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_metadata_states_the_chosen_phase_and_the_repositorys_public_facts() -> None:
    m = _cbom()["metadata"]
    assert m["lifecycles"] == [{"phase": "pre-build"}]
    assert m["tools"] == {"components": [{"type": "application", "name": "scripts/generate_cbom.py", "version": qsh.__version__}]}
    assert (REPO / "scripts" / "generate_cbom.py").exists()
    assert m["manufacturer"] == ORGANISATION
    c = m["component"]
    assert c["supplier"] == ORGANISATION and c["version"] == qsh.__version__
    licence = (REPO / "LICENSE").read_text()
    assert c["licenses"] == [{"license": {"id": "Apache-2.0"}}] and "Apache License" in licence and "Version 2.0" in licence
    # pkg:github/<owner>/<repository>, lower-cased as the purl specification asks, and without a version: the file
    # describes the source tree it was generated from, not a tag.
    assert c["purl"] == "pkg:github/quantum-daemons/qsmpc-qkd-qhe-ai-hybrid"
    refs = c["externalReferences"]
    assert refs == [{"type": "security-contact", "url": "https://github.com/Quantum-Daemons/QSMPC-QKD-QHE-AI-Hybrid/blob/main/SECURITY.md"}]
    assert "Report a vulnerability" in (REPO / "SECURITY.md").read_text()
    assert "timestamp" not in m, "a creation time would make each generation differ from the committed file and from the digest the build records"


def test_the_metadata_names_no_person_and_no_address() -> None:
    text = CBOM.read_text()
    assert "mailto:" not in text and "authors" not in _cbom()["metadata"]
    assert not re.search(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}", text), "an e-mail address in the CBOM"


def test_the_two_oids_are_the_ones_the_rfcs_assign() -> None:
    by_ref = {a.ref: a for a in ASSETS}
    for ref, oid in RFC_OIDS.items():
        assert by_ref[ref].oid == oid, ref
    comps = {c["bom-ref"]: c for c in _cbom()["components"]}
    for ref, oid in RFC_OIDS.items():
        assert comps[f"crypto/{ref}"]["cryptoProperties"]["oid"] == oid, ref


def test_the_expected_scorecard_is_complete_and_every_unmet_control_says_why() -> None:
    e = json.loads(EXPECTED.read_text())
    assert sorted(e["controls"]) == [f"CISA-MIN-{i:03d}" for i in range(1, 19)]
    for rule, v in e["controls"].items():
        assert v["status"] in ("pass", "fail", "manual"), rule
        if v["status"] != "pass":
            assert len(v.get("why", "")) > 20, f"{rule} is {v['status']} with no reason"
    assert e["schemaValid"] is True and e["tool"]["version"] == "13.10.1" and re.fullmatch(r"[0-9a-f]{64}", e["tool"]["sha256"])
    assert [k for k, v in e["controls"].items() if v["status"] == "fail"] == ["CISA-MIN-002", "CISA-MIN-007", "CISA-MIN-012", "CISA-MIN-014"]


def test_the_gate_and_ci_run_the_pinned_binary_with_the_expected_arguments() -> None:
    e = json.loads(EXPECTED.read_text())
    args = " ".join(e["arguments"])
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    gate = (REPO / "scripts" / "ci_local.sh").read_text()
    for where, text in (("ci.yml", ci), ("ci_local.sh", gate)):
        assert "schemas/cdx-validate/cisa-2026-expected.json" in text, where
        assert args in text, f"{where} does not pass {args}"
        assert "scripts/check_cdx_validate.py" in text, where
    assert "releases/download/v$v/cdx-validate-linux-amd64" in ci and 'sha256sum -c -' in ci
    # cdxgen's report-only job runs the same release.
    assert "releases/download/v13.10.1/cdxgen-linux-amd64" in ci and "v13.9.0" not in ci


def test_the_checker_fails_on_any_difference() -> None:
    m = _checker()
    e = json.loads(EXPECTED.read_text())
    report = {"schemaValid": True, "findings": [{"ruleId": k, "status": v["status"]} for k, v in e["controls"].items()]}
    assert m.compare(report, e) == []
    flipped = json.loads(json.dumps(report))
    flipped["findings"][0]["status"] = "fail"
    assert m.compare(flipped, e) == ["CISA-MIN-001: fail, expected pass"]
    missing = {"schemaValid": True, "findings": report["findings"][1:]}
    assert m.compare(missing, e) == ["CISA-MIN-001: expected pass, not in the report"]
    assert m.compare({**report, "schemaValid": False}, e) == ["schemaValid is False, expected True"]
    extra = {"schemaValid": True, "findings": [*report["findings"], {"ruleId": "CISA-MIN-019", "status": "pass"}]}
    assert m.compare(extra, e) == ["CISA-MIN-019: pass in the report, not in the expected file"]


def test_the_cbom_is_attested_on_main_by_the_workflow_identity_alone() -> None:
    """The owner's choice of 2026-12-01: a GitHub artifact attestation, keyless, only on a push to main."""
    import yaml

    text = (REPO / ".github" / "workflows" / "ci.yml").read_text()
    job = yaml.safe_load(text)["jobs"]["cbom-attestation"]
    assert job["if"] == "github.event_name == 'push' && github.ref == 'refs/heads/main'"
    assert job["permissions"] == {"contents": "read", "id-token": "write", "attestations": "write"}
    uses = [s["uses"] for s in job["steps"] if "uses" in s]
    attest = [u for u in uses if u.startswith("actions/attest@")]
    assert len(attest) == 1 and re.fullmatch(r"actions/attest@[0-9a-f]{40}", attest[0]), "pin the signing action by commit"
    step = next(s for s in job["steps"] if s.get("uses", "").startswith("actions/attest@"))
    assert step["with"] == {"subject-path": "web/public/cbom/qsh.cdx.json"}
    runs = "\n".join(s.get("run", "") for s in job["steps"])
    assert runs.count("gh attestation verify web/public/cbom/qsh.cdx.json") == 2
    assert '--signer-workflow "$GITHUB_REPOSITORY/.github/workflows/ci.yml"' in runs
    reason = json.loads(EXPECTED.read_text())["controls"]["CISA-MIN-002"]
    assert reason["status"] == "fail" and "attested" in reason["why"]
