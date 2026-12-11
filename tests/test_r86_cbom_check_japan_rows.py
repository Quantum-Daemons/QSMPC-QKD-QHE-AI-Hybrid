"""The CBOM check's opt-in Japan rows say what an instrument states and what a file declares, and nothing more.

WHY THIS EXISTS (Round 86, S1 gate 3, the owner's choice of 2026-12-11)

The free action (actions/cbom-check) checks the format only by default. On the owner's choice, `mode: japan-rows` adds
the rows in actions/cbom-check/rules/japan.json (CC0 1.0): what a Japanese instrument states, for whom, with its
source. The one row, JP-GOV-PQC-2035, was read on 2026-12-11 in the Cybersecurity Strategy of 23 December 2025 (part
III, section 3 (3), item 2, page 37) and the interim summary of November 2025 (section 4 (1); annex items 3 (1) and
4 (1)): government bodies aim to carry out the move to PQC, in principle, by 2035, with a roadmap due in fiscal 2026
and none published (the liaison council's page, last modified 2026-11-25, lists the interim summary only); mainly
public-key cryptography is to be moved; no year is set for critical-infrastructure operators or private companies.

What must hold: a component is listed only on what its file declares (an algorithm of primitive signature, pke,
key-agree or kem at nistQuantumSecurityLevel 0), never on its name; a level written as a JSON boolean is not a level;
nested components count; the listing never fails a file and names no replacement and no advice; the rows carry their
sources, the day each was checked and, for the documents, their SHA-256; and nothing is sent anywhere.
"""

from __future__ import annotations

import json
import re
import subprocess
import sys
import textwrap
from datetime import date
from pathlib import Path

import yaml

REPO = Path(__file__).resolve().parents[1]
ACTION = REPO / "actions" / "cbom-check"
RULES = ACTION / "rules" / "japan.json"
SCRIPT = REPO / "scripts" / "cbom_japan_rows.py"
CBOM = REPO / "web" / "public" / "cbom" / "qsh.cdx.json"

# The default mode's words (tests/test_r86_cbom_check_action.py), with the imperatives a row could slip into.
ADVICE = re.compile(r"(?i)\b(recommend\w*|migrat\w*|priorit\w*|upgrad\w*|replac\w*|insecure|vulnerab\w*|advice|"
                    r"advis\w*|quantum[- ]safe|deadline\w*|deprecat\w*|should|must|need\w*|ought)\b")
# What a listing must never name: a replacement.
REPLACEMENTS = re.compile(r"(?i)\b(ML-KEM|ML-DSA|SLH-DSA|FN-DSA|HQC|Kyber|Dilithium|Falcon|SPHINCS\+?|XMSS|LMS|HSS)\b")


def _run(*paths: Path | str) -> subprocess.CompletedProcess[str]:
    return subprocess.run([sys.executable, str(SCRIPT), *map(str, paths)], capture_output=True, text=True, timeout=120)


def _algorithm(ref: str, name: str, primitive: str, level: object = None) -> dict:
    props: dict = {"primitive": primitive}
    if level is not None:
        props["nistQuantumSecurityLevel"] = level
    return {"type": "cryptographic-asset", "bom-ref": ref, "name": name,
            "cryptoProperties": {"assetType": "algorithm", "algorithmProperties": props}}


def _write(tmp_path: Path, name: str, components: list[dict]) -> Path:
    doc = {"bomFormat": "CycloneDX", "specVersion": "1.7", "version": 1, "components": components}
    out = tmp_path / name
    out.write_text(json.dumps(doc), encoding="utf-8")
    return out


def test_the_rows_carry_their_sources_the_day_checked_and_the_licence() -> None:
    rules = json.loads(RULES.read_text(encoding="utf-8"))
    assert rules["license_url"] == "https://creativecommons.org/publicdomain/zero/1.0/"
    assert rules["rights"].startswith("CC0 1.0 Universal")
    ids = [row["id"] for row in rules["rows"]]
    assert ids == ["JP-GOV-PQC-2035"] and len(set(ids)) == len(ids)
    for row in rules["rows"]:
        assert not ADVICE.findall(row["statement"] + row["status"]), row["id"]
        assert not REPLACEMENTS.findall(row["statement"] + row["status"]), row["id"]
        assert row["match"] == {"assetType": "algorithm", "primitive": ["signature", "pke", "key-agree", "kem"],
                                "nistQuantumSecurityLevel": 0}
        for source in row["sources"]:
            assert source["url"].startswith("https://"), source
            date.fromisoformat(source["checked"])
            if source["url"].endswith(".pdf"):
                assert re.fullmatch(r"[0-9a-f]{64}", source["sha256"]), source
    row = rules["rows"][0]
    for words in ("23 December 2025", "in principle, by 2035", "fiscal 2026", "mainly public-key cryptography",
                  "critical-infrastructure operators or private companies"):
        assert words in row["statement"], words
    assert [s["url"] for s in row["sources"]][:2] == ["https://www.cyber.go.jp/pdf/policy/kihon-s/cs_strategy2025.pdf",
                                                      "https://www.cas.go.jp/jp/seisaku/pqc/pdf/report_202511.pdf"]


def test_on_this_repository_s_cbom_it_lists_the_two_level_zero_key_agreements() -> None:
    run = _run(CBOM)
    assert run.returncode == 0, run.stdout + run.stderr
    listing = [line for line in run.stdout.splitlines() if "algorithm components declare assetType" in line]
    assert len(listing) == 1, run.stdout
    assert re.search(r": 2 of \d+ algorithm components declare", listing[0]), listing[0]
    assert listing[0].endswith(": X25519 (crypto/x25519), ECDH P-256 (crypto/ecdh-p256)"), listing[0]
    assert "declare primitive" not in run.stdout, "every public-key component of this CBOM declares its level"


def test_it_lists_on_declared_fields_only(tmp_path) -> None:
    doc = _write(tmp_path, "mixed.cdx.json", [
        _algorithm("rsa", "RSA-2048", "pke", 0),
        _algorithm("ecdsa", "ECDSA P-384", "signature", 0),
        _algorithm("hash-0", "Some hash", "hash", 0),               # level 0, not a public-key primitive
        _algorithm("kem-3", "A level-3 KEM", "kem", 3),               # a public-key primitive, not level 0
        _algorithm("no-level", "Ed25519", "signature"),               # no level: counted, not guessed from the name
        _algorithm("bool-level", "X448", "key-agree", False),          # a JSON boolean is not a level
        {**_algorithm("outer", "A protocol suite", "other", 0),
         "components": [_algorithm("inner", "ECDH P-521", "key-agree", 0)]},  # nested components count
    ])
    run = _run(doc)
    assert run.returncode == 0, run.stderr
    listing = next(line for line in run.stdout.splitlines() if "algorithm components declare assetType" in line)
    assert ": 3 of 8 algorithm components declare" in listing, listing
    assert listing.endswith(": RSA-2048 (rsa), ECDSA P-384 (ecdsa), ECDH P-521 (inner)"), listing
    undeclared = next(line for line in run.stdout.splitlines() if "but no nistQuantumSecurityLevel" in line)
    assert ": 2 algorithm components declare primitive" in undeclared, undeclared


def test_it_never_fails_a_file_and_skips_what_the_format_check_reports(tmp_path) -> None:
    not_json = tmp_path / "not-json.cdx.json"
    not_json.write_text("{ not JSON", encoding="utf-8")
    old = tmp_path / "old.cdx.json"
    old.write_text(json.dumps({"bomFormat": "CycloneDX", "specVersion": "1.6"}), encoding="utf-8")
    run = _run(CBOM, not_json, old, tmp_path / "missing.cdx.json")
    assert run.returncode == 0 and "Traceback" not in run.stderr, run.stdout + run.stderr
    assert run.stdout.count("skipped (not a CycloneDX 1.7 JSON object") == 3, run.stdout
    assert _run().returncode == 2, "no file is a usage error, not a pass"


def test_its_output_names_no_replacement_and_no_advice(tmp_path) -> None:
    doc = _write(tmp_path, "classical.cdx.json", [_algorithm("rsa", "RSA-3072", "pke", 0),
                                                   _algorithm("dh", "FFDH 3072", "key-agree", 0)])
    out = _run(CBOM, doc).stdout
    assert not ADVICE.findall(out), ADVICE.findall(out)
    listings = "\n".join(line for line in out.splitlines() if line.startswith("  ") and "source:" not in line)
    assert not REPLACEMENTS.findall(listings), REPLACEMENTS.findall(listings)


def test_it_sends_nothing() -> None:
    code = textwrap.dedent("""
        import runpy, sys
        def hook(event, args):
            if event.startswith("socket.") or event in ("urllib.Request", "http.client.connect", "http.client.send"):
                raise RuntimeError("network: " + event)
        sys.addaudithook(hook)
        sys.argv = [sys.argv[1], *sys.argv[2:]]
        runpy.run_path(sys.argv[0], run_name="__main__")
    """)
    run = subprocess.run([sys.executable, "-c", code, str(SCRIPT), str(CBOM)], capture_output=True, text=True,
                         timeout=120)
    assert run.returncode == 0 and "network:" not in run.stderr, run.stdout + run.stderr


def test_the_action_runs_the_rows_only_when_asked_and_after_the_format_check() -> None:
    spec = yaml.safe_load((ACTION / "action.yml").read_text(encoding="utf-8"))
    names = [step["name"] for step in spec["runs"]["steps"]]
    rows = spec["runs"]["steps"][-1]
    assert names.index("Validate each file against the CycloneDX 1.7 schema") < names.index(rows["name"])
    assert rows["if"] == "inputs.mode == 'japan-rows'", "no status function: it runs only after the check passes"
    assert rows["env"]["CBOM_FILES"] == "${{ inputs.files }}"
    assert '"$GITHUB_ACTION_PATH/../../scripts/cbom_japan_rows.py"' in rows["run"]
    readme = " ".join((ACTION / "README.md").read_text(encoding="utf-8").split())
    for phrase in ("**The Japan rows (opt-in).**", "mode: japan-rows", "(CC0 1.0)", "Nothing is inferred from a name",
                   "The listing never fails a file, says nothing about the product and names no replacement."):
        assert phrase in readme, phrase
