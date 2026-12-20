"""c2patool 0.29.1, the C2PA SDK's own command-line tool, reads the C2PA tool's twin stores.

WHY THIS EXISTS (Round 86, batch 24, AI5; the owner's choice of 2026-12-03: c2patool on this machine and in CI)

tests/test_r86_c2pa_twin.py reads the Ed25519 twin back with code that is not the tool's, but that code is still this
repository's. c2patool is the Content Authenticity Initiative's (contentauth/c2patool, Apache-2.0) and is built on
the C2PA SDK (c2pa-rs; c2patool 0.29.1 is built on c2pa 0.92.8, 0.29.0 on 0.92.0), so it is a validator nobody here
wrote. What it said on 2026-12-03 with 0.29.0, and again on 2026-12-20 with 0.29.1, pinned here:

- the Ed25519 twin, inside a PNG (caBX) and a JPEG (APP11), and as a sidecar beside a text file: Valid, with both
  hashed URIs, the data hash, the claim signature and its validity window matched, the c2pa.created action and its
  digitalSourceType read back, and signingCredential.untrusted the only failure (no trust list holds a one-time
  certificate). It fetched nothing: the SDK skipped OCSP (signingCredential.ocsp.skipped) and no trust list was given.
- the ML-DSA-65 twin, in the same places and also split over two APP11 segments: both hashed URIs and the data hash
  matched, and the claim signature failed with algorithm.unsupported and claimSignature.mismatch. The SDK maps the COSE
  algorithms -7, -8 and -35 to -39 and no ML-DSA (-48, -49, -50; contentauth/c2pa-rs main at d54c0caf, 2026-12-02,
  sdk/src/crypto/cose/sign1.rs), so this says the store around the signature is one the SDK reads, not that the
  signature is right; tests/test_r86_c2pa_cose.py and the RFC 9964 examples check that.
- a text file with the store at its end (Appendix A.8): c2patool answers "Unsupported file type".

When a later c2patool reads ML-DSA or text, this file fails on purpose, and the Validations card's sentence about
outside validators changes with it.

The binary: QSH_C2PATOOL names it. CI downloads the release asset, checks the SHA-256 that GitHub's release record
gives for it, and sets the variable; on a machine with glibc older than 2.38 it can name a wrapper that runs the
binary in a container. Unset, this file skips, or fails when QSH_REQUIRE_C2PATOOL=1, as CI sets it.
"""

from __future__ import annotations

import json
import os
import subprocess
from pathlib import Path

import pytest

from test_r86_c2pa_twin import SCRIPT, WEB, _jpeg_in, _require_browser_or_skip

VERSION = "c2patool 0.29.1"
DST = "http://cv.iptc.org/newscodes/digitalsourcetype/trainedAlgorithmicMedia"


def _tool() -> str:
    tool = os.environ.get("QSH_C2PATOOL", "")
    if tool and os.access(tool, os.X_OK):
        return tool
    msg = "QSH_C2PATOOL does not name an executable c2patool, so no outside C2PA validator read the twins. This is a SKIP, not a pass."
    if os.environ.get("QSH_REQUIRE_C2PATOOL") == "1":
        pytest.fail(msg + " QSH_REQUIRE_C2PATOOL=1 is set, so this is a FAILURE.")
    pytest.skip(msg)


@pytest.fixture(scope="module")
def twins(tmp_path_factory) -> Path:
    _tool()
    _require_browser_or_skip()
    out = tmp_path_factory.mktemp("c2pa-c2patool")
    _jpeg_in(out / "in.jpg")
    r = subprocess.run(["node", str(SCRIPT), str(out), f"--jpeg={out / 'in.jpg'}"], cwd=WEB, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0 and "c2pa-twin OK" in r.stdout, f"c2pa_twin.mjs failed:\n{r.stdout}\n{r.stderr}"
    return out


def _read(twins: Path, asset: str, sidecar: str | None) -> dict:
    args = [_tool(), str(twins / asset)] + (["--external-manifest", str(twins / sidecar)] if sidecar else [])
    r = subprocess.run(args, capture_output=True, text=True, timeout=300)
    assert r.returncode == 0, f"c2patool could not read {asset}:\n{r.stdout}\n{r.stderr}"
    return json.loads(r.stdout)


def _codes(report: dict, kind: str) -> list[str]:
    return [x["code"] for x in report["validation_results"]["activeManifest"][kind]]


def test_the_c2patool_named_is_the_pinned_one() -> None:
    r = subprocess.run([_tool(), "--version"], capture_output=True, text=True, timeout=120)
    assert r.returncode == 0 and r.stdout.strip() == VERSION, f"expected {VERSION!r}, got {r.stdout!r} {r.stderr!r}"


def _the_store_around_the_signature(report: dict, name: str) -> dict:
    manifest = report["manifests"][report["active_manifest"]]
    assert report["active_manifest"].startswith("urn:c2pa:"), report["active_manifest"]
    assert manifest["claim_version"] == 2, "C2PA 2.x claims (claim-map-v2)"
    assert manifest["signature_info"]["common_name"] == f"QSH C2PA tool, gate twin ({name})"
    ok = _codes(report, "success")
    assert ok.count("assertion.hashedURI.match") == 2, ok
    assert "assertion.dataHash.match" in ok, ok
    assert "signingCredential.ocsp.skipped" in _codes(report, "informational"), "the SDK must not have fetched OCSP"
    [actions] = [a for a in manifest["assertions"] if a["label"] == "c2pa.actions.v2"]
    assert actions["data"]["actions"][0] == {"action": "c2pa.created", "digitalSourceType": DST}
    assert actions["data"]["allActionsIncluded"] is False
    return manifest


@pytest.mark.parametrize(("asset", "sidecar"), [("twin-ed25519.png", None), ("twin-ed25519.jpg", None), ("twin-ed25519.txt", "twin-ed25519.c2pa")])
def test_c2patool_reads_the_ed25519_twin_as_valid_not_trusted(twins: Path, asset: str, sidecar: str | None) -> None:
    report = _read(twins, asset, sidecar)
    manifest = _the_store_around_the_signature(report, "Ed25519")
    assert report["validation_state"] == "Valid", report["validation_state"]
    assert manifest["signature_info"]["alg"] == "Ed25519"
    ok = _codes(report, "success")
    assert {"claimSignature.validated", "claimSignature.insideValidity"} <= set(ok), ok
    assert _codes(report, "failure") == ["signingCredential.untrusted"], _codes(report, "failure")


@pytest.mark.parametrize(("asset", "sidecar"), [("twin-mldsa65.png", None), ("twin-mldsa65.jpg", None), ("twin-mldsa65-two-segments.jpg", None),
                                                ("twin-mldsa65.txt", "twin-mldsa65.c2pa")])
def test_c2patool_reads_the_ml_dsa_store_but_not_its_signature(twins: Path, asset: str, sidecar: str | None) -> None:
    report = _read(twins, asset, sidecar)
    manifest = _the_store_around_the_signature(report, "ML-DSA-65")
    assert "alg" not in manifest["signature_info"], "c2patool now names an algorithm for ML-DSA: update this pin and the card"
    assert report["validation_state"] == "Invalid", report["validation_state"]
    assert sorted(_codes(report, "failure")) == ["algorithm.unsupported", "claimSignature.mismatch"], (
        "c2patool's answer to the ML-DSA-65 claim signature changed: update this pin and the card", _codes(report, "failure"))


@pytest.mark.parametrize("asset", ["twin-ed25519-embedded.txt", "twin-mldsa65-embedded.txt"])
def test_c2patool_does_not_read_a_text_file(twins: Path, asset: str) -> None:
    r = subprocess.run([_tool(), str(twins / asset)], capture_output=True, text=True, timeout=300)
    assert r.returncode != 0 and "Unsupported file type" in r.stdout + r.stderr, (
        "c2patool now reads a text file (Appendix A.8): update this pin and the card", r.stdout[:400], r.stderr[:400])
