"""The C2PA tool's classical twin: the same manifest store with an Ed25519 claim signature, for an outside validator.

WHY THIS EXISTS (Round 86, batch 24, AI5; the owner's choice of 2026-12-02)

The tool signs claims with ML-DSA-65, which C2PA 2.5 allows but which the C2PA SDKs may not read yet, so an outside
validator cannot by itself show that the tool's JUMBF boxes, claim, assertions, hashed URIs, data hash and PNG
embedding are right. `web/scripts/c2pa_twin.mjs` builds the same store with the same modules twice, once with
ML-DSA-65 and once with Ed25519 (C2PA 2.5 section 12.3.1 lists both), as a PNG with a caBX chunk and as a text file
with a sidecar. This file runs it and reads the Ed25519 twin back with code that is not the module's: the store with
the few lines of JUMBF and CBOR in tests/test_r86_c2pa_manifest.py, the certificate and the claim signature with
OpenSSL (cryptography 51.0.0), the PNGs with Pillow. Ed25519 appears only in the gate; the page signs with ML-DSA.

An outside C2PA validator is the next check: it is not run here yet.
"""

from __future__ import annotations

import io
import os
import shutil
import subprocess
from pathlib import Path

import pytest

from test_r86_c2pa_manifest import (  # the same few lines of JUMBF and CBOR
    _one,
    _sig_structure,
    _superbox,
)

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
SCRIPT = WEB / "scripts" / "c2pa_twin.mjs"
FILES = ("twin-ed25519.png", "twin-ed25519.txt", "twin-ed25519.c2pa", "twin-mldsa65.png", "twin-mldsa65.txt", "twin-mldsa65.c2pa")


def _require_browser_or_skip() -> None:
    missing = [n for n, ok in (("web/node_modules/.bin/esbuild", ESBUILD.exists()), ("node", shutil.which("node") is not None)) if not ok]
    if not missing:
        return
    msg = f"{' and '.join(missing)} absent, so the C2PA twin cannot be built. Run `npm ci` in web/. This is a SKIP, not a pass."
    if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
        pytest.fail(msg + " QSH_REQUIRE_BROWSER_GATES=1 is set, so this is a FAILURE.")
    pytest.skip(msg)


@pytest.fixture(scope="module")
def twin(tmp_path_factory) -> Path:
    _require_browser_or_skip()
    out = tmp_path_factory.mktemp("c2pa-twin")
    r = subprocess.run(["node", str(SCRIPT), str(out)], cwd=WEB, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"c2pa_twin.mjs failed:\n{r.stdout}\n{r.stderr}"
    assert "c2pa-twin OK" in r.stdout, r.stdout
    return out


def test_the_twin_writes_its_six_files(twin: Path) -> None:
    for name in FILES:
        assert (twin / name).stat().st_size > 0, name
    assert (twin / "twin-ed25519.txt").read_bytes() == (twin / "twin-mldsa65.txt").read_bytes()


def test_pillow_decodes_both_pngs_to_the_same_pixels(twin: Path) -> None:
    from PIL import Image

    with Image.open(io.BytesIO((twin / "twin-ed25519.png").read_bytes())) as a, Image.open(io.BytesIO((twin / "twin-mldsa65.png").read_bytes())) as b:
        assert a.size == b.size == (8, 8) and a.convert("RGB").tobytes() == b.convert("RGB").tobytes()


@pytest.mark.parametrize("name", ["twin-ed25519.c2pa", "twin-ed25519.png"])
def test_openssl_accepts_the_ed25519_twin(twin: Path, name: str) -> None:
    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    from cryptography import x509

    data = (twin / name).read_bytes()
    if name.endswith(".png"):
        at = 8
        while at < len(data):
            n = int.from_bytes(data[at:at + 4], "big")
            if data[at + 4:at + 8] == b"caBX":
                data = data[at + 8:at + 8 + n]
                break
            at += 12 + n
        else:
            pytest.fail("no caBX chunk")
    manifest = _superbox(data)["children"][-1]
    by_label = {c["label"]: c for c in manifest["children"]}
    claim = by_label["c2pa.claim.v2"]["cbor"][0]
    _, _, (protected, unprotected, payload, signature) = _one(by_label["c2pa.signature"]["cbor"][0])
    header = _one(protected)
    assert header[1] == -8 and payload is None and unprotected == {}
    cert = x509.load_der_x509_certificate(header[33])
    assert cert.signature_algorithm_oid.dotted_string == "1.3.101.112"
    cert.verify_directly_issued_by(cert)
    cert.public_key().verify(signature, _sig_structure(protected, claim))
