"""The C2PA tool's signing certificate: RFC 9881's examples byte for byte, seen to fail, and OpenSSL agreeing both ways.

WHY THIS EXISTS (Round 86, batch 24, AI5; the owner's choice of 2026-12-02)

C2PA 2.5 carries the claim signer's X.509 certificate in the COSE_Sign1's x5chain, and the tool makes a fresh ML-DSA-65
key and a self-signed end-entity certificate per file. `web/src/lib/c2pa/der.ts` and `web/src/lib/c2pa/x509.ts` write
and read that certificate. `web/scripts/check_c2pa_x509.mjs` holds them to RFC 9881's Appendix C through the real
modules (its TBSCertificates re-encoded byte for byte, its keys and signatures) and to C2PA 2.5's signer profile; this
file runs it from the Python suite, which CI runs with `QSH_REQUIRE_BROWSER_GATES=1`.

WHAT IS ASSERTED

1. The node check exits 0 and prints its OK line; each corruption family makes it exit 1 and name the ML-DSA-65
   example; the test and the script agree on the families.
2. OpenSSL through `cryptography` (requirements.lock), a second implementation: it derives the appendix's public keys
   from the appendix's seed, reads each certificate's key as that key, and accepts each self-signature.
3. BOTH WAYS: the signer certificates the module builds load in OpenSSL with the profile C2PA 2.5 section 13.5.1
   asks for (v3, keyUsage critical with digitalSignature and without keyCertSign, cA not asserted, c2pa-kp-claimSigning
   among the EKUs, no anyExtendedKeyUsage, a subject key identifier) and verify as self-issued; certificates OpenSSL
   builds read and verify in the module, and a tampered one does not.
4. The vector module carries the IETF Trust's notice and the Revised BSD License text, and DATA_LICENSES.md names it.
"""

from __future__ import annotations

import base64
import datetime
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
SCRIPT = WEB / "scripts" / "check_c2pa_x509.mjs"
VECTORS_TS = WEB / "src" / "lib" / "c2pa" / "vectors" / "rfc9881AppendixC.ts"

#: Mirrors FAMILIES in the node script.
CORRUPTIONS = ("seed", "spki", "cert")
CLAIM_SIGNING = "1.3.6.1.4.1.62558.2.1"
DOCUMENT_SIGNING = "1.3.6.1.5.5.7.3.36"


def _require_browser_or_skip() -> None:
    missing = []
    if not ESBUILD.exists():
        missing.append("web/node_modules/.bin/esbuild")
    if shutil.which("node") is None:
        missing.append("node")
    if not missing:
        return
    msg = f"{' and '.join(missing)} absent, so the C2PA tool's X.509 layer cannot be run. Run `npm ci` in web/. This is a SKIP, not a pass."
    if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
        pytest.fail(msg + " QSH_REQUIRE_BROWSER_GATES=1 is set, so this is a FAILURE.")
    pytest.skip(msg)


def _run(*args: str, corrupt: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "QSH_C2PA_X509_CORRUPT"}
    if corrupt is not None:
        env["QSH_C2PA_X509_CORRUPT"] = corrupt
    return subprocess.run(["node", str(SCRIPT), *args], cwd=WEB, env=env, capture_output=True, text=True, timeout=600)


def _vectors() -> list[dict]:
    text = VECTORS_TS.read_text(encoding="ascii")
    body = text.split("export const RFC9881_C", 1)[1]
    out = []
    for block in re.findall(r"\n  \{(.*?)\n  \}", body, re.S):
        e: dict = {"name": re.search(r'name: "([^"]+)"', block).group(1)}
        for field in ("seedPkcs8", "spki", "certificate"):
            m = re.search(rf"\n    {field}:\s*((?:\"[A-Za-z0-9+/=]+\"\s*\+?\s*)+),", block)
            assert m, f"{e['name']}: no {field} in the vector module"
            e[field] = base64.b64decode("".join(re.findall(r'"([A-Za-z0-9+/=]+)"', m.group(1))), validate=True)
        out.append(e)
    return out


def _mldsa():
    return pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")


def test_the_node_check_passes() -> None:
    _require_browser_or_skip()
    r = _run()
    assert r.returncode == 0, f"check_c2pa_x509.mjs failed:\n{r.stdout}\n{r.stderr}"
    assert "check:c2pa-x509 OK" in r.stdout and "byte for byte" in r.stdout, r.stdout


@pytest.mark.parametrize("family", CORRUPTIONS)
def test_each_corruption_fails_and_names_the_example(family: str) -> None:
    _require_browser_or_skip()
    r = _run(corrupt=family)
    assert r.returncode == 1, f"--corrupt={family} did not fail (exit {r.returncode}):\n{r.stdout}\n{r.stderr}"
    assert "ML-DSA-65" in r.stderr.split("NEGATIVE CONTROL", 1)[1], r.stderr


def test_the_families_match() -> None:
    m = re.search(r"const FAMILIES = \{([^}]*)\}", SCRIPT.read_text(encoding="utf-8"))
    assert m and tuple(re.findall(r"(\w+): \"", m.group(1))) == CORRUPTIONS


def test_openssl_reads_the_appendix_keys_and_certificates() -> None:
    mldsa = _mldsa()
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization

    classes = {"ML-DSA-44": mldsa.MLDSA44PrivateKey, "ML-DSA-65": mldsa.MLDSA65PrivateKey, "ML-DSA-87": mldsa.MLDSA87PrivateKey}
    vectors = _vectors()
    assert [v["name"] for v in vectors] == list(classes)
    for v in vectors:
        seed = v["seedPkcs8"][-32:]
        assert seed == bytes(range(32)), f"{v['name']}: the seed is not 000102...1e1f"
        derived = classes[v["name"]].from_seed_bytes(seed).public_key()
        spki = derived.public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo)
        assert spki == v["spki"], f"{v['name']}: OpenSSL derives another public key"
        cert = x509.load_der_x509_certificate(v["certificate"])
        assert cert.public_key().public_bytes(serialization.Encoding.DER, serialization.PublicFormat.SubjectPublicKeyInfo) == spki
        cert.verify_directly_issued_by(cert)


def test_the_signer_certificates_the_module_builds_load_in_openssl(tmp_path: Path) -> None:
    _require_browser_or_skip()
    _mldsa()
    from cryptography import x509
    from cryptography.x509.oid import ExtendedKeyUsageOID

    out = tmp_path / "certs.json"
    r = _run(f"--emit={out}")
    assert r.returncode == 0, f"--emit failed:\n{r.stdout}\n{r.stderr}"
    cases = json.loads(out.read_text())
    assert [c["name"] for c in cases] == ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]
    oids = {"ML-DSA-44": "2.16.840.1.101.3.4.3.17", "ML-DSA-65": "2.16.840.1.101.3.4.3.18", "ML-DSA-87": "2.16.840.1.101.3.4.3.19"}
    for c in cases:
        cert = x509.load_der_x509_certificate(bytes.fromhex(c["certificate"]))
        assert cert.version == x509.Version.v3
        assert cert.signature_algorithm_oid.dotted_string == oids[c["name"]]
        ku = cert.extensions.get_extension_for_class(x509.KeyUsage)
        assert ku.critical and ku.value.digital_signature and not ku.value.key_cert_sign
        bc = cert.extensions.get_extension_for_class(x509.BasicConstraints)
        assert bc.value.ca is False
        eku = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
        dotted = [o.dotted_string for o in eku]
        assert dotted == [CLAIM_SIGNING, DOCUMENT_SIGNING] and ExtendedKeyUsageOID.ANY_EXTENDED_KEY_USAGE not in eku
        cert.extensions.get_extension_for_class(x509.SubjectKeyIdentifier)
        assert cert.issuer == cert.subject
        cert.verify_directly_issued_by(cert)


def test_certificates_openssl_builds_verify_in_the_module(tmp_path: Path) -> None:
    _require_browser_or_skip()
    mldsa = _mldsa()
    from cryptography import x509
    from cryptography.hazmat.primitives import serialization
    from cryptography.x509.oid import NameOID

    cases = []
    for name, cls in (("ML-DSA-44", mldsa.MLDSA44PrivateKey), ("ML-DSA-65", mldsa.MLDSA65PrivateKey), ("ML-DSA-87", mldsa.MLDSA87PrivateKey)):
        sk = cls.generate()
        dn = x509.Name([x509.NameAttribute(NameOID.COMMON_NAME, "OpenSSL-built signer")])
        cert = (
            x509.CertificateBuilder().subject_name(dn).issuer_name(dn).public_key(sk.public_key())
            .serial_number(x509.random_serial_number())
            .not_valid_before(datetime.datetime(2026, 12, 3, tzinfo=datetime.UTC))
            .not_valid_after(datetime.datetime(2027, 12, 3, tzinfo=datetime.UTC))
            .add_extension(x509.KeyUsage(True, False, False, False, False, False, False, False, False), critical=True)
            .add_extension(x509.BasicConstraints(ca=False, path_length=None), critical=True)
            .add_extension(x509.ExtendedKeyUsage([x509.ObjectIdentifier(CLAIM_SIGNING)]), critical=False)
            .sign(sk, None)
        )
        der = cert.public_bytes(serialization.Encoding.DER)
        cases.append({"label": f"{name} OpenSSL", "name": name, "certificate": der.hex(), "expect": True})
        bad = bytearray(der)
        bad[-30] ^= 1
        cases.append({"label": f"{name} OpenSSL tampered", "name": name, "certificate": bytes(bad).hex(), "expect": False})
    path = tmp_path / "foreign.json"
    path.write_text(json.dumps(cases))
    r = _run(f"--foreign={path}")
    assert r.returncode == 0, f"the module did not agree with OpenSSL:\n{r.stdout}\n{r.stderr}"


def test_the_vector_module_carries_the_notice_and_the_licence_row() -> None:
    text = VECTORS_TS.read_text(encoding="ascii")
    for phrase in (
        "This code was derived from IETF RFC 9881. Please reproduce this note if possible.",
        "Copyright (c) 2025 IETF Trust and the persons identified as authors of the code.",
        "Neither the name of Internet Society, IETF or IETF Trust",
        "https://www.rfc-editor.org/rfc/rfc9881.txt",
    ):
        assert phrase in text, f"the vector module lacks: {phrase}"
    licences = (REPO / "DATA_LICENSES.md").read_text(encoding="utf-8")
    row = next((line for line in licences.splitlines() if line.startswith("| RFC 9881 ")), "")
    assert "rfc9881AppendixC.ts" in row and "Revised BSD" in row, "DATA_LICENSES.md has no row for RFC 9881's examples"
