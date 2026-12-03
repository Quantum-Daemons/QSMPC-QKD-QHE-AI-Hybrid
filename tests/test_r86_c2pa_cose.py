"""The C2PA tool's COSE layer reproduces RFC 9964's examples, is seen to fail, and agrees with OpenSSL both ways.

WHY THIS EXISTS (Round 86, batch 24, AI5; the owner's choice of 2026-12-02)

The C2PA tool signs a manifest's claim with ML-DSA-65 in a COSE_Sign1. `web/src/lib/c2pa/cose.ts` builds and checks
that structure and `web/src/lib/c2pa/cbor.ts` writes and reads the CBOR under it. RFC 9964's Appendix A.2 publishes,
for ML-DSA-44, -65 and -87 from the all-zero seed, the key, the COSE_Sign1, its Sig_structure and the signature, all
made with FIPS 204's deterministic variant, so the module can be held to them byte for byte.
`web/scripts/check_c2pa_cose.mjs` does that through the real modules; this file runs it from the Python suite, which
CI runs with `QSH_REQUIRE_BROWSER_GATES=1`, so the check cannot pass by being skipped.

WHAT IS ASSERTED

1. The node check exits 0 and prints its OK line.
2. The SEEDED NEGATIVE: each corruption family the script defines makes it exit 1 and name the ML-DSA-65 example,
   and the test and the script agree on the set of families.
3. A SECOND IMPLEMENTATION, OpenSSL through `cryptography` (requirements.lock): from each example's seed it derives
   the same public key and accepts the appendix's signature over the appendix's Sig_structure, and the Sig_structure
   this file builds with its own few lines of CBOR from the COSE_Sign1 equals the appendix's.
4. BOTH WAYS: fresh hedged COSE_Sign1 messages the browser module writes (`--emit`) verify under OpenSSL and fail with
   a flipped bit; messages OpenSSL signs, encoded here, verify in the browser module (`--foreign`), and a tampered
   one does not.
5. The vector module carries the IETF Trust's notice and the Revised BSD License text, and DATA_LICENSES.md names it.

WHAT IS NOT ASSERTED

That RFC 9964's text still hashes to the recorded SHA-256 today (CI is offline by design), or anything about C2PA's
own structures, which later steps of AI5 add with their own known answers.
"""

from __future__ import annotations

import json
import os
import re
import secrets
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
SCRIPT = WEB / "scripts" / "check_c2pa_cose.mjs"
VECTORS_TS = WEB / "src" / "lib" / "c2pa" / "vectors" / "rfc9964AppendixA2.ts"

#: Mirrors FAMILIES in the node script; test_the_families_match fails if the two drift apart.
CORRUPTIONS = ("pub", "akp", "tbs", "sig", "sign1")


def _require_browser_or_skip() -> None:
    missing = []
    if not ESBUILD.exists():
        missing.append("web/node_modules/.bin/esbuild")
    if shutil.which("node") is None:
        missing.append("node")
    if not missing:
        return
    msg = (
        f"{' and '.join(missing)} absent, so the C2PA tool's COSE layer cannot be run against RFC 9964. Run `npm ci` "
        "in web/. This is a SKIP, not a pass."
    )
    if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
        pytest.fail(msg + " QSH_REQUIRE_BROWSER_GATES=1 is set, so this is a FAILURE.")
    pytest.skip(msg)


def _run(*args: str, corrupt: str | None = None) -> subprocess.CompletedProcess[str]:
    env = {k: v for k, v in os.environ.items() if k != "QSH_C2PA_CORRUPT"}
    if corrupt is not None:
        env["QSH_C2PA_CORRUPT"] = corrupt
    return subprocess.run(["node", str(SCRIPT), *args], cwd=WEB, env=env, capture_output=True, text=True, timeout=600)


def _vectors() -> list[dict]:
    """The three examples as the vector module stores them (hex joined across its string concatenations)."""
    text = VECTORS_TS.read_text(encoding="ascii")
    body = text.split("export const RFC9964_A2", 1)[1]
    out = []
    for block in re.findall(r"\n  \{(.*?)\n  \}", body, re.S):
        e: dict = {
            "name": re.search(r'name: "([^"]+)"', block).group(1),
            "alg": int(re.search(r"alg: (-?\d+)", block).group(1)),
        }
        for field in ("seed", "akp", "sign1", "toBeSigned", "signature", "pub"):
            m = re.search(rf"\n    {field}:\s*((?:\"[0-9a-f]+\"\s*\+?\s*)+),", block)
            assert m, f"{e['name']}: no {field} in the vector module"
            e[field] = "".join(re.findall(r'"([0-9a-f]+)"', m.group(1)))
        out.append(e)
    return out


# --------------------------------------------------------------------------------------------------
# A few lines of CBOR, written here so the Sig_structure is built by code that is not the module's
# --------------------------------------------------------------------------------------------------

def _head(major: int, arg: int) -> bytes:
    if arg < 24:
        return bytes([major << 5 | arg])
    for ai, size in ((24, 1), (25, 2), (26, 4), (27, 8)):
        if arg < 1 << (8 * size):
            return bytes([major << 5 | ai]) + arg.to_bytes(size, "big")
    raise ValueError(arg)


def _bstr(b: bytes) -> bytes:
    return _head(2, len(b)) + b


def _int(v: int) -> bytes:
    return _head(0, v) if v >= 0 else _head(1, -1 - v)


def _sig_structure(protected: bytes, payload: bytes, aad: bytes = b"") -> bytes:
    return _head(4, 4) + _head(3, 10) + b"Signature1" + _bstr(protected) + _bstr(aad) + _bstr(payload)


def _read_head(b: bytes, at: int) -> tuple[int, int, int]:
    major, ai = b[at] >> 5, b[at] & 0x1F
    at += 1
    if ai < 24:
        return major, ai, at
    size = {24: 1, 25: 2, 26: 4, 27: 8}[ai]
    return major, int.from_bytes(b[at:at + size], "big"), at + size


def _parse_sign1(b: bytes) -> tuple[bytes, bytes, bytes]:
    """protected, payload, signature of a tagged COSE_Sign1 with an empty unprotected map and an attached payload."""
    major, tag, at = _read_head(b, 0)
    assert (major, tag) == (6, 18), "not tag 18"
    major, n, at = _read_head(b, at)
    assert (major, n) == (4, 4), "not an array of four"
    major, n, at = _read_head(b, at)
    assert major == 2
    protected, at = b[at:at + n], at + n
    major, n, at = _read_head(b, at)
    assert (major, n) == (5, 0), "the unprotected header is not empty"
    major, n, at = _read_head(b, at)
    assert major == 2
    payload, at = b[at:at + n], at + n
    major, n, at = _read_head(b, at)
    assert major == 2
    signature, at = b[at:at + n], at + n
    assert at == len(b), "bytes after the COSE_Sign1"
    return protected, payload, signature


def _openssl_classes():
    mldsa = pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")
    return {
        "ML-DSA-44": (mldsa.MLDSA44PrivateKey, mldsa.MLDSA44PublicKey),
        "ML-DSA-65": (mldsa.MLDSA65PrivateKey, mldsa.MLDSA65PublicKey),
        "ML-DSA-87": (mldsa.MLDSA87PrivateKey, mldsa.MLDSA87PublicKey),
    }


# --------------------------------------------------------------------------------------------------
# The node check, and that it can fail
# --------------------------------------------------------------------------------------------------

def test_the_node_check_passes() -> None:
    _require_browser_or_skip()
    r = _run()
    assert r.returncode == 0, f"check_c2pa_cose.mjs failed:\n{r.stdout}\n{r.stderr}"
    assert "check:c2pa OK" in r.stdout and "byte for byte" in r.stdout, r.stdout


@pytest.mark.parametrize("family", CORRUPTIONS)
def test_each_corruption_fails_and_names_the_example(family: str) -> None:
    _require_browser_or_skip()
    r = _run(corrupt=family)
    assert r.returncode == 1, f"--corrupt={family} did not fail (exit {r.returncode}):\n{r.stdout}\n{r.stderr}"
    assert "NEGATIVE CONTROL" in r.stderr and "ML-DSA-65" in r.stderr.split("NEGATIVE CONTROL", 1)[1], r.stderr


def test_the_families_match() -> None:
    src = SCRIPT.read_text(encoding="utf-8")
    m = re.search(r"const FAMILIES = \{([^}]*)\}", src)
    assert m, "FAMILIES not found in the node script"
    assert tuple(re.findall(r"(\w+): \"", m.group(1))) == CORRUPTIONS


# --------------------------------------------------------------------------------------------------
# OpenSSL, a second implementation
# --------------------------------------------------------------------------------------------------

def test_openssl_derives_the_keys_and_accepts_the_appendix_signatures() -> None:
    classes = _openssl_classes()
    vectors = _vectors()
    assert [v["name"] for v in vectors] == ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]
    for v in vectors:
        priv_cls, _ = classes[v["name"]]
        sk = priv_cls.from_seed_bytes(bytes.fromhex(v["seed"]))
        assert sk.public_key().public_bytes_raw().hex() == v["pub"], f"{v['name']}: OpenSSL derives another public key"
        sk.public_key().verify(bytes.fromhex(v["signature"]), bytes.fromhex(v["toBeSigned"]))
        protected, payload, signature = _parse_sign1(bytes.fromhex(v["sign1"]))
        assert payload == b"hello post quantum signatures"
        assert signature.hex() == v["signature"]
        assert protected[:1] == b"\xa2" and _int(v["alg"]) in protected, f"{v['name']}: the protected header does not name alg"
        assert _sig_structure(protected, payload).hex() == v["toBeSigned"], f"{v['name']}: Sig_structure differs"


def test_messages_the_module_writes_verify_under_openssl(tmp_path: Path) -> None:
    _require_browser_or_skip()
    classes = _openssl_classes()
    from cryptography.exceptions import InvalidSignature

    out = tmp_path / "emitted.json"
    r = _run(f"--emit={out}")
    assert r.returncode == 0, f"--emit failed:\n{r.stdout}\n{r.stderr}"
    cases = json.loads(out.read_text())
    assert [c["name"] for c in cases] == ["ML-DSA-44", "ML-DSA-65", "ML-DSA-87"]
    for c in cases:
        _, pub_cls = classes[c["name"]]
        pk = pub_cls.from_public_bytes(bytes.fromhex(c["pub"]))
        protected, payload, signature = _parse_sign1(bytes.fromhex(c["sign1"]))
        assert protected == b"\xa1\x01" + _int(c["alg"]), f"{c['name']}: protected header {protected.hex()}"
        pk.verify(signature, _sig_structure(protected, payload))
        bad = bytearray(signature)
        bad[len(bad) // 2] ^= 1
        with pytest.raises(InvalidSignature):
            pk.verify(bytes(bad), _sig_structure(protected, payload))


def test_messages_openssl_signs_verify_in_the_module(tmp_path: Path) -> None:
    _require_browser_or_skip()
    classes = _openssl_classes()
    cases = []
    for name, alg in (("ML-DSA-44", -48), ("ML-DSA-65", -49), ("ML-DSA-87", -50)):
        priv_cls, _ = classes[name]
        sk = priv_cls.from_seed_bytes(secrets.token_bytes(32))
        protected = b"\xa1\x01" + _int(alg)
        payload = f"signed by OpenSSL with {name}".encode()
        signature = sk.sign(_sig_structure(protected, payload))
        msg = _head(6, 18) + _head(4, 4) + _bstr(protected) + b"\xa0" + _bstr(payload) + _bstr(signature)
        pub = sk.public_key().public_bytes_raw().hex()
        cases.append({"label": f"{name} OpenSSL", "name": name, "alg": alg, "pub": pub, "sign1": msg.hex(), "expect": True})
        tampered = bytearray(msg)
        tampered[-5] ^= 1
        cases.append({"label": f"{name} OpenSSL tampered", "name": name, "alg": alg, "pub": pub, "sign1": bytes(tampered).hex(), "expect": False})
    path = tmp_path / "foreign.json"
    path.write_text(json.dumps(cases))
    r = _run(f"--foreign={path}")
    assert r.returncode == 0, f"the module did not agree with OpenSSL:\n{r.stdout}\n{r.stderr}"


# --------------------------------------------------------------------------------------------------
# The vectors' notice and licence record
# --------------------------------------------------------------------------------------------------

def test_the_vector_module_carries_the_notice_and_the_licence_row() -> None:
    text = VECTORS_TS.read_text(encoding="ascii")
    for phrase in (
        "This code was derived from IETF RFC 9964. Please reproduce this note if possible.",
        "Copyright (c) 2026 IETF Trust and the persons identified as authors of the code.",
        "Neither the name of Internet Society, IETF or IETF Trust",
        'THIS SOFTWARE IS PROVIDED BY THE COPYRIGHT HOLDERS AND CONTRIBUTORS "AS IS"',
        "https://www.rfc-editor.org/rfc/rfc9964.txt",
    ):
        assert phrase in text, f"the vector module lacks: {phrase}"
    assert re.search(r'sha256: "[0-9a-f]{64}"', text) and re.search(r'retrieved: "\d{4}-\d{2}-\d{2}"', text)
    licences = (REPO / "DATA_LICENSES.md").read_text(encoding="utf-8")
    row = next((line for line in licences.splitlines() if line.startswith("| RFC 9964 ")), "")
    assert "rfc9964AppendixA2.ts" in row and "Revised BSD" in row, "DATA_LICENSES.md has no row for RFC 9964's examples"
