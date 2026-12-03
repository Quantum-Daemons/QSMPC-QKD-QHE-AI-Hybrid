"""The C2PA tool's manifest store: built and validated by the browser modules, then read again here with other code.

WHY THIS EXISTS (Round 86, batch 24, AI5; the owner's choice of 2026-12-02)

`web/src/lib/c2pa/manifest.ts` writes a C2PA 2.5 manifest store (JUMBF, `web/src/lib/c2pa/jumbf.ts`) with
c2pa.actions.v2, c2pa.hash.data, c2pa.claim.v2 and an ML-DSA-65 claim signature, and validates one with section 15's
status codes. `web/scripts/check_c2pa_manifest.mjs` runs both through the real modules, including each failure and its
code. A module that reads only what it wrote could agree with itself and still be wrong, so this file reads the store
it emits with its own few lines of JUMBF and CBOR and checks the cryptography with OpenSSL (cryptography 51.0.0):

1. the node check exits 0 and prints its OK line;
2. the store's boxes carry C2PA 2.5 Table 2's type UUIDs and labels, the Requestable and Label Present toggles, in the
   order section 11.5 gives;
3. each hashed URI in the claim is SHA-256 over the box's description and content boxes without its header (section
   9.4.2.3), and the data hash is SHA-256 of the asset;
4. the claim signature is a COSE_Sign1_Tagged with alg -49 and the x5chain in the protected bucket, a nil payload and
   an empty unprotected map, and OpenSSL accepts it over the Sig_structure built here from the claim's bytes;
5. the certificate in the x5chain loads in OpenSSL, is self-issued, and names c2pa-kp-claimSigning.

WHAT IS NOT ASSERTED

That another C2PA implementation accepts the store: that needs a C2PA validator, which this repository does not yet
run. Until one does, the page says so.
"""

from __future__ import annotations

import hashlib
import json
import os
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
SCRIPT = WEB / "scripts" / "check_c2pa_manifest.mjs"

TYPES = {
    "c2pa": "63327061-0011-0010-8000-00AA00389B71",
    "c2ma": "63326D61-0011-0010-8000-00AA00389B71",
    "c2as": "63326173-0011-0010-8000-00AA00389B71",
    "c2cl": "6332636C-0011-0010-8000-00AA00389B71",
    "c2cs": "63326373-0011-0010-8000-00AA00389B71",
    "cbor": "63626F72-0011-0010-8000-00AA00389B71",
}
CLAIM_SIGNING = "1.3.6.1.4.1.62558.2.1"


def _require_browser_or_skip() -> None:
    missing = [n for n, ok in (("web/node_modules/.bin/esbuild", ESBUILD.exists()), ("node", shutil.which("node") is not None)) if not ok]
    if not missing:
        return
    msg = f"{' and '.join(missing)} absent, so the C2PA tool's manifest store cannot be built. Run `npm ci` in web/. This is a SKIP, not a pass."
    if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
        pytest.fail(msg + " QSH_REQUIRE_BROWSER_GATES=1 is set, so this is a FAILURE.")
    pytest.skip(msg)


# ---- A few lines of JUMBF and CBOR, written here -----------------------------------------------------------------------

def _boxes(b: bytes) -> list[tuple[str, bytes, bytes]]:
    out, at = [], 0
    while at < len(b):
        n = int.from_bytes(b[at:at + 4], "big")
        assert 8 <= n <= len(b) - at, f"bad box length {n} at {at}"
        out.append((b[at + 4:at + 8].decode("ascii"), b[at:at + n], b[at + 8:at + n]))
        at += n
    return out


def _superbox(raw: bytes) -> dict:
    [(t, _, payload)] = _boxes(raw)
    assert t == "jumb"
    inner = _boxes(payload)
    assert inner[0][0] == "jumd"
    d = inner[0][2]
    h = d[:16].hex().upper()
    end = d.index(0, 17)
    return {
        "type": f"{h[:8]}-{h[8:12]}-{h[12:16]}-{h[16:20]}-{h[20:]}",
        "toggles": d[16],
        "label": d[17:end].decode("utf-8"),
        "hashed": payload,
        "children": [_superbox(r) for (bt, r, _) in inner[1:] if bt == "jumb"],
        "cbor": [p for (bt, _, p) in inner[1:] if bt == "cbor"],
    }


def _cbor(b: bytes, at: int = 0):
    """Decode one CBOR item (the subset the store uses) and return (value, next offset)."""
    ib = b[at]
    major, ai = ib >> 5, ib & 0x1F
    at += 1
    if ai < 24:
        arg = ai
    else:
        size = {24: 1, 25: 2, 26: 4, 27: 8}[ai]
        arg = int.from_bytes(b[at:at + size], "big")
        at += size
    if major == 0:
        return arg, at
    if major == 1:
        return -1 - arg, at
    if major in (2, 3):
        v = b[at:at + arg]
        return (v if major == 2 else v.decode("utf-8")), at + arg
    if major == 4:
        items = []
        for _ in range(arg):
            item, at = _cbor(b, at)
            items.append(item)
        return items, at
    if major == 5:
        out = {}
        for _ in range(arg):
            k, at = _cbor(b, at)
            v, at = _cbor(b, at)
            out[k] = v
        return out, at
    if major == 6:
        v, at = _cbor(b, at)
        return ("tag", arg, v), at
    return {20: False, 21: True, 22: None}[ai], at


def _one(b: bytes):
    v, end = _cbor(b)
    assert end == len(b), "bytes after the item"
    return v


def _head(major: int, arg: int) -> bytes:
    if arg < 24:
        return bytes([major << 5 | arg])
    for ai, size in ((24, 1), (25, 2), (26, 4), (27, 8)):
        if arg < 1 << (8 * size):
            return bytes([major << 5 | ai]) + arg.to_bytes(size, "big")
    raise ValueError(arg)


def _sig_structure(protected: bytes, payload: bytes) -> bytes:
    bstr = lambda x: _head(2, len(x)) + x  # noqa: E731
    return _head(4, 4) + _head(3, 10) + b"Signature1" + bstr(protected) + bstr(b"") + bstr(payload)


@pytest.fixture(scope="module")
def emitted(tmp_path_factory) -> dict:
    _require_browser_or_skip()
    folder = tmp_path_factory.mktemp("c2pa")
    out = folder / "store.json"
    from PIL import Image

    Image.new("RGB", (12, 12), (40, 120, 200)).save(folder / "in.jpg", quality=85)
    r = subprocess.run(["node", str(SCRIPT), f"--emit={out}", f"--jpeg={folder / 'in.jpg'}"], cwd=WEB, capture_output=True, text=True, timeout=600)
    assert r.returncode == 0, f"check_c2pa_manifest.mjs failed:\n{r.stdout}\n{r.stderr}"
    assert "check:c2pa-manifest OK" in r.stdout, r.stdout
    assert int(r.stdout.split("OK: ")[1].split(" ")[0]) >= 38, "the JPEG checks did not run"
    d = json.loads(out.read_text())
    return {k: bytes.fromhex(v) for k, v in d.items()}


def test_the_node_check_passes(emitted: dict) -> None:
    assert emitted["store"] and emitted["asset"]


def test_the_boxes_are_those_of_table_2(emitted: dict) -> None:
    store = _superbox(emitted["store"])
    assert (store["type"], store["label"]) == (TYPES["c2pa"], "c2pa")
    [manifest] = store["children"]
    assert manifest["type"] == TYPES["c2ma"] and manifest["label"].startswith("urn:c2pa:")
    assert [(c["type"], c["label"]) for c in manifest["children"]] == [
        (TYPES["c2as"], "c2pa.assertions"), (TYPES["c2cl"], "c2pa.claim.v2"), (TYPES["c2cs"], "c2pa.signature")]
    assertions = manifest["children"][0]["children"]
    assert [(a["type"], a["label"]) for a in assertions] == [(TYPES["cbor"], "c2pa.actions.v2"), (TYPES["cbor"], "c2pa.hash.data")]
    for b in [store, manifest, *manifest["children"], *assertions]:
        assert b["toggles"] & 0x03 == 0x03, f"{b['label']}: Requestable and Label Present must be set"


def test_the_hashed_uris_and_the_data_hash(emitted: dict) -> None:
    manifest = _superbox(emitted["store"])["children"][0]
    store_of_assertions, claim_box, _ = manifest["children"]
    claim = _one(claim_box["cbor"][0])
    by_label = {a["label"]: a for a in store_of_assertions["children"]}
    urls = []
    for ref in claim["created_assertions"]:
        label = ref["url"].split("/")[-1]
        urls.append(ref["url"])
        assert hashlib.sha256(by_label[label]["hashed"]).digest() == ref["hash"], f"{label}: the hashed URI does not match"
    assert urls == ["self#jumbf=c2pa.assertions/c2pa.actions.v2", "self#jumbf=c2pa.assertions/c2pa.hash.data"]
    data_hash = _one(by_label["c2pa.hash.data"]["cbor"][0])
    assert data_hash["alg"] == "sha256" and data_hash["hash"] == hashlib.sha256(emitted["asset"]).digest()
    actions = _one(by_label["c2pa.actions.v2"]["cbor"][0])
    assert actions["actions"][0]["action"] == "c2pa.created" and actions["allActionsIncluded"] is False


def test_openssl_accepts_the_claim_signature_and_the_certificate(emitted: dict) -> None:
    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")
    from cryptography import x509

    manifest = _superbox(emitted["store"])["children"][0]
    _, claim_box, sig_box = manifest["children"]
    claim_bytes = claim_box["cbor"][0]
    tag, number, (protected, unprotected, payload, signature) = _one(sig_box["cbor"][0])
    assert (tag, number) == ("tag", 18) and unprotected == {} and payload is None
    header = _one(protected)
    assert header[1] == -49 and isinstance(header[33], bytes), "alg -49 and the x5chain in the protected bucket"
    assert header[33] == emitted["certificate"]
    cert = x509.load_der_x509_certificate(header[33])
    cert.verify_directly_issued_by(cert)
    eku = cert.extensions.get_extension_for_class(x509.ExtendedKeyUsage).value
    assert CLAIM_SIGNING in [o.dotted_string for o in eku]
    cert.public_key().verify(signature, _sig_structure(protected, claim_bytes))


def test_the_png_carries_the_store_in_cabx_before_idat(emitted: dict) -> None:
    """Appendix A.3.2 and section 16.3.1.4, read here: chunk order and CRCs with zlib, the exclusion is the chunk, the
    PNG without it is the original, Pillow decodes both to the same pixels, and OpenSSL accepts the store's signature."""
    import io
    import zlib

    from PIL import Image

    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.mldsa")
    from cryptography import x509

    out, original = emitted["png"], emitted["pngOriginal"]
    assert out[:8] == b"\x89PNG\r\n\x1a\n"
    chunks, at = [], 8
    while at < len(out):
        n = int.from_bytes(out[at:at + 4], "big")
        ctype, data = out[at + 4:at + 8], out[at + 8:at + 8 + n]
        assert int.from_bytes(out[at + 8 + n:at + 12 + n], "big") == zlib.crc32(ctype + data), f"{ctype!r}: CRC"
        chunks.append((ctype.decode(), at, 12 + n, data))
        at += 12 + n
    assert [c[0] for c in chunks] == ["IHDR", "caBX", "IDAT", "IEND"]
    _, start, size, store_bytes = chunks[1]
    assert out[:start] + out[start + size:] == original, "without caBX the PNG is not the original"
    with Image.open(io.BytesIO(out)) as a, Image.open(io.BytesIO(original)) as b:
        assert a.size == b.size == (2, 2) and a.convert("RGBA").tobytes() == b.convert("RGBA").tobytes()
    manifest = _superbox(store_bytes)["children"][0]
    assertions, claim_box, sig_box = manifest["children"]
    data_hash = _one({a["label"]: a for a in assertions["children"]}["c2pa.hash.data"]["cbor"][0])
    assert data_hash["exclusions"] == [{"start": start, "length": size}]
    assert data_hash["hash"] == hashlib.sha256(original).digest()
    _, _, (protected, _, _, signature) = _one(sig_box["cbor"][0])
    cert = x509.load_der_x509_certificate(_one(protected)[33])
    cert.public_key().verify(signature, _sig_structure(protected, claim_box["cbor"][0]))


def test_the_card_claims_no_conformance_no_compliance_and_no_trust() -> None:
    """The plan's lines for AI5: not C2PA conformance, not a law's compliance, not "trusted", no signer identity."""
    card = (WEB / "src" / "components" / "C2paTool.tsx").read_text(encoding="utf-8")
    page = (WEB / "src" / "pages" / "Validations.tsx").read_text(encoding="utf-8")
    assert "<C2paTool />" in page and 'from "../components/C2paTool"' in page
    for must in ("not a statement of conformance to C2PA", "nor of compliance with any law", "not trusted",
                 "cannot check the claim signature (algorithm.unsupported)", "c2patool 0.29.0", "names no person or organisation",
                 "the file is not uploaded"):
        assert must in " ".join(card.split()), f"the card no longer says: {must}"
    low = card.lower()
    for never in ("c2pa compliant", "c2pa-compliant", "conforms to c2pa", "c2pa certified", "article 50", "eu ai act",
                  "is trusted", "verified signer", "post-quantum provenance end to end", "c2patool accepts the ml-dsa",
                  "other validators accept"):
        assert never not in low, f"the card says {never!r}"
