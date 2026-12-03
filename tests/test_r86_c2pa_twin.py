"""The C2PA tool's classical twin: the same manifest store with an Ed25519 claim signature, for an outside validator.

WHY THIS EXISTS (Round 86, batch 24, AI5; the owner's choice of 2026-12-02)

The tool signs claims with ML-DSA-65, which C2PA 2.5 allows but which the C2PA SDKs may not read yet, so an outside
validator cannot by itself show that the tool's JUMBF boxes, claim, assertions, hashed URIs, data hash and PNG
embedding are right. `web/scripts/c2pa_twin.mjs` builds the same store with the same modules twice, once with
ML-DSA-65 and once with Ed25519 (C2PA 2.5 section 12.3.1 lists both), as a PNG with a caBX chunk and as a text file
with a sidecar. This file runs it and reads the Ed25519 twin back with code that is not the module's: the store with
the few lines of JUMBF and CBOR in tests/test_r86_c2pa_manifest.py, the certificate and the claim signature with
OpenSSL (cryptography 51.0.0), the PNGs with Pillow. Ed25519 appears only in the gate; the page signs with ML-DSA.

c2patool, the C2PA SDK's own command-line tool, reads both twins as well: tests/test_r86_c2pa_c2patool.py.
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
FILES = ("twin-ed25519.png", "twin-ed25519.txt", "twin-ed25519.c2pa", "twin-mldsa65.png", "twin-mldsa65.txt", "twin-mldsa65.c2pa",
         "twin-ed25519.jpg", "twin-mldsa65.jpg", "twin-mldsa65-two-segments.jpg", "twin-ed25519-embedded.txt", "twin-mldsa65-embedded.txt")


def _text_wrapper(data: bytes) -> tuple[int, int, bytes, bytes]:
    """Appendix A.8, read here: (start, length) of U+FEFF and the variation-selector run in UTF-8 bytes, the wrapper's
    bytes, and the store."""
    text = data.decode("utf-8")
    i = text.index("\ufeff")
    vals = []
    for ch in text[i + 1:]:
        cp = ord(ch)
        if 0xFE00 <= cp <= 0xFE0F:
            vals.append(cp - 0xFE00)
        elif 0xE0100 <= cp <= 0xE01EF:
            vals.append(cp - 0xE0100 + 16)
        else:
            break
    raw = bytes(vals)
    start = len(text[:i].encode("utf-8"))
    length = len(("\ufeff" + text[i + 1:i + 1 + len(vals)]).encode("utf-8"))
    assert raw[:8] == b"C2PATXT\x00" and raw[8] == 1, "magic and version"
    m = int.from_bytes(raw[9:13], "big")
    return start, length, raw, raw[13:13 + m]


def _require_browser_or_skip() -> None:
    missing = [n for n, ok in (("web/node_modules/.bin/esbuild", ESBUILD.exists()), ("node", shutil.which("node") is not None)) if not ok]
    if not missing:
        return
    msg = f"{' and '.join(missing)} absent, so the C2PA twin cannot be built. Run `npm ci` in web/. This is a SKIP, not a pass."
    if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
        pytest.fail(msg + " QSH_REQUIRE_BROWSER_GATES=1 is set, so this is a FAILURE.")
    pytest.skip(msg)


def _jpeg_in(path: Path) -> None:
    """A 16 x 16 JPEG written by Pillow, for the twin to embed a store in."""
    from PIL import Image

    im = Image.new("RGB", (16, 16))
    px = im.load()
    for x in range(16):
        for y in range(16):
            px[x, y] = (x * 16, y * 16, 100)
    im.save(path, quality=90)


@pytest.fixture(scope="module")
def twin(tmp_path_factory) -> Path:
    _require_browser_or_skip()
    out = tmp_path_factory.mktemp("c2pa-twin")
    _jpeg_in(out / "in.jpg")
    r = subprocess.run(["node", str(SCRIPT), str(out), f"--jpeg={out / 'in.jpg'}"], cwd=WEB, capture_output=True, text=True, timeout=600)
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


def _app11(jpeg: bytes) -> list[tuple[int, int, bytes]]:
    """(offset, size, contents) of each APP11 segment before SOS, read here."""
    assert jpeg[:2] == b"\xff\xd8"
    out, at = [], 2
    while at < len(jpeg) and jpeg[at + 1] not in (0xDA, 0xD9):
        n = int.from_bytes(jpeg[at + 2:at + 4], "big")
        if jpeg[at + 1] == 0xEB:
            out.append((at, 2 + n, jpeg[at + 4:at + 2 + n]))
        at += 2 + n
    return out


@pytest.mark.parametrize("name", ["twin-ed25519.jpg", "twin-mldsa65.jpg", "twin-mldsa65-two-segments.jpg"])
def test_the_jpegs_carry_the_store_in_contiguous_app11_segments(twin: Path, name: str) -> None:
    """Appendix A.3.1 and section 16.3.1.3, read here: "JP", one Box Instance Number, Z from 1, the c2pa box type at
    offset 24 of the first segment, LBox and TBox repeated in the others, one contiguous excluded range, and Pillow
    decoding the image the same as the JPEG it came from."""
    import hashlib

    from PIL import Image

    out, original = (twin / name).read_bytes(), (twin / "in.jpg").read_bytes()
    segs = _app11(out)
    assert segs and all(c[:2] == b"JP" and c[2:4] == segs[0][2][2:4] for _, _, c in segs)
    assert [int.from_bytes(c[4:8], "big") for _, _, c in segs] == list(range(1, len(segs) + 1))
    assert segs[0][2][24:28] == b"c2pa"
    store = segs[0][2][8:] + b"".join(c[16:] for _, _, c in segs[1:])
    assert all(c[8:16] == store[:8] for _, _, c in segs[1:]), "LBox and TBox repeated in each continuation"
    assert int.from_bytes(store[:4], "big") == len(store)
    start, end = segs[0][0], segs[-1][0] + segs[-1][1]
    assert all(segs[i][0] + segs[i][1] == segs[i + 1][0] for i in range(len(segs) - 1)), "contiguous"
    assert out[:start] + out[end:] == original
    data_hash = _one({a["label"]: a for a in _superbox(store)["children"][-1]["children"][0]["children"]}["c2pa.hash.data"]["cbor"][0])
    assert data_hash["exclusions"] == [{"start": start, "length": end - start}] and data_hash["hash"] == hashlib.sha256(original).digest()
    with Image.open(io.BytesIO(out)) as a, Image.open(io.BytesIO(original)) as b:
        assert a.size == b.size and a.convert("RGB").tobytes() == b.convert("RGB").tobytes()
    if name.endswith("two-segments.jpg"):
        assert len(segs) == 2


@pytest.mark.parametrize("name", ["twin-ed25519-embedded.txt", "twin-mldsa65-embedded.txt"])
def test_the_texts_carry_the_store_as_a_deterministic_wrapper(twin: Path, name: str) -> None:
    """Appendix A.8 read here: the wrapper at the end, its UTF-8 length 3 + (13 + M) x 4 + 6, the padding zeros then
    0x10s, the exclusion its range, and the hash over the rest normalised to NFC with Python's unicodedata."""
    import hashlib
    import unicodedata

    data = (twin / name).read_bytes()
    start, length, raw, store = _text_wrapper(data)
    assert start + length == len(data), "the wrapper is at the end"
    assert length == 3 + (13 + len(store)) * 4 + 6, "A.8.5's deterministic length"
    pad = raw[13 + len(store):]
    zeros = len(pad) - len(pad.lstrip(b"\x00"))
    assert pad == b"\x00" * zeros + b"\x10" * (len(pad) - zeros) and len(pad) - zeros < 3, "padding: zeros, then G mod 3 bytes of 0x10"
    manifest = _superbox(store)["children"][-1]
    data_hash = _one({a["label"]: a for a in manifest["children"][0]["children"]}["c2pa.hash.data"]["cbor"][0])
    assert data_hash["exclusions"] == [{"start": start, "length": length}]
    rest = unicodedata.normalize("NFC", (data[:start] + data[start + length:]).decode("utf-8")).encode("utf-8")
    assert data_hash["hash"] == hashlib.sha256(rest).digest()


@pytest.mark.parametrize("name", ["twin-ed25519.c2pa", "twin-ed25519.png", "twin-ed25519.jpg", "twin-ed25519-embedded.txt"])
def test_openssl_accepts_the_ed25519_twin(twin: Path, name: str) -> None:
    pytest.importorskip("cryptography.hazmat.primitives.asymmetric.ed25519")
    from cryptography import x509

    data = (twin / name).read_bytes()
    if name.endswith("-embedded.txt"):
        data = _text_wrapper(data)[3]
    elif name.endswith(".jpg"):
        segs = _app11(data)
        data = segs[0][2][8:] + b"".join(c[16:] for _, _, c in segs[1:])
    elif name.endswith(".png"):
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
