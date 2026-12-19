"""liboqs and @noble/post-quantum agree on ML-KEM-768 (Round 86, batch 46, prerequisite for plan item P25).

The browser's ML-KEM is `@noble/post-quantum`; the full deployment's is liboqs through `oqs`. Everything that calls
itself a twin across those two tiers -- the hybrid session key, and the pairwise mask seeds P25 is about to make
hybrid -- rests on the two libraries agreeing, and nothing in this suite established that. `test_pqc.py` exercises
liboqs; `test_hybrid_combiner_binding.py` exercises liboqs; the browser's side was checked against neither.

Both implement FIPS 203, so they are expected to interoperate. Expected is not verified, which is the whole point of
the twin tests, so it is verified here, in both directions and on the path that is easy to get wrong:

  happy path          one library encapsulates to the other's encapsulation key; the other decapsulates to the same
                      32-byte shared secret. Run both ways round.
  implicit rejection  FIPS 203 section 7.3: decapsulating a DAMAGED ciphertext does not fail, it returns a secret
                      derived from the implicit-rejection value z in the decapsulation key. So both libraries must
                      return the same WRONG secret for the same damaged ciphertext -- a sharper check than the happy
                      path, because it exercises the rejection branch and the key's z, not only the lattice maths.

Encapsulation is randomised and liboqs-python exposes no derandomised form, so the two sides' ciphertexts are never
compared: what crosses the languages is a ciphertext, and what is compared is what each side decapsulates it to.
"""

from __future__ import annotations

import json
import shutil
import subprocess
from pathlib import Path

import pytest

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"

oqs = pytest.importorskip("oqs", reason="liboqs-python is required for ML-KEM")

pytestmark = pytest.mark.skipif(
    shutil.which("node") is None or not (WEB / "node_modules" / "@noble" / "post-quantum").exists(),
    reason="node and web/node_modules/@noble/post-quantum are required for the browser's side",
)

ALGORITHM = "ML-KEM-768"


def _noble(script: str) -> dict:
    """Run a snippet against the browser's own @noble/post-quantum and read its JSON back."""
    proc = subprocess.run(
        ["node", "--input-type=module", "-e",
         "import { ml_kem768 } from '@noble/post-quantum/ml-kem.js';\n"
         "const hex = (u) => Buffer.from(u).toString('hex');\n"
         "const bin = (h) => new Uint8Array(Buffer.from(h, 'hex'));\n" + script],
        capture_output=True, text=True, timeout=120, cwd=WEB, check=False,
    )
    assert proc.returncode == 0, f"node failed: {proc.stderr[-800:]}"
    return json.loads(proc.stdout.strip().splitlines()[-1])


def test_noble_encapsulates_to_a_liboqs_key() -> None:
    kem = oqs.KeyEncapsulation(ALGORITHM)
    ek = kem.generate_keypair()
    dk = kem.export_secret_key()
    out = _noble(f"const {{ cipherText, sharedSecret }} = ml_kem768.encapsulate(bin('{ek.hex()}'));"
                 "console.log(JSON.stringify({ct: hex(cipherText), ss: hex(sharedSecret)}));")
    assert len(bytes.fromhex(out["ct"])) == 1088 and len(bytes.fromhex(out["ss"])) == 32
    theirs = oqs.KeyEncapsulation(ALGORITHM, secret_key=dk).decap_secret(bytes.fromhex(out["ct"]))
    assert theirs.hex() == out["ss"], "liboqs decapsulated noble's ciphertext to a different secret"


def test_liboqs_encapsulates_to_a_noble_key() -> None:
    keys = _noble("const k = ml_kem768.keygen();"
                  "console.log(JSON.stringify({ek: hex(k.publicKey), dk: hex(k.secretKey)}));")
    ciphertext, ours = oqs.KeyEncapsulation(ALGORITHM).encap_secret(bytes.fromhex(keys["ek"]))
    out = _noble(f"const ss = ml_kem768.decapsulate(bin('{ciphertext.hex()}'), bin('{keys['dk']}'));"
                 "console.log(JSON.stringify({ss: hex(ss)}));")
    assert out["ss"] == ours.hex(), "noble decapsulated liboqs's ciphertext to a different secret"


def test_both_reject_a_damaged_ciphertext_implicitly_and_identically() -> None:
    """The rejection branch, which the happy path never reaches.

    A flipped bit must not raise on either side, must not give the right secret, and -- because the fallback is
    derived deterministically from the decapsulation key's z and the ciphertext -- must give the SAME wrong secret
    on both. A library that raised, or that returned something of its own, would fail here while passing above.
    """
    kem = oqs.KeyEncapsulation(ALGORITHM)
    ek = kem.generate_keypair()
    dk = kem.export_secret_key()
    out = _noble(f"const {{ cipherText, sharedSecret }} = ml_kem768.encapsulate(bin('{ek.hex()}'));"
                 "console.log(JSON.stringify({ct: hex(cipherText), ss: hex(sharedSecret)}));")
    damaged = bytearray(bytes.fromhex(out["ct"]))
    damaged[0] ^= 0x01
    damaged = bytes(damaged)

    theirs = oqs.KeyEncapsulation(ALGORITHM, secret_key=dk).decap_secret(damaged)
    mine = _noble(f"const ss = ml_kem768.decapsulate(bin('{damaged.hex()}'), bin('{dk.hex()}'));"
                  "console.log(JSON.stringify({ss: hex(ss)}));")
    assert theirs.hex() != out["ss"], "a damaged ciphertext still gave liboqs the original secret"
    assert mine["ss"] != out["ss"], "a damaged ciphertext still gave noble the original secret"
    assert theirs.hex() == mine["ss"], (
        "the two libraries implicitly rejected the same damaged ciphertext to different secrets: "
        f"liboqs {theirs.hex()[:16]}..., noble {mine['ss'][:16]}..."
    )
