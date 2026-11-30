#!/usr/bin/env python
"""Write the CycloneDX 1.7 cryptography bill of materials from `qsh.crypto_inventory` (Round 86).

The output is deterministic (no timestamp; the serial number is derived from the content), so `tests/test_r86_cbom.py` can require the file to be what this writes.

    .venv/bin/python scripts/generate_cbom.py
"""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

OUTPUT = REPO / "web" / "public" / "cbom" / "qsh.cdx.json"
NOTE = ("Generated from this repository's own list of the cryptography its code calls (src/qsh/crypto_inventory.py), each entry checked against the source. Not the output of a scanner; "
        "library internals are not listed, and nothing here is FIPS 140-3 validated.")
# Facts already public in the repository, on the owner's choices of 2026-11-30: the organisation that publishes it, its
# licence, its package URL (without a version: the file describes the source tree it was generated from, not a tag),
# where to report a vulnerability, and the generator itself. "pre-build" is CycloneDX 1.7's phase for a BOM from source
# files before any build, which is how this one is made.
ORGANISATION = {"name": "Quantum-Daemons", "url": ["https://github.com/Quantum-Daemons"]}
REPOSITORY = "https://github.com/Quantum-Daemons/QSMPC-QKD-QHE-AI-Hybrid"
PURL = "pkg:github/quantum-daemons/qsmpc-qkd-qhe-ai-hybrid"


def _component(a) -> dict:
    # certificationLevel "none": no implementation this repository calls is FIPS 140 or Common Criteria certified here.
    alg: dict = {"primitive": a.primitive, "executionEnvironment": "software-plain-ram", "implementationPlatform": "generic", "certificationLevel": ["none"],
                 "cryptoFunctions": list(a.functions)}
    if a.family:
        alg["algorithmFamily"] = a.family
    if a.parameter_set:
        alg["parameterSetIdentifier"] = a.parameter_set
    if a.mode:
        alg["mode"] = a.mode
    if a.curve:
        alg["ellipticCurve"] = a.curve
    if a.nist_quantum_level is not None:
        alg["nistQuantumSecurityLevel"] = a.nist_quantum_level
    if a.classical_bits is not None:
        alg["classicalSecurityLevel"] = a.classical_bits
    crypto: dict = {"assetType": "algorithm", "algorithmProperties": alg}
    if a.oid:
        crypto["oid"] = a.oid
    return {
        "type": "cryptographic-asset",
        "bom-ref": f"crypto/{a.ref}",
        "name": a.name,
        "description": a.role,
        "cryptoProperties": crypto,
        "properties": [{"name": "qsh:standard", "value": a.standard}, {"name": "qsh:scope", "value": ", ".join(a.scope)}],
        "evidence": {"occurrences": [{"location": path} for path in dict.fromkeys(p for p, _ in a.evidence)]},
    }


def build() -> dict:
    import qsh
    from qsh.crypto_inventory import ASSETS

    components = [_component(a) for a in ASSETS]
    root = "qsh"
    body = {
        "bomFormat": "CycloneDX",
        "specVersion": "1.7",
        "version": 1,
        "metadata": {
            "lifecycles": [{"phase": "pre-build"}],
            "tools": {"components": [{"type": "application", "name": "scripts/generate_cbom.py", "version": qsh.__version__}]},
            "manufacturer": ORGANISATION,
            "component": {"type": "application", "bom-ref": root, "supplier": ORGANISATION, "name": "qsh", "version": qsh.__version__,
                          "licenses": [{"license": {"id": "Apache-2.0"}}], "purl": PURL,
                          "externalReferences": [{"type": "security-contact", "url": f"{REPOSITORY}/blob/main/SECURITY.md"}]},
            "properties": [{"name": "qsh:scope", "value": NOTE}],
        },
        "components": components,
        # The application uses every asset; an asset that combines others (the hybrid combiner) depends on them. An asset with no entry of its own has
        # unknown dependencies, as CycloneDX reads a missing one, because library internals are not listed.
        "dependencies": [{"ref": root, "dependsOn": [c["bom-ref"] for c in components]}]
        + [{"ref": f"crypto/{a.ref}", "dependsOn": [f"crypto/{d}" for d in a.depends_on]} for a in ASSETS if a.depends_on],
    }
    serial = uuid.uuid5(uuid.NAMESPACE_URL, "qsh-cbom:" + json.dumps(body, sort_keys=True))
    return {"bomFormat": body["bomFormat"], "specVersion": body["specVersion"], "serialNumber": f"urn:uuid:{serial}", **{k: v for k, v in body.items() if k not in ("bomFormat", "specVersion")}}


def main() -> int:
    OUTPUT.parent.mkdir(parents=True, exist_ok=True)
    OUTPUT.write_text(json.dumps(build(), indent=1) + "\n")
    print(f"wrote {OUTPUT.relative_to(REPO)}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
