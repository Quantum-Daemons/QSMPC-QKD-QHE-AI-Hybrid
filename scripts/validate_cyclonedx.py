#!/usr/bin/env python
"""Validate CycloneDX 1.7 JSON documents against the vendored schema, offline (Round 86). Exits 1 and prints the first errors if any file fails.

    python scripts/validate_cyclonedx.py sbom-out/*.cdx.json

FORMATS ARE CHECKED, AND A MISSING CHECKER STOPS THE RUN (2026-12-10). jsonschema checks a "format" only when that
format's checker package is installed; without one it passes every value. Before this date no format was checked. The
CycloneDX 1.7.2 examples then disagreed with this script on 4 of 90: it passed `invalid-metadata-timestamp-1.7.json`
(a malformed date-time), and failed `valid-signatures-1.7.json`, `valid-attestation-1.7.json` and
`valid-standard-1.7.json`. JSF's signature algorithm is a oneOf whose two branches, a list of names and a string of
format "uri", differ only by that format, so "ES256" matched both. With the checkers below all 90 agree. The formats
come from the vendored schemas themselves, and the run stops (exit 2) if any has no checker installed.

A FILE THAT CANNOT BE READ AS JSON IS A FAIL, NOT A CRASH (2026-12-11). Until this date a file that was not JSON
stopped the run with a traceback, and the files after it were never checked. JSON is read as UTF-8 (RFC 8259),
whatever the platform's locale; an unreadable file, text that is not UTF-8, text that is not JSON and JSON that
is not an object each print one FAIL line, and the run goes on.
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

import jsonschema
from referencing import Registry, Resource
from referencing.jsonschema import DRAFT7

SCHEMAS = Path(__file__).resolve().parents[1] / "schemas" / "cyclonedx"
SCHEMA_FILES = ("bom-1.7.schema.json", "spdx.schema.json", "jsf-0.82.schema.json", "cryptography-defs.schema.json")

#: The package that gives jsonschema its checker for each format the vendored schemas declare (requirements-core.txt,
#: and the action's own lock). None: the checker needs no package.
FORMAT_PACKAGES = {"date": None, "date-time": "rfc3339-validator", "idn-email": None,
                   "iri-reference": "rfc3987-syntax", "uri": "rfc3986-validator"}


def declared_formats() -> set[str]:
    """Every value of the "format" keyword in the vendored schemas (a property named "format" is walked into)."""
    found: set[str] = set()

    def walk(node: object) -> None:
        if isinstance(node, dict):
            for key, value in node.items():
                if key == "format" and isinstance(value, str):
                    found.add(value)
                else:
                    walk(value)
        elif isinstance(node, list):
            for item in node:
                walk(item)

    for name in SCHEMA_FILES:
        walk(json.loads((SCHEMAS / name).read_text()))
    return found


def format_checker() -> jsonschema.FormatChecker:
    declared = declared_formats()
    missing = sorted(declared - set(jsonschema.FormatChecker.checkers))
    if missing:
        needs = sorted({FORMAT_PACKAGES.get(f) or f"a checker for {f}" for f in missing})
        print(f"cannot check format(s) {', '.join(missing)}: install {', '.join(needs)} (requirements.lock)",
              file=sys.stderr)
        raise SystemExit(2)
    return jsonschema.FormatChecker(formats=sorted(declared))


def validator():
    registry = Registry()
    for name in SCHEMA_FILES:
        data = json.loads((SCHEMAS / name).read_text())
        resource = Resource.from_contents(data, default_specification=DRAFT7)
        registry = registry.with_resource(uri=data.get("$id", name), resource=resource).with_resource(uri=name, resource=resource)
    root = json.loads((SCHEMAS / "bom-1.7.schema.json").read_text())
    return jsonschema.validators.validator_for(root)(root, registry=registry, format_checker=format_checker())


def main(paths: list[str]) -> int:
    v, failed = validator(), 0
    for path in paths:
        doc, problem = None, None
        try:
            doc = json.loads(Path(path).read_bytes().decode("utf-8"))
        except OSError as e:
            problem = f"cannot be read ({e.strerror or e.__class__.__name__})"
        except UnicodeDecodeError:
            problem = "not UTF-8 text"
        except json.JSONDecodeError as e:
            problem = f"not valid JSON ({e.msg}, line {e.lineno} column {e.colno})"
        if problem is None and not isinstance(doc, dict):
            problem = f"not a JSON object (a {type(doc).__name__})"
        if problem:
            print(f"FAIL {path}: {problem}")
            failed += 1
            continue
        if doc.get("specVersion") != "1.7":
            print(f"FAIL {path}: specVersion {doc.get('specVersion')!r}, this checks 1.7")
            failed += 1
            continue
        errors = list(v.iter_errors(doc))
        print(f"{'FAIL' if errors else 'ok  '} {path}: {len(doc.get('components', []))} components")
        for e in errors[:5]:
            print(f"     {'/'.join(map(str, list(e.path)[:6]))}: {e.message[:160]}")
        failed += bool(errors)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1:]))
