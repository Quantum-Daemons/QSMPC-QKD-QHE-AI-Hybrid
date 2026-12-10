"""The free CBOM-format check action is format-only, hash-pinned, and tested in CI both ways (Round 86, 2026-12-02).

WHY THIS EXISTS. On the owner's choice of 2026-12-02 the repository offers a free GitHub Action that validates CycloneDX
1.7 JSON documents, CBOMs included, against the vendored schema in other people's CI, as a public tool whose installs
show demand. What it must be is held here: a composite action that passes its input through the environment rather than
into a shell line, installs its dependencies with every hash and at the repository's own versions, checks the format
and nothing more, and is run by CI on this repository's CBOM and on a broken copy that must fail.
"""

from __future__ import annotations

import importlib.util
import json
import re
from pathlib import Path

import jsonschema
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
ACTION = REPO / "actions" / "cbom-check"


def test_the_action_is_composite_and_keeps_its_input_out_of_the_shell_line() -> None:
    spec = yaml.safe_load((ACTION / "action.yml").read_text(encoding="utf-8"))
    assert spec["runs"]["using"] == "composite"
    assert set(spec["inputs"]) == {"files"}
    for step in spec["runs"]["steps"]:
        assert "${{" not in step.get("run", ""), f"an expression is interpolated into a shell line: {step['name']}"
    check = spec["runs"]["steps"][-1]
    assert check["env"]["CBOM_FILES"] == "${{ inputs.files }}"
    assert '"$GITHUB_ACTION_PATH/../../scripts/validate_cyclonedx.py"' in check["run"]


def test_its_dependencies_are_hash_pinned_at_the_repository_s_versions() -> None:
    spec = (ACTION / "action.yml").read_text(encoding="utf-8")
    assert "--require-hashes --no-deps" in spec and "venv" in spec
    pins = dict(re.findall(r"^([a-z0-9-]+)==(\S+) \\$", (ACTION / "requirements.lock").read_text(), re.M))
    assert set(pins) == {"attrs", "jsonschema", "jsonschema-specifications", "referencing", "rpds-py",
                         "typing-extensions", "rfc3339-validator", "rfc3986-validator", "rfc3987-syntax", "lark", "six"}
    repo_lock = (REPO / "requirements.lock").read_text(encoding="utf-8")
    for name, version in pins.items():
        assert re.search(rf"^{re.escape(name)}=={re.escape(version)} \\$", repo_lock, re.M), (name, version)
    blocks = re.split(r"^(?=[a-z0-9-]+==)", (ACTION / "requirements.lock").read_text(), flags=re.M)[1:]
    assert all("--hash=sha256:" in b for b in blocks)
    assert "-L requirements.txt:actions/cbom-check/requirements.lock" in (REPO / "scripts" / "scan_lockfiles.sh").read_text()


def test_it_says_it_checks_the_format_only() -> None:
    readme = " ".join((ACTION / "README.md").read_text(encoding="utf-8").split())
    for phrase in ("The format only", "does not judge the cryptography", "sends nothing anywhere",
                   "not that the product is quantum-safe or compliant with anything"):
        assert phrase in readme, phrase
    assert "@main" not in readme, "the example must pin a release or a commit, not a branch"


def test_ci_runs_it_on_the_cbom_and_on_a_broken_copy() -> None:
    ci = yaml.safe_load((REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8"))
    steps = ci["jobs"]["cbom-check-action"]["steps"]
    uses = [s for s in steps if s.get("uses") == "./actions/cbom-check"]
    assert len(uses) == 4 and uses[0]["with"]["files"] == "web/public/cbom/qsh.cdx.json"
    for must_fail in ("broken", "timestamp"):
        step = next(s for s in uses if s.get("id") == must_fail)
        assert step.get("continue-on-error") is True
        assert any(f"steps.{must_fail}.outcome" in str(s.get("env", {})) and "failure" in s.get("run", "")
                   for s in steps), must_fail
    signed = next(s for s in uses if "signed" in s["with"]["files"])
    assert "continue-on-error" not in signed, "a JSF signature must pass the action"


def _validator_module():
    spec = importlib.util.spec_from_file_location("validate_cyclonedx", REPO / "scripts" / "validate_cyclonedx.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _cbom() -> dict:
    return json.loads((REPO / "web" / "public" / "cbom" / "qsh.cdx.json").read_text(encoding="utf-8"))


def test_it_checks_every_format_the_schema_declares() -> None:
    """2026-12-10: no format was checked, so a malformed date-time passed and every JSF signature failed.

    The CycloneDX 1.7.2 examples disagreed with the script on 4 of 90 (valid-signatures, valid-attestation and
    valid-standard failed; invalid-metadata-timestamp passed); with the checkers all 90 agree. These two documents hold
    the same two cases on this repository's own CBOM.
    """
    vc = _validator_module()
    assert vc.declared_formats() == set(vc.FORMAT_PACKAGES)
    v = vc.validator()
    assert not list(v.iter_errors(_cbom()))
    signed = _cbom()
    signed["components"][0]["signature"] = {"algorithm": "ES256", "value": "c2lnbmF0dXJl"}
    assert not list(v.iter_errors(signed)), "a JSF signature naming a registered algorithm must validate"
    bad_time = _cbom()
    bad_time["metadata"]["timestamp"] = "2026-13-45T99:99:99Z"
    assert any(e.validator == "format" for e in v.iter_errors(bad_time)), "a malformed date-time must fail"


def test_it_stops_when_a_format_has_no_checker(monkeypatch) -> None:
    vc = _validator_module()
    checkers = dict(jsonschema.FormatChecker.checkers)
    del checkers["date-time"]
    monkeypatch.setattr(jsonschema.FormatChecker, "checkers", checkers)
    with pytest.raises(SystemExit) as stop:
        vc.validator()
    assert stop.value.code == 2


def test_ci_installs_the_format_checkers_at_the_action_s_versions() -> None:
    ci = (REPO / ".github" / "workflows" / "ci.yml").read_text(encoding="utf-8")
    action_pins = dict(re.findall(r"^([a-z0-9-]+)==(\S+) \\$", (ACTION / "requirements.lock").read_text(), re.M))
    for name in ("rfc3339-validator", "rfc3986-validator", "rfc3987-syntax", "lark", "jsonschema"):
        assert f'"{name}=={action_pins[name]}"' in ci, name
