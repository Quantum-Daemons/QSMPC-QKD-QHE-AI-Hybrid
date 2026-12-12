"""The free CBOM-format check action is format-only, hash-pinned, and tested in CI both ways (Round 86, 2026-12-02).

WHY THIS EXISTS. On the owner's choice of 2026-12-02 the repository offers a free GitHub Action that validates CycloneDX
1.7 JSON documents, CBOMs included, against the vendored schema in other people's CI, as a public tool whose installs
show demand. What it must be is held here: a composite action that passes its input through the environment rather than
into a shell line, installs its dependencies with every hash and at the repository's own versions, checks the format
and nothing more, and is run by CI on this repository's CBOM and on a broken copy that must fail.

2026-12-11 (Round 86, batch 43; the owner's choice of 2026-12-10, S1): two of the promises the README makes
are now tested, not only stated. It sends nothing anywhere: every socket, URL or HTTP call raises while it
validates, and where unprivileged network namespaces exist it runs in one with no network at all. It
advises nothing: its output, on a valid CBOM and on every kind of error the schema reports, names no
migration, priority, deadline, replacement or advice.
"""

from __future__ import annotations

import importlib.util
import json
import re
import shutil
import subprocess
import sys
import textwrap
from pathlib import Path

import jsonschema
import pytest
import yaml

REPO = Path(__file__).resolve().parents[1]
ACTION = REPO / "actions" / "cbom-check"


def test_the_action_is_composite_and_keeps_its_input_out_of_the_shell_line() -> None:
    spec = yaml.safe_load((ACTION / "action.yml").read_text(encoding="utf-8"))
    assert spec["runs"]["using"] == "composite"
    assert set(spec["inputs"]) == {"files", "mode"}
    assert spec["inputs"]["mode"]["default"] == "format", "the default must stay the format check alone"
    for step in spec["runs"]["steps"]:
        assert "${{" not in step.get("run", ""), f"an expression is interpolated into a shell line: {step['name']}"
    steps = {step["name"]: step for step in spec["runs"]["steps"]}
    check = steps["Validate each file against the CycloneDX 1.7 schema"]
    assert check["env"]["CBOM_FILES"] == "${{ inputs.files }}" and "if" not in check
    assert '"$GITHUB_ACTION_PATH/../../scripts/validate_cyclonedx.py"' in check["run"]
    mode = spec["runs"]["steps"][0]
    assert mode["name"] == "Check the mode" and mode["env"]["CBOM_MODE"] == "${{ inputs.mode }}"
    assert "format|japan-rows) ;;" in mode["run"] and "exit 1" in mode["run"]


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
    assert len(uses) == 6 and uses[0]["with"]["files"] == "web/public/cbom/qsh.cdx.json"
    assert "mode" not in uses[0]["with"], "the first run is the default mode"
    assert any(u["with"].get("mode") == "japan-rows" and "continue-on-error" not in u for u in uses)
    for must_fail in ("broken", "timestamp", "badmode"):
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


# What the action must never say: a migration, a priority, a deadline, a replacement or advice (S1, gate 2).
ADVICE = re.compile(r"(?i)\b(recommend\w*|migrat\w*|priorit\w*|upgrad\w*|replac\w*|insecure|vulnerab\w*|advice|"
                    r"advis\w*|quantum[- ]safe|deadline\w*|deprecat\w*)\b")
SCRIPT = REPO / "scripts" / "validate_cyclonedx.py"


def _broken_documents(tmp_path: Path) -> list[Path]:
    """One file per kind of error the schema reports, each on this repository's own CBOM."""
    def write(name: str, change) -> Path:
        doc = _cbom()
        change(doc)
        out = tmp_path / f"{name}.cdx.json"
        out.write_text(json.dumps(doc), encoding="utf-8")
        return out

    files = [
        write("format", lambda d: d["metadata"].__setitem__("timestamp", "yesterday")),
        write("enum", lambda d: d["components"][0].__setitem__("type", "not-a-type")),
        write("pattern", lambda d: d.__setitem__("serialNumber", "urn:uuid:not-a-uuid")),
        write("required", lambda d: d.pop("bomFormat")),
        write("unknown-property", lambda d: d.__setitem__("notAField", True)),
        write("version", lambda d: d.__setitem__("specVersion", "1.6")),
    ]
    not_json = tmp_path / "not-json.cdx.json"
    not_json.write_text("{ this is not JSON", encoding="utf-8")
    not_utf8 = tmp_path / "not-utf8.cdx.json"
    not_utf8.write_bytes(b"\xff\xfe{}")
    array = tmp_path / "array.cdx.json"
    array.write_text("[]", encoding="utf-8")
    return [*files, not_json, not_utf8, array, tmp_path / "missing.cdx.json"]


def _cbom_path() -> Path:
    return REPO / "web" / "public" / "cbom" / "qsh.cdx.json"


def test_its_output_names_no_migration_priority_or_advice(tmp_path) -> None:
    broken = _broken_documents(tmp_path)
    run = subprocess.run([sys.executable, str(SCRIPT), str(_cbom_path()), *map(str, broken)],
                         capture_output=True, text=True, timeout=300)
    out = run.stdout + run.stderr
    assert run.returncode == 1, out
    assert "Traceback" not in out, "a file that is not a CycloneDX document must be a FAIL line, not a crash"
    assert out.count("FAIL") == len(broken) and "ok" in out, out
    assert not ADVICE.findall(out), ADVICE.findall(out)


def test_it_sends_nothing_while_it_validates(tmp_path) -> None:
    """Every socket, URL request or HTTP connection raises inside the run (a Python audit hook, set before the script)."""
    broken = _broken_documents(tmp_path)[0]
    code = textwrap.dedent("""
        import runpy, sys
        def hook(event, args):
            if event.startswith("socket.") or event in ("urllib.Request", "http.client.connect", "http.client.send"):
                raise RuntimeError("network: " + event)
        sys.addaudithook(hook)
        sys.argv = [sys.argv[1], *sys.argv[2:]]
        runpy.run_path(sys.argv[0], run_name="__main__")
    """)
    good = subprocess.run([sys.executable, "-c", code, str(SCRIPT), str(_cbom_path())],
                          capture_output=True, text=True, timeout=300)
    assert good.returncode == 0 and "network:" not in good.stderr, good.stdout + good.stderr
    bad = subprocess.run([sys.executable, "-c", code, str(SCRIPT), str(broken)], capture_output=True, text=True, timeout=300)
    assert bad.returncode == 1 and "network:" not in bad.stderr, bad.stdout + bad.stderr


def test_it_validates_in_a_namespace_with_no_network(tmp_path) -> None:
    """Where an unprivileged network namespace can be made (the local gate's machine), it runs in one with no network."""
    if shutil.which("unshare") is None or subprocess.run(["unshare", "-rn", "true"], capture_output=True).returncode:
        pytest.skip("no unprivileged network namespace here; the audit-hook test above still holds")
    good = subprocess.run(["unshare", "-rn", sys.executable, str(SCRIPT), str(_cbom_path())],
                          capture_output=True, text=True, timeout=300)
    assert good.returncode == 0 and good.stdout.startswith("ok"), good.stdout + good.stderr
    bad = subprocess.run(["unshare", "-rn", sys.executable, str(SCRIPT), str(_broken_documents(tmp_path)[0])],
                         capture_output=True, text=True, timeout=300)
    assert bad.returncode == 1 and "FAIL" in bad.stdout + bad.stderr

