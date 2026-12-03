"""The free CBOM-format check action is format-only, hash-pinned, and tested in CI both ways (Round 86, 2026-12-02).

WHY THIS EXISTS. On the owner's choice of 2026-12-02 the repository offers a free GitHub Action that validates CycloneDX
1.7 JSON documents, CBOMs included, against the vendored schema in other people's CI, as a public tool whose installs
show demand. What it must be is held here: a composite action that passes its input through the environment rather than
into a shell line, installs its dependencies with every hash and at the repository's own versions, checks the format
and nothing more, and is run by CI on this repository's CBOM and on a broken copy that must fail.
"""

from __future__ import annotations

import re
from pathlib import Path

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
                         "typing-extensions"}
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
    assert len(uses) == 2 and uses[0]["with"]["files"] == "web/public/cbom/qsh.cdx.json"
    broken = uses[1]
    assert broken.get("continue-on-error") is True and broken["id"] == "broken"
    assert any("steps.broken.outcome" in str(s.get("env", {})) and "failure" in s.get("run", "") for s in steps)
