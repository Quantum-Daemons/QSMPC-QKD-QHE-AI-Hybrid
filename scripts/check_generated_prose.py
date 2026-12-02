#!/usr/bin/env python
"""Assert that every prose field in models/metrics.json still matches its GENERATOR.

WHY THIS EXISTS, and why the existing parity gate cannot do it

`models/metrics.json` is written by the training scripts. `web/src/lib/config.defaults.json` is
derived from it by `scripts/export_config.py`. CI step 2/8 compares those two, which catches drift
between the two DERIVED artifacts and is blind by construction to the case where both derived copies
agree with each other and neither agrees with the code that produced them.

That case happened. Round 32 judged the `medical_fl.student` `baseline_gap_note` an overclaim ("a
CKKS-feasibility budget, not a diagnostic one"), corrected it by hand in metrics.json and in
config.defaults.json, and left `scripts/train/medical_breastmnist.py` emitting the original. Both
derived sides agreed, so step 2/8 passed. Three things would have followed from the next retrain:
the correction reverts silently, `scripts/publish_hf.py` pushes the reverted sentence into a public
Hugging Face model card, and the ledger entry recording the correction becomes false without anyone
editing it. The project had already named this defect class - "a hand-patched generated artifact is
a defect with a timer on it" - one round before committing it again.

Retraining to check is not an option: these scripts need a GPU and hours, and the point of a gate is
that it runs in seconds on every push. So this reads the generator's string literal STATICALLY, out
of the AST, and compares it to the recorded value. No model runs.

WHAT IT CANNOT SEE, stated so the pass is not read as more than it is
    A note assembled at runtime from measured values (an f-string, a join, a concatenation with a
    variable) has no static literal to compare, so it is reported as UNCHECKABLE and does not fail
    the gate. That is a real hole and the count is printed on every run rather than hidden: a field
    that moves from a literal to an f-string silently leaves this gate's coverage, and the printed
    count is what makes that visible.
"""

from __future__ import annotations

import ast
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from qsh.models import train  # noqa: E402  (for RUN_SCOPED)

METRICS = ROOT / "models" / "metrics.json"
#: Every script that can write metrics.json: the trainers and their subfolders (IBM's Multi-GNN recorder), and the export,
#: calibration and measurement scripts under scripts/ that call `train.record_metrics`. Until 2026-12-02 only
#: scripts/train/*.py was read, and seven prose fields written elsewhere sat beyond this gate (the open-items sweep of
#: 2026-11-23).
TRAINERS = sorted(set((ROOT / "scripts" / "train").rglob("*.py"))
                  | {p for p in (ROOT / "scripts").glob("*.py") if p.name != Path(__file__).name})

#: Free-text fields whose wording carries a CLAIM rather than a measurement. These are the ones worth
#: gating: a number that drifts shows up in a test, a sentence that drifts shows up nowhere. Keys are
#: matched exactly against the dict passed to `record_metrics`.
PROSE_FIELDS = frozenset({
    "baseline_gap_note",
    "metric_note",
    "sample_size_note",
    "classical_rf_attribution_note",
    "framing",
})


def _module_constants(tree: ast.Module) -> dict[str, str]:
    """Module-level ``NAME = "..."`` bindings, so a note hoisted to a constant still resolves."""
    out: dict[str, str] = {}
    for node in tree.body:
        if isinstance(node, ast.Assign) and len(node.targets) == 1:
            target = node.targets[0]
            if isinstance(target, ast.Name):
                try:
                    value = ast.literal_eval(node.value)
                except (ValueError, TypeError, SyntaxError):
                    continue
                if isinstance(value, str):
                    out[target.id] = value
    return out


def _static_str(node: ast.expr, constants: dict[str, str]) -> str | None:
    """The literal string this expression denotes, or None if it is only knowable at runtime."""
    if isinstance(node, ast.Name):
        return constants.get(node.id)
    try:
        value = ast.literal_eval(node)
    except (ValueError, TypeError, SyntaxError):
        return None
    return value if isinstance(value, str) else None


def _returned_dicts(tree: ast.Module) -> dict[str, ast.Dict]:
    """Module-level functions whose body returns a dict literal, by name (`payload = registry_record(...)`)."""
    out: dict[str, ast.Dict] = {}
    for node in tree.body:
        if isinstance(node, ast.FunctionDef):
            for sub in ast.walk(node):
                if isinstance(sub, ast.Return) and isinstance(sub.value, ast.Dict):
                    out[node.name] = sub.value
                    break
    return out


def _bound_dict(name: str, scope: ast.AST, returned: dict[str, ast.Dict]) -> ast.Dict | None:
    """The dict a name is bound to in this scope: a dict literal, or the dict a module function returns."""
    for node in ast.walk(scope):
        if (isinstance(node, ast.Assign) and len(node.targets) == 1 and isinstance(node.targets[0], ast.Name)
                and node.targets[0].id == name):
            if isinstance(node.value, ast.Dict):
                return node.value
            if (isinstance(node.value, ast.Call) and isinstance(node.value.func, ast.Name)
                    and node.value.func.id in returned):
                return returned[node.value.func.id]
    return None


def _record_metrics_calls(tree: ast.Module, constants: dict[str, str]) -> list[tuple[str | None, ast.Dict]]:
    """Every ``record_metrics(<key>, <dict>)`` in the module, as (key, dict-node) pairs.

    The key is resolved through module constants, not only as a string literal. `satellite_opssat.py`
    writes `record_metrics(STUDENT, {...})` with a perfectly readable literal dict, and this skipped
    the whole call because `STUDENT` is a Name - so a prose field sat outside the gate for a reason
    that had nothing to do with the prose.

    Since 2026-12-02 the dict may also be a name bound in the calling function, to a dict literal or to the dict a
    module function returns (the export scripts' `payload = registry_record(...)`), and a key known only at run time
    (`record_metrics(a.key, record)` in IBM's recorder) is returned as None, for the caller to match by content.
    """
    returned = _returned_dicts(tree)
    scopes: list[ast.AST] = [n for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
    found: list[tuple[str | None, ast.Dict]] = []
    seen_calls: set[int] = set()
    for scope in [*scopes, tree]:
        for node in ast.walk(scope):
            if not isinstance(node, ast.Call) or len(node.args) < 2 or id(node) in seen_calls:
                continue
            func = node.func
            name = func.attr if isinstance(func, ast.Attribute) else getattr(func, "id", None)
            if name != "record_metrics":
                continue
            seen_calls.add(id(node))
            key = _static_str(node.args[0], constants)
            arg = node.args[1]
            dict_node = arg if isinstance(arg, ast.Dict) else (
                _bound_dict(arg.id, scope, returned) if isinstance(arg, ast.Name) else None)
            if isinstance(arg, ast.Name):
                # Fields set on the name after it is built (`record["baseline_gap_note"] = mlp_gap_note(...)` in the
                # MLP trainer) are the generator's too.
                extra = [(sub.targets[0].slice, sub.value) for sub in ast.walk(scope)
                         if isinstance(sub, ast.Assign) and len(sub.targets) == 1
                         and isinstance(sub.targets[0], ast.Subscript) and isinstance(sub.targets[0].value, ast.Name)
                         and sub.targets[0].value.id == arg.id]
                if extra:
                    base = dict_node or ast.Dict(keys=[], values=[])
                    dict_node = ast.Dict(keys=[*base.keys, *(k for k, _ in extra)], values=[*base.values, *(v for _, v in extra)])
            if dict_node is not None:
                found.append((key, dict_node))
    return found


def check_no_field_vanished() -> list[str]:
    """Report any metrics.json field that HEAD has and the working tree does not.

    The prose half of this gate compares a generator's literal to the artifact. It is blind to a
    field that simply disappears, because there is no prose to disagree with - and that is how Round
    33 lost eight `quantum_*` fields, including one `references/REFERENCES.md` cites by name, when a
    trainer was re-run with an optional stage skipped. `train.record_metrics` now carries un-remeasured
    fields forward and labels them, so a disappearance should no longer happen by accident; this is
    the check that says so rather than assuming it.

    Compared against `git show HEAD:models/metrics.json` rather than a stored snapshot, so there is no
    second file to keep current. A deliberate removal is expected to show up here and be resolved by
    committing it in a change whose message says why - the point is that it stops being silent, not
    that it becomes impossible.
    """
    try:
        head = subprocess.run(["git", "show", "HEAD:models/metrics.json"], cwd=ROOT,
                              capture_output=True, text=True, check=True).stdout
        before = json.loads(head)
    except (subprocess.CalledProcessError, json.JSONDecodeError, FileNotFoundError):
        return []                       # no HEAD version (fresh repo) - nothing to compare against
    now = json.loads(METRICS.read_text())
    lost: list[str] = []
    for key, old in before.items():
        if not isinstance(old, dict):
            continue
        if key not in now:
            lost.append(f"{key}: the whole record is gone")
            continue
        for field in old:
            if field not in now[key] and field not in train.RUN_SCOPED:
                lost.append(f"{key}.{field}")
    return lost


def main() -> int:
    recorded = json.loads(METRICS.read_text())
    checked = mismatched = uncheckable = 0
    problems: list[str] = []
    holes: list[str] = []
    #: (key, field) pairs a run-time key's literal was matched to, by content, for the coverage count.
    matched_by_content: set[tuple[str, str]] = set()

    for path in TRAINERS:
        tree = ast.parse(path.read_text())
        constants = _module_constants(tree)
        rel = path.relative_to(ROOT)
        for metrics_key, dict_node in _record_metrics_calls(tree, constants):
            for key_node, value_node in zip(dict_node.keys, dict_node.values, strict=True):
                field = _static_str(key_node, {}) if key_node is not None else None
                if field not in PROSE_FIELDS:
                    continue
                generated = _static_str(value_node, constants)
                if metrics_key is None:
                    # A key known only at run time: the literal is held to every record that carries it.
                    matches = [] if generated is None else [
                        k for k, v in recorded.items() if isinstance(v, dict) and v.get(field) == generated]
                    if matches:
                        checked += len(matches)
                        matched_by_content.update((k, field) for k in matches)
                    else:
                        uncheckable += 1
                        holes.append(f"{rel}: {field} for a key set at run time "
                                     + ("is built at runtime" if generated is None else "matches no record's text"))
                    continue
                if generated is None:
                    uncheckable += 1
                    holes.append(f"{rel}: {metrics_key}.{field} is built at runtime")
                    continue
                if metrics_key not in recorded or field not in recorded[metrics_key]:
                    # A generator emits it and the artifact has no such record. Either the trainer
                    # has never been run since the field was added, or the key was renamed.
                    mismatched += 1
                    problems.append(
                        f"{rel}: emits {metrics_key}.{field}, which metrics.json does not record"
                    )
                    continue
                checked += 1
                if recorded[metrics_key][field] != generated:
                    mismatched += 1
                    problems.append(
                        f"{rel}: {metrics_key}.{field} DIFFERS from the recorded value.\n"
                        f"      generator: {generated[:160]}...\n"
                        f"      artifact : {recorded[metrics_key][field][:160]}..."
                    )

    for hole in holes:
        print(f"  ~ uncheckable  {hole}")
    for problem in problems:
        print(f"  x {problem}")

    # Coverage, measured rather than assumed. A prose field sitting in metrics.json that no generator
    # emits is exactly the hole this gate was blind to: it passes silently, because there is nothing
    # to disagree with. Reporting the count each run is what makes a field leaving coverage visible.
    seen: set[tuple[str, str]] = set()
    for path in TRAINERS:
        tree2 = ast.parse(path.read_text())
        consts2 = _module_constants(tree2)
        for mk, dn in _record_metrics_calls(tree2, consts2):
            if mk is None:
                continue
            for kn in dn.keys:
                f = _static_str(kn, {}) if kn is not None else None
                if f in PROSE_FIELDS:
                    seen.add((mk, f))
    seen |= matched_by_content
    in_artifact = {(k, f) for k, v in recorded.items() if isinstance(v, dict)
                   for f in v if f in PROSE_FIELDS}
    unreached = sorted(in_artifact - seen)
    for k, f in unreached:
        print(f"  ~ NO GENERATOR reaches {k}.{f} - it cannot be checked by this gate")

    lost = check_no_field_vanished()
    for item in lost:
        print(f"  x FIELD VANISHED since HEAD: {item}")

    print(
        f"\n{checked} prose field(s) verified against their generator, "
        f"{uncheckable} not statically checkable, {mismatched} mismatched; "
        f"{len(lost)} recorded field(s) vanished since HEAD; "
        f"{len(in_artifact)} prose field(s) in the artifact, {len(unreached)} beyond this gate's reach"
    )
    if lost:
        print(
            "FAIL: a measurement disappeared from models/metrics.json.\n"
            "      A partial re-run should now carry un-remeasured fields forward and label them, so\n"
            "      this usually means a field was deleted deliberately - commit that in a change whose\n"
            "      message says why, or re-run the stage that produces it. Round 33 lost eight\n"
            "      quantum_* fields this way, one of which references/REFERENCES.md cites by name."
        )
        return 1
    if not checked and not uncheckable:
        # The empty-snapshot failure this project has now hit twice: a gate that passes because it
        # found nothing to test. Matching zero generators means the parse or the field list is wrong.
        print("FAIL: no prose fields were found at all - this gate did not run")
        return 1
    if mismatched:
        print(
            "FAIL: a generated artifact was edited by hand without its generator.\n"
            "      Fix the trainer, not the artifact: the artifact is regenerated on the next run,\n"
            "      and publish_hf.py copies these fields into public model cards."
        )
        return 1
    print("OK: every statically-readable prose field matches its generator")
    return 0


if __name__ == "__main__":
    sys.exit(main())
