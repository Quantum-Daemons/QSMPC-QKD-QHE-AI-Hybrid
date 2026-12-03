"""The CBOM panel reads the CBOM under a policy in the PKI Consortium's CBOM format as the working group's own evaluator
does, and writes its result and its own IR 8547 reading in the group's formats (Round 86, SB12, 2026-12-03).

WHY THIS EXISTS

On the owner's choice of 2026-12-03 the Validations page's CBOM panel applies a policy written in the PKI Consortium
CBOM working group's format (pkic.cbom.policy 0.2): by default the group's example policy for NIST IR 8547 (final),
vendored with its classification set from https://github.com/pkic/cbom (MIT) at commit 1f6288c, read on 2026-12-03;
or a policy file the reader picks, read in the tab. The panel names the matched rule, the policy's own word for the
status on a date, the source, the version, the digests and the date read, and no verdict of its own. A reading like
that is worth only its faithfulness to the group's method, so this file holds:

1. the vendored files to the group's commit, byte for byte (SHA-256, in the page's code and in PROVENANCE.txt), and the
   classification set to the digest the policy pins;
2. the page's evaluation (web/src/lib/pkicPolicy.ts, bundled by esbuild and run in node) to a result the group's own
   evaluator wrote under the same policy file: every one of its findings, value by value, on its evaluation date;
3. the page's reading of this repository's CBOM on the dates the schedule turns on, and the result it writes to the
   group's result schema, with the policy and the CBOM by digest and the group's own list of what it does not assert;
4. the page's IR 8547 reading, written as a policy, to the group's policy schema, to IR 8547's tables as the Python
   twin holds them, ML-DSA-44 (Table 3) among them since the C2PA tool's COSE layer (batch 24) calls it;
5. a set whose digest is not the pinned one, a set of another id, a missing set and another method all refused;
6. what the panel shows held to the rule, the status, the next transition, the source, the version, the digests and the
   date read, and its words free of a verdict.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from qsh.pqc import ir8547 as py

REPO = Path(__file__).resolve().parents[1]
WEB = REPO / "web"
ESBUILD = WEB / "node_modules" / ".bin" / "esbuild"
CBOM = WEB / "public" / "cbom" / "qsh.cdx.json"
VENDORED = WEB / "public" / "cbom" / "pkic"
FIXTURES = REPO / "tests" / "fixtures" / "pkic-cbom"
SOURCE = WEB / "src" / "lib" / "pkicPolicy.ts"
PANEL = WEB / "src" / "components" / "CbomPkicPolicy.tsx"
COMMIT = "1f6288cab76a21000f83dbb3341279428bafed69"
POLICY = "policy-algorithm-transition.policy.json"
SET = "pkic-example-algorithms.classification.json"
EXAMPLE = "result-algorithm-transition-keycloak-product.json"
DAYS = ("2026-12-03", "2030-12-31", "2031-01-01", "2035-12-31", "2036-01-01")

RUNNER = r"""
import { readFileSync } from "node:fs";
import { createHash } from "node:crypto";
const m = await import(%(bundle)s);
const sha = (b) => createHash("sha256").update(b).digest("hex");
const pBytes = readFileSync(%(policy)s), sBytes = readFileSync(%(set)s), cBytes = readFileSync(%(cbom)s);
const policy = JSON.parse(pBytes.toString("utf8")), set = JSON.parse(sBytes.toString("utf8"));
const doc = JSON.parse(cBytes.toString("utf8"));
const loaded = m.loadPolicy(policy, %(policyName)s, sha(pBytes), { doc: set, sha256: sha(sBytes) });
const example = JSON.parse(readFileSync(%(example)s, "utf8"));
const out = { policySha: loaded.sha256, cbomSha: sha(cBytes), constants: m.PKIC };
out.parity = example.findings.map((f) => ({ value: f.value, theirs: f, ours: m.readValue(loaded, f.value, example.evaluationDate) }));
out.days = {};
for (const d of %(days)s) out.days[d] = m.findingsFor(loaded, doc, "qsh.cdx.json", d);
out.result = m.policyResult(loaded, doc, "qsh.cdx.json", sha(cBytes), "2026-12-03");
out.display = m.displayRows(loaded, out.days["2026-12-03"]);
out.header = m.policyHeader(loaded, m.PKIC.read);
const names = Object.fromEntries(doc.components.map((c) => [c["bom-ref"], c.name]));
out.written = m.ir8547AsPkicPolicy(names);
const own = m.loadPolicy(out.written, "qsh-ir8547.policy.json", sha(Buffer.from(JSON.stringify(out.written))), null);
out.writtenDays = {};
for (const d of %(days)s) out.writtenDays[d] = m.findingsFor(own, doc, "qsh.cdx.json", d);
const refused = {};
const tryIt = (k, f) => { try { f(); refused[k] = null; } catch (e) { refused[k] = String(e.message); } };
tryIt("tampered", () => m.loadPolicy(policy, "p", sha(pBytes), { doc: set, sha256: "0".repeat(64) }));
tryIt("otherSet", () => { const s2 = { ...set, setId: "another.set" }; m.loadPolicy(policy, "p", sha(pBytes), { doc: s2, sha256: sha(sBytes) }); });
tryIt("missingSet", () => m.loadPolicy(policy, "p", sha(pBytes), null));
tryIt("otherMethod", () => m.loadPolicy({ ...policy, method: "readiness-gap" }, "p", sha(pBytes), { doc: set, sha256: sha(sBytes) }));
tryIt("notAPolicy", () => m.loadPolicy({ bomFormat: "CycloneDX" }, "p", "", null));
out.refused = refused;
console.log(JSON.stringify(out));
"""


def _sha(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _norm(name: str) -> str:
    return re.sub(r"[^a-z0-9]", "", str(name).lower())


@pytest.fixture(scope="module")
def page(tmp_path_factory) -> dict:
    missing = [n for n, ok in (("web/node_modules/.bin/esbuild", ESBUILD.exists()), ("node", shutil.which("node"))) if not ok]
    if missing:
        msg = f"{' and '.join(missing)} absent, so the browser code cannot run. This is a SKIP, not a pass."
        if os.environ.get("QSH_REQUIRE_BROWSER_GATES") == "1":
            pytest.fail(msg)
        pytest.skip(msg)
    d = tmp_path_factory.mktemp("pkicpolicy")
    entry, bundle, runner = d / "entry.ts", d / "bundle.mjs", d / "run.mjs"
    entry.write_text(f"export * from {json.dumps(str(SOURCE.with_suffix('')))};\n")
    subprocess.run([str(ESBUILD), str(entry), "--bundle", "--format=esm", "--platform=node", f"--outfile={bundle}",
                    "--log-level=error"], cwd=WEB, check=True, capture_output=True)
    runner.write_text(RUNNER % {
        "bundle": json.dumps(bundle.as_uri()), "policy": json.dumps(str(VENDORED / POLICY)), "set": json.dumps(str(VENDORED / SET)),
        "cbom": json.dumps(str(CBOM)), "example": json.dumps(str(FIXTURES / EXAMPLE)), "policyName": json.dumps(POLICY),
        "days": json.dumps(list(DAYS))})
    proc = subprocess.run(["node", str(runner)], capture_output=True, text=True, timeout=300, cwd=WEB)
    assert proc.returncode == 0, proc.stderr[-2000:]
    return json.loads(proc.stdout)


def test_the_vendored_files_are_the_working_groups_at_the_pinned_commit() -> None:
    src = SOURCE.read_text(encoding="utf-8")
    policy, cset = json.loads((VENDORED / POLICY).read_text()), json.loads((VENDORED / SET).read_text())
    psha, ssha = _sha(VENDORED / POLICY), _sha(VENDORED / SET)
    assert f'policySha256: "{psha}"' in src and f'classificationSha256: "{ssha}"' in src, "the page's constants and the files differ"
    assert f'commit: "{COMMIT}"' in src
    prov = (VENDORED / "PROVENANCE.txt").read_text(encoding="utf-8")
    assert COMMIT in prov and psha in prov and ssha in prov
    assert policy["policyFormat"] == "pkic.cbom.policy" and policy["policyFormatVersion"] == "0.2"
    assert (policy["policyId"], policy["version"], policy["status"], policy["interpretation"]) == (
        "pkic.example.policy.algorithm-transition", "0.4", "illustrative", "mechanical")
    assert f'policyVersion: "{policy["version"]}"' in src and f'classificationVersion: "{cset["version"]}"' in src
    ref = policy["classificationSource"]
    assert (ref["setId"], ref["version"], ref["file"], ref["digest"]["value"]) == (cset["setId"], cset["version"], SET, ssha), \
        "the set is not the one the policy pins"
    for licence in (VENDORED / "LICENSE", FIXTURES / "LICENSE"):
        text = licence.read_text(encoding="utf-8")
        assert text.startswith("MIT License") and "PKI Consortium" in text
    fprov = (FIXTURES / "PROVENANCE.txt").read_text(encoding="utf-8")
    assert COMMIT in fprov
    for name in ("policy.schema.json", "classification.schema.json", "policy-result.schema.json", EXAMPLE):
        assert _sha(FIXTURES / name) in fprov, f"{name} is not the file PROVENANCE.txt records"
    example = json.loads((FIXTURES / EXAMPLE).read_text())
    assert example["policy"]["digest"]["value"] == psha, "the example result was not written under this policy file"


def test_every_finding_of_the_working_groups_own_result_is_reproduced(page: dict) -> None:
    rows = page["parity"]
    assert len(rows) == 159
    keys = ("family", "securityStrength", "quantumVulnerable", "status", "nextTransition")
    for r in rows:
        theirs, ours = r["theirs"], r["ours"]
        for k in keys:
            assert ours.get(k) == theirs.get(k), (r["value"], k, ours.get(k), theirs.get(k))
    statuses = {r["theirs"]["status"] for r in rows}
    assert {"acceptable", "not-fixed-by-product", "decided-by-peer", "not-applicable"} <= statuses
    assert any("nextTransition" in r["theirs"] for r in rows), "the example exercises no transition"


def test_this_repositorys_cbom_on_the_days_the_schedule_turns(page: dict) -> None:
    doc = json.loads(CBOM.read_text())
    cset = json.loads((VENDORED / SET).read_text())
    carried = {_norm(n) for e in cset["entries"] for n in e["names"]}
    expected_unclassified = {c["bom-ref"] for c in doc["components"] if _norm(c["name"]) not in carried}
    for day, findings in page["days"].items():
        assert [f["asset"] for f in findings] == [c["bom-ref"] for c in doc["components"]]
        un = {f["asset"] for f in findings if f["status"] == "unclassified"}
        assert un == expected_unclassified, (day, un ^ expected_unclassified)
        by = {f["asset"]: f for f in findings}
        x = by["crypto/x25519"]
        assert (x["family"], x["securityStrength"], x["quantumVulnerable"], x["scheduleRule"]) == ("EC", 128, True, 2)
        if day <= "2030-12-31":
            assert x["status"] == "acceptable" and x["nextTransition"] == {"status": "deprecated", "after": "2030-12-31"}
        elif day <= "2035-12-31":
            assert x["status"] == "deprecated" and x["nextTransition"] == {"status": "disallowed", "after": "2035-12-31"}
        else:
            assert x["status"] == "disallowed" and "nextTransition" not in x
        for ref in ("crypto/ml-kem-768", "crypto/ml-kem-1024", "crypto/ml-dsa-65", "crypto/ml-dsa-87"):
            f = by[ref]
            assert (f["status"], f["quantumVulnerable"], f["scheduleRule"]) == ("acceptable", False, 3) and "nextTransition" not in f
    counts = {}
    for f in page["days"]["2026-12-03"]:
        counts[f["status"]] = counts.get(f["status"], 0) + 1
    n = len(doc["components"])
    assert counts == {"acceptable": n - len(expected_unclassified), "unclassified": len(expected_unclassified)}


def test_the_result_is_in_the_working_groups_format(page: dict) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    schema = json.loads((FIXTURES / "policy-result.schema.json").read_text())
    res = page["result"]
    jsonschema.Draft7Validator(schema).validate(res)
    assert res["policy"]["digest"]["value"] == _sha(VENDORED / POLICY) == page["policySha"]
    assert res["policy"]["classificationSource"]["digest"]["value"] == _sha(VENDORED / SET)
    assert res["documents"][0]["digest"]["value"] == _sha(CBOM) == page["cbomSha"]
    assert res["evaluationDate"] == "2026-12-03"
    example = json.loads((FIXTURES / EXAMPLE).read_text())
    assert res["notAsserted"] == example["notAsserted"], "the result's disclaimers are not the group's own"
    assert sum(res["summary"].values()) == len(res["findings"]) == len(json.loads(CBOM.read_text())["components"])


def test_the_page_writes_its_ir8547_reading_as_a_policy(page: dict) -> None:
    jsonschema = pytest.importorskip("jsonschema")
    pol = page["written"]
    jsonschema.Draft7Validator(json.loads((FIXTURES / "policy.schema.json").read_text())).validate(pol)
    assert (pol["policyFormat"], pol["policyFormatVersion"], pol["method"], pol["status"], pol["interpretation"]) == (
        "pkic.cbom.policy", "0.2", "algorithm-transition", "illustrative", "mechanical")
    entries = {e["names"][0]: e for e in pol["classification"]}
    assert entries["ML-DSA-44"]["securityStrength"] == 128 and entries["ML-DSA-44"]["quantumVulnerable"] is False
    doc = json.loads(CBOM.read_text())
    name = {c["bom-ref"]: c["name"] for c in doc["components"]}
    for ref, rule in py.BY_REF.items():
        tabled = rule.basis.startswith("Table") or ref == "crypto/x25519"
        assert (name[ref] in entries) == tabled, ref
        if tabled:
            e = entries[name[ref]]
            assert e["quantumVulnerable"] is rule.quantum_vulnerable, ref
            assert e.get("securityStrength") == rule.classical_bits, ref
    under = {f["asset"]: f for f in page["writtenDays"]["2031-01-01"]}
    for ref in ("crypto/x25519", "crypto/ecdh-p256"):
        assert under[ref]["status"] == "deprecated"
    assert all(under[r]["status"] == "unclassified" for r in ("crypto/hkdf-sha256", "crypto/ckks", "crypto/shamir"))
    assert under["crypto/ml-kem-768"]["status"] == "acceptable"
    assert {f["asset"]: f["status"] for f in page["writtenDays"]["2036-01-01"]}["crypto/x25519"] == "disallowed"


def test_a_set_or_policy_the_page_cannot_trust_is_refused(page: dict) -> None:
    r = page["refused"]
    assert "does not match the digest the policy pins" in r["tampered"]
    assert "but the policy names" in r["otherSet"]
    assert "was not given" in r["missingSet"]
    assert "algorithm-transition method only" in r["otherMethod"]
    assert "not a pkic.cbom.policy document" in r["notAPolicy"]


def test_the_panel_shows_the_rule_the_status_the_source_the_version_the_digest_and_the_date(page: dict) -> None:
    assert all(set(row) == {"asset", "value", "rule", "status", "next"} for row in page["display"])
    h = page["header"]
    assert set(h) == {"policyId", "version", "digest", "classification", "source", "read"}
    assert (h["policyId"], h["version"], h["digest"], h["read"]) == (
        "pkic.example.policy.algorithm-transition", "0.4", _sha(VENDORED / POLICY), "2026-12-03")
    assert "NIST IR 8547" in h["source"] and "2026-10-27" in h["source"]
    rows = {row["asset"]: row for row in page["display"]}
    assert rows["crypto/x25519"]["rule"].startswith("rule 2 of 3: quantum-vulnerable, strength at least 112")
    assert rows["crypto/hkdf-sha256"]["rule"] == "no entry in the classification for this name"
    panel = PANEL.read_text(encoding="utf-8").lower()
    for word in ("compliant", "conformant", "certified", "recommend", "you should", "you must", "safe to use"):
        assert word not in panel, word
    assert "<CbomPkicPolicy" in (WEB / "src" / "components" / "CbomPanel.tsx").read_text(encoding="utf-8")
    licences = (REPO / "DATA_LICENSES.md").read_text(encoding="utf-8")
    assert "pkic/cbom" in licences and COMMIT[:7] in licences
