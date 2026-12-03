# CycloneDX 1.7 format check (a GitHub Action)

Validates CycloneDX 1.7 JSON documents, CBOMs included, against the official CycloneDX 1.7 JSON schema, offline, in
your own CI. It is free and public, like the rest of this repository (Apache-2.0).

```yaml
- uses: actions/checkout@v7
- uses: Quantum-Daemons/QSMPC-QKD-QHE-AI-Hybrid/actions/cbom-check@<release tag or full commit SHA>
  with:
    files: "cbom/*.cdx.json"
```

Pin a release that contains this action, or a full commit SHA, not a branch.

**What it checks.** The format only: each file must declare `specVersion` 1.7 and validate against the schema files in
[`schemas/cyclonedx`](../../schemas/cyclonedx) (CycloneDX/specification at tag 1.7.2, Apache-2.0), with
[`scripts/validate_cyclonedx.py`](../../scripts/validate_cyclonedx.py). A file that fails prints its first errors and the
step fails.

**What it does not do.** It does not judge the cryptography a CBOM lists, rate algorithms, read migration deadlines,
scan anything or advise. It sends nothing anywhere: the schema is in the repository and the check runs on the runner.
Passing it means the document is well formed CycloneDX 1.7, not that the product is quantum-safe or compliant with
anything.

**How it installs.** Its Python dependencies (jsonschema and five others) are pinned with every hash in
[`requirements.lock`](requirements.lock), the same versions as the repository's own lock, and installed with
`--require-hashes --no-deps` into a virtual environment under the runner's temporary directory. The lock is scanned for
known vulnerabilities with the repository's other lockfiles. CI runs the action on this repository's own CBOM, and on a
broken copy that must fail.
