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
step fails. The formats the schema declares (`date`, `date-time`, `idn-email`, `iri-reference` and `uri`) are checked
too, and the check stops if a checker for one of them is missing. Until 2026-12-10 none was checked: the action then
passed a malformed timestamp and failed valid JSF signatures, disagreeing with the specification's own examples on 4 of
90. It now agrees on all 90.

**What it does not do.** It does not judge the cryptography a CBOM lists, rate algorithms, scan anything or advise,
and by default it reads no target dates either (the opt-in Japan rows below print what an instrument states, and no
more). It sends nothing anywhere: the schema and the rows are in the repository and the check runs on the runner.
Passing it means the document is well formed CycloneDX 1.7, not that the product is quantum-safe or compliant with
anything.

**The Japan rows (opt-in).** With `mode: japan-rows`, once the format check passes, the action also prints the rows in
[`rules/japan.json`](rules/japan.json), whose text is dedicated to the public domain (CC0 1.0), with
[`scripts/cbom_japan_rows.py`](../../scripts/cbom_japan_rows.py). Each row says what one Japanese instrument states, for
whom, and where, with the date it was last checked; then, for each file, which components the file itself declares in
the row's terms. There is one row today; the same instrument, from the same primary sources, is in the PKI
Consortium's regulation catalogue (`jp-nco-pqc-interim-2025` in pkic/cbom, added 2026-12-12). The Cybersecurity
Strategy of 23 December 2025 states the aim of carrying out the move of government bodies to PQC, in principle, by
2035, with a roadmap to be drawn up in fiscal 2026, and the
interim summary of November 2025 names mainly public-key cryptography as what is to be moved; neither sets a year for
critical-infrastructure operators or private companies. A component is listed when the file declares an algorithm whose
`primitive` is `signature`, `pke`, `key-agree` or `kem` and whose `nistQuantumSecurityLevel` is 0. Nothing is inferred
from a name: a component of those primitives that declares no level is counted, not guessed. The listing never fails a
file, says nothing about the product and names no replacement.

```yaml
- uses: Quantum-Daemons/QSMPC-QKD-QHE-AI-Hybrid/actions/cbom-check@<release tag or full commit SHA>
  with:
    files: "cbom/*.cdx.json"
    mode: japan-rows
```

**How it installs.** Its Python dependencies (jsonschema, the three packages behind its format checkers, and their
dependencies: eleven in all) are pinned with every hash in
[`requirements.lock`](requirements.lock), the same versions as the repository's own lock, and installed with
`--require-hashes --no-deps` into a virtual environment under the runner's temporary directory. The lock is scanned for
known vulnerabilities with the repository's other lockfiles. CI runs the action on this repository's own CBOM and on a
copy carrying a JSF signature, which must pass, and on a copy that breaks the schema and one with a malformed
timestamp, which must fail.
