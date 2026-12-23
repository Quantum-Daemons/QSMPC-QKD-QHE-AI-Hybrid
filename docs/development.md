# Development environment

## Quickstart, with its notes

```bash
# 1. Python 3.12 venv + core (crypto + quantum CPU) stack
bash env/setup_venv.sh      # or: make setup
source .venv/bin/activate

# 2. The locked tiers the suite needs: the use-case tests import torch and xgboost and fail at collection
#    without them. This is the lock CI and the API image install, CPU wheels; a GPU box, see below.
pip install --require-hashes --extra-index-url https://download.pytorch.org/whl/cpu -r requirements.lock

# 3. Run the test suite (crypto correctness, FHE accuracy, E2E smoke)
make test             # pytest prints the count; the Node/OpenFHE-gated slow tests are deselected
# No count is quoted here. This line read "187 collected, 183 passed" while the suite had grown to
# 393 - and `Makefile` two files over already carries the same lesson from its own help text, which
# said 174 when the truth was 236. A count maintained by hand in a comment drifts; pytest reports it.
# `make test` already passes -m "not slow", which is what deselects the gated ones.
# `make test-all` runs every test. The OpenFHE bootstrap test runs in a subprocess, so a native crash
# fails that test rather than the suite; scripts/ci_local.sh and CI run it too.

# 4. Or the tiers unlocked, at their floors (how a GPU box gets CUDA torch; PennyLane is in the core tier)
pip install -r requirements-ai.txt  # torch (CUDA 13 auto), XGBoost, MedMNIST, ONNX, MCP SDK
pip install -r requirements-fhe.txt  # TenSEAL + OpenFHE (commercial-OK CKKS), MPyC
pip install -r requirements-api.txt  # FastAPI backend

# 5. Run an E2E use case (writes results/ artifacts)
python -m qsh.orchestration.pipeline --usecase finance_aml --out results/

# 6. Classical-vs-quantum benchmark
bash scripts/run_benchmark.sh linear

# 7. Web: API + SPA (two terminals); the SPA imports the wasm modules, built once (Docker)
uvicorn api.main:app --port 8000      # backend
bash scripts/build_wasm.sh && cd web && npm ci && npm run dev    # SPA at http://localhost:5173
```

GPU quantum simulation (Blackwell): see **Dev environment** below. CUDA-Q, PennyLane `lightning.gpu` and
Qiskit Aer GPU 0.18.2 all run on it; `quantum_sim.device` chooses the Python tiers' simulator.

---

## Dev environment

Target box: **AlmaLinux 9.8, i5-13600K, 128 GB DDR5, NVIDIA RTX PRO 6000 Blackwell 96 GB**. Read
2026-11-22: kernel 5.14.0-687.66.2, Python 3.12.15, gcc 11.5, cmake 3.31, Node 22.23, Docker 29.9,
`torch 2.13.0+cu130` with `cuda.is_available() == True`, nvcc 13.5.37, driver 620.70.06
(from 2026-12-22 the GPU lock pins `torch 2.16.0+cu134` and `torchvision 0.29.2+cu134`, CUDA 13.4; on 2026-12-22
the not-slow suite gave the same outcome under 2.16.0+cu134 as under 2.15.0+cu134, 3,363 passed, 53 skipped and
the same one failure on each, the missing #28 register row; the lock pinned 2.15.0+cu134 from 2026-12-12 to then,
and GPU records dated before 2026-12-12 ran on 2.13.0+cu130)
(CUDA 13 wheels require 580.65.06 or newer on Linux). The GPU records from 2026-11-06 on name driver 620.70.06 on
AlmaLinux 9.8; a GPU figure dated before 2026-11-04 ran on AlmaLinux 9.7, nvcc 13.0.88 and driver 580.105.08. CUDA 13.0 became a **stable** PyTorch build target in 2.11, so this
box is no longer on a leading edge - the capability is verified by launching a real kernel and
checking that `get_arch_list()` contains the device's `sm_120`, rather than by trusting a version
string here.

### NOTE GPU quantum simulation on Blackwell
Measured on this machine on 2026-11-06 ([State-vector simulators, measured](models-and-benchmarks.md#state-vector-simulators-measured)):
- **CUDA-Q** (`cuda-quantum-cu13` 0.16.0.post1) and **PennyLane `lightning.gpu`** 0.45.0 (cuQuantum cuStateVec, on its bundled CUDA 12
  runtime) both run on `sm_120`, and so does **Qiskit Aer GPU** 0.18.2 (2026-10-26, CUDA 12 runtime). Earlier records said Aer's wheels did
  not target `sm_120` and that it had not been released since 2024; both were true of what was available then.
- `quantum_sim.device` (`qsh.quantum_device`) chooses the Python tiers' simulator: `default.qubit` by default, `lightning.gpu` for a large
  experiment. `tests/test_r86_quantum_device.py` holds every simulator to the same outputs.
- CUDA-Q 0.16.0.post1 needs `custatevec-cu13` 1.14 and `cuquantum-python-cu13` 26.9.0 needs 1.15 or later, so the two cannot share one
  environment. See [`requirements-gpu.txt`](../requirements-gpu.txt); `requirements-gpu.lock` pins the part this machine trains and simulates with, by hash.

### FHE backends (commercial-OK only)
- **TenSEAL** (Apache-2.0, CPU CKKS via Microsoft SEAL) - the always-available default (`TenSEALBackend`).
- **OpenFHE** (BSD-2-Clause, CPU CKKS **with approximate bootstrapping**) - the live
  `OpenFHEBackend` via the `openfhe` wheel, `openfhe>=1.6.1,<1.7` since Round 86 (never 1.6.0, whose issue
  #1364 is this repository's bootstrap path; the 1.6 bindings moved `GetBootstrapDepth` from `FHECKKSRNS` to
  `CryptoContext`, and the bootstrap path calls it there). The
  wheel needs a recent libstdc++ (Ubuntu 24.04 / the Debian-trixie Docker image); on RHEL 9 build the
  bindings with `env/build_openfhe_el9.sh`, and on an older host the import fails with a clear
  `ImportError`.
- **HEonGPU** (Apache-2.0, GPU CKKS/BFV + collective bootstrapping) - the GPU `HeongpuBackend` since
  Round 86. HEonGPU has no Python API, so this project binds the seven operations the hybrid uses
  (`native/heongpu_py`), and `bash scripts/build_heongpu.sh` builds the pinned v2.1.1 with that
  module for the GPU it finds (CUDA 12.8 or later, CMake 4, GMP's headers; it fetches NTL and checks
  its hash). The script fails if the module carries no code for that GPU's architecture: the first
  build carried only Turing's, which the driver recompiled at load. The backend runs where the module
  is built and a GPU is present, and only there is `heongpu-gpu` an `fhe` option. CI has neither, so
  `tests/test_r86_heongpu_backend.py` skips there. What it measured is in
  [the benchmark document](models-and-benchmarks.md#ckks-on-each-backend-measured).

> **DESILO `desilofhe` was removed.** Its license is **non-commercial** - commercial use requires a separate
> paid license ([fhe.desilo.dev/latest/license](https://fhe.desilo.dev/latest/license/)). To keep the stack
> unambiguously commercial-OK, the FHE layer uses TenSEAL + OpenFHE, and HEonGPU on a GPU where it is built.

### Non-linear MPC backend (the hybrid's other half)
- **MPyC** (MIT, pure-Python, v0.11 2026, a pip dependency - the submodule was dropped in Round 17) - Shamir secret-sharing with secure
  comparison drives the **non-linear** layers (ReLU/argmax) on shares, the `ReLU([x]) =
  [x] * [x>0]` pattern. Wired in `src/qsh/mpc/secret_inference.py` and run as three parties, each its own
  process over loopback TCP (`src/qsh/mpc/parties.py`, $`t = 1`$, $`k = 40`$); the `mpc` crypto-agility family's one
  option, `mpyc-shamir` (MP-SPDZ and hpmpc were names in it that nothing ran, until Round 86). The linear layers stay under FHE - see
  the hybrid benchmark in [`docs/models-and-benchmarks.md`](models-and-benchmarks.md).

### Rust/WASM toolchain
Since Round 65 the demo's garbled-circuit tier is a WebAssembly module built from Rust:
`wasm/qsh-mpc/` (Polytune), loaded by `web/src/lib/clientMPC.ts` from `web/src/wasm/qsh_mpc/`. That
directory is generated, never committed, so a fresh checkout builds it once before `npm run dev`:

```bash
scripts/build_wasm.sh
```

It runs the Rust stage of `docker/Dockerfile.web` - the same one the demo image runs - so the host needs
only Docker. The stage uses the official `rust:1.99.1-bookworm` image pinned by digest, adds the
`wasm32-unknown-unknown` target, `wasm-pack` 0.15.0 and `wasm-bindgen-cli` 0.2.129, runs the crate's
`cargo test`, builds the module, and writes third-party notices for the 69 crates compiled into it to
`web/public/licenses/qsh-mpc.txt`, failing if any licence falls outside its permissive list.
`CARGO_JOBS` sets the compile's parallelism (2 by default, as on the shared demo host). The tests run in
every image build, the public demo's included.

Since Round 86 the same script also runs the image's Go stage, which builds the threshold-aggregation module
`wasm/qsh-fedthresh` (Lattigo v6.3.0, Apache-2.0) for the medical page's encrypted-aggregation comparison. The stage
uses the official `golang:1.27.4-bookworm` image pinned by digest, verifies the module checksums (`go mod verify`),
runs `go vet` and the module's `go test` (threshold BGV exact, each CKKS setting within its bound, every setting clear
of the Gaussian-sampler defect reported as tuneinsight/lattigo#596, which Lattigo v6.3.0 fixed on 2026-12-11), builds it with `GOOS=js GOARCH=wasm`, copies
Go's `wasm_exec.js` beside it into `web/public/wasm/qsh_fedthresh/`, and writes the notices for the nine Go modules
and Go itself compiled into it to `web/public/licenses/qsh-fedthresh.txt`, failing on a licence outside Apache-2.0,
BSD, ISC or MIT. Both outputs are gitignored. `npm run check:fed-agg` then runs the comparison in Node against them.

A host build also works for crates whose minimum Rust version the host compiler meets:

```bash
sudo dnf install rust-std-static-wasm32-unknown-unknown
```

```bash
cargo install --locked wasm-pack
```

Polytune needs Rust 1.89 or newer. This box's system Rust (1.92.0, read 2026-12-02) would build it, but the build
uses the container's toolchain, `rust:1.99.1-bookworm` pinned by digest in `docker/Dockerfile.web`, so the module
does not depend on the machine that builds it. The measurements that led to the module are in `prototypes/polytune-argmax/` (in one tab)
and `prototypes/net-bench/` (between two tabs over netem-shaped TCP).

### Dependency advisories
One script checks the locked npm (`web/`, `docker/mcp-fs/`), Rust and Python (`requirements.lock`) dependencies against the published advisories, and fails on any; it also watches node-seal and Polytune upstream. It does not cover the Go module of the threshold wasm, the walkthrough's lock or `requirements-gpu.lock`; since 2026-11-23 CI's `osv` job scans those, with every other tracked lockfile, through OSV-Scanner's offline databases (`scripts/scan_lockfiles.sh`, its exceptions in `osv-scanner.toml`). Since
Round 67, `.github/workflows/audit.yml` runs it daily, on demand, and whenever a manifest, a lockfile
or the policy changes:

```bash
bash scripts/audit_deps.sh
```

- `web/`: `npm audit` at the lowest level, development tooling included. An advisory fails the check unless
  `scripts/npm_audit_ignore.json` lets it through with its reason, the packages it may be reported through, what
  reopens it and a last day, which `scripts/npm_audit_filter.mjs` checks. None is let through now; the only entry so
  far, a disputed picomatch advisory let through for a day in November 2026, is told in
  [the threat model's residual risks](threat-model.md#residual-risk--honest-limitations).
- `wasm/qsh-mpc/`: cargo-deny 0.20.2, run in the same pinned Rust image as the build. Every RustSec
  advisory fails the check (vulnerability, unsound, unmaintained or yanked) unless
  `wasm/qsh-mpc/deny.toml` ignores it with a reason. Only crates.io and the pinned Polytune repository
  may supply crates. One advisory is ignored, RUSTSEC-2025-0141 (bincode 2.0.1 through Polytune, unmaintained),
  for the reason the maintenance rule below records.

`bash scripts/audit_deps.sh npm` runs only the npm check, and `bash scripts/audit_deps.sh rust` only the
Rust one. The Rust check needs Docker, and caches cargo-deny in `wasm/qsh-mpc/.cargo-home/`. GitHub
disables a public repository's scheduled workflows after 60 days without activity, so a long pause
needs the workflow re-enabled in the Actions tab.

### Languages
Python-first, plus **TypeScript** for the browser tier. **C++ and CUDA** only for the GPU: the
HEonGPU binding (`native/heongpu_py`) and the submodules it and hpmpc build from. **Go** builds the threshold module (`wasm/qsh-fedthresh`, Lattigo v6.3.0, Apache-2.0) to WebAssembly, since Round 86. **Rust** builds the demo's MPC module
(`wasm/qsh-mpc`, Polytune, MIT) and the measurement prototypes in `prototypes/`; the client-side Rust
decline recorded in the register concerned tfhe-rs (no FHE evaluation in its WASM build, and a licence
that withholds patent rights) and still stands.

**Julia: DECLINED 2026-08-12 (Round 33), and it should have been declined twenty-nine plans ago.** It was
listed as "optional (defer)" in the first plan and this line said "optional and deferred" ever since. The
word appears in exactly one of thirty plan files and in no instruction after the first, and **no condition
was ever attached to it** - so it could not even fail the three-round rule in
[`docs/deliverable-verification.md`](deliverable-verification.md), because an item with no condition
never becomes due. Two reasons, both checkable:

- **No in-browser path exists.** The browser tier is the deliverable, and Julia's WebAssembly target is
  still experimental in 2026: `ExportWebAssembly.jl` is marked work-in-progress, Julia's task runtime needs
  its stacks managed explicitly in the wasm heap rather than on the native WebAssembly stack, and only a
  few packages are built for the wasm platform through BinaryBuilder's experimental support. This is the
  same test that declined Rust for the client-side stack: not "is the language good" but "can the tab load
  it and evaluate".
- **There is no numerical gap for it to close.** The numerical work runs through numpy, torch and
  PennyLane, and the paths that dominate wall clock are already compiled native code - SEAL through
  Emscripten (`node-seal`), torch's kernels, Polytune compiled from Rust. Julia's argument is speed against interpreted
  Python, and the hot loops here are not interpreted Python.

**Reopening condition (both halves required, so it can actually fire):** a numerical kernel appears here
that is neither a SEAL/`node-seal` call nor a torch/numpy call and is measured to be a run's bottleneck in
pure Python, **and** Julia's wasm target stops being experimental - a Julia release listing wasm32 as a
supported platform, or `ExportWebAssembly.jl` out of WIP.

---


## The lending page's checks

`npm run check:lending` holds the market to closed forms, Aave's own worked example, its knots and its books. `npm run check:lending-private` runs the private check on the real node-seal and Polytune against the same check in the clear: every checkpoint's bit, positions built one stable unit either side of zero, the masks, the circuit's size, a tampered, replayed or wrongly signed submission, and the worker pool's own path through a stub `Worker`. Both run in CI and in `scripts/ci_local.sh`.

## Bills of materials

**SBOMs.** The `sbom` job in `.github/workflows/ci.yml` runs `scripts/generate_sbom.sh` on every push and keeps the output as a 90-day workflow artefact: CycloneDX 1.7 documents for `requirements.lock` (cyclonedx-py), `web/package-lock.json` without development dependencies (cyclonedx-npm), `wasm/qsh-mpc/Cargo.lock` (cargo-cyclonedx), and, since Round 86, the threshold-aggregation module `wasm/qsh-fedthresh`: the Go modules `go list` compiles into its wasm and Go's standard library, written by its own `sbom.py` with the licences read from each module's licence files, the same reading its `notices.py` makes for the notices it ships. The three tools are Apache-2.0. No shipped image (api or web) is built in CI, so there is no SBOM of an image; CI builds only the web image's walkthrough stage and, through `scripts/build_wasm.sh`, its wasm stage.

**CBOM.** `web/public/cbom/qsh.cdx.json` is a CycloneDX 1.7 list of the cryptography this repository's code calls, generated by `scripts/generate_cbom.py` from `src/qsh/crypto_inventory.py` and rendered on the Validations page. It is hand-written and checked, not scanned: `tests/test_r86_cbom.py` requires each entry's evidence to be in the source and fails on a cryptographic import no entry accounts for. A scanner was not used because CBOMkit's sonar-cryptography carries SonarSource's source-available licence. OWASP's cdxgen 12.9.2 (Apache-2.0) was tried once as a cross-check on 2026-11-15, with the owner's approval, on an export of `web/` from main, with `-t js --include-crypto --evidence`: it wrote a CycloneDX 1.7 SBOM of 354 components (the noble libraries and node-seal among them, as libraries) and no cryptographic asset, though the page calls WebCrypto (SHA-256, HKDF, AES-GCM) in 7 files. Its algorithm-level detection for JS and TS runs through `@appthreat/atom`, whose npm package 2.5.6 is the JVM build and needs JDK 21 or later, and this machine has 17; it would not see the noble libraries' ML-KEM, ML-DSA and X25519, node-seal's CKKS or the Python side in any case, since it follows node:crypto, WebCrypto and JWT calls. The inventory stays the CBOM's source. Neither kind of document is a claim of conformance to anything.

**PQC-readiness report.** The CBOM panel reads every asset against NIST IR 8547 (final, October 2026, doi:10.6028/NIST.IR.8547) on a date the reader picks, the owner's choice of 2026-11-23. `web/src/lib/ir8547.ts` holds one row per asset with the table or section it rests on (Tables 3, 4, 5, 6 and 8; sections 3.2.1, 4.1.2 and 4.1.3), and `web/src/lib/cbomReport.ts` turns them into the panel's rows and its Markdown and CSV downloads. An asset IR 8547 does not name is outside its tables, with what it is. The hybrid combiner is read by both of its parts, ML-KEM (Table 5) and X25519 (quantum-vulnerable, under the dates section 4.1.2 gives all quantum-vulnerable cryptography), and as the composite section 3.2.1 allows; it is not validated. The panel shows the served file's serial number, version and SHA-256, compares the digest with the one the build recorded (`__CBOM_SHA256__` in `web/vite.config.ts`), and draws the document's dependency graph. It also checks the document against the vendored CycloneDX 1.7 schema in the tab: the page's Content-Security-Policy has no 'unsafe-eval', so `web/scripts/build_cdx_validator.mjs` compiles the schema ahead of time with Ajv 8.20.0 (MIT) into `web/src/lib/generated/cdx17Validate.js`, committed because the web image builds from `web/` alone and CI typechecks before it builds. The generator drops the keywords that only annotate a schema (titles and descriptions, most of the 1.2 MB it first wrote) and keeps every property name; the page loads the result as its own chunk when the panel mounts (464 KB minified, 59 KB gzipped, measured on 2026-11-23). `tests/test_r86_cbom_in_the_tab.py` requires the file to be what the generator writes and the page to judge the CBOM and fourteen variants of it, twelve of them made wrong, as Python's jsonschema does. The generator gives the combiner `dependsOn` its four inputs and every asset `certificationLevel: ["none"]`. `src/qsh/pqc/ir8547.py` is the Python twin, and `tests/test_r86_pqc_readiness.py` holds the two to IR 8547's tables, to each other on five dates around 2031-01-01 and 2036-01-01, and to the CBOM's own fields. It is a classification by IR 8547's tables, not a certification.

**A policy in the PKI Consortium's format.** On the owner's choice of 2026-12-03 the CBOM panel also reads the CBOM under a policy written in the PKI Consortium CBOM working group's format (`pkic.cbom.policy` 0.2, method `algorithm-transition`): by default the group's example policy for NIST IR 8547 (final), version 0.4, with the classification set it pins, vendored verbatim from `pkic/cbom` at commit 1f6288c under the MIT licence (`web/public/cbom/pkic/`, with the group's `LICENSE` and a `PROVENANCE.txt` of each file's SHA-256); or a policy file and set the reader picks, read in the tab and sent nowhere. `web/src/lib/pkicPolicy.ts` applies it as the group's `evaluate_policy.py` does (the same name key, the first schedule rule whose conditions hold, the same date comparison) to each algorithm the CBOM lists, by its name, and refuses a set whose SHA-256 is not the one the policy pins; a name the set does not carry stays unclassified (17 of the 26 under the example set). The panel shows the matched rule, the policy's own word for the status on the date, the next transition, the source, the version, the digests and the date the files were read, and offers the result in the group's result format and the panel's own IR 8547 reading written as a policy, with ML-DSA-44 from Table 3. It is the policy's output, not a verdict of the page's; the group marks the example illustrative and "not advice". `tests/test_r86_pkic_policy.py` holds the files to the commit by SHA-256, the evaluation to every one of the 159 findings of a result the group's evaluator wrote under the same policy file, and the result and the written policy to the group's schemas (`tests/fixtures/pkic-cbom/`).

**Graphs on the pages.** The owner's rule of 2026-11-23: the SBOM tools' own interfaces (sbom-utility's experimental desktop window, sbom-tools' terminal view) are not brought into the project. A graph the pages need is drawn client-side, in SVG while it has up to a few thousand nodes, so every label stays text that screen readers and the layout scan, in both fonts, can read; it is made live with the page's own controls, as the E2E simulator's graph is. Past that size it goes to the GPU through the bundled three.js (its WebGPU renderer, with WebGL2 where a browser has no WebGPU), always with a table beside it carrying the same facts. On 2026-11-23 the CBOM graph had 25 nodes, and the four SBOMs, which the site does not serve, about 385 components, the largest graph about 150 nodes.

The CBOM graph is live (`web/src/components/CbomLive.tsx`, its logic in `web/src/lib/cbomRun.ts`). "Run the checks" fetches the file again, hashes it against the build's digest, checks it against the schema and reads each asset against IR 8547 one event at a time: an asset stays dim until it is read, and the combiner's edges appear when its parts are read; a slider replays the run. "Play the years" moves the panel's date through 1 January of each year from 2026 to 2037, so the table, the counts and the dots change as IR 8547's dates arrive. An asset selected by click, Enter or Space shows its reading, its standing year by year and the files the CBOM says call it. Five broken copies of the document can be checked in the tab, and the schema check must refuse each and say where. `tests/test_r86_cbom_run.py` runs the logic in node: the events in order, a wrong digest or an invalid document failing the run, the replay lighting exactly what has been read, the years against the Python twin, and every broken copy refused by the page's validator and by Python's jsonschema.

**The SBOM tools in CI.** The owner's choices of 2026-11-23, each tool pinned, checked against the SHA-256 GitHub records for its release asset and run offline in the `sbom` job. sbom-utility v1.0.1 checks the CBOM against `schemas/sbom-utility/qsh-cbom-rules.json` (the document's format and serial number, the application, every asset's type, bom-ref, role, properties and evidence, and the dependency entries of the application and the combiner) and fails the job on a broken rule. sbom-tools 0.4.0 reads the CBOM against NIST IR 8547 with `--pqc-mode deadline`, and `scripts/compare_sbom_tools.py` fails the job on any difference from the Validations page's reading that has no review note. sbomqs 2.1.4 (2.1.3 until 2026-12-01) scores the four SBOMs into the job summary and never fails it. sbom-tools' JSON, the comparison and its whole Markdown view are artefacts of every run, kept 90 days. On 2026-11-23 the two readings agreed on 12 assets and differed on 3, each reviewed and kept: the combiner, which sbom-tools dates by the X25519 in its name, and the OPRF and WRK17b, which it dates or fails where IR 8547 does not classify them; sbom-tools gave no verdict on 9. Re-run the same day once the CBOM listed the BFV meter (25 assets), they agree on 13,
differ on the same 3 and sbom-tools gives no verdict on 9. Re-run on 2026-12-03 once the CBOM listed ML-DSA-44 for the C2PA tool (26 assets), they agree on 15 (ML-DSA-44, and BLAKE2s-256, which sbom-tools reads since the asset gained its RFC 7693 OID on 2026-11-30), differ on the same 3 and sbom-tools gives no verdict on 8 (`docs/measurements/sbom-tools-comparison-2026-12-03.json`). The CBOM part of its view is committed as dated tool output, not a compliance statement (`docs/measurements/sbom-tools-0.4.0-cbom-view-2026-12-03.md`); its CRA section, which scores product metadata a cryptography inventory does not carry, is left out. A separate `cdxgen` job runs cdxgen's standalone binary on a copy of `web/` and lists the cryptographic assets it finds beside the CBOM's in its summary; it cannot fail the build. It ran 13.8.0 until 2026-11-30 and 13.9.0 (released 2026-11-27) until 2026-12-19, whose fix for cdxgen issue #4896 (algorithm names in Node.js and OpenSSL spelling, such as `createCipheriv`, `createSign`, `scrypt` and `generateKeyPair`, detected and then dropped; closed on 2026-11-26 by cdxgen/cdxgen#4904, whose commit the 13.9.0 tag contains) it picked up; `web/` makes none of those calls, so the issue explained no row of this comparison. Since 2026-12-19 it runs 13.10.1 (released 2026-12-16; the owner's choice), outside GHSA-ppmx-4m2g-8j3m's range and inside GHSA-6pxq-j9q5-f3j9's, a server-mode issue the one-shot job cannot reach; on 2026-12-20, on the same copy of `web/`, 13.9.0 listed no cryptographic asset and 13.10.1 listed six, SHA-256 and SHAKE256 among the CBOM's. sbom-tools 0.4.0 needs glibc 2.38 or later, so `scripts/ci_local.sh` step 11n runs the two tools only when `QSH_SBOM_UTILITY` and `QSH_SBOM_TOOLS` are set (the latter may wrap a container); without them it prints a SKIP. `tests/test_r86_sbom_tools.py` holds the comparison's logic, the committed records, the workflow's pins and the rules file.

**The CBOM's metadata and CISA's minimum elements.** On the owner's choices of 2026-11-30 the CBOM states its CycloneDX 1.7 lifecycle phase as "pre-build", the phase for a BOM made from source files before any build, which is how `scripts/generate_cbom.py` makes it, and `SECURITY.md` as its security contact. It also states facts the repository already publishes: the organisation (Quantum-Daemons, with its GitHub URL) as the BOM's manufacturer and the application's supplier, the Apache-2.0 licence, the package URL `pkg:github/quantum-daemons/qsmpc-qkd-qhe-ai-hybrid` without a version (the file describes the source tree, not a tag), and the generator as its tool. Two assets gained the OIDs their RFCs assign: ChaCha20-Poly1305 the CMS identifier of RFC 8103 section 3, and BLAKE2s-256 that of RFC 7693 section 4. The other assets without one (CKKS, BFV, the threshold schemes, Shamir sharing, the garbled circuits, the combiner, the OPRF, the CSPRNG and ECDH P-256) have no single standard identifier. The `sbom` job downloads cdx-validate 13.10.1 (13.9.0 until 2026-12-19, every control scoring the same under both on 2026-12-20), cdxgen's validator, checks it against the SHA-256 GitHub records, and scores the CBOM against CISA's 2026 minimum elements for an SBOM; `scripts/check_cdx_validate.py` fails the job on any control whose status differs from `schemas/cdx-validate/cisa-2026-expected.json`, and `scripts/ci_local.sh` step 11o does the same when `QSH_CDX_VALIDATE` is set. On 2026-11-30, 10 of the 14 automatable controls pass. Four fail, each for the reason the expected file gives: the file carries no embedded JSON Signature Format signature, the only kind CISA-MIN-002 reads (it is attested instead, as the next paragraph describes); it has no timestamp, which would make each generation differ from the committed file the tests compare with the generator and from the SHA-256 the site's build records for the CBOM panel; and it has no inventory components to hash or relate, which a cryptography inventory does not list. Four are process questions no single document answers. Before these changes it was 4 of 14. `tests/test_r86_cbom_metadata_and_cdx_validate.py` holds the metadata to its sources, the OIDs to the RFCs, the expected file's completeness and the checker. The lifecycle phase is revisited when CycloneDX 2.0 is published.

**The CBOM's attestation.** On the owner's choice of 2026-12-01, the `cbom-attestation` job signs the CBOM on each push to main: `actions/attest` v4.2.2, pinned by its commit, writes an in-toto statement naming `web/public/cbom/qsh.cdx.json` and its SHA-256, with SLSA build provenance, and signs it through Sigstore under this workflow's identity. No key is kept, and the public transparency log records the repository, the workflow, the commit and the run, not a person. The job skips the signing when this workflow's attestation of the same digest already verifies, so an unchanged CBOM adds no new entry, and it always ends by verifying. A reader checks the file the site serves with `gh attestation verify qsh.cdx.json -R Quantum-Daemons/QSMPC-QKD-QHE-AI-Hybrid --signer-workflow Quantum-Daemons/QSMPC-QKD-QHE-AI-Hybrid/.github/workflows/ci.yml`. cdx-validate's CISA-MIN-002 reads only a JSON Signature Format signature embedded in the file (cdxgen 13.9.0 and 13.10.1, `lib/validator/complianceRules.js`), so it stays failed, as the expected file says; an embedded signature would change the file the tests compare with its generator and the digest the build records. None of these signatures is post-quantum: JSF lists no ML-DSA identifier, and Sigstore's ML-DSA support is still experimental.

**The C2PA tool against c2patool.** On the owner's choice of 2026-12-03 the `python` job downloads c2patool (contentauth/c2patool, Apache-2.0, built on the C2PA SDK; 0.29.1 since 2026-12-20, released 2026-12-11 on c2pa 0.92.8 and ed25519-dalek 3.0.0, after 0.29.0 of 2026-11-12 on c2pa 0.92.0), checks the SHA-256 that GitHub's release record gives for the asset, and `tests/test_r86_c2pa_c2patool.py` has it read the twins that `web/scripts/c2pa_twin.mjs` builds from the tool's own modules. On 2026-12-03 it read the Ed25519 twin as Valid, with `signingCredential.untrusted` the only failure, inside a PNG and a JPEG and as a sidecar. On the ML-DSA-65 twin it matched both hashed URIs and the data hash and failed the claim signature with `algorithm.unsupported` and `claimSignature.mismatch`, since the SDK maps no ML-DSA COSE algorithm (c2pa-rs main at d54c0caf, 2026-12-02). It answered "Unsupported file type" for the text embedding: c2pa 0.92.0 keeps its plain-text handler behind the Cargo feature `unstable_plain_text`, which c2patool 0.29.0 does not enable. The test pins all three answers, so a c2patool that reads ML-DSA or text fails it until the Validations card's sentence changes with it. Its first run found that the SDK asks every signer certificate for an authority key identifier, which C2PA 2.5 section 13.5.1.1 lets a self-signed certificate leave out; the tool's certificate now carries one. c2patool needs glibc 2.38 or later, so on an older machine `QSH_C2PATOOL` can name a wrapper that runs it in a container; unset, the test skips, and `QSH_REQUIRE_C2PATOOL=1`, which CI sets, makes that a failure.

**The regulatory clock as a feed.** On the owner's choices of 2026-12-03 every build writes the Value page's regulatory clock to `/feeds/regulatory-clock.atom` (Atom, RFC 4287) and `/feeds/regulatory-clock.json` (JSON Feed 1.1), from the rows in `web/src/lib/regulatoryClock.ts` (`web/src/lib/regulatoryFeed.ts`, a plugin in `web/vite.config.ts`). They are static files: reading them fetches nothing and counts no one. One entry per row, newest change first, dated by the row's `changed` day, the day it last changed here; the days of the 31 rows of that day were taken from the file's history on 2026-12-03, and the six rows added on 2026-12-06 (RG32) carry that day. `tests/fixtures/regulatory_clock_fingerprints.json` records a SHA-256 of each row's text, and `tests/test_r86_regulatory_feed.py` fails when the rows and the record differ: after changing a row, set its `changed` day and run `python scripts/regulatory_clock_fingerprints.py --write`, which refuses a row whose text changed while its day did not move. The entry ids are tag URIs under the organisation's domain and the links to the page are relative, because the image does not know the host that serves it; both Caddyfiles give the files their media types. The text is dedicated to the public domain under CC0 1.0 (`DATA_LICENSES.md`, section 2b). A month's changes, as a draft to read: `python scripts/regulatory_clock_changes.py --month YYYY-MM` writes a Markdown table of the rows added, changed and removed since the last version before that month, rows from before 2026-12-03 (which carry no id) matched by lane and label. Every cell is a row's value, a field's name, or the old and new values of a row's date, whom it binds and its firmness; the script's own words are the column names and one fixed line (`tests/test_r86_regulatory_clock_changes.py`; the owner's choice of 2026-12-20).

**The SBOMs' metadata.** sbomqs's first scores in CI (2026-11-23) were F, F, D and F. Part of that is deliberate: the generators write reproducibly, with no creation time and no random serial number. Part was wrong: the WASM SBOM said it was created on 1970-01-01, because `SOURCE_DATE_EPOCH=0` stood in for a time. `scripts/generate_sbom.sh` now gives cargo-cyclonedx the commit's time, and `scripts/sbom_metadata.py` fills in what the generators leave out and is the same on every run of a commit: the commit's time where there was none, a serial number derived from the content, the supplier (Quantum Daemons), the same organisation as the BOM's manufacturer, which is CycloneDX's field for the creator of a BOM made by an automated process (a hand-written one names authors), the lifecycle phase "build", the Python SBOM's primary component and the threshold-aggregation module's version. On the 2026-11-23 CI files that lifts sbomqs to 5.01, 5.25, 7.08 and 4.85 (the manufacturer changes none of them). It writes no compositions: an aggregate of "complete" would say no further component or dependency is known to exist, and requirements mode records no dependency graph. The step reads no hash and no licence itself; it copies them from where they are recorded (the owner's choices of 2026-11-23). The web SBOM's component hashes are each package's SHA-512 from `web/package-lock.json`'s `integrity`, the hash of the tarball npm installs: cyclonedx-npm writes the same value on the package's distribution reference, where sbomqs does not look, and the step stops if the two differ (on 2026-11-23 they agreed on all 151 packages, and the web SBOM's score on that day's CI file went from 5.25 to 6.89). The Python SBOM's licences are read in the `python` job, where `requirements.lock` is installed with its hashes: cyclonedx-bom 9.0.0's environment mode, from a venv of its own, writes the installed packages' SBOM before the tests, and the `sbom` job, which waits for that job (about two minutes more wall time), copies each licence onto the same package at the same version. It still runs when the `python` job fails, and its summary then says the licences are missing; it lists, for each SBOM, how many components carry a hash and a licence. The Python SBOM gets no component hash: the lock lists every file of a version, and which one is installed depends on the machine, so the hashes stay on the distribution references where cyclonedx-py puts them. The threshold-aggregation module's SBOM, which `wasm/qsh-fedthresh/sbom.py` writes from `go list`, gives each Go module the SHA-256 of its zip as `go mod download` reports it, the file Go fetched and checked against `go.sum`, and stops if a module has no verified zip; Go's standard library, which ships with Go, has none. `tests/test_r86_sbom_metadata.py` holds the step, its wiring in CI and the module SBOM's hashes, the last against the go command's output replayed.

`scripts/validate_cyclonedx.py` checks all of them against the schema vendored in `schemas/cyclonedx/` (tag 1.7.2, Apache-2.0).

**Known vulnerabilities.** Since 2026-11-23 the `osv` job scans every tracked lockfile, nine that day, with
OSV-Scanner v2.7.1 (Apache-2.0), checked against its release's SHA-256, against the OSV databases downloaded fresh each
run (`scripts/scan_lockfiles.sh`; `scripts/ci_local.sh` runs the same scan on a local copy, or says SKIP).
Exceptions are in `osv-scanner.toml`, each with its reason and a date after which it stops being ignored, and
`tests/test_r86_osv_scan_covers_every_lockfile.py` fails when a tracked lockfile is missing from the scan. The first
scan found golang.org/x/crypto 0.45.0 (advisories in ssh, ssh/agent, knownhosts and openpgp; the threshold-aggregation
module reaches x/crypto only through Lattigo, whose sources import blake2b alone: v6.2.0's then, v6.3.0's too), golang.org/x/sys 0.38.0 (in
x/sys/windows) and rustix 1.1.5 in both Cargo lockfiles; they were moved to x/crypto 0.59.0, x/sys 0.50.0 and rustix
1.1.6, and the module's `go` line to 1.26, which x/crypto 0.59.0 requires. Left as exceptions: bincode 2.0.1, an
"unmaintained" advisory naming no vulnerability, through polytune; and zod 3.25.76 in the net-bench prototype, which is
not part of the demo, through mpc-framework 0.3.0, which requires zod 3 (the fix is in zod 4).

The walkthrough's Pyodide lock (`walkthroughs/pyodide-lock.json`) was outside that list until 2026-12-03: OSV-Scanner reads
no Pyodide lock format, so the script writes its packages out as a Pipfile.lock first, read as locked (a requirements list
would be resolved, and the marimo lock it comes from pairs marimo-base (0.26.0 then, 0.26.1 since 2026-12-04) with msgspec
0.20.0, below the 0.22.0 PyPI's marimo asks for, which fails the resolution and scans nothing). Its first scan found
pymdown-extensions 10.21.3 under
GHSA-9xwg-3r6f-jcx2 and GHSA-gm37-52c6-37mw; `scripts/build_walkthrough.py` now overrides that one wheel with 11.0.2, inside
marimo-base's own range (`>=10.21.2,<12` in 0.26.0 and 0.26.1), and `--check` fails if the lock carries an older one; marimo
0.26.1's lock still ships 10.21.3, so the override stays. It also overrides docutils 0.22.4 (marimo 0.26.1's Pyodide lock)
with 0.23.2, past GHSA-c3cf-rq9c-2hg9 and GHSA-v94f-35v7-v735 (both fixed in 0.23.1), inside marimo's `docutils>=0.16.0`;
`walkthroughs/requirements.lock` pins the same 0.23.2. Pillow 13.0.0's GHSA-rr9w-vmjp-9cg9 is accepted in
`osv-scanner.toml` and `scripts/pip_audit_ignore.json` until 2027-01-22; [the threat model](threat-model.md) gives its reason.

## OSS / submodules

**The maintenance rule, in one place** (owner's choice, 2026-11-05): a dependency's project must have moved within the last
**12 months**, and an advisory with no fix fails a dependency at any age. The window is wide so that a stable cryptographic
library with few releases is not refused for being finished. Commercial use must be allowed.

**Recorded exceptions.** The one to the maintenance window (the owner's choice, 2026-11-08) is `RUSTSEC-2025-0141`: bincode
2.0.1, reached through Polytune, is unmaintained. No vulnerability is reported against it and no fixed version exists, so `wasm/qsh-mpc/deny.toml` ignores that one id. Reopens if a
vulnerability is reported against bincode 2.x, or if Polytune changes the dependency; `.github/workflows/audit.yml` runs `cargo deny` on a schedule.
The advisories with no released fix that are accepted against the rule's second half (zod 3.25.76 in a prototype outside
the demo, and anyio 4.16.0) are listed with their reasons in
[the threat model](threat-model.md#residual-risk--honest-limitations); the two that a lockfile carries, zod and anyio,
are also in `osv-scanner.toml` with RUSTSEC-2025-0141, each ignored until a date. Two liboqs 0.16.0 verifiers that nothing
registers, accepted on 2026-12-01 in the Docker image's C library, which no lockfile records, were closed on
2026-12-11, when the image and the development machine moved to liboqs 0.17.0, which fixes both.

**The GPU tier's licences and the published timings (read 2026-11-08; a reading of the texts, not legal advice).** The cuQuantum SDK's "NVIDIA SOFTWARE LICENSE (version
August 18, 2021)", the CUDA Toolkit EULA and cuTensorNet's shipped LICENSE contain no clause on benchmarks or on publishing results, and CUDA-Q is Apache-2.0, so
the timings in `models-and-benchmarks.md` stand. A different NVIDIA agreement, the enterprise-software license, does bar disclosing benchmark results; it is not the licence these
libraries carry. Re-read on an upgrade: https://docs.nvidia.com/cuda/cuquantum/latest/license.html and https://docs.nvidia.com/cuda/eula/index.html.

Only the two submodules that code actually builds against are vendored:

```bash
QSH_SET=all bash scripts/bootstrap_submodules.sh  # HEonGPU (the GPU CKKS backend) + hpmpc
# The bare command defaults to QSH_SET=min and both entries are tagged `all`, so it adds nothing.
```

Round 17 removed ten others (CQC-QHE, AMLSim, shark, mpyc, oqs-provider, openfhe, SEAL, liboqs,
MP-SPDZ, synthea). None was referenced by any import, script or Dockerfile; five were superseded by
the pip/npm package of the same project; and `.dockerignore` excludes `submodules/` wholesale, so
none of them ever reached an image. Cloning ~10 GB of C++ that nothing links against is a cost with
no matching capability. They remain **cited as upstream work** in
[`references/REFERENCES.md`](../references/REFERENCES.md), which is the accurate relationship - using a
library through its published package does not require vendoring its source tree.

| Dependency | How it is used | How it is obtained | License | Locked, and its release |
|---|---|---|---|---|
| `liboqs-python` | PQC ML-KEM / ML-DSA. liboqs 0.17.0 (released 2026-12-09), in the Docker image and on the development machine (built from the same tag with the same flags, 2026-12-11), also builds SLH-DSA (in liboqs since 0.15.0), CROSS and HQC by default; Classic McEliece is off by default from 0.17.0. No code here registers them, and the MCP channel verifies only with the sender's own algorithm; 0.17.0 fixes the advisories 0.16.0 had in the CROSS and SLH-DSA verifiers (GHSA-454p-339c-wp9p, GHSA-4v62-6gqr-8xw7) | pip; the C library built from the 0.17.0 tag in `docker/Dockerfile.api` | MIT | 0.16.0.2, 2026-10-28 |
| `pysodium` | libsodium's ristretto255 for the full deployment's RFC 9497 OPRF PSI (`qsmpc/oprf.py`, Round 85); without the system library the OPRF falls back to its pure-Python code, which is not constant-time, and the run says so (`psi_oprf_backend`) | pip, over the system libsodium 1.0.18 (`libsodium23` in `docker/Dockerfile.api` and CI; EL9 `libsodium`) | BSD-2-Clause (libsodium: ISC) | 0.7.19, 2026-10-17 |
| `tenseal` | CKKS (default FHE backend). It bundles its own SEAL: 4.1.1 in 0.3.16, the version the venv runs, and 4.3.3 from 0.3.17 on, which the `>=0.3.15` floor admits; both predate SEAL 4.4.0 | pip | Apache-2.0 (over Microsoft SEAL, MIT) | 0.3.18, 2026-09-12 |
| `openfhe` | CKKS + approximate bootstrapping | pip; on RHEL 9 build with [`env/build_openfhe_el9.sh`](../env/build_openfhe_el9.sh) | BSD-2-Clause | 1.6.1.0.24.4, 2026-10-27 |
| `mpyc` | **non-linear MPC** - Shamir ReLU/argmax, the hybrid's non-linear half | pip | MIT | 0.11, 2026-02-09 |
| `pennylane` | variational quantum layers (QFL, QML-IDS) | pip | Apache-2.0 | 0.45.1, 2026-06-26 |
| `qiskit` / `qiskit-aer` | circuit authoring + state-vector simulation | pip | Apache-2.0 | 2.6.2, 2026-11-05 / 0.18.2, 2026-10-26 |

The last column is the version `requirements.lock` pins and the date PyPI gives for that release, read 2026-11-10; each is the newest on PyPI that day, so every row
has a release inside the last year, as the maintenance rule above asks. A development venv can lag the lock: this machine's ran TenSEAL 0.3.16, Qiskit 2.5.1 and Qiskit Aer
0.17.2 that day, while CI and the Docker image install from the lock. TenSEAL 0.3.18's notes name no SEAL bump after 0.3.17's move to 4.3.3.

HEonGPU builds the GPU CKKS backend and hpmpc is vendored for the GPU MPC measurement of 2026-11-06 (`scripts/bench_hpmpc_gpu.sh`), which no stage runs; their pins,
licences, what the HEonGPU build links and the unlicensed submodule one level below hpmpc are in
[`DATA_LICENSES.md`](../DATA_LICENSES.md#6a-git-submodules).

**Client-side / AI OSS (npm, all commercial-OK):** `@noble/post-quantum` **0.8.0** (MIT, 2026-12-08) for
in-browser ML-KEM and ML-DSA, with `@noble/curves`, `@noble/hashes` and `@noble/ciphers` at 2.5.0: 0.8.0 depends on
curves and hashes 2.5.0 exactly, and ciphers moves with them (Round 85: moved together, so one copy of each is
bundled). From 0.8.0 an ML-DSA or SLH-DSA signature of the wrong length makes `verify` throw instead of returning
false; every verify path here that takes outside input treats that as a rejection. The pin
matters: **0.2.1 accepted all 2,595 malformed encapsulation keys** in the C2SP/CCTV modulus set,
because its polynomial coder took the compression path for
$`d = 12`$ where FIPS 203 specifies plain ByteEncode12/ByteDecode12, making the section 7.2 modulus check
a no-op. 0.6.1, 0.7.0, 0.7.1 and 0.8.0 reject all 2,595, and `npm run check:pqc` asserts it - now with a
keygen/encapsulate/decapsulate round trip and the FIPS 203 Table 3 ciphertext lengths on the same
line, because the rejection count alone reads identically for a working library and a totally broken
one.

**Moved from 0.6.1 to 0.7.0 in Round 56, and what that release is NOT.** `^0.6.1` does not admit
0.7.0 - a caret on a 0.x version means `>=0.6.1 <0.7.0` - so this was a deliberate bump, verified by
running `check:pqc` unmodified against 0.7.0: identical rejection counts, identical key/ciphertext
/signature sizes, exit 0. The breaking changes do not reach this project (the removed hybrid aliases
and `utils.afunction` appear zero times here) and the argument order is unchanged. **Its
`MultiplyNTTs` note is a PERFORMANCE fix, not a security one** - 0.7.0's own comment says the wide
intermediate "forc[es] JS engines into slow float fmod", and 0.6.1 reduces before truncating, so
0.6.1 is not numerically wrong. Recorded because that changelog line reads like a vulnerability and
would otherwise be transcribed as one. What 0.7.0 genuinely improves for this repo's usage: ML-DSA
draws randomness before decoding the secret key, and ML-KEM detaches the caller's public key before
caching. Note the honest scope: noble
is self-audited and carries no side-channel protection, so this is conformance evidence, not
production assurance. Also `node-seal` 7.1.0, which bundles **Microsoft
SEAL 4.7.3** (its README: "powered by Microsoft SEAL 4.7.3"), the lock's version since Round 86's batch 36. Until then
it held node-seal 7.0.0 (2025-11-08), which bundles SEAL 4.1.2. SEAL 4.7.3 (2026-11-28) is upstream's newest, and its
one change fixes BGV addition and subtraction of ciphertexts with different correction factors (issue #768, read on
GitHub on 2026-11-29); this project uses SEAL's CKKS and BFV only (its BGV is Lattigo's), so 4.7.3 moves no exposure
here. node-seal's main branch merged SEAL 4.7.2 on 2026-10-31 (PR #168; its `CHANGES.md` names the release 7.1.0).
**node-seal 7.1.0 was released on 2026-12-05** (the GitHub release and npm, with a provenance attestation; its
`CHANGES.md` at the tag read on 2026-12-06): SEAL 4.7.3, from s0l0ist's fork at `cff6afe` (upstream v4.7.3 and the
fork's WebAssembly kernels); CKKS encoding rejects NaN and infinities, and Base64 loading rejects malformed input;
`jsArrayFromVecModulus()` and `vecFromArrayModulus()` are renamed `modulusValues()` and `modulusVectorFromArray()`, and
`Ciphertext.correctionFactor()` returns BGV's correction factor as a `bigint`. `clientFHE.ts` calls none of these and is
unchanged byte for byte. On 2026-12-06 the owner chose to move from 7.0.0 (SEAL 4.1.2) to 7.1.0, so the browser has
run 7.1.0 since Round 86's batch 36, with the page's CKKS parameters and `clientFHE.ts` unchanged. **What a browser needs.** Its README asks for WebAssembly SIMD128, WebAssembly exception
handling and BigInt typed arrays. Counted in the code section of both builds' `.wasm` files on 2026-12-06: 7.1.0 has
13,828 SIMD instructions (7.0.0 none), and both versions throw with the exnref form of exception handling
(`try_table` and `throw_ref`, no legacy `try` or `catch`). So the CKKS paths need Chrome 137, Firefox 131 or Safari 18.4
or later, as they already did on 7.0.0; SIMD128 alone dates from Chrome 91, Firefox 89 and Safari 16.4 (webassembly.org's
feature table, read 2026-12-06). `bash scripts/audit_deps.sh seal`, which the audit workflow runs daily, fails once
npm's newest node-seal is not the one locked. The upgrade reran `tests/test_r84_medtel_ckks_decrypts_only_outputs.py`,
`tests/test_r86_private_inference_review.py` and every CKKS check. One check belongs to the upgrade itself
(review PI-14): that the masked slots' imaginary parts carry double-precision round-off only, which
is what lets `clientFHE.ts` flood the real parts alone. It had been shown on TenSEAL's SEAL, whose
encoder node-seal shares, and not on node-seal's build, whose `decodeFloat64` returns real parts only.
A real slot vector encodes to coefficients with $`m_i = -m_{N-i}`$, so `web/scripts/check_ckks_real_encoding.mjs`
checks it on node-seal itself without its decoder: it reads each plaintext's coefficients through SEAL's integer
inverse NTT (a transparent ciphertext in the `allows` build) and the CRT. The page's four mask layouts and a weights and an
input vector at $`2^{40}`$ encode to exactly antisymmetric coefficients, none of 8,191 pairs differing, so their encoding
error is exactly real; and on a product shaped like the page's, decrypted there without the flood and evaluated by the
check's own canonical embedding (slot $`i`$ at $`\zeta^{3^i}`$, SEAL's generator 3), the masked slots' imaginary parts
stay below $`10^{-14}`$ (at most $`2.7 \times 10^{-15}`$ over eight runs each on 7.0.0 and 7.1.0) while their real
residual, the part the flood covers, is above it. `CHANGES.md`
calls **4.4.0 a "Critical security update: all users should upgrade ... as soon as possible"**, which
hardened untrusted deserialization and fixed native memory-safety and concurrency defects across
ciphertext evaluation; 4.4.3 fixes null-output-pointer dereferences and C++ exceptions leaking across
the **C API** boundary (issues #753-#755); 4.4.4 adds input validation to several evaluator
functions; and 4.7.2 fixes an off-by-one in the rejection sampling of `util::sample_poly_uniform`,
which made its output very slightly non-uniform. Read in SEAL's source on 2026-11-14: v4.1.2, the version node-seal 7.0.0
bundles, bounds the draw at `max_random - barrett_reduce_64(max_random, modulus) - 1`, and v4.7.2 drops the `- 1`, so
each draw rejects one 64-bit value more than it needs to; by this project's reading one residue loses one of its
preimages, a statistical distance from uniform of about $`2^{-64}`$ per coefficient, far below any security margin. The C-API items do not reach a WASM build, but
deserialization, ciphertext evaluation and sampling are core C++, so 4.4.0's two most serious items
and 4.7.2's sampling fix **did** reach node-seal 7.0.0's build; 7.1.0 carries all of them. Full
analysis and what it means for this demo: [`docs/deliverable-verification.md`](deliverable-verification.md)
and [`docs/threat-model.md`](threat-model.md). **No CVE and no GHSA advisory
exists for SEAL**, so the version is recorded as a fact and no vulnerability is claimed.
Beside node-seal (SEAL compiled to WASM for CKKS, MIT), the demo's real in-browser FHE/MPC uses
`polytune` with `garble_lang` (sine-fdn, garbled-circuit 2PC, MIT; built from `wasm/qsh-mpc`, its
third-party notices served at `/licenses/qsh-mpc.txt`); the page also uses Lattigo v6.3.0 (Tune Insight, Apache-2.0; built from `wasm/qsh-fedthresh`, its notices served at `/licenses/qsh-fedthresh.txt`) for threshold CKKS and BGV in the medical page's aggregation comparison; `onnxruntime-web` (MIT) for the published industry models (the notices of every npm package in the page's JavaScript, the workers' included, are written at build time to `/licenses/js-bundle.txt` and linked from the sidebar); `@huggingface/transformers` +
`@mlc-ai/web-llm` (Apache-2.0) for in-browser AI; `mcp` Python SDK (MIT) + the official
`@modelcontextprotocol/server-filesystem` (MIT and Apache-2.0, moving from one to the other) for the real MCP server (full deployment). Full table
+ dataset licenses in [`DATA_LICENSES.md`](../DATA_LICENSES.md).

**Originality note:** the GPU CKKS backend is this project's binding over the *upstream* HEonGPU
(`native/heongpu_py`, `scripts/build_heongpu.sh`, `qsh.fhe.backends.HeongpuBackend`).
