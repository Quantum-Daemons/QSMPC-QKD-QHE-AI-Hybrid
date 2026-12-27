# QSMPC, QKD, QHE, AI - Quantum-Safe Hybrid Orchestration

> An end-to-end orchestration **security layer** that chains **QKD -> QSMPC -> QHE/FHE ->
> privacy-preserving AI** on a **PQC-first hybrid** foundation, with industry use cases
> (finance / healthcare / genomics / telecom-defence / **satellite**) and a DeFi lending check, a **classical-vs-quantum
> benchmark** (latency, accuracy, a **security posture table**, and an
> animated **architecture simulator** per use case), and a researcher/business-facing **SPA** that runs **entirely
> client-side** in public-demo mode.

License: **Apache-2.0**, Python **3.12**, GPU: **NVIDIA RTX PRO 6000 Blackwell + CUDA 13**

This is a **research / proof-of-concept**: real implementations where tractable, honest simulation
where not. Claims are cited to primary sources in [`references/`](references/REFERENCES.md), and
the corrections the checks have made are recorded in
[`docs/deliverable-verification.md`](docs/deliverable-verification.md) and
[`docs/verification-log.md`](docs/verification-log.md).

**So the claim is the composition, not either half:** PQC key establishment to a simulated QKD link
(it yields a key length, not key bytes) to secure multiparty computation to homomorphic evaluation to
model inference, chained end to end in one browser tab with zero server compute, in the client-only build the public demo ships. The two MPC parties
are notional and the quantum channel is simulated, because no browser API for QKD exists. What is
and is not new, the positioning (quantum-safe, not quantum-advantage) and the four workstreams:
[`docs/use-cases.md`](docs/use-cases.md).

---

## At a glance

| Area | What runs | Real or simulated | What it is checked against |
|---|---|---|---|
| Post-quantum cryptography | ML-KEM-768 + X25519 hybrid key agreement, ML-DSA-65 signatures | real, in the browser and in Python | FIPS 203 and FIPS 204; NIST's ACVP cases for ML-KEM-768 (10) and for ML-DSA-65 (10 keyGen, 15 sigVer); Project Wycheproof's ML-DSA-65 verification cases (29) and X25519 low-order points (31) |
| QKD on fibre | BB84 decoy-state and E91; the BB84 key is a finite key (Rusca et al. 2018's formula) over a privacy-amplification block of $`10^{7}`$ key-basis bits, E91's stays asymptotic | simulated channel, real bounds | Ma et al. 2005; Rusca et al. 2018 Table I (this project's one-decoy 26, 46 and 56 dB rows: up to 3 percent above, 6 percent below, 22 percent below); Yin et al. 2020's Chernoff-type statistics |
| QKD from a satellite | Micius downlink; the key is the finite key of one pass; a trusted relay and a constellation | simulated | Liao et al. 2017's pass (detections within 1 percent; the key 0.75 of theirs on one basis, 1.50 on both, as they keyed it), 23 measured Micius nights, Lim et al. 2014 |
| QRNG | quantum-measurement simulation with SP 800-90B health tests and seeded or seedless extraction | simulated source, real tests | NIST SP 800-90B |
| Private inference | CKKS linear layers (node-seal) and a garbled-circuit 2PC for the argmax (Polytune); on the medical CNN's layer-by-layer path ReLU and pooling run in plaintext between its encrypted layers, and a separate run puts one held-out image through the same CNN with its ReLUs and argmax in garbled circuits; the published chest X-ray model runs split, its network up to the 512 pooled features in the clear and its own last layer under CKKS; and a square-activation student runs end to end under CKKS with no layer decrypted, in its own context ($`N = 8{,}192`$ or $`16{,}384`$) | real protocols, notional parties | plaintext against CKKS on the same inputs |
| QSMPC | a semi-honest set intersection on RFC 9497's OPRF over ristretto255 (not post-quantum) and secure summation; quantum forms in the full deployment | computed in the browser with both parties in one tab (notional parties), simulated quantum forms | the plaintext result; the RFC 9496 and RFC 9497 test vectors, in Python and in the browser |
| QHE and QML | quantum one-time pad, an untrained Clifford+T comparison circuit, trained QCNNs (run in the clear, or with their input under CKKS as a linear form), a QML intrusion detector | simulated circuits | the QCNNs against a logistic-regression baseline on the same split |
| Models | twenty-one published models: nineteen run with ONNX Runtime in the browser, two only from their weights files (the compact GNN under CKKS and garbled circuits, the 3D nodule student under CKKS from the site's copy), and nine of the nineteen from their weights files as well (under CKKS: the medical CNN student and square student and the satellite forecaster student from the Hub, the OPS-SAT student, the telecom student, the federated 5G-NIDD detector and the chest X-ray model's last layer from the site's copies, and the medical client encoder's head on its encoder's latents; under CKKS and garbled circuits: the finance MLP); each page with a published ONNX graph (all but genomics and DeFi) also runs its fp32 graphs on WebGPU beside WASM on request, value by value ([measured](docs/models-and-benchmarks.md#the-published-graphs-on-webgpu-beside-wasm-measured)) | real inference | per-model metrics and model cards |
| Agentic AI | a small language model in the browser over a quantum-safe MCP channel | real | a signed, sealed `tools/call` request in the browser (no tool runs); signed tool results in the full deployment |

What each step hides, in the browser and in the full deployment:
[`docs/threat-model.md`](docs/threat-model.md#what-each-step-protects-in-the-browser-and-in-the-full-deployment).
How the QKD keys are counted, and checked against Rusca et al.'s table and the flown keys:
[`docs/models-and-benchmarks.md`](docs/models-and-benchmarks.md#the-qkd-key-blocks).

---

## Architecture

```mermaid
flowchart TB
  CFG["config: defaults.py, link profiles, validation sets"]
  UI["Pages: React + Vite SPA"] --> CC["clientCompute: one pipeline, data to signed result"]
  CFG -->|export_config.py| CC
  CC --> BR
  subgraph BR["Runs in the browser: the public demo, no server compute"]
    PQC["PQC: ML-KEM-768 + X25519, ML-DSA-65"]
    QKD["QKD: simulated channel, finite-key bounds"]
    FHE["CKKS: node-seal"]
    MPC["2PC: Polytune, WASM"]
    ONNX["Models: ONNX Runtime Web, weights from the Hugging Face Hub"]
    MCP["Agent: MCP channel, a small LM"]
    PQC ~~~ FHE ~~~ ONNX
    QKD ~~~ MPC ~~~ MCP
  end
  UI -.->|full mode| SRV
  subgraph SRV["Full deployment, optional"]
    API["FastAPI: REST and WebSocket"] --> ORCH["qsh.orchestration: the same pipeline, reading the config directly"]
    ORCH --> MOD["qsh: pqc, qkd, qrng, qsmpc, qhe, fhe, mpc, qml_ids, models, mcp"]
  end
```

Both columns run one pipeline from one config: `scripts/export_config.py` bakes the Python defaults
into the browser, and cross-language tests hold the two implementations to each other. More:
[`docs/architecture.md`](docs/architecture.md).

### How a run flows

```mermaid
flowchart TB
  subgraph S1["1. Set up the session"]
    direction LR
    D["Data"] --> H["PQC handshake: ML-KEM-768 + X25519"] --> K["QKD key: rate and finite key, simulated"]
  end
  subgraph S2["2. Compute without revealing the data"]
    direction LR
    C["QSMPC: PSI or secure sum"] --> I["Private inference: CKKS + 2PC"] --> Q["QSMPC-FHE comparison"]
  end
  subgraph S3["3. Report"]
    direction LR
    R["Result"] --> SG["Signed with ML-DSA-65"]
  end
  S1 --> S2 --> S3
```

| Use case | Industry | Its own stages |
|---|---|---|
| `finance_aml` | finance, AML | PSI over cross-bank blacklists (the count of shared accounts, as it would be published, with differential privacy at $`\varepsilon = 1`$), federated training, FHE fraud inference |
| `medical_fl` | healthcare | federated training across four real hospitals (UCI Heart Disease, FLamby's benchmark: each alone, federated, pooled) with pairwise masks whose seeds each pair of hospitals agrees by ML-KEM-768 with X25519 (no dropout recovery, no public-key authentication), and on request the same federation aggregated under CKKS with one shared key (NVIDIA FLARE's design) and under threshold CKKS and BGV (Lattigo, compiled to WebAssembly), side by side, and a record-level differential-privacy arm (distributed discrete Gaussian inside the masks, $`\varepsilon`$ from 8 to 1, and once more inside threshold BGV on request); private inference: the encrypted CNN reads a held-out BreastMNIST image in the browser, and the square student reads one with no layer decrypted in between, as a 3D student does with a 28 mm chest CT crop around a nodule from LIDC-IDRI (drawn as three planes with its exact contribution map) |
| `genomics` | genomics | secure summation of pooled allele counts, released with differential privacy at an $`\varepsilon`$ chosen on the page (the cohorts' exact discrete Gaussian noise inside the sum, and on request the same contributions summed under threshold BGV), FHE |
| `telecom_ids` | telecom, defence | simulated QKD with an optional eavesdropper, an intrusion detector (classical in the browser; the QML-IDS workstream's quantum models are recorded beside the published random forest) |
| `satellite_comms` | satellite | simulated free-space QKD over a model of the Micius downlink, a two-way QSDC feasibility check with an inline eavesdrop check, and one-way quasi-QSDC under a pre-shared key where that check cannot close |
| `defi_lending` | DeFi, lending | a simulated month of a lending pool with Aave V3's mechanics re-derived; at chosen hours the pool checks a borrower's margin under CKKS and takes its sign in a garbled circuit, with a separate key holder by default; and the same check on FHEVM, modelled from Zama's documentation (nothing of Zama's runs). Browser demo only, no QKD; beside the check, on a card of its own, a pre-registered QCNN on Aave V3 liquidations, trained offline and not encrypted |

Each use-case page also sets its published figures beside this project's offline measurement and the run, with a
verdict whose rule is written in `web/src/lib/publishedComparisons.ts` (reproduced, differs, no spread, a reference
of another method, or not comparable, with the reason), and shows every published model's re-scoring in the tab, not
only the selected one's. Each card's rows download as CSV and JSON, and a run downloads as one results file whose
ML-DSA-signed record verifies from the file alone (`tests/test_r86_results_bundle.py`); no key, no mask seed and no
party's own contribution is in it. The Models section is in tabs, an overview first.

Each use case's implementation, stage by stage: what runs it in the browser, and where the full
deployment differs. Open a section to see its flowchart.

<details>
<summary>Finance: cross-bank anti-money laundering</summary>

<!-- figure: uc-finance_aml -->
```mermaid
flowchart TB
  D["Data: AMLworld HI-Small test-window transactions, synthetic; PaySim rows for the federated step"]
  H["PQC handshake: ML-KEM-768 + X25519, HKDF-SHA256"]
  K["QKD: simulated BB84 decoy-state, or E91, over fibre"]
  Q{"Key possible? BB84 and E91: secure key bits above 0"}
  N["No QKD key: the session rests on PQC"]
  L["Key length: BB84 finite key of a 1e7-bit block, E91 asymptotic; the full deployment mixes 256 bits or more into the session key"]
  P["PSI: OPRF (RFC 9497, ristretto255-SHA512) over two banks' generated account lists"]
  MP["PSI among 3 to 5 banks under MPC: one garbled circuit (Polytune), 8 generated accounts each"]
  FL["Federated training, in the browser: 4 clients, 6 rounds of FedAvg, pairwise masks"]
  I["Private inference: the square network end to end under CKKS (node-seal, A2, Web Workers), garbled-circuit argmax (Polytune)"]
  MM["The published MLP on one held-out row: CKKS layers, ReLUs and argmax in garbled circuits"]
  X["Explainability: exact quadratic SHAP of the square network, signed"]
  M["Published model: finance_aml.gbm on ONNX Runtime Web"]
  C["QSMPC-FHE comparison: untrained QOTP and Clifford+T circuit, T-gates counted"]
  S["Result signed with ML-DSA-65"]
  D --> H
  H --> K
  K --> Q
  Q -->|no| N
  Q -->|yes| L
  N --> P
  L --> P
  P --> MP
  MP --> FL
  FL --> I
  I --> MM
  MM --> X
  X --> M
  M --> C
  C --> S
```

</details>

<details>
<summary>Healthcare: federated training and private inference</summary>

<!-- figure: uc-medical_fl -->
```mermaid
flowchart TB
  D["Data: Wisconsin breast-cancer measurements, 569 rows, real"]
  H["PQC handshake: ML-KEM-768 + X25519, HKDF-SHA256"]
  K["QKD: simulated BB84 decoy-state, or E91, over fibre"]
  Q{"Key possible? BB84 and E91: secure key bits above 0"}
  N["No QKD key: the session rests on PQC"]
  L["Key length: BB84 finite key of a 1e7-bit block, E91 asymptotic; the full deployment mixes 256 bits or more into the session key"]
  FL["Federated training: 4 real hospitals (UCI Heart Disease), 15 rounds of FedAvg, pairwise masks; each alone and pooled beside it"]
  I["Private inference: CKKS linear layer and an encrypted 4x14x14 CNN (node-seal), garbled-circuit argmax"]
  X["Explainability: exact linear SHAP, signed"]
  M["Published model: medical_fl.resnet18 on a BreastMNIST image, ONNX Runtime Web"]
  C["QSMPC-FHE comparison: untrained QOTP and Clifford+T circuit, T-gates counted"]
  S["Result signed with ML-DSA-65"]
  D --> H
  H --> K
  K --> Q
  Q -->|no| N
  Q -->|yes| L
  N --> FL
  L --> FL
  FL --> I
  I --> X
  X --> M
  M --> C
  C --> S
```

</details>

<details>
<summary>Genomics: pooled allele counts</summary>

<!-- figure: uc-genomics -->
```mermaid
flowchart TB
  D["Data: 30 real 1000 Genomes individuals, PGS000783 weights over 158 of its 162 variants"]
  H["PQC handshake: ML-KEM-768 + X25519, HKDF-SHA256"]
  K["QKD: simulated BB84 decoy-state, or E91, over fibre"]
  Q{"Key possible? BB84 and E91: secure key bits above 0"}
  N["No QKD key: the session rests on PQC"]
  L["Key length: BB84 finite key of a 1e7-bit block, E91 asymptotic; the full deployment mixes 256 bits or more into the session key"]
  P["Secure sum of 4 cohorts' allele counts at one variant, in a field above any total they can reach: additive shares mod p in the browser, QSMS with analytically sampled outcomes in the full deployment"]
  I["Private inference: the full 158-variant score under CKKS (node-seal), then the 90th-percentile cut by a garbled-circuit argmax"]
  X["Explainability: exact linear SHAP, signed"]
  M["Published model: none on the Hub (the score ships with the page)"]
  C["QSMPC-FHE comparison: untrained QOTP and Clifford+T circuit, T-gates counted"]
  S["Result signed with ML-DSA-65"]
  D --> H
  H --> K
  K --> Q
  Q -->|no| N
  Q -->|yes| L
  N --> P
  L --> P
  P --> I
  I --> X
  X --> M
  M --> C
  C --> S
```

</details>

<details>
<summary>Telecom and defence: intrusion detection on a QKD link</summary>

<!-- figure: uc-telecom_ids -->
```mermaid
flowchart TB
  D["Data: synthetic QKD-attack telemetry, 7 attacks and normal"]
  H["PQC handshake: ML-KEM-768 + X25519, HKDF-SHA256"]
  K["QKD: simulated BB84 decoy-state, or E91, with an optional intercept-resend eavesdropper; OptiQKD tunes it when switched on"]
  Q{"Key possible? BB84 and E91: secure key bits above 0"}
  N["Eavesdropper or noise: no QKD key, the session rests on PQC"]
  L["Key length: BB84 finite key of a 1e7-bit block, E91 asymptotic; the full deployment mixes 256 bits or more into the session key"]
  IDS["IDS stage: an 8-class classical softmax detector trained in the browser, scored by macro-F1"]
  X["Explainability: exact linear SHAP, signed"]
  I["Private inference: the published CKKS student on one held-out row, every score masked, its argmax in a garbled circuit (Polytune)"]
  M["Published model: the random forest for QKD attacks, on ONNX Runtime Web"]
  C["QSMPC-FHE comparison: untrained QOTP and Clifford+T circuit, T-gates counted"]
  S["Result signed with ML-DSA-65"]
  D --> H
  H --> K
  K --> Q
  Q -->|no| N
  Q -->|yes| L
  N --> IDS
  L --> IDS
  IDS --> X
  X --> I
  I --> M
  M --> C
  C --> S
```

</details>

<details>
<summary>Satellite: simulated free-space QKD and direct telemetry</summary>

<!-- figure: uc-satellite_comms -->
```mermaid
flowchart TB
  D["Data: OPS-SAT-AD telemetry segments, real"]
  H["PQC handshake: ML-KEM-768 + X25519, HKDF-SHA256"]
  V{"Satellite in view, 10 degrees or more?"}
  NV["Out of view: no QKD key and no QSDC; the anomaly score still runs"]
  K["Free-space QKD, simulated: a model of the Micius downlink, BB84 with a vacuum state, or E91; OptiQKD tunes it when switched on"]
  L["Key length: BB84 finite key of one pass, Lim et al. 2014, E91 asymptotic; the full deployment mixes 256 bits or more"]
  QD{"Two-way QSDC: secrecy capacity positive?"}
  NA["Two-way QSDC aborts: link budget too small, an eavesdropper detected, or, in the full deployment, too few check carriers to certify an error rate"]
  QS{"One-way quasi-QSDC: a key pool holding the frame, a positive key rate, and the message decodes?"}
  QT["Telemetry sent one way under the pre-shared key, simulated"]
  F["Nothing sent over the quantum channel: the telemetry falls back to the PQC session key"]
  T["Telemetry sent directly over the simulated quantum channel"]
  A["Anomaly score, the published model satellite_comms.telemanom, CKKS checks of both published students and the trained QCNN's tree network under CKKS, in the browser; the full deployment also scores a bundled OPS-SAT-AD segment under CKKS, whatever QSDC did"]
  X["Explainability: exact linear SHAP, signed"]
  C["QSMPC-FHE comparison: untrained QOTP and Clifford+T circuit, T-gates counted"]
  S["Result signed with ML-DSA-65"]
  D --> H
  H --> V
  V -->|no| NV
  V -->|yes| K
  K --> L
  L --> QD
  QD -->|no| NA
  QD -->|yes| T
  NA --> QS
  QS -->|yes| QT
  QS -->|no| F
  QT --> A
  F --> A
  T --> A
  A --> X
  X --> C
  C --> S
```

</details>

### The QKD key

```mermaid
flowchart TD
  CH["Channel: fibre loss, or a satellite pass"] --> G["Gains and errors per intensity"]
  G --> A["Asymptotic decoy bound: the rate per pulse sent"]
  G --> BL["Counts of a block: 1e7 key-basis bits on fibre, one pass from a satellite"]
  BL --> F["Finite key: Rusca et al. 2018, or Lim et al. 2014 with a vacuum state"]
  F --> W{"Where does the run execute?"}
  W -->|"in the browser, the public demo"| BR["A key length only: the session rests on PQC"]
  W -->|"full deployment"| T{"256 bits or more?"}
  T -->|yes| X["Mixed into the session key: HKDF-SHA256"]
  T -->|no| P["The session rests on PQC alone"]
```

The browser simulates the channel and reports the key length it would carry, but derives no key
material from it, so the public demo's session key is always the PQC one. The full deployment
derives a 256-bit QKD key from the simulated sifted bits and mixes it into the session key.

---

## Pages

```mermaid
flowchart LR
  O["Overview"] --- V["Introduction and Value"]
  O --- VA["Validations"]
  O --- E["E2E Orchestration"]
  O --- U["Use cases"]
  U --- F["Finance - AML"]
  U --- M["Medical - FL"]
  U --- G["Genomics"]
  U --- T["Telecom / Defense"]
  U --- ST["Satellite: Downlink and Network tabs"]
  U --- DL["DeFi lending"]
```

| Page | Route | What it shows |
|---|---|---|
| Overview | `/` | the architecture at a glance, the four workstreams, what is real and what is simulated |
| Introduction and Value | `/value` | what is and is not new, the prior art checked, and why now: the regulatory clock |
| Validations | `/validations` | in the browser: the PQC primitives, a BB84 run with an eavesdropper, NIST ACVP cases, network key schedules, an MCP agent call and C2PA manifests signed with ML-DSA-65; the CBOM read against IR 8547; and two recorded results, a garbled-circuit argmax measured over a network and the models' privacy audits |
| E2E Orchestration | `/orchestration` | the pipeline of any use case or the generic demo, run live (start, pause, step, stop), in two tabs: the architecture canvas, and the stage order with the stages only the full deployment adds |
| Use cases | `/usecases` | the five industry use cases and the DeFi lending check |
| A use case | `/usecase/<id>` | an animated architecture simulator, the run's metrics and security facts, the benchmark, the models, an MCP panel; the satellite page adds the Network tab |
| Python walkthrough | `/walkthrough/`, redirected on the demo to an origin of its own | a marimo notebook, run in the tab by Pyodide, that checks the flows the published 5G-NIDD file holds twice; linked from the 5G-NIDD card, 47 MB, fetched only if opened ([`references/notebook-walkthroughs.md`](references/notebook-walkthroughs.md)) |

<table>
<tr>
<td><img src="docs/images/overview.jpg" alt="Overview page" width="420"><br>Overview</td>
<td><img src="docs/images/value.jpg" alt="Introduction and Value page" width="420"><br>Introduction and Value</td>
</tr>
<tr>
<td><img src="docs/images/validations.jpg" alt="Validations page after an ML-KEM and a BB84 run" width="420"><br>Validations, after an ML-KEM and a BB84 run</td>
<td><img src="docs/images/orchestration.jpg" alt="E2E Orchestration page after a run, Architecture tab" width="420"><br>E2E Orchestration, after a run</td>
</tr>
<tr>
<td><img src="docs/images/usecases.jpg" alt="Use cases index" width="420"><br>Use cases</td>
<td><img src="docs/images/usecase-finance.jpg" alt="Finance AML use case after a run" width="420"><br>Finance - AML</td>
</tr>
<tr>
<td><img src="docs/images/usecase-medical.jpg" alt="Medical FL use case after a run" width="420"><br>Medical - FL</td>
<td><img src="docs/images/usecase-genomics.jpg" alt="Genomics use case after a run" width="420"><br>Genomics</td>
</tr>
<tr>
<td><img src="docs/images/usecase-telecom.jpg" alt="Telecom and defense use case after a run" width="420"><br>Telecom / Defense</td>
<td><img src="docs/images/usecase-satellite.jpg" alt="Satellite use case after a run" width="420"><br>Satellite, Downlink tab</td>
</tr>
<tr>
<td><img src="docs/images/usecase-satellite-network.jpg" alt="Satellite Network tab: a pass, the measured nights, the relay" width="420"><br>Satellite, Network tab</td>
<td><img src="docs/images/usecase-defi.jpg" alt="DeFi lending use case after a run" width="420"><br>DeFi lending</td>
</tr>
</table>

The images are captured from the deployed demo, after its pages are checked, by
[`web/scripts/capture_screenshots.mjs`](web/scripts/capture_screenshots.mjs), which also runs against
a local client-only build, so they can be regenerated with each change. Every page is also scanned
after its run, locally and in CI, for text over text, out of its box or cut off by its chart, and for
content wider than its box ([`web/scripts/check_text_overlap.mjs`](web/scripts/check_text_overlap.mjs)).

---

## Quickstart

```bash
bash env/setup_venv.sh && source .venv/bin/activate   # Python 3.12 venv and the core stack
pip install --require-hashes --extra-index-url https://download.pytorch.org/whl/cpu \
  -r requirements.lock                                 # the lock CI installs; the suite needs torch and xgboost
make test                                              # the test suite, slow tests deselected
bash scripts/build_wasm.sh                             # the wasm modules the SPA imports (needs Docker)
cd web && npm ci && npm run dev                        # the SPA at http://localhost:5173
```

The full deployment adds the optional tiers and the backend:

```bash
pip install -r requirements-ai.txt -r requirements-fhe.txt -r requirements-api.txt
uvicorn api.main:app --port 8000
python -m qsh.orchestration.pipeline --usecase finance_aml --out results/
```

The GPU, FHE, MPC, Rust/WASM and dependency notes, the upstream submodules and the languages each
part is written in: [`docs/development.md`](docs/development.md).

### Development workflow

<!-- figure: workflow -->
```mermaid
flowchart TB
  subgraph W1["1. Build"]
    direction LR
    RS["Research: primary sources in references/"] --> IM["Implement: Python and TypeScript, one config"] --> LG["Local gates: pytest, scripts/ci_local.sh"]
  end
  subgraph W2["2. Before the merge"]
    direction LR
    PR["Pull request: GitHub Actions CI"] --> AP["The maintainer's approval to merge"]
  end
  subgraph W3["3. After the merge"]
    direction LR
    MG["Merge to main"] --> DM["Main on the demo: Docker, deployed from git"] --> LM["Live check in a browser"] --> RC["Records: register, log"]
  end
  W1 --> W2 --> W3
```

<details>
<summary>The verification environment: what runs where</summary>

<!-- figure: verification-environment -->
```mermaid
flowchart TB
  subgraph LOC["Local workstation"]
    direction LR
    PY["Python 3.12 venv: pytest suite, cross-language tests"] --> CL["scripts/ci_local.sh: 18 gates"]
    WEB["Web checks: tsc, vite build, node checks, text layout"] --> CL
    SHOT["Headless Chrome: README screenshots"]
  end
  subgraph GH["GitHub"]
    direction LR
    PR["Pull request"] --> ACT["GitHub Actions: Python, web typecheck, build and text layout, SBOMs and the CBOM (sbom-utility, sbom-tools, sbomqs), OSV over every lockfile, cdxgen (report only), repository guards"]
    AUD["Audit workflow: npm audit, pip-audit, cargo-deny, upstream checks"]
  end
  subgraph DEMO["Demo host"]
    direction LR
    DOCK["Docker image built from git: scripts/deploy_demo.sh"] --> PROXY["Behind a reverse proxy"]
  end
  LIVE["Live check in a browser: bundle, pages, console"] --> REC["Records: register and log"]
  LOC --> GH --> DEMO --> LIVE
```

</details>

Every round is recorded in [`docs/deliverable-verification.md`](docs/deliverable-verification.md)
(what was checked and found) and [`docs/verification-log.md`](docs/verification-log.md) (what it
taught). The technical report is not part of this repository.

---

## Repository layout

```
src/qsh/       the qsh package: orchestration, pqc, qkd, qml_ids, qsmpc, qhe, config, models, qrng,
               fhe, mpc, ai, mcp (real MCP server, MCP Python SDK), usecases, benchmark, data, monitoring
api/           FastAPI backend (REST, WebSocket, downloads, /metrics)
web/           React + Vite + TS SPA, and web/scripts/ checks and the screenshot capture
wasm/          compiled to WebAssembly for the SPA: qsh-mpc (Rust, the garbled-circuit MPC on Polytune)
               and qsh-fedthresh (Go, threshold CKKS and BGV on Lattigo)
walkthroughs/  the Python walkthrough (a marimo notebook) and the records its build checks
models/        the model cards, metrics.json and the Hub file hashes
data/          the bundled demo samples (finance, genomics, satellite) and Aave V3 on-chain reads (DeFi)
docker/        Dockerfiles, compose (full and client-only builds), Caddyfile
monitoring/    Prometheus config and Grafana notes
native/        the HEonGPU Python binding (GPU CKKS, full deployment)
submodules/    upstream submodules: HEonGPU, hpmpc
prototypes/    measurement harnesses, not part of the demo: net-bench, polytune-argmax
spaces/        a Hugging Face Space's card and app, kept but not deployed (docs/findings.md says why)
references/    primary-source notes and REFERENCES.md
schemas/       the CycloneDX 1.7 JSON schema, vendored to validate the CBOM and SBOMs; sbom-utility's rules for the CBOM;
               cdx-validate's expected CISA scorecard of it
actions/       cbom-check, a free GitHub Action that checks CycloneDX 1.7 documents against that schema, format only
               by default; `mode: japan-rows` adds what a Japanese instrument states (rows under CC0 1.0)
scripts/       bootstrap, benchmark, export_config.py, publish_hf.py, deploy_demo.sh, ci_local.sh,
               train/ (per-vertical training), data/ (dataset provenance)
env/           the venv set-up and the OpenFHE build for EL9
docs/          the documents below, and images/
tests/         pytest suite
```

---

## Documentation

| Document | What it holds |
|---|---|
| [`docs/use-cases.md`](docs/use-cases.md) | what is and is not new, the positioning, the four workstreams, the industry use cases, the trained QCNNs |
| [`docs/architecture.md`](docs/architecture.md) | the pipeline contract, faithful hybrid inference, the SPA's shape, the compute topologies |
| [`docs/development.md`](docs/development.md) | the quickstart with its notes, the dev environment, GPU, FHE, MPC, Rust/WASM, advisories, languages, submodules |
| [`docs/models-and-benchmarks.md`](docs/models-and-benchmarks.md) | the datasets, the MPC-FHE against QSMPC-FHE benchmark and what its ct/pt measures, model tiers, what the pages show, which pages encrypt, the QKD key blocks |
| [`docs/findings.md`](docs/findings.md) | the WS3 and WS4 challenges, the per-industry models and their caveats, and every concern and recommendation recorded so far |
| [`docs/deployment.md`](docs/deployment.md) | the deployment runbook and tiers |
| [`docs/threat-model.md`](docs/threat-model.md) | the threat model, and what each step protects in the browser and in the full deployment |
| [`docs/crypto-agility.md`](docs/crypto-agility.md) | the crypto-agility registry and its rules |
| [`docs/pqc-roadmap.md`](docs/pqc-roadmap.md) | the PQC roadmap, NSA's and BSI's positions on QKD, and future tracks |
| [`docs/ai-act-art50-gap-analysis.md`](docs/ai-act-art50-gap-analysis.md) | the EU AI Act Art. 50 gap analysis |
| [`docs/deliverable-verification.md`](docs/deliverable-verification.md) | the verification register, round by round |
| [`docs/verification-log.md`](docs/verification-log.md) | the verification log |
| [`references/REFERENCES.md`](references/REFERENCES.md) | the annotated primary sources |
| [`DATA_LICENSES.md`](DATA_LICENSES.md) | the datasets and their licences, and the submodules |
| [`actions/cbom-check/README.md`](actions/cbom-check/README.md) | the free CycloneDX 1.7 format check for other repositories' CI, and its opt-in Japan rows |

---

## References & license

- Primary sources: [`references/REFERENCES.md`](references/REFERENCES.md) (annotated, paper -> code -> workstream).
- Standards/threat context: [`docs/pqc-roadmap.md`](docs/pqc-roadmap.md).
- Security reports: [`SECURITY.md`](SECURITY.md) (private vulnerability reporting). Contributions:
  [`CONTRIBUTING.md`](CONTRIBUTING.md).
- Code license: **Apache-2.0** ([`LICENSE`](LICENSE)). Upstream OSS retains its own licenses
  ([`docs/development.md`](docs/development.md), OSS / submodules).

