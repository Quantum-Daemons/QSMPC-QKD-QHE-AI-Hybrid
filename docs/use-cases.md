# Use cases, workstreams and positioning

This is a **research / proof-of-concept**. Real implementations where tractable, honest
simulation/scaffolds where not - claims are cited to primary sources in
[`references/`](../references/REFERENCES.md) where one exists, and the corrections each fact-check made are
recorded in [`docs/deliverable-verification.md`](deliverable-verification.md) and
[`docs/verification-log.md`](verification-log.md).

> **What is new here, and what is not.** This project's verification rule is that a novelty claim
> must survive an adversarial search for prior art. Applied to its own headline claim the answer is
> asymmetric, so both halves are stated.
>
> **MPC in a browser is not new.** webSPDZ (IACR ePrint 2025/487) compiles MP-SPDZ to WebAssembly
> over WebRTC or WebSockets, and names JIFF and MPyC-Web as earlier browser MPC engines. The
> garbled-circuit half here re-implements a known idea.
>
> **Homomorphic evaluation in a browser is not new either.** node-seal, the SEAL build this demo
> runs, benchmarks homomorphic evaluation operations in Chrome, Firefox and Safari, and Attrapadung
> et al. (AsiaCCS 2018) shipped two-level homomorphic evaluation compiled to WebAssembly. Most
> deployed designs still encrypt client-side and evaluate server-side: IACR ePrint 2026/515 defines
> "client-side operations" as encryption and decryption while *"users offload large computations to
> servers"*, and Zama's TFHE-rs WASM API documents that it supports key generation, encryption and
> decryption but **not FHE computation**. It gives no reason for that; separately it notes that
> without WASM threads key generation can be too slow, and that some parameter sets' keys exceed
> what it calls WASM's 2 GB memory limit (WebAssembly's own limit is 4 GiB for a 32-bit memory and 16 GiB for a 64-bit one). The narrower thing the search did not find is a peer-reviewed 2025-26 report of CKKS neural-network
> inference evaluated in a browser tab, and that is an absence of evidence rather than a proof.
> Outside peer review, a teaching demo, crypto-lab-ckks-lab (2026, re-checked 2026-11-19), runs a
> two-layer network's forward pass on its own toy CKKS in the browser, with a symmetric key and no
> claim to be a hardened library.
> This demo evaluates a real CKKS dot product and a real CKKS convolution in the tab.
>
> **So the claim is the composition, not either half:** PQC key establishment to a simulated QKD link
> (it yields a key length, not key bytes) to secure multiparty computation to homomorphic evaluation to
> model inference, chained end to end in one browser tab with zero server compute, in the client-only build the public demo ships. A search for an integrated browser system doing
> all of that returned nothing. Two caveats travel with it: the two MPC parties are notional - one
> tab, an in-memory transport, real protocol and bytes and wall-clock but no genuine party separation
> - and the quantum channel is simulated, because no browser API for QKD exists. And client-side is
> not automatically private: WWW 2026's WAMO paper argues browser deployment moves a model into a
> hostile environment, which is one reason the models here are public rather than treated as secrets.

> **Positioning - quantum-safe, not quantum-advantage.** The value here is **quantum-safe / PQC**, and
> what drives it is regulation (NIST FIPS 203/204/205; for national security systems only, CNSSP 15
> requires CNSA 2.0 algorithms in new acquisitions from 2027 and in all use by 2031; US EO 14412 moves
> federal high-value assets and high impact systems to PQC key establishment by 2030 and signatures by
> 2031; EU roadmap 2026/2030/2035; "harvest-now-decrypt-later"). A general **quantum *advantage*** for these workloads is **not** claimed
> as a market benefit - it is broadly unproven in 2026 (e.g. D-Wave's claim of beyond-classical spin-glass
> simulation, King et al., *Science* 388, 199 (2025), is contested: Tindall et al., *Science* 392, 868 (2026),
> matched or beat the annealer's error with tensor networks on the 2D and 3D lattices they ran, and D-Wave
> replies in arXiv:2504.06283 that biclique graphs and fourth-order observables were not reproduced),
> and the numeric "quantum advantage" score the benchmark used to print is
> **retired from every page of the demo** (2026-10-23): its inputs measured different things on the two
> sides, and no run computes it any more: `advantage` is null in the browser and in the full deployment. For the QCNN specifically the evidence is sharper than "unproven": the trained QCNNs here are
> classically simulable, nothing on their plaintext path is encrypted (the CKKS option evaluates only their readout, as a linear form), and logistic regression beats or ties
> each of them on the same split but one: finance's shipped seed leads both comparators, while over its twenty seeds the
> circuit stays below logistic regression ([what the trained QCNNs are](#what-the-trained-qcnns-are)).
>
> The production-relevant output is the **security posture table** - per-row facts, each
> traceable to FIPS 203/204 or to the run that produced it - which replaced a 0-100 composite score
> ([why it was retired](../references/security-scoring-fact-check.md#why-the-existing-score-had-to-go)). The whole stack is deliberately a
> **hybrid** (PQC-classical + QKD/QHE quantum-simulated + FHE/MPC-classical + AI) - the pragmatic 2026
> pioneering-product shape.

---

## What it does

Four workstreams (WS), unified by one pipeline and a crypto-agility registry:

| WS | Theme | What's implemented |
|----|-------|--------------------|
| **WS1** | **AI-QKD** parameter optimization | BB84 **two-intensity decoy-state** simulation (Ma et al.'s own one-decoy bound, section 3.5 Eq. 41, which leaves the vacuum yield $`Y_0`$ to Eve), over **Rusca et al. 2018's stated detector set** (SNSPDs at efficiency 0.5, $`10^{-8}`$ dark counts per gate, a 1% error floor, 1 GHz with a 100 ns dead time charged by their Eq. B3; a simulation set, not a measured link) (+ a selectable **E91/CHSH** protocol), QBER/SKR telemetry, eavesdropper detection (intercept-resend's $`0.25 f`$ disturbance composed independently with the channel error, $`a + b - 2ab`$, in both languages); a **published-reference decoy model** (`qkd/decoy_reference.py`) whose 14 tests hold it to published values where the papers state them (Lo, Ma and Chen, PRL 94, 230504: over 140 km with decoys, "only about 30 km" without; Ma et al., PRA 72, 012326: 142.05 km asymptotic) and to this model's own outputs where they do not (about 42 km without decoys, and at the customary $`\mu = 0.1`$ a tagged fraction of about 1.04 at **zero** distance, so no key even back-to-back); a **QRNG** entropy source (state-vector quantum-measurement sim + SP 800-90B section 4.4 continuous health tests, an **SP 800-90B min-entropy estimate**, and a **Leftover-Hash-Lemma / seedless** Toeplitz extractor) that can seed the BB84/E91 basis choices in Python (opt-in, off by default; in the browser its bits feed only the health metrics); a config-gated PQC+QKD key combiner (HKDF, or a Toeplitz+QLHL extractor seeded with SHAKE-256 of its own inputs, so computational rather than information-theoretic); and **OptiQKD** - a measured optimizer (a scikit-learn surrogate with gradient-free polish in the full deployment, gradient-free coordinate ascent on the page) tuning decoy (`mu_signal` / `mu_decoy`) + basis params to raise the secret-key rate vs default (with a convergence metric); the reference framework reports +14-25 % in simulation |
| **WS2** | **QML-IDS** intrusion detection | 8 classes = **7 QKD attack types + normal traffic**; RandomForest baseline + PennyLane variational quantum classifier and a quantum-kernel SVC, both offline; the published `telecom_ids.qml` is the random forest, which neither beats ([why](findings.md#telecom-the-classical-forest-wins)). The forest is scored on macro F1 over the eight classes; the two quantum models are binary attack-against-normal classifiers |
| **WS3** | **QSMPC x QKD** | Shamir + d-level QFT secure summation (faithful to the paper example), a sketch of quantum oblivious transfer (not a secure OT; nothing is built on it), and a semi-honest PSI on RFC 9497's OPRF over the PQC channel, not post-quantum ([what each step protects](threat-model.md#what-each-step-protects-in-the-browser-and-in-the-full-deployment)) |
| **WS4** | **QHE x AI** | Quantum one-time pad (perfectly hiding as a scheme; the demo's pad is seeded); a trained variational QCNN that predicts in the clear (no T gate, no mask) or with its readout under CKKS as a linear form, beside an untrained QOTP + Clifford+T comparison circuit in the browser that counts T gates and predicts nothing (the Python module has no T gate); Rate-1 quantum **transport** (no `Eval`, so not QFHE); classical hybrid = CKKS **linear** layers (TenSEAL CPU / OpenFHE CPU, or HEonGPU on a GPU where it is built, commercial-OK) + **MPyC** secret-sharing **non-linear** layers (ReLU/argmax) in the full deployment, a Polytune garbled-circuit 2PC between notional parties in the browser - incl. a **genuine FHE convolution** (im2col -> CKKS `dot_plain`). The full deployment runs the medical use case's small CNN on **real MedMNIST images** under that hybrid; the browser runs the published student's convolution and dense layers under CKKS on a held-out BreastMNIST image of its published evaluation sample (until 2026-11-13 a tabular WDBC row tiled to the image size), decrypting between layers to apply ReLU and pooling in plaintext; a square-activation student runs whole under CKKS, and one image per run goes through the CNN with its ReLUs and argmax in garbled circuits |

**Crypto-agility is the headline library strategy** - in the EU NIS Cooperation Group sense
([PQC Roadmap](https://digital-strategy.ec.europa.eu/en/library/coordinated-implementation-roadmap-transition-post-quantum-cryptography),
23 Jun 2025, section 3.2): *modular design that enables replacing the cryptographic components*,
explicitly **not** cipher-suite negotiation during protocol execution. Every algorithm
(KEM / QKD / FHE / **MPC** / signature) is resolved from a registry and selected by the
operator (config / WebUI) **before a run**, so a future PQC migration is a configuration
change, not a rewrite. There is **no in-band negotiation and no silent fallback**
(see [`docs/crypto-agility.md`](crypto-agility.md)).

Cross-cutting: **PQC-first hybrid** (ML-KEM-768 + X25519, ML-DSA-65 - the hybrid-first
approach the EU roadmap recommends), **crypto-agility**
(operator-selected, modular provider replacement), **federated learning with pairwise masking** (each
pair of clients agrees its mask seed by X25519, so the aggregator cannot remove a mask alone, though
a client that drops breaks the round: [what each step protects](threat-model.md#what-each-step-protects-in-the-browser-and-in-the-full-deployment)) - including a **Quantum
Federated Learning** option (a PennyLane hybrid quantum-classical VQC over this repo's own FedAvg; in the
browser it runs on every finance run rather than behind a toggle, over the page's own
bundled sample, as a logistic regression over a closed-form feature map with no circuit behind it; the medical page federates four real hospitals instead), **explainable AI**
(exact SHAP attributions for independent features, linear on most pages and quadratic for finance's square network, ML-DSA-signed under a per-run key - aimed at EU AI Act
Art. 13, which binds high-risk systems only: from 2 Dec 2027 for Annex III and 2 Aug 2028 for Annex I
products after the AI Omnibus, and each use-case page states which, if either, would apply to it), an **E2E orchestration** engine with **Run / Pause / Resume / Step / Stop / Restart**
controls, live WebSocket event streaming, config-driven parameters editable in the WebUI (a per-page
**Parameters** panel - every QKD / QRNG / OptiQKD / IDS / data knob defaults from `config/defaults.py`
and is editable per run, with reset-to-defaults; no hardcoded values), and
high-DPI PNG / animated-GIF / WebM export of the run. An **Agentic AI, MCP** capability runs a small language
model **entirely in the browser** (Transformers.js on WASM by default and WebGPU on request, or WebLLM
on WebGPU; Apache-2.0) whose
request/response is sealed + signed over a **client-side quantum-safe MCP** channel - agentic AI with a
quantum-safe layer, zero server compute. It is **integrated into every use-case page** as a per-industry
panel (its own MCP tool - `score_transaction` / `query_cohort` / `pool_allele_counts` /
`inspect_qkd_telemetry` / `relay_mission_telemetry`, and on the lending page, in the browser only, `check_position_health` - fed by that run's live metrics), so MCP is the
per-use-case **cross-cutting integration layer** (no standalone page - it lives inside each industry use
case). The **full
deployment** additionally runs a **real MCP server** (MCP Python SDK, `mcp>=2.2.0`; the class is `MCPServer`,
and `server.py` still resolves the 1.x `FastMCP`) exposing those 5 tools, bound to the
quantum-safe transport so a `tools/call` returns a **signed real result** (plus interop with the
official filesystem MCP server); the public demo keeps the zero-server client mirror.

The **public demo computes real encrypted inference in the browser** on the finance, medical and
genomics pages - node-seal **CKKS** (a genuine homomorphic linear layer) + a real **Polytune
garbled-circuit 2PC** for the non-linear argmax, so those FHE/MPC figures are **measured client-side,
zero VPS compute** (the DeFi lending page computes a rule rather than a model the same way, each check's margin under
CKKS and its sign in a garbled circuit; telecom's IDS stage does the same for one held-out row, CKKS and then the
garbled-circuit argmax, and its 5G-NIDD path runs the square network end to end under CKKS on 2,048 test flows; and
satellite runs a CKKS check of a published student and no 2PC:
[which pages encrypt](models-and-benchmarks.md#which-pages-encrypt)). The model and the data are
public, the PSI's two banks are notional parties in one tab with generated account lists, and the secure-aggregation step keeps
nothing private between the parties ([what each step protects](threat-model.md#what-each-step-protects-in-the-browser-and-in-the-full-deployment)), so this demonstrates the
computation rather than a privacy property.

The `Inference` control on the finance, medical and telecom pages can also run the trained QCNN with its input under CKKS ([what that is](models-and-benchmarks.md#the-trained-qcnn-under-ckks)), and each page draws its circuit in the `Quantum circuits on this page` panel.

Each use case shows a figure of the kind a reviewer expects beside its model, computed from data the page already ships or from the run's own result: the finance page draws laundering patterns and the neighbourhood of the transaction its MLP scored as a graph, the medical page an occlusion map of the held-out image, the genomics page a locus plot of its score's variants, and the telecom page the confusion matrix of its detector. The satellite page's forecast chart and the DeFi page's lending charts already play this part.

### Industry use cases

| Use case | Pipeline | Industry |
|----------|----------|----------|
| `finance_aml` | PQC -> QKD -> **PSI** (cross-bank blacklists, and among 3 to 5 banks under MPC) -> FHE fraud inference, and the published MLP and the compact GNN on one held-out transaction each under CKKS and garbled circuits | finance / AML |
| `medical_fl` | PQC -> QKD -> **federated training** + pairwise-masked aggregation -> private inference by a separate model, not a diagnosis | healthcare |
| `genomics` | PQC -> QKD -> **QSMS secure summation** (pooled allele counts) -> FHE | genomics |
| `telecom_ids` | PQC -> simulated QKD (optional eavesdropper) -> attack detection (classical by default; the **QML-IDS** workstream compares quantum models) | telecom / defence |
| `satellite_comms` | PQC -> simulated **free-space QKD** (BB84 downlink) -> two-way **QSDC** test with an inline eavesdrop check (it cannot close at the default link budget, and the run says why) -> one-way **quasi-QSDC** (STIKE) from a pre-shared key pool | satellite |
| `defi_lending` | PQC -> simulated lending market -> **margin under CKKS, its sign in a garbled circuit** (threshold BGV in the committee mode). Browser demo only, no QKD; a pre-registered QCNN on Aave v3 liquidations on a card of its own, trained offline and not encrypted | DeFi |

`/orchestration?usecase=<id>` opens the end-to-end page on that use case. An id the page does not know selects the finance use case and says so on the page.

**The lending page in one paragraph.** Alice's pool and Bob, one of its borrowers, run through a simulated month with the mechanics of Aave V3's public contracts, re-derived: a two-slope rate, debt on a public index and liquidation below a health factor of 1, up to half the debt in one step, or all of it at or below 0.95. At chosen hours the pool checks Bob's position with his balances encrypted. By default a separate key holder, Carol, holds the CKKS key, standing in for the threshold committees confidential-DeFi systems use: Bob encrypts once and can go offline, and prices and thresholds are public. A committee mode puts the key with three members instead, holding Shamir shares of a collective BGV key, any two of whom re-encrypt each masked margin to Carol; a bilateral mode has Bob hold the key and the pool keep its thresholds from him. The check is the sign of the margin

$$M = \frac{1}{1000}\sum_i c_i\, p_i\, \mathrm{LT}_i - \frac{\tilde d}{1000}\, I_t ,$$

linear in what Bob holds, with $`M < 0`$ exactly when the health factor is below 1. **Why a separate key holder:** a liquidation does not wait for the borrower, and a borrower who holds the key could stop one by not answering. In the bilateral mode the thresholds have to be the pool's own, since with public ones Bob can compute $`M`$ himself and the mask and the circuit hide nothing. The sources are in [`defi-lending-key-custody.md`](../references/defi-lending-key-custody.md), and the protocol, what each side learns and what is out of scope in [`threat-model.md`](threat-model.md).

**The same check on FHEVM, modelled.** The canvas has a second view, *FHEVM, modelled*, and a card after the private check, *FHEVM beside this check*. Both are drawn from Zama's documentation as read on 2026-11-21 and run nothing of Zama's: its code is free only for development, research, prototyping and experimentation, and commercial use needs its patent licence. FHEVM has no encrypted divisor and no signed integers, so the check becomes a comparison, $`c_1 w_1 + c_2 w_2 < \tilde d\, I_t`$ with the weights $`w_i = p_i \mathrm{LT}_i`$ public. On Zama's HCU table that is $`1{,}403{,}000`$ HCU a check on 64-bit integers, and at most 14 checks fit in a transaction. These are the documentation's figures added up, not measurements; the sources are in [`defi-lending-key-custody.md`](../references/defi-lending-key-custody.md).

**Maturity, stated in the same breath as the novelty.** CISA's Space Systems Critical Infrastructure
Working Group (*Space Systems Security and Resilience Landscape: Zero Trust in the Space
Environment*, April 2024) assessed both halves of that satellite row. Homomorphic encryption schemes
"have yet to be applied to space systems, and their technology readiness level remains low"; QKD
"has been tested in the space environment, but its technology readiness level remains low ...
quantum systems operate on specialized equipment that is costly". This is carried here rather than
somewhere quieter because it does two things at once: it independently corroborates the gap the
prior-art search found, and it sets the register - a research demonstrator, not something an operator
could fly. CISA attributes the QKD caution to NSA's published position, which reads the same at
[NSA's page](https://www.nsa.gov/Cybersecurity/Quantum-Key-Distribution-QKD-and-Quantum-Cryptography-QC/)
(read in a browser 2026-11-05). Details and the
five motivations to avoid: [`references/satellite-motivation-fact-check.md`](../references/satellite-motivation-fact-check.md).

Each use case has its **own page** (`/usecase/:id`) - a **live architecture simulator** you Start /
Pause / Step / Stop / Restart. A **single Run** drives both the animated E2E protocol **and** the
benchmark: the benchmark is **assembled from that very run** (no separate "Run benchmark" button) -
the MPC-FHE row is built from the run's **measured FHE-linear + MPC-non-linear cost** (at scale 1,
the run's own measured cost, on finance, medical and genomics; only the generic demo, and medical when its convolution
did not run, is scaled to a cost-model architecture), shown next to
the QSMPC-FHE comparison, security posture, and (on the five industry pages) a signed
SHAP explanation. The architecture canvas makes the **MPC-FHE secret-sharing over a LAN <-> WAN <-> LAN** link
explicit - linear layers cross as a **CKKS ciphertext**, non-linear layers as **secret-shares**. The
**E2E Orchestration** page draws the same canvas for any use case, and for its generic
demo between Party A and Party B, in an Architecture tab beside the stage-order graph. In
the **public demo** (a client-only build) every use case runs **entirely in the browser**, with **real,
measured FHE/MPC** (node-seal CKKS + a Polytune garbled-circuit 2PC) on the pages whose flow has a
private-inference stage, and an in-browser federated stage on every finance and medical run (the
"Quantum Federated Learning" label notwithstanding, nothing quantum is computed in it) - zero `/api`
compute; the **full local** deployment adds the real MCP server, and a direct `POST /api/run/medical_fl` with `qfl` set and no `dataset` trains the server-side PennyLane QFL (no page sends that: the medical page federates its CNN). See [`docs/architecture.md`](architecture.md)
for the full diagram.

## What the trained QCNNs are

The trained QCNNs that decide a page's class when Inference is set to QCNN run on few qubits:
finance at 8 wires, eight of AMLworld's 114 inputs (the pre-registered comparison's circuit since Round 86's batch 6;
four PaySim columns at 4 wires until then); medical at 8; and
telecom at 8 and at 7. No 9-wire artefact ships: the 9-wire finance and medical circuits were removed
because their pad wire changed no class. The satellite page shows two more, 8-wire tree circuits on real telemetry
(OPS-SAT-AD and ESA-ADB Mission1, pre-registered in
[`references/satellite-qcnn-tn-preregistration.md`](../references/satellite-qcnn-tn-preregistration.md)), on a card
of their own rather than through the Inference control. The DeFi page shows one more on a card of its own, an 8-wire
tree circuit on Aave v3 liquidations (pre-registered in
[`references/defi-qcnn-aave-v3-preregistration.md`](../references/defi-qcnn-aave-v3-preregistration.md)); its test
figure does not carry from the validation window, which the card states
([the DeFi QCNN](models-and-benchmarks.md#the-defi-qcnn-on-aave-v3-liquidations-pre-registered-round-86-batch-8)). On the plaintext option nothing on the QCNN path is encrypted; the CKKS option evaluates its readout as a linear form
under CKKS ([the trained QCNN under CKKS](models-and-benchmarks.md#the-trained-qcnn-under-ckks)).

**They are classically simulable.** Bermejo, Braccia, Rudolph, Holmes, Cincio and Cerezo show that
randomly initialised QCNNs **can only act on low-bodyness measurements of their input and are
efficiently classically simulable** with Pauli shadows, and argue that QCNN successes largely reflect
benchmark simplicity (PRX Quantum 7, 020304, 2026; [arXiv:2408.12739](https://arxiv.org/abs/2408.12739)).
The trained QCNNs here are simulable for a more direct reason. Finance's and medical's blocks act on
disjoint pairs of wires over a product angle encoding, so each is, up to its small final readout
block, a tree of two-qubit blocks that a classical computer evaluates exactly, the regime of that
paper's Section IV.B, "Classical datasets". Telecom's circuit is Hur, Kim and Park's SU(4) block on
every neighbouring pair, which is not a tree: its survivors are entangled. It is simulated exactly on
$`2^n`$ amplitudes at 7 or 8 wires, so it is classically simulable at this size, and classical data
in a product angle encoding is still that section's regime.

**And measured, with a classical tensor network beside them** (Round 86, batch 6; pre-registered in
[`references/qcnn-tensor-network-checks-preregistration.md`](../references/qcnn-tensor-network-checks-preregistration.md),
recorded in `docs/measurements/qcnn-tn-checks-2026-11-26.json`). Traced in double precision over each circuit's test
rows, the largest Schmidt rank of its state across any cut of the wire order, after any layer, is 8 of the 16 an
eight-wire state can reach for the three tree circuits (medical and both satellite corpora) and the bound itself for
telecom's SU(4) circuit, 16 at eight wires and 8 at seven: its survivors are as entangled as their width allows, and the
state is still 256 amplitudes. A matrix-product-state classifier on each input's rank among the fit rows ties medical's
circuit and logistic regression at minority-class F1 0.9394, sits between telecom's circuit and logistic regression
(macro F1 0.9659 against 0.9444 and 0.9764), leads on OPS-SAT-AD (average precision 0.960 against the classical
surrogate's 0.943) and trails on ESA-ADB (0.656). The first run counted single-precision round-off as rank, so even the
encoding's product state read the bound; the pre-registration's addendum records it, and each card shows the corrected
figures.

**Logistic regression beats or ties every trained QCNN that decides a page's class, on the same split, but one.**
Finance's shipped circuit, seed 6 of twenty picked on validation, leads both comparators on minority-class F1 (0.5095
against 0.4968 on the same inputs and 0.2628 on the circuit's products), while over the twenty seeds its test average
precision averages 0.253 against logistic regression's 0.370. On the
satellite card the order differs and the conclusion does not: there the circuit is ahead of logistic regression on its
eight inputs (average precision 0.931 against 0.881 on OPS-SAT-AD, 0.864 against 0.857 on ESA-ADB) and behind the same
estimator on the circuit's own 6,561 products (0.943 and 0.892), so a classical model with the circuit's hypothesis
class leads there too. On the class-deciding pages, logistic regression ties medical at the
shipped seed (accuracy 0.9535 each, the same class on all 86 held-out rows) and leads it by 0.0186
over five seeds, and both figures are printed side by side on the page. Two circuit widths ship for
telecom so the effect of the register size can be read rather than assumed: the eighth wire encodes
no feature, and on the SU(4) circuit seven wires beat eight on five of five seeds (mean macro F1
0.9705 against 0.9537, paired $`p = 0.041`$), so the padding wire buys nothing and measurably costs
something ([`references/qcnn-width-ablation.md`](../references/qcnn-width-ablation.md)).

Relatedly, Li, Wu, Li and Yung separate observable concentration from loss of parameter sensitivity
and show that **avoiding concentration is necessary but not sufficient for trainability**
([arXiv:2603.18479](https://arxiv.org/abs/2603.18479), Mar 2026, rev. Jun 2026); the untrained
circuit this project removed from its inference path failed exactly the concentration symptom, with
$`|\langle Z_0 \rangle| < 0.21`$ for every input tested.
