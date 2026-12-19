# Architecture

```
                         +----------------------------------------------+
   Browser (SPA)         |            FastAPI backend (api/)             |
   React + Vite          |                                              |
   + @noble/post-quantum |  RunManager -- threads -- Pipeline           |
   + onnxruntime-web     |      |                       |               |
   + React Flow (DAG)    |   WebSocket  <-- EventBus <--+ stages        |
   + recharts            |      |                       v               |
        ^   | REST/WS    |   /api/*                 +------------+       |
        |   v            |                          |  qsh core  |       |
   +------------+  HTTP  |                          +------------+       |
   |   Caddy    |<-------+  COOP/COEP, TLS, /api proxy, static SPA       |
   +------------+        +----------------------------------------------+

   qsh core (src/qsh/) - the E2E security layer
   +-------------------------------------------------------------------+
   | orchestration/  Pipeline . Stage . EventBus . CryptoRegistry        |
   |   pqc/      ML-KEM+X25519 hybrid KEM . ML-DSA sig . AEAD transport   |
   |   qkd/      BB84/decoy sim . channel/QBER . optimizer (WS1)          |
   |   qml_ids/  7 attack types + normal . RF + variational QNN (WS2)     |
   |   qsmpc/    Shamir+QFT secure sum . QOT . PSI (WS3)                  |
   |   qhe/      QOTP+Clifford homomorphic . QCNN . Rate-1 transport (WS4)|
   |   fhe/      CKKS LINEAR layers: TenSEAL . OpenFHE (CPU) . HEonGPU GPU|
   |             + genuine FHE CONVOLUTION (conv.py: im2col > dot_plain)  |
   |   mpc/      NON-LINEAR (ReLU/argmax/maxpool): MPyC Shamir shares;     |
   |             layer specs (Conv/Dense/Pool/Flatten) + hybrid dispatch   |
   |   ai/       models . own FedAvg + pairwise-mask secure aggregation   |
   |   benchmark/ hybrid MPC-FHE (linear>FHE+non-linear>MPC) vs QSMPC-FHE |
   |   usecases/ finance_aml . medical_fl . genomics . telecom_ids .      |
   |             satellite_comms                                          |
   +-------------------------------------------------------------------+
```

**WS1 entropy + QKD protocols.** The `qrng/` package, beside `qkd/`, provides a **QRNG entropy
backbone** (`qrng/`: state-vector `|+>` measurement, the **SP 800-90B section 4.4** continuous health
tests (Repetition Count + Adaptive Proportion) which gate the verdict, with SP 800-22 p-values reported
but NOT gating -- section 4.1 states those tests "are not useful for monitoring the noise source" -- + an **SP 800-90B**
most-common-value **min-entropy** estimate, and a **Leftover-Hash-Lemma-bounded Toeplitz / seedless two-source**
extractor - Giestinhas & Spiller, arXiv:2603.26907) that **can** seed the BB84 basis+bit choices (**opt-in, off by default**: `qrng.enabled = False` in `src/qsh/config/defaults.py`, so BB84 entropy is byte-for-byte unchanged unless enabled), plus a selectable
**E91/CHSH** entanglement protocol (`qkd/e91.py`, `protocol="e91"`) alongside the two-intensity decoy-state BB84
(`bb84.py`, where `mu_decoy` genuinely moves the SKR - Ma-Qi-Zhao-Lo 2005; OptiQKD tunes it, arXiv:2603.04192).
The `pqc/` module adds a config-gated PQC+QKD key combiner (`transport.py`,
`hybrid_combiner_mode = hkdf | its_toeplitz`). `its_toeplitz` is the Toeplitz+QLHL extractor of
arXiv:2603.26907, seeded here with SHAKE-256 of its own inputs; the paper's leakage-resilience
property needs a seed independent of the input, so as implemented the combiner is computational, not
information-theoretic, like HKDF. Its QKD input is a simulated key at best, and the browser mixes
no QKD key into any key, though its MCP channel can mix a fixed 32-byte constant ([what each tier mixes in](threat-model.md#what-each-step-protects-in-the-browser-and-in-the-full-deployment)).
The QRNG post-processing and the combiner mode are both runtime-selectable - see
`crypto-agility.md`.

**QKD networking control plane.** Two modules model it, so the Agentic-AI panel beside it is not
read as driving the quantum layer:

- `qkd/sdn_controller.py` implements **ETSI GS QKD 015 V2.1.1**, the SDN control interface. Field
  names (`qkdn_id`, `qkdl_id`, `qkdl_type`, `virt_next_hop`, `phys_channel_att`, `skr`, `eskr`) come
  verbatim from the published YANG module, so a reader can line the topology payload up against the
  standard without a translation table. The controller distinguishes a **PHYS** link (direct
  quantum channel) from a **VIRT** one (multi-hop through trusted relays) and makes every VIRT link
  state its trusted-node exposure - clause 5.4 relaying means an intermediate node holds the key in
  plaintext, which is the part of QKD networking a demo usually hides.
- `qkd/kme.py` implements the **ETSI GS QKD 014 V1.1.1** Key Management Entity: `status`,
  `get_key` and `get_key_with_ids`. The master SAE draws `(key_ID, key)` pairs and the slave later
  presents only the `key_ID`, so key material never crosses the application channel.

`web/src/lib/clientSdnController.ts` mirrors both for the browser, which is why the public demo can
draw three separate planes instead of implying two. **The MCP agent is a SAE** (Secure Application
Entity), an application-plane key consumer - GS QKD 015 clause 1 puts application-layer and
quantum-channel interfaces out of scope, so an agent that "controls QKD" would be a category error.
`tests/test_sdn_qkd.py` (15 tests) asserts the two properties that make this worth having rather
than decorative: a VIRT link must declare its trusted-node exposure, and a key ID must not be
redeemable by an SAE it was not issued to.

The quantum layer underneath remains **simulated** - there is no QKD hardware anywhere in this
project - and every payload says so in-band rather than leaving it to the reader.

## The pipeline contract
A `Pipeline` runs an ordered list of `Stage`s over a shared `Context`, emitting
structured `Event`s to an `EventBus`. The canonical chain:

```
PQCHandshake > QKDKeyAgreement > QSMPCCompute > PrivateInference > Explainability > QuantumComparison > Result > Signature
```

Each stage resolves its algorithm from the `CryptoRegistry` (crypto-agility), so the
same chain runs PQC-only or PQC+QKD, TenSEAL or OpenFHE (linear-FHE), ML-KEM-768 or -1024 -
**selected by the operator from configuration and pinned into the run config before the run
starts, never negotiated in-band between parties** (see [`crypto-agility.md`](crypto-agility.md)).
The non-linear MPC half is always MPyC: the registry's `mpc` family has that one provider,
and no stage reads the `mpc` choice. Use cases swap
in their own data and extra stages (`FederatedTrainingStage` for medical, `QMLIDSStage` for telecom).

## Faithful hybrid private inference (linear -> FHE, non-linear -> MPC)

### Where the non-linear half goes, and why that choice is a security decision

There are two live answers in the 2026 literature and this repository takes the more expensive one on
purpose.

**Offload the non-linearity to the client in plaintext.** Safhire (Biswas et al., *Practical and
Private Hybrid ML Inference with Fully Homomorphic Encryption*, arXiv:2509.01253, 1 Sep 2025) runs
linear layers encrypted on the server and sends intermediate values to the client, which evaluates
the activations in the clear. It is the closest published architecture to this one, and the payoff is
large: no bootstrapping, exact rather than polynomial-approximated activations, and up to 7.6x
lower latency than Orion and 7.4x lower than Concrete-ML (TMLR, arXiv:2509.01253v2; v1 said 1.5x to 10.5x). The cost is that the client now sees per-layer intermediates, so model
confidentiality has to be recovered by obfuscation - Safhire uses randomised shuffling of
those values.

**That obfuscation has since been broken.** Kim and Lee, *Shuffling is Not Enough: Breaking
Permutation-Based Model Confidentiality in Hybrid FHE Inference* (IACR eprint 2026/1527, ESORICS
2026), recover a permutation-invariant summary of a linear layer exactly, needing $`d + 1`$ queries for a
layer with $`d`$ inputs - 5,712 queries for every linear layer of a ResNet-20 - and achieve perfect
model distinguishability. Shuffling plus noise, defended by an appeal to shuffle-model differential
privacy, does not hold.

**This repository sends the non-linear half as secret shares instead**, evaluated under MPyC secure
comparison among three parties: the client, who holds the CKKS key; the server, who holds the model;
and a helper. The conversions between the halves are masked, as Gazelle's and Delphi's are
(`src/qsh/mpc/secret_inference.py`):

- the server masks every slot of each linear output's ciphertext before the client decrypts it:
  slot 0's real part gets a fresh random mask, every other real part and every imaginary part an
  independent one, so the value the client reads in slot 0 is the intermediate plus the mask and
  the other slots show masks;
- the MPC runs on the sum of the client's masked value and the server's negated mask, adds a second
  server mask to its result, and opens that to the client alone, which the server then removes
  inside the next ciphertext;
- the final MPC opens the class index to the client and nothing else.

**Every slot is masked, not slot 0 alone**, by `src/qsh/fhe/masking.py`, which
`tests/test_r84_c1_slot_masking.py` checks by decoding every slot with the client's own key and
finding no linear combination that predicts a product; until Round 84 one scalar mask left the bare
mask in the zero-padded slots and partial sums of the products in the low ones, and one query
recovered the unmasked output and the layer's weight row (confirmed with the TenSEAL backend: the
output to $`1.4 \times 10^{-6}`$, the weights to $`3.3 \times 10^{-6}`$). What the masking now hides, and the OpenFHE exception, are
in [the threat model's table](threat-model.md#what-each-step-protects-in-the-browser-and-in-the-full-deployment).

**What the client decodes is statistically hidden, not perfectly.** CKKS is approximate, so the
masks are real numbers, uniform on $`[-2^{30}, 2^{30})`$ from the OS CSPRNG, where Gazelle and Delphi
mask exactly over a ring. Behind such a mask a value of size $`B`$ is $`B / 2^{30}`$ from any other
in statistical distance, and every run reports two bounds. `mask_statistical_distance` covers the
values that enter and leave the MPC through slot 0, $`n \max_i |v_i| / 2^{30}`$ for the $`n`$ of them (about $`2 \times 10^{-7}`$ on the test CNNs and $`1.4 \times 10^{-6}`$ on the medical use case's $`14 \times 14`$ CNN, recorded
before Round 84). `view_statistical_distance` covers the client's whole view, every real and
imaginary part of every slot it decrypts plus each value the MPC opens, $`\sum_j |v_j| / 2^{30}`$ over those
coordinates: about $`2 \times 10^{-7}`$ on an 8-4-2 MLP, measured 2026-10-30. The masks on the other slots double as
the noise flood over the CKKS error, and each run reports the flood's margin over the error it measured
(`flood_margin_bits`, about 50). Two further limits are part of the claim. It is
semi-honest with an honest majority: a client and helper who pool their Shamir shares recover the
server's masks, and with them every intermediate. And the class index itself is an output, so
label-only extraction from repeated queries stays possible; that is a different attack from this one.

**The attack paper does not analyse the MPC-evaluated case**, and its precondition, a client that
observes plaintext intermediates, was present here through the unmasked slots until Round 84. With
every slot masked, what the client decodes is bounded per run by `view_statistical_distance`; the
claim is the semi-honest, honest-majority one above, and the class index remains an output.
The browser tier is different and says so: its 2PC runs on logits the tab has decrypted, for a model
that is published anyway (`web/src/lib/clientMPC.ts`;
[what each tier protects](threat-model.md#what-each-step-protects-in-the-browser-and-in-the-full-deployment)).

**This is a trip-wire, not just background.** If the non-linear path is ever changed to plaintext
client offload for the latency win, or the conversions lose their masks, eprint 2026/1527 becomes
directly applicable. Anyone making that change should read it first. `tests/test_mpc.py` fails if the
key holder's decrypted slot 0 is unmasked or a party other than the client receives a result, and
`tests/test_r84_c1_slot_masking.py` fails if any other slot the key holder decodes carries a product
of the weights; the first decodes slot 0 only, which is why it passed with the leak above.

**A third option exists as of 2026, and it is named here rather than left implied away.** The split
above rests on non-linearities being expensive under CKKS. Lin and Wu's **Tailor** (IACR ePrint
2026/1551, approved 2026-08-03) evaluates **ReLU and comparisons exactly under FHE** - not
polynomial-approximated - with per-layer precision as a runtime parameter under a single keygen,
reporting MNIST at 96.44% in 222 s. So there is a design that needs **no MPC round at all**.

That does not refute this repository's choice, and the reasons are specific rather than defensive.
Tailor's backends are TFHE and FINAL, not CKKS, so adopting it means changing scheme and not just
layer assignment; 222 s is a server measurement, against a demo whose budget is a page interaction in a
single-threaded WASM tab; and the exactness that makes it attractive is what makes it slow. But the
sentence "non-linearities go to MPC because CKKS cannot do them cheaply" is now only half the story,
and the half it omits is the one a reviewer will raise. Recorded as an alternative design with its
trade-off, not as a refinement of this one.

**The measured number that closes the argument for the specific non-linearity this demo needs.** The
final step of a classifier is an argmax, and there is now a published cost for doing that under CKKS:
Mazzone, Everts, Hahn and Peter, *Efficient Ranking, Order Statistics, and Sorting under CKKS* (USENIX
Security 2025, arXiv:2412.15126), evaluate argmin/argmax over a **128-element vector in 12.83 s**, with
comparison depth *"of up to 2 (constant)"*. That is a state-of-the-art result, not a naive baseline,
and the constant depth blocks the obvious rebuttal that the cost is a depth artefact to be optimised
away. Twelve seconds for one argmax **rules out a homomorphic argmax in a browser tab**, which is why
the logits go out as secret shares to a garbled comparison circuit (`web/src/lib/clientMPC.ts`,
`src/qsh/mpc/secret_inference.py`) rather than staying under CKKS. The split is now a measured decision
rather than a stated preference.

### What the plaintext-versus-CKKS comparison proves, and what it does not

The demo measures its CKKS result against a plaintext reference computed in the same tab
(`web/src/lib/clientFHE.ts` returns `maxAbsError`, about $`10^{-9}`$ on the linear path, and the convolution
path computes its own against a plaintext reference). That comparison is worth having and it is easy to
overstate, so the boundary is drawn here rather than left to a reader.

**It is empirical fidelity. It is not cryptographic integrity.** The verifiable-FHE literature proves a
different property: that **the server ran the circuit that was requested**. Atapoor, Baghery, Pereira
and Spiessens (*Verifiable FHE via Lattice-based SNARKs*, IACR CiC 2024, ePrint 2024/032) verify an
approximate neural network of three layers and more than 100 ciphertexts in *"less than 1 second"*, and
Tremblay Thibault and Walter (Zama, *Towards Verifiable FHE in Practice*, ACM CCS 2025, ePrint
2024/451) prove TFHE bootstrapping with a prover under 20 min, a proof of about 200 kB and a verifier
under 10 ms. Neither proves that the decrypted result matches a plaintext reference - that is not what
those proofs say - and conversely, an agreement figure proves nothing about whether the evaluator
followed the circuit. **This project implements neither construction**, so the honest reading of the
comparison is "the approximate scheme agreed with the exact one on this input", full stop. Anyone who
knows this literature will otherwise read a side-by-side agreement number as an integrity claim, and
nothing here establishes integrity.

In the taxonomy of Peng et al. (*A Survey of Zero-Knowledge Proof Based Verifiable Machine Learning*,
arXiv:2502.18535) - verifiable training, verifiable testing, verifiable inference - this dual-path
comparison sits in **verifiable testing**. Naming the slot is useful precisely because it is the modest
one.

**How to report it, using someone else's convention rather than inventing one.** Two exist, and they
are the same measurement in two directions:

- **An integer count of disagreements, expected zero.** Li, Wu and Miao (arXiv:2605.22237) report
  **"PH-mis"** in Table IX, defined verbatim as *"the integer number of top-1 mismatches between
  plaintext polynomial evaluation and CKKS evaluation on the evaluated test set; it is zero for every
  selected row"* - reported **beside** plaintext and ciphertext accuracy, not folded into either.
- **A percentage of agreements.** Zama's Concrete-ML prints **"Similarity"**, the mean per-sample
  agreement between clear and FHE predictions. That is the convention from the vendor with the largest
  FHE-ML install base.

Either is defensible; neither is this project's invention; reporting an unlabelled error magnitude with
no agreement statistic is the option to avoid. Note also that Concrete-ML's deployment model **returns
class scores and has the CLIENT decrypt**, which is the mainstream construction for encrypted multiclass
inference and is what this demo already does - with the client and the key holder being the same tab.

### The split itself
A common private-inference split (the line of work from Gazelle through Delphi, BOLT and Bumblebee to BLB, and the
preprint EncFormer) is **linear layers under homomorphic encryption** (matmul/conv, as CKKS here; GPU libraries such as HEonGPU accelerate it, and HEonGPU runs here where
it is built) and **non-linear
layers under MPC** (ReLU/argmax via secret-sharing secure comparison). `qsh.mpc.secret_inference`
implements it with TenSEAL/OpenFHE for the linear half and **MPyC** (Shamir shares, the
`ReLU([x]) = [x] * [x>0]` pattern) for the non-linear half, converting CKKS <-> shares at each boundary;
the benchmark reports the FHE-linear vs MPC-non-linear latency split + MPC communication. The linear
half includes a **genuine FHE convolution** (`fhe/conv.py`): im2col turns the encrypted image into
receptive-field patches and each output `(channel, position)` is one `dot_plain(patch_ct, kernel)` +
bias - the same CKKS primitive as a dense layer, and like it not rotation-free: `dot_plain` is a
ciphertext-plaintext multiply followed by a rotate-and-sum over the slots, so the context carries
rotation (Galois) keys, and TenSEAL refuses the dot product without them. The server encrypts one
patch per ciphertext, so it runs one rotate-and-sum per (patch, output channel); the browser packs
every patch into one ciphertext and reduces each output channel with $`\log_2`$ of the block size
in rotations, 16 for the medical student's four $`3 \times 3`$ kernels (`web/src/lib/clientFHE.ts`). The engine
dispatches on tagged layer specs (`mpc/layers.py`: `ConvSpec`/`DenseSpec`/`PoolSpec`/`FlattenSpec`),
so the **medical** use case runs a real MedMNIST-scale CNN under FHE-linear conv + MPC `secure_relu`,
with its average pool on each party's share locally (`secure_maxpool` serves max-pool layers; the
dense MLP path is byte-identical via `normalize_layers`), with every slot masked as above.
Small by design at this demo's operating point - MedMNIST-scale, not ResNet. The quantum-comparison stage has no published benchmark to be judged against, and the
**QSMPC-FHE** row draws an analogy, not a fact about the gates, every one of which is a linear map: Clifford gates
are cheap the way linear layers are and T gates expensive the way non-linear ones are, with no FHE <-> MPC
boundary: the Python QOTP demo evaluates Clifford gates on the encrypted state with Pauli key updates,
the browser's comparison circuit applies its T gates to the padded state without correcting or
decrypting it, so it measures cost only, and the Rate-1 module is a transport with no `Eval`, so it
evaluates nothing. **On ct/pt:** the QSMPC-FHE row's ct/pt is **not rendered** (a dash), on either
transport, because no quantum ratio can share a column with the CKKS byte ratio
([what ct/pt measures](models-and-benchmarks.md#what-ctpt-measures)). The pages' **lightweight / medium / large** model-size selector was removed, because it scaled
invented MLPs rather than the models that exist; `tier_architectures` and `workload_multipliers` remain
in the config for the CLI benchmark's `--model-size` and `--workload`. In the browser, the benchmark costs
the encrypted student where a use case has one, and the full deployment's dense path on finance costs the one published MLP ([`models-and-benchmarks.md`](models-and-benchmarks.md#the-finance-models-on-114-inputs-and-the-compact-gnn)).

## SPA shape
Overview, Introduction & Value, Validations, E2E Orchestration (generic "run any pipeline"), Use Cases
index, and **5 per-use-case simulator pages** (`/usecase/:id`), and in the client-only build a sixth, the DeFi lending check. The E2E page shows its run in two tabs:
the use-case pages' architecture canvas, for any use case or the generic demo, and the
stage-order graph, the one figure that also places the stages only the full deployment runs.

**Agentic AI, MCP** is a **cross-cutting per-use-case layer** (`web/src/components/AgenticAIPanel.tsx`) - a
reusable panel **embedded in every use-case page**, not a standalone page (MCP is treated here as the AI
integration layer under the quantum-safe channel, applied per use case; the standalone `/agentic-ai` page was
removed in Round 12 and now redirects to the Use Cases index). It runs a small language model **in the
browser** - Transformers.js (`@huggingface/transformers`, onnxruntime-web, WASM by default and WebGPU on
request since Round 60) or WebLLM
(`@mlc-ai/web-llm`, WebGPU), both Apache-2.0 and **dynamically imported** (async chunks, never in the entry
bundle). The AI request/response is wrapped in a **client-side quantum-safe MCP channel**
(`web/src/lib/clientMcp.ts` - a zero-server mirror of `pqc/mcp_bridge.py` + `transport.py` via @noble
ML-KEM-768/ML-DSA-65 + WebCrypto HKDF/AES-256-GCM), with a **per-industry MCP tool** (`score_transaction` /
`query_cohort` / `pool_allele_counts` / `inspect_qkd_telemetry` / `relay_mission_telemetry`, and on the lending page, in the browser only,
`check_position_health`) and the live
run's metrics composed into the prompt. Everything fails soft (WebGPU selected without a usable adapter
-> Transformers.js WASM, and the result says so; the MCP envelope always runs). Each use-case page
unifies a **live architecture canvas** (each party's components and a lane per stage, driven by the running pipeline's
stages - Start/Pause/Step/Stop/Restart), that industry's benchmark, and a signed SHAP explanation
(the five industry pages; the DeFi lending page has no model to explain). **One Run drives both**: the live pipeline runs, and the
`QuantumComparisonStage` assembles the benchmark **from that run** into `ctx.artifacts["benchmark_result"]`
(rides on `/api/runs/{id}`, no extra endpoint) - the MPC-FHE row is built from the run's measured FHE-linear +
MPC-non-linear cost, next to the QSMPC-FHE comparison row (no advantage score is displayed). There is **no separate "Run
benchmark" button**; `BenchmarkPanel` is a controlled results panel. The diagram makes the MPC-FHE
secret-sharing over **LAN <-> WAN <-> LAN** explicit (CKKS ciphertext for the linear half, secret-shares for
the non-linear half). The run engine is a shared hook (`web/src/lib/usePipelineRun.ts`) reused by the
Orchestration page and every use-case page; the demo mirrors it client-side via
`clientCompute.assembleBenchmark` (zero `/api` compute).

**Config single source of truth.** The benchmark cost model, per-use-case tier architectures, workload
multipliers, the retired advantage function's weights, demo data sizes and in-browser-AI knobs all live in
`src/qsh/config/defaults.py`, overlaid by `config.yaml` (or the file `$QSH_CONFIG` names). The backend reads the dataclasses directly; the SPA gets the same data from
`/api/config` (full mode) or the baked `web/src/lib/config.defaults.json` (demo, zero `/api`), generated
by `scripts/export_config.py`. So the demo's representative numbers can never drift from the backend
(`web/src/lib/config.ts` is the single frontend accessor; a test asserts the baked JSON == the config).

## Real client-side FHE/MPC, QFL, and a real MCP server
The public demo's encrypted compute is **genuinely real and measured in the browser** (no server;
the benchmark row prices the model each page encrypts at its own size, scale 1, and scales a measured
per-operation cost only on the generic demo, which has no model to cost, and on medical's CNN workload if its
convolution did not run, and labels which it did):
- **FHE** - `web/src/lib/clientFHE.ts` runs **node-seal** (Microsoft SEAL -> WASM, MIT) **CKKS**: the
  feature vector is encrypted, the linear layer $`Wx + b`$ is evaluated homomorphically (multiply-plain +
  rotate-and-add slot sum), and only the decrypted logits leave encryption. Reported FHE-linear ms,
  ciphertext bytes and the approx. $`10^{-9}`$ approximation error are real `performance.now()` measurements.
- **MPC** - `web/src/lib/clientMPC.ts` runs a real **garbled-circuit authenticated-garbling 2PC**
  (Polytune with a Garble-compiled circuit, MIT, built from `wasm/qsh-mpc` by the web image's Rust stage;
  `mpc-framework` + `emp-wasm-engine` + `summon-ts` until Round 65): the logits are additively
  secret-shared modulo $`2^{32}`$ with masks from the browser's CSPRNG (since Round 66), the argmax circuit
  privately reconstructs + compares them, and **both parties run loopback
  in one tab** (zero VPS) - the reported MPC ms + real garbled-circuit communication bytes are measured.
- **Threshold FHE** - `web/src/lib/fedThresh.ts` loads Lattigo v6.3.0 (Go -> WASM, Apache-2.0, built from
  `wasm/qsh-fedthresh`) for threshold CKKS and BGV: the medical federation's sums and its DP arm on request, the
  genomics sum on request, and the lending page's committee. Every party is notional, in one tab, and each
  decryption share is flooded by the module's own uniform noise.
- **QFL** - "Quantum Federated Learning" runs on every run of the finance and medical pages; it is
  not a toggle. It performs a real client-side FedAvg, on finance over the page's own bundled sample and on medical across four
  real hospitals (UCI Heart Disease, since 2026-11-13), so it is
  part of what the demo does rather than something to opt into. Server side, reached only by a direct
  `POST /api/run/medical_fl` with `qfl` set and no `dataset` (no page sends that; the medical page federates its CNN):
  `ai.federated.federated_train(kind="qfl")` trains a hybrid **PennyLane VQC (`HybridQNN`) + classical**
  model with FedAvg under pairwise-mask secure aggregation, each pair of clients agreeing its mask
  seed by ML-KEM-768 with X25519 (CPU, since `default.qubit` simulates the VQC).
  Demo, on finance: `clientQFL` (`web/src/lib/clientQFL.ts`, which `clientCompute` imports) is an in-browser
  FedAvg of a 4-weight logistic regression whose features come from `qcnnExpectation`, a closed-form
  $`\tanh\big(\tfrac{1}{n}\sum_i \sin(x_i + 0.5\,i)\big)`$ with no circuit or state vector behind it, so nothing quantum is
  computed in the browser's QFL stage; round accuracy is genuinely computed. On medical, `clientFedHeart`
  (`web/src/lib/clientFedHeart.ts`) runs FLamby's Fed-Heart-Disease baseline instead, logistic regression on 13
  features across the four hospitals, and `clientQFL` runs there only if the hospitals' file cannot be read. Both
  aggregate through the same pairwise masks, from seeds each pair of clients agrees by ML-KEM-768 with X25519, as in the full deployment
  ([what that hides](threat-model.md#what-each-step-protects-in-the-browser-and-in-the-full-deployment)).
- **Real MCP server** (`src/qsh/mcp/server.py`, full deployment only) - an **`MCPServer`** server (MCP Python
  SDK, MIT) exposing the 5 per-industry tools; `pqc/mcp_bridge.secure_agent_call` now **dispatches the
  real tool** and seals the **ML-DSA-signed result** back over an AES-GCM channel keyed by a PQC
  session, optionally mixed with a fixed 32-byte QKD-domain constant (no QKD key reaches this channel;
  disjoint nonce ranges per direction). `src/qsh/mcp/fs_interop.py` connects (stdio) to the **official
  `@modelcontextprotocol/server-filesystem`** and carries its real result under the same quantum-safe
  seal: real external-MCP interop, over the SDK's low-level session and so its pre-2026 handshake (the
  result's `protocol_version` says which). `/api/mcp/{tools,call,filesystem}`. The demo keeps the
  client-side `clientMcp.ts` mirror, so the VPS takes **zero per-user MCP load**.
- **The channel's messages** are MCP revision 2026-07-28 (Round 86): a `tools/call` request with an id
  and the required `_meta` fields, and a JSON-RPC response with `resultType: "complete"`, checked against
  the SDK's own types and the browser's text against Python's (`web/scripts/vectors/mcp_envelope_vectors.json`).
  In that revision's terms it is a custom transport, in one process, which it asks to document three
  things. Establishment: one ML-KEM-768 + X25519 session per request. Framing: one AES-256-GCM record per
  message, associated data `mcp`, holding `{body, sig, alg}`, where `body` is the exact JSON-RPC text the
  ML-DSA-65 signature covers. Cancellation: none, since a session carries one request and its response.
  It serves `tools/call` only, so it is not a complete MCP implementation.
- **Per-industry real data/models** - finance: an XGBoost teacher on AMLworld, distilled to a
  115-parameter CKKS-linear student on its 114 inputs; since F7b (2026-11-25) the browser's CKKS steps run F7b's square
  network on those inputs end to end, the finance QCNN reads eight of the same inputs (since Round 86's batch 6), and the
  PaySim demo sample feeds the federated step; medical: a MedMNIST CNN; **genomics: the PGS-Catalog polygenic risk score**
  PGS000783, whose full 158-variant dot product runs under CKKS in the browser and in the full
  deployment, each person against their own super-population's 90th percentile over all 2,504 individuals of the
  panel (since Round 86's batch 6; the pooled cut is shown beside it); telecom: synthetic QKD-attack data,
  whose published `telecom_ids.qml` is a random forest
  ([and why](findings.md#telecom-the-classical-forest-wins)); satellite: ESA-ADB telemetry for the
  forecaster and its student and OPS-SAT-AD for the segment classifier and its student, with CKKS checks of the students in the browser and a CKKS anomaly score of one segment in the full deployment
  ([which pages encrypt](models-and-benchmarks.md#which-pages-encrypt)). The FHE-*encrypted*
  inference is the FHE-feasible part; the full model is the real industry architecture (honest crypto scope).

**Backend layout (kept lean).** Modules: `pqc/` (hybrid KEM, transport, signatures,
MCP bridge), `qkd/` (BB84, channel, QSDC), `qsmpc/` (QOT, Shamir, secure summation), `fhe/` (CKKS
inference, conv, backends), `mpc/` (secret inference, layers), `ai/` (models incl. `HybridQNN`, federated,
explainability), `qml_ids/`, `benchmark/`, `usecases/`, `orchestration/`, `mcp/`, `config/`
(single source), `qrng/` (the simulated QRNG, its health tests and extractors), `qhe/` (QOTP, the QCNNs, Rate-1 transport), `models/` (the registry, training, export, publishing), `data/` (loaders), `monitoring/` (the Prometheus exporter), `crypto_inventory.py` (the CBOM's source), `quantum_device.py` and `cli.py`. Not every `/api/*` endpoint has a caller in the SPA. `/api/mcp/tools`,
`/api/mcp/call` and `/api/mcp/filesystem` have **no** reference anywhere in `web/src`; the SPA's MCP
path is `/api/demo/mcp` or the in-browser `clientMcp.ts` mirror, so those three are reachable only by
an external MCP client. `/api/health`, `/api/usecases`, `/api/benchmark`, `/api/alice-bob`,
`/api/infer/fraud`, `/api/results`, `/api/download/{filename}` and `/api/restart` serve only direct
API clients too: `web/src/lib/api.ts` carried wrappers for them that nothing in the SPA called, and
Round 86 removed those, with the browser mirrors of the benchmark and Alice-Bob endpoints. The
full-mode SPA uses the run controls (`/api/run`, `/api/stop`, `/api/pause`, `/api/resume`,
`/api/step`, `/api/runs/{id}`, `/api/ws/{id}`; Restart stops the run and starts a new one),
`/api/config`, `/api/crypto-options` and the three `/api/demo/*` endpoints. The dense+conv hybrid dispatch is unified
(`normalize_layers`), and config is centralized.

## Two compute topologies
- **Full** (GPU box): everything runs server-side - federated training (own FedAvg; PennyLane QFL by direct API call), CPU
  FHE (TenSEAL / OpenFHE) and GPU FHE (HEonGPU, where `scripts/build_heongpu.sh` has built it), GPU quantum sim (PennyLane's lightning.gpu through `quantum_sim.device`; CUDA-Q is benchmarked only), the real MCP server, Prometheus + Grafana.
- **Client-side build** (no GPU, no server-side ML): the static SPA runs **all** heavy compute in the
  browser (PQC via @noble in plain JavaScript, **real CKKS FHE, threshold CKKS and BGV, and garbled-circuit MPC**, ONNX inference, in-browser
  AI, JS BB84/PSI/SHAP/QFL, the client MCP mirror, and the Python walkthrough on Pyodide, from an origin of its own) - it makes **zero `/api` compute calls** (Validations'
  PQC/QKD/MCP are client-mirrored). It ships **no backend at all**. A slim
  API image (core+api, no FHE/torch) used to run beside it as a `?demo=full` fallback. Two separate
  removals a round apart: **Round 17** stopped serving it after testing it on the deployed site, and
  **Round 18** deleted `docker/Dockerfile.api.demo` itself once nothing referenced it. The
  image excludes FHE by design, so any run it accepted failed at `No module named 'tenseal'` and
  ended in `State: error`, while the page still told the visitor no computation was sent to a
  server. It also left `/api/run/*` writable by anonymous visitors. The client-only image now
  carries `docker/env/Caddyfile.client-only`, which answers `/api` and `/metrics` with 404, and
  `VITE_CLIENT_ONLY=1` makes `?demo=` non-overridable - a client-only build is client-only.
  The **demo** topology therefore offers inference plus the in-browser federated stage, which runs on
  every finance and medical run; the **full**
  topology additionally runs server-side federated learning + FHE inference + the MCP server. AI model weights come from
  Hugging Face at a pinned revision (browser-cached), and the engines' runtime files from the demo host.

## GPU state-vector simulation
CUDA-Q, PennyLane `lightning.gpu` and Qiskit Aer GPU 0.18.2 all run on this Blackwell `sm_120` GPU (measured 2026-11-06,
[models-and-benchmarks.md](models-and-benchmarks.md#state-vector-simulators-measured)); earlier text here said Aer's wheels did not.
The Python tiers choose by `quantum_sim.device`, `default.qubit` by default: at the 4 to 8 wires the shipped circuits use, every
backend answers in milliseconds, and the GPU pays from about 18 qubits. Qiskit (CPU/Aer-CPU) is still used for circuit authoring.
